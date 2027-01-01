"""Independent one-shot inference. No import of search, training, validation or scoring."""
from pathlib import Path
import sys,os,json,time,gzip,hashlib,platform
from concurrent.futures import ProcessPoolExecutor
os.umask(0o077)
HOME=Path.home()
ROOT=Path(os.environ.get("DATA_ROOT",HOME/'data_from_zhangyajie'))
L3=Path(os.environ.get("FORMULA",HOME/'sv_math_level3'))
L2=Path(os.environ.get("RULES",HOME/'sv_rules_level2_next'))
ML=Path(os.environ.get("ML_RUN",HOME/'misinfo_unified_WLOV1Cff_v2'))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def store(p,data):
    with Path(p).open("x") as f:json.dump(data,f,ensure_ascii=False,indent=2)
def require(test,msg):
    if not test:raise RuntimeError(msg)
def checks():
    hashes={}
    for name,path,key,expected in (
        ('L3',L3,'sha','b89d0b9dce8b6aab0e0f30c8a6e0b23b5f75c61e8d1b3a0f5d8c7fefd137df3d'),
        ('L2',L2,'hashes','9bd92282c1585bf24fc5fb7f22644521b4bf9da28478337b21a7938d972334a6')):
        manifest=path/'frozen.json'
        require(sha(manifest)==expected,name+' freeze mismatch')
        hashes[name]=expected
        for file,val in read(manifest)[key].items():
            require(sha(path/file)==val,name+' mismatch '+file)
    for name,file,expected in [
        ('L3_python',L3/'equation.py','6588ccc583044b652848d4ad57c5a23a49b664f5c368128b96cac5f95ce729dd'),
        ('L2_44',L2/'baseline/detector.py','f196ea2e7aa51009415f1eafff54a3472f58ba651771ec945932ec6c801e1289'),
        ('ML_file',ML/'run/model.joblib','6b675fcd47bb93b6069c2f172a57d45930cc328279d86a9a6bcb4b5a24e9e8ae'),
        ('ML_predictions',ML/'official/full.jsonl.gz','96d0c43d7ad18416400901ea6256355961c3dd51aea1309d9b8e0110b416c342')]:
        require(sha(file)==expected,name+' mismatch')
        hashes[name]=expected
    for f in ('independent.py','topics.py','published_ml.json'):hashes[f]=sha(f)
    return hashes
def ids(part):
    return (ROOT/'data/FakeSV/data-split'/('vid_time3_'+part+'.txt')).read_text().split()
def population():
    order=ids('test');allowed=set(order)
    require(len(order)==len(allowed)==542,'unexpected test split')
    require(not allowed.intersection(ids('train')+ids('val')),'overlap')
    inputs={}
    for line in (ROOT/'fakesv/fake_sv.json').open():
        if not line.strip():continue
        row=json.loads(line)
        k=str(row['video_id'])
        if k not in allowed:continue
        require(k not in inputs,'duplicate')
        path=ROOT/'fakesv/video'/(k+'.mp4')
        require(path.is_file() and path.stat().st_size>0,'missing video')
        inputs[k]=(k,str(path),row.get('title') or '',row.get('ocr') or '')
    require(set(inputs)==allowed,'metadata incomplete')
    return [inputs[k] for k in order]
def run(which,items):
    if which=='L3':
        sys.path.insert(0,str(L3))
        import equation as model
        require(Path(model.__file__).resolve()==(L3/'equation.py').resolve(),'wrong import')
    else:
        sys.path.insert(0,str(L2))
        import predict as model
        from baseline.signal_av import measure
        from baseline.detector import classify as first
        require(Path(model.__file__).resolve()==(L2/'predict.py').resolve(),'wrong import')
    import av,numpy
    require(av.__version__=='17.1.0' and numpy.__version__=='2.2.6','wrong runtime')
    out=Path('private')/(which+'.jsonl.gz')
    with gzip.open(out,'xt',encoding='utf-8') as fp:
        for j,(vid,path,t,o) in enumerate(items,1):
            start=time.perf_counter_ns()
            if which=='L3':
                r=model.detect(path,t,o)
                elapsed=(time.perf_counter_ns()-start)/1e6
                pred=dict(L3=r)
            else:
                measurements=measure(path)
                mid=time.perf_counter_ns()
                current=model.classify(t,o,measurements)
                end=time.perf_counter_ns()
                elapsed=(end-start)/1e6
                begin=time.perf_counter_ns()
                original=first(t,o,measurements)
                original_ms=(time.perf_counter_ns()-begin+mid-start)/1e6
                pred=dict(L2=current,L2_44=original)
            for key,z in pred.items():
                if key=='L3':z['p_fake']=1-z['score_real']
                else:z['partial_decode']=measurements['partial']
                z['ms']=original_ms if key=='L2_44' else elapsed
                require(z['label']==('假' if z['p_fake']>=.5 else '真'),'unexpected score direction')
            print(json.dumps([vid,pred],ensure_ascii=False,allow_nan=False),file=fp)
            if j%100==0:print(which,j,flush=True)
    return which,sha(out)
def main():
    before=checks()
    items=population()
    print('frozen files and inputs OK',len(items),flush=True)
    Path('private').mkdir(mode=0o700)
    with ProcessPoolExecutor(2) as pool:
        jobs=[pool.submit(run,name,items) for name in ('L3','L2')]
        files=dict(j.result() for j in jobs)
    require(checks()==before,'freeze changed')
    store('audit.json',dict(hashes=before,files=files,python=platform.python_version(),n=len(items),
                            split=sha(ROOT/'data/FakeSV/data-split/vid_time3_test.txt'),
                            timing='one sequential worker per family, concurrent L3 and L2, decode included'))
    print('completed; freeze rechecked')
if __name__=='__main__':main()
