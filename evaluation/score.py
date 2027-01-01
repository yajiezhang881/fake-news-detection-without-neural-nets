"""Scoring takes place only after all inference artifacts are sealed."""
import csv,json,gzip
import numpy as np
from independent import checks,read,store,ids,ROOT,ML,require,sha,Path
from topics import topic

def metrics(y,d,p):
    tn,fp,fn,tp=cm=np.bincount(2*y+d,minlength=4).tolist()
    f0=2*tn/(2*tn+fp+fn)
    f1=2*tp/(2*tp+fp+fn)
    pairs=p[y==1,None]-p[y==0]
    auc=float((pairs>0).mean()+.5*(pairs==0).mean())
    return dict(n=len(y),cm=cm,macro_f1=(f0+f1)/2,accuracy=(tp+tn)/len(y),
                precision_fake=tp/max(tp+fp,1),recall_fake=tp/(tp+fn),
                f1_real=f0,f1_fake=f1,auroc=auc,brier=float(np.mean((p-y)**2)))
def fscore(c):
    tn,fp,fn,tp=c.T
    return tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn)
def main():
    audit=read('audit.json')
    require(checks()==audit['hashes'],'frozen artifacts changed')
    require(sha(ROOT/'data/FakeSV/data-split/vid_time3_test.txt')==audit['split'],'split changed')
    order=ids('test')
    allowed=set(order)
    gold={}
    for l in (ROOT/'fakesv/fake_sv.json').open():
        if not l.strip():continue
        row=json.loads(l);k=str(row['video_id'])
        if k in allowed:
            require(k not in gold,'duplicate annotation')
            gold[k]=({'真':0,'假':1}[row['annotation']],row.get('keywords') or '')
    require(set(gold)==allowed,'missing truth')
    y=np.array([gold[k][0] for k in order])
    events=[gold[k][1] for k in order]
    groups=np.array([topic(v) for v in events])
    data={k:{} for k in ('L3','L2','L2_44','ML')}
    for source,h in audit['files'].items():
        file=Path('private')/(source+'.jsonl.gz')
        require(sha(file)==h,'inference file changed')
        with gzip.open(file) as f:
            for line in f:
                vid,preds=json.loads(line)
                for version,z in preds.items():
                    require(vid not in data[version],'duplicate prediction')
                    data[version][vid]=z
    with gzip.open(ML/'official/full.jsonl.gz') as f:
        for line in f:
            z=json.loads(line);vid=str(z['id'])
            require(z['mode']=='full' and vid not in data['ML'],'ML archive')
            data['ML'][vid]=z
    ref=read('published_ml.json')['modes']['full']
    require(set(groups)==set(ref['topics']),'topic mismatch')
    blocks,idx=np.unique(events,return_inverse=True)
    n=len(blocks)
    rng=np.random.default_rng(2027)
    draws=rng.multinomial(n,np.full(n,1/n),size=5000)
    results={};rows=[];paired={}
    for name,m in data.items():
        require(set(m)==allowed,'population mismatch '+name)
        records=[m[k] for k in order]
        d=np.array([r['label'] if name=='ML' else {'假':1,'真':0}[r['label']] for r in records])
        p=np.array([r['p_fake'] for r in records])
        require(((p>=0)&(p<=1)&(d==(p>=.5))).all(),'direction '+name)
        stats=results[name]={}
        for group in ['overall']+sorted(set(groups)):
            mask=groups==group if group!='overall' else np.ones(len(y),bool)
            s=metrics(y[mask],d[mask],p[mask])
            if name=='ML':
                old=ref if group=='overall' else ref['topics'][group]
                for key,val in s.items():
                    require(np.allclose(old[key],val,atol=1e-10,rtol=0),'ML mismatch '+group+' '+key)
                if group=='overall':s['timing_ms']=ref['timing_ms']
            else:
                rec=[r for r,ok in zip(records,mask) if ok]
                times=np.array([r['ms'] for r in rec])
                s['timing_ms']=dict(mean=float(times.mean()),p50=float(np.median(times)),p95=float(np.percentile(times,95)))
                for field in ('partial_decode','tied' if name=='L3' else 'uncertain'):
                    s[field]=sum(bool(r[field]) for r in rec)
            stats[group]=s
            rows.append(dict(version=name,topic=group,**{k:v for k,v in s.items() if k not in ('cm','timing_ms')},
                             **dict(zip(('TN','FP','FN','TP'),s['cm'])),**{k+'_ms':v for k,v in s.get('timing_ms',{}).items()}))
        c=np.zeros((n,4),int)
        np.add.at(c,(idx,2*y+d),1)
        boot=fscore(draws@c)
        if name=='L3':base=boot;ok3=d==y
        else:
            ok=d==y
            paired[name]=dict(delta=results['L3']['overall']['macro_f1']-stats['overall']['macro_f1'],
                keyword_interval_95=np.percentile(base-boot,[2.5,97.5]).tolist(),
                only_L3_correct=int((ok3&~ok).sum()),only_other_correct=int((~ok3&ok).sum()),
                both_correct=int((ok3&ok).sum()),both_wrong=int((~ok3&~ok).sum()))
    require(results['L2_44']['overall']['cm']==[174,64,78,226],'baseline check')
    require(checks()==audit['hashes'],'artifacts changed')
    report=dict(n=len(order),n_keywords=n,versions=results,paired=paired,model_bytes=dict(L3=0,L2=0,L2_44=0,ML=(ML/'run/model.joblib').stat().st_size),
               hashes={k:sha(k) for k in ['score.py','audit.json']},bootstrap=dict(replicates=5000,seed=2027,unit='keywords'))
    store('summary.json',report)
    with open('metrics.csv','x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
    print('OK',len(rows),n)
if __name__=='__main__':main()
