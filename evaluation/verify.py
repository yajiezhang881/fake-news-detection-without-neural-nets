"""Local: verify public aggregate tables. --private: recompute from sealed rows."""
import csv,json,sys,gzip,itertools
from collections import Counter
from independent import sha,read,require,ROOT,ML,checks,ids
from topics import topic

def close(a,b):
    require(abs(a-b)<1e-10,repr((a,b)))
def aggregate():
    s=read('summary.json')
    for path,h in {**read('audit.json')['hashes'],**s['hashes']}.items():
        if '.' in path:require(sha(path)==h,path)
    with open('metrics.csv',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==len(set((r['version'],r['topic']) for r in rows))==24,'rows')
    for r in rows:
        w=s['versions'][r['version']][r['topic']]
        a,b,c,d=w['cm']
        m=a+b+c+d
        require(w['cm']==[int(r[k]) for k in ['TN','FP','FN','TP']],'counts')
        for k,v in w.items():
            if k=='cm':continue
            if k=='timing_ms':
                for field,t in v.items():close(t,float(r[field+'_ms']))
            else:close(v,float(r[k]))
        close(w['n'],m)
        close(w['macro_f1'],a/(2*a+b+c)+d/(2*d+b+c))
        close(w['accuracy'],(a+d)/m)
        close(w['precision_fake'],d/(b+d))
        close(w['recall_fake'],d/(c+d))
        close(w['f1_real'],2*a/(2*a+b+c))
        close(w['f1_fake'],2*d/(2*d+b+c))
        u=s['versions']['ML'][r['topic']]['cm']
        require((a+b,c+d)==(sum(u[:2]),sum(u[2:])),'support')
    for name,v in s['versions'].items():
        t=v['overall'];parts=[w for k,w in v.items() if k!='overall']
        require(t['n']==542 and [sum(col) for col in zip(*(w['cm'] for w in parts))]==t['cm'],'sums')
        close(t['brier'],sum(w['brier']*w['n'] for w in parts)/542)
        if name!='ML':close(t['timing_ms']['mean'],sum(w['timing_ms']['mean']*w['n'] for w in parts)/542)
        if name!='L3':
            pair=s['paired'][name]
            close(pair['only_other_correct']+pair['both_correct'],t['accuracy']*542)
            close(pair['only_L3_correct']+pair['both_correct'],s['versions']['L3']['overall']['accuracy']*542)
    print('Checked overall and topic aggregates, CSV and checksums.')
def private():
    au=read('audit.json')
    require(au['hashes']==checks(),'freeze')
    videos=set(ids('test'))
    labels={}
    for line in (ROOT/'fakesv/fake_sv.json').open():
        if not line.strip():continue
        r=json.loads(line);k=str(r['video_id'])
        if k in videos:labels[k]=(int(r['annotation']=='假'),topic(r.get('keywords')))
    pred={k:{} for k in read('summary.json')['versions']}
    for group,h in au['files'].items():
        path='private/'+group+'.jsonl.gz'
        require(sha(path)==h,'archive')
        for line in gzip.open(path):
            vid,entries=json.loads(line)
            for key,w in entries.items():
                pred[key][vid]=(int(w['label']=='假'),1-w['score_real'] if key=='L3' else w['p_fake'])
    for line in gzip.open(ML/'official/full.jsonl.gz'):
        w=json.loads(line);pred['ML'][str(w['id'])]=(w['label'],w['p_fake'])
    for name,stats in read('summary.json')['versions'].items():
        require(set(pred[name])==videos,'coverage')
        for t,w in stats.items():
            records=sorted((pred[name][k][1],y,pred[name][k][0]) for k,(y,g) in labels.items() if t=='overall' or t==g)
            counts=Counter((y,d) for p,y,d in records)
            require([counts[a,b] for a,b in itertools.product(range(2),repeat=2)]==w['cm'],'confusion')
            close(w['brier'],sum((y-p)**2 for p,y,d in records)/len(records))
            neg=pos=points=0
            for p,batch in itertools.groupby(records,key=lambda x:x[0]):
                c=Counter(y for _,y,_ in batch)
                points+=c[1]*(neg+.5*c[0])
                pos+=c[1];neg+=c[0]
            close(w['auroc'],points/(pos*neg))
    print('Verified all 24 confusion matrices, Brier and tie-aware rank AUROC from private records.')
if __name__=='__main__':
    aggregate()
    if '--private' in sys.argv:private()
