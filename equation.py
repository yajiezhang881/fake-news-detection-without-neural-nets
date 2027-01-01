"""Direct implementation of the winning formula. No lookup or model file."""
import json, math, unicodedata
from collections import Counter
import numpy as np

def tokens(s):
    return ''.join(x for x in unicodedata.normalize("NFKC",s or "") if '\u3400'<=x<='\u9fff')

def terms(title,ocr,principal):
    t,o=map(tokens,(title,ocr))
    A={t[i:i+2] for i in range(len(t)-1)}
    B=[o[i:i+2] for i in range(len(o)-1)]
    C={t[i:i+4] for i in range(len(t)-3)}
    D={o[i:i+4] for i in range(len(o)-3)}
    first={}
    for j,e in enumerate(B):
        if e in A:first.setdefault(e,j)
    cov=len(first)/len(A) if A and B else .5
    nov=len(D-C)/len(D) if C and D else .5
    early=sum(1-(j+.5)/len(B) for j in first.values())/len(A) if A and B else .5
    head=min(first.values())/len(B) if first else .5
    counts=sorted(Counter(t).values());n=len(t);v=len(counts)
    div=v/n if n else .5
    gini=sum((2*i-v+1)*c for i,c in enumerate(counts))/(v*n) if n else .5
    deg=Counter(c for edge in A for c in edge)
    eff=sum(deg.values())**2/(v*sum(x*x for x in deg.values())) if deg else .5
    return dict(cov2=cov,nov4=nov,earlymass=early,head=head,tdiv=div,tgini=gini,
                tedge_eff=eff,principal=principal)

def ratio(a,b):return a/(a+b) if a+b else .5
def harmonic(a,b):return 2*a*b/(a+b) if a+b else 0.
def odds(a,b):return ratio(a*(1-b),b*(1-a))
def value(cov2,nov4,earlymass,head,tdiv,tgini,tedge_eff,principal):
    relation=math.sqrt(harmonic(cov2,nov4)*ratio(earlymass,head))
    texture=harmonic(odds(tdiv,tgini),odds(tedge_eff,principal))
    return float(np.round(relation*texture,12))

def classify(title,ocr,principal):
    f=terms(title,ocr,principal)
    s=value(**f)
    return dict(label="真" if s>.5 else "假",score_real=s,confidence=.5+abs(s-.5),
                tied=s==.5,terms=f,reason=dict(
                    overlap_and_position=math.sqrt(harmonic(f['cov2'],f['nov4'])*ratio(f['earlymass'],f['head'])),
                    title_and_frame_structure=harmonic(odds(f['tdiv'],f['tgini']),odds(f['tedge_eff'],f['principal']))),
                note="两项之积大于 0.5 判真。支持度不是概率。")

def spectrum(path):
    import av
    av.logging.set_level(av.logging.ERROR)
    partial=False
    for quick in (True,False):
        frames=[]
        try:
            with av.open(str(path)) as c:
                v=c.streams.video[0];v.thread_count=1
                if quick:v.codec_context.skip_frame='NONKEY'
                for j,f in enumerate(c.decode(v)):
                    if quick or j%24==0:
                        frames.append(f.to_ndarray(format='gray',width=64,height=96))
                    if len(frames)>=20 or (len(frames)>=4 and (f.time or 0)>=45):break
        except (av.error.FFmpegError,IndexError,ValueError):partial=True
        if len(frames)>=3:break
    if len(frames)<3:return .5,True
    x=np.stack(frames).astype(float).reshape(len(frames),-1)/255
    x-=x.mean(1,keepdims=True)
    vals=np.maximum(0,np.linalg.eigvalsh(x@x.T))
    return (float(vals[-1]/vals.sum()) if vals.sum()>1e-12 else .5),partial

def detect(path,title,ocr):
    mass,partial=spectrum(path)
    return dict(classify(title,ocr,mass),partial_decode=partial)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('path',metavar='video')
    p.add_argument('--title',required=True)
    p.add_argument('--ocr',required=True)
    print(json.dumps(detect(**vars(p.parse_args())),indent=2,ensure_ascii=False))
