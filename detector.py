"""Formula-first FakeSV detection with a bounded ridge residual."""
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

# Intercept, 13 measurements, then their squares.
WEIGHTS = (
    -0.9284452601364601, -0.44538189718709525, -0.49594310670644276,
    -0.27638465232286946, 0.4872516624510705, 0.2340274755774447,
    1.2160613369413544, -0.06737146316923935, -0.4134502376916837,
    0.2923772875155692, 0.5192846144672374, 0.11319249657636181,
    0.8040466889564415, 0.632124854288197, 0.30175992891903297,
    0.29294744919641985, 0.20882919701489744, -0.34435397276559293,
    0.43017813219734696, 0.9152968488318692, 0.4303407827487182,
    0.2998661061718137, 0.027750910055034404, -0.3730864790997403,
    -0.11423497692696893, -0.05103202955500163, -0.9724276103036138,
)
LIMIT = 0.1

def classify(title, ocr, principal, use_residual=True):
    f = terms(title, ocr, principal)
    raw = value(**f)
    t, o = title or "", ocr or ""
    a = sum("\u3400" <= c <= "\u9fff" for c in t)
    b = sum("\u3400" <= c <= "\u9fff" for c in o)
    x = [*f.values(), a/(a+20), b/(b+50), min(a,b)/max(a,b,1),
         sum(c.isdigit() for c in t)/max(len(t),1), sum(c.isdigit() for c in o)/max(len(o),1)]
    residual = math.fsum(w*z for w,z in zip(WEIGHTS, [1,*x,*(v*v for v in x)])) if use_residual else 0.
    score = max(0., min(1., raw + max(-LIMIT, min(LIMIT, residual))))
    return dict(label="真" if score>.5 else "假", score_real=score, formula=raw,
                correction=score-raw, confidence=.5+abs(score-.5), terms=f)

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

def detect(path,title,ocr,use_residual=True):
    mass,partial=spectrum(path)
    return dict(classify(title,ocr,mass,use_residual),partial_decode=partial)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('path',metavar='video')
    p.add_argument('--title',required=True)
    p.add_argument('--ocr',required=True)
    p.add_argument('--no-residual',dest='use_residual',action='store_false')
    print(json.dumps(detect(**vars(p.parse_args())),indent=2,ensure_ascii=False))
