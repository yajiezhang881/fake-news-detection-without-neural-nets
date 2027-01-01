"""Fit compact residuals on the official training split and select on validation."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FAMILIES = ("original", "structure", "curve", "interaction", "structure_curve")
PENALTIES = (0.3, 3.0, 30.0)
LIMITS = (0.06, 0.10, 0.15, 0.20, 0.24)
TARGETS = ("residual", "balanced_residual", "score_blend")
TRAIN_N = 2480


def vector(title, ocr, features, raw, family):
    base = list(features.values())
    if family == "original":
        return [1, *base]
    if family in ("structure", "structure_curve"):
        t, o = title or "", ocr or ""
        a = sum("\u3400" <= c <= "\u9fff" for c in t)
        b = sum("\u3400" <= c <= "\u9fff" for c in o)
        length = [a/(a+20), b/(b+50), min(a,b)/max(a,b,1),
                  sum(c.isdigit() for c in t)/max(len(t),1),
                  sum(c.isdigit() for c in o)/max(len(o),1)]
        base += length
    if family in ("curve", "structure_curve"):
        base += [x*x for x in base]
    if family == "interaction":
        base += [raw*x for x in base]
    return [1, *base]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def inputs(root, data, run, stage, formula):
    ids = lambda part: set((data/"data/FakeSV/data-split"/f"vid_time3_{part}.txt").read_text().split())
    val_ids = ids("val")
    train_ids = ids("train")
    if train_ids & val_ids:
        raise ValueError("overlapping train / val IDs")
    selection = {str(r["id"]) for r in lines(run/"dev_full.jsonl.gz")}
    current = selection if stage == "select" else {str(r["id"]) for r in lines(run/"review_full.jsonl.gz")}
    if not current <= val_ids or len(current) != (350 if stage == "select" else 175):
        raise ValueError("unexpected validation archive")
    if stage == "review" and current & selection:
        raise ValueError("selection overlaps the review set")
    def item(title, ocr, mass, y):
        f = formula.terms(title, ocr, mass)
        return title, ocr, f, formula.value(**f), y
    train = []
    if stage == "select":
        media = {}
        for line in (root/"train.media").open():
            key, features, _ = json.loads(line)
            media[key] = features["principal"]
        rows = json.loads((root/"research.json").read_text())
        keys = {r["id"] for r in rows}
        if len(keys) != len(rows) or len(keys) != TRAIN_N or not keys <= train_ids:
            raise ValueError("unexpected deduplicated training IDs")
        train = [item(r["title"], r["ocr"], media[r["id"]], r["y"]) for r in rows]
    docs = {str(r["id"]): r for r in json.loads((root.parent/"sv_rules_level2_next/val.json").read_text())
            if str(r["id"]) in current}
    validation = []
    for r in lines(root/"private/val_predictions.jsonl.gz"):
        k = str(r["id"])
        if k not in current:
            continue
        v = docs[k]
        old = r["after"]
        z = item(v["title"], v["ocr"], old["terms"]["principal"], r["y"])
        if z[2] != old["terms"] or z[3] != old["score_real"] or v["y"] != r["y"]:
            raise ValueError("validation archive parity failure")
        validation.append(z)
    if len(validation) != len(current):
        raise ValueError("validation inputs missing")
    return train, validation


def arrays(rows, family):
    return (np.array([vector(*r[:4],family) for r in rows]),
            np.array([r[3] for r in rows]), np.array([r[4] for r in rows]))


def metrics(y, d):
    tn, fp, fn, tp = cm = np.bincount(2*y+d,minlength=4).tolist()
    return dict(n=len(y), cm=cm, correct=tn+tp, accuracy=(tn+tp)/len(y),
                macro_f1=tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn))


def correction(x, raw, cfg):
    fitted = x @ np.array(cfg["weights"])
    if cfg["target"] == "score_blend":
        fitted = 0.5*(fitted-raw)
    return np.clip(fitted, -cfg["limit"], cfg["limit"])


def evaluate(x, raw, y, cfg):
    adjusted = raw + correction(x, raw, cfg) <= 0.5
    baseline = raw <= 0.5
    return dict(lite=metrics(y, adjusted), formula=metrics(y, baseline),
                fixed=int(((baseline != y)&(adjusted == y)).sum()),
                introduced=int(((baseline == y)&(adjusted != y)).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select","review"))
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ml-run", type=Path, required=True)
    args=parser.parse_args()
    root=args.research.resolve()
    sys.path.insert(0,str(root))
    import equation
    hashes={p.name:digest(p) for p in (Path(__file__),root/"equation.py",root/"research.json",
            root/"train.media",root/"private/val_predictions.jsonl.gz",args.ml_run/"dev_full.jsonl.gz")}
    if hashes["equation.py"] != "6588ccc583044b652848d4ad57c5a23a49b664f5c368128b96cac5f95ce729dd":
        raise ValueError("original formula has changed")
    train, val=inputs(root,args.data,args.ml_run,args.phase,equation)
    if args.phase=="select":
        best=None
        trials=[]
        for family in FAMILIES:
            x, raw, y=arrays(train,family)
            validation=arrays(val,family)
            for target, penalty in itertools.product(TARGETS,PENALTIES):
                weight=np.ones(len(y))
                answer=1-y
                if target!="score_blend":
                    answer=answer-raw
                if target=="balanced_residual":
                    weight=0.5/np.bincount(y)[y]*len(y)
                reg=penalty*np.eye(x.shape[1])
                reg[0,0]=0
                coef=np.linalg.solve(x.T@(weight[:,None]*x)+reg,x.T@(weight*answer))
                for limit in LIMITS:
                    cfg=dict(family=family,target=target,penalty=penalty,limit=limit,weights=coef.tolist())
                    result=evaluate(*validation,cfg)
                    z=result["lite"]
                    trials.append(dict(family=family,target=target,penalty=penalty,limit=limit,**z))
                    rank=(z["correct"],z["macro_f1"],-limit,-len(coef),penalty)
                    if best is None or rank>best[0]:
                        best=(rank,dict(config=cfg,selection=result,hashes=hashes))
        with open("selected.json","x") as f:
            json.dump(best[1],f,indent=2)
        with open("trials.json","x") as f:
            json.dump(trials,f,indent=2)
    else:
        previous=json.loads(Path("selected.json").read_text())
        if hashes!=previous["hashes"]:
            raise ValueError("inputs or script changed after selection")
        cfg=previous["config"]
        results=evaluate(*arrays(val,cfg["family"]),cfg)
        with open("review.json","x") as f:
            json.dump(dict(frozen=digest(Path("selected.json")),review=results),f,indent=2)


if __name__=="__main__":
    main()
