"""Fit the 27-parameter bounded ridge residual directly from the official FakeSV dataset."""
import argparse
import itertools
import json
import multiprocessing
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import detector

FAMILIES = ("original", "structure", "curve", "interaction", "structure_curve")
PENALTIES = (0.3, 3.0, 30.0)
LIMITS = (0.06, 0.10, 0.15, 0.20, 0.24)
TARGETS = ("residual", "balanced_residual", "score_blend")


def _norm_key(text):
    return re.sub(r"[^\u4e00-\u9fff a-z0-9]", "", (text or "").lower()).replace(" ", "")


def deduplicate_train(rows):
    """Deduplicate near-identical training records using 3-gram Jaccard >= 0.72."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i, j):
        parent[root(i)] = root(j)

    inv = defaultdict(list)
    sizes = []
    exact = {}
    for i, r in enumerate(rows):
        s = _norm_key(r["title"] + r["ocr"])
        if len(s) >= 12:
            if s in exact:
                link(i, exact[s])
            exact[s] = i
        grams = {s[j : j + 3] for j in range(len(s) - 2)} if len(s) >= 12 else set()
        sizes.append(len(grams))
        for j, n in Counter(j for g in grams for j in inv[g]).items():
            if n / (len(grams) + sizes[j] - n) >= 0.72:
                link(i, j)
        for g in grams:
            inv[g].append(i)

    labels = defaultdict(set)
    for i, r in enumerate(rows):
        r["dup"] = root(i)
        labels[r["dup"]].add(r["y"])
    return [r for i, r in enumerate(rows) if r["dup"] == i and len(labels[i]) == 1]


def _extract_one(item):
    vid, video_dir = item
    vp = Path(video_dir) / f"{vid}.mp4"
    if not vp.exists():
        return vid, 0.5, True
    mass, partial = detector.spectrum(str(vp))
    return vid, float(mass), bool(partial)


def load_split(data_root, part, cache, video_dir, workers):
    split_file = data_root / "data/FakeSV/data-split" / f"vid_time3_{part}.txt"
    order = split_file.read_text(encoding="utf-8").split()
    allowed = set(order)
    if len(order) != len(allowed):
        raise ValueError(f"Duplicate IDs in {split_file}")

    rows = {}
    with (data_root / "fakesv/fake_sv.json").open("r", encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            vid = str(rec["video_id"])
            if vid not in allowed:
                continue
            ann = rec["annotation"]
            if ann == "辟谣":
                continue
            if ann not in ("真", "假"):
                raise ValueError(f"Unexpected annotation {ann!r} for {vid}")
            rows[vid] = dict(
                id=vid,
                title=rec.get("title") or "",
                ocr=rec.get("ocr") or "",
                y=0 if ann == "真" else 1,
                time=int(rec.get("publish_time_norm") or 0),
            )
    ordered = sorted((rows[vid] for vid in order if vid in rows), key=lambda r: r["time"])
    if part == "train":
        ordered = deduplicate_train(ordered)

    todo = [(r["id"], str(video_dir)) for r in ordered if r["id"] not in cache]
    if todo:
        if workers <= 1:
            extracted = [_extract_one(item) for item in todo]
        else:
            with multiprocessing.Pool(workers) as pool:
                extracted = list(pool.imap(_extract_one, todo))
        for vid, mass, partial in extracted:
            cache[vid] = dict(principal=mass, partial=partial)

    out = []
    for r in ordered:
        mass = cache[r["id"]]["principal"]
        f = detector.terms(r["title"], r["ocr"], mass)
        out.append((r["title"], r["ocr"], f, detector.value(**f), r["y"]))
    return out


def vector(title, ocr, features, raw, family):
    base = list(features.values())
    if family == "original":
        return [1.0, *base]
    if family in ("structure", "structure_curve"):
        t, o = title or "", ocr or ""
        a = sum("\u3400" <= c <= "\u9fff" for c in t)
        b = sum("\u3400" <= c <= "\u9fff" for c in o)
        base += [
            a / (a + 20),
            b / (b + 50),
            min(a, b) / max(a, b, 1),
            sum(c.isdigit() for c in t) / max(len(t), 1),
            sum(c.isdigit() for c in o) / max(len(o), 1),
        ]
    if family in ("curve", "structure_curve"):
        base += [x * x for x in base]
    if family == "interaction":
        base += [raw * x for x in base]
    return [1.0, *base]


def arrays(rows, family):
    return (
        np.array([vector(*r[:4], family) for r in rows], dtype=float),
        np.array([r[3] for r in rows], dtype=float),
        np.array([r[4] for r in rows], dtype=int),
    )


def metrics(y, pred, score_fake):
    tn, fp, fn, tp = cm = np.bincount(2 * y + pred, minlength=4).tolist()
    pos, neg = score_fake[y == 1], score_fake[y == 0]
    diff = pos[:, None] - neg[None, :]
    auroc = float((diff > 0).mean() + 0.5 * (diff == 0).mean()) if len(pos) and len(neg) else None
    return dict(
        n=len(y),
        cm=cm,
        correct=tn + tp,
        accuracy=(tn + tp) / len(y),
        macro_f1=tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn),
        auroc=auroc,
    )


def solve_ridge(x, raw, y, target, penalty):
    weight = np.ones(len(y), dtype=float)
    answer = 1.0 - y
    if target != "score_blend":
        answer = answer - raw
    if target == "balanced_residual":
        weight = 0.5 / np.bincount(y)[y] * len(y)
    reg = penalty * np.eye(x.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(x.T @ (weight[:, None] * x) + reg, x.T @ (weight * answer))


def evaluate(x, raw, y, weights, target, limit):
    fitted = x @ np.asarray(weights, dtype=float)
    if target == "score_blend":
        fitted = 0.5 * (fitted - raw)
    score_real = np.clip(raw + np.clip(fitted, -limit, limit), 0.0, 1.0)
    adjusted = (score_real <= 0.5).astype(int)
    baseline = (raw <= 0.5).astype(int)
    return dict(
        with_residual=metrics(y, adjusted, 1.0 - score_real),
        no_residual=metrics(y, baseline, 1.0 - raw),
        fixed=int(((baseline != y) & (adjusted == y)).sum()),
        introduced=int(((baseline == y) & (adjusted != y)).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_root",
        type=Path,
        help="Official FakeSV root containing fakesv/fake_sv.json, fakesv/video/, and data/FakeSV/data-split/",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=Path, help="Optional JSON file to cache extracted video principal values")
    parser.add_argument("--grid", action="store_true", help="Run the full 225-candidate hyperparameter grid on val")
    parser.add_argument("--output", type=Path, help="Optional JSON path to save fitted weights and validation scores")
    args = parser.parse_args()

    cache = json.loads(args.cache.read_text(encoding="utf-8")) if args.cache and args.cache.exists() else {}
    video_dir = args.data_root / "fakesv/video"
    train = load_split(args.data_root, "train", cache, video_dir, args.workers)
    val = load_split(args.data_root, "val", cache, video_dir, args.workers)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    if not args.grid:
        x_tr, raw_tr, y_tr = arrays(train, "structure_curve")
        x_va, raw_va, y_va = arrays(val, "structure_curve")
        weights = solve_ridge(x_tr, raw_tr, y_tr, "balanced_residual", 0.3)
        res = dict(
            train_dedup_n=len(train),
            val_n=len(val),
            config=dict(
                family="structure_curve",
                target="balanced_residual",
                penalty=0.3,
                limit=0.10,
                weights=weights.tolist(),
            ),
            validation=evaluate(x_va, raw_va, y_va, weights, "balanced_residual", 0.10),
        )
    else:
        best = None
        for family in FAMILIES:
            x_tr, raw_tr, y_tr = arrays(train, family)
            x_va, raw_va, y_va = arrays(val, family)
            for target, penalty in itertools.product(TARGETS, PENALTIES):
                weights = solve_ridge(x_tr, raw_tr, y_tr, target, penalty)
                for limit in LIMITS:
                    ev = evaluate(x_va, raw_va, y_va, weights, target, limit)
                    z = ev["with_residual"]
                    rank = (z["correct"], z["macro_f1"], -limit, -len(weights), penalty)
                    if best is None or rank > best[0]:
                        best = (
                            rank,
                            dict(
                                train_dedup_n=len(train),
                                val_n=len(val),
                                config=dict(
                                    family=family,
                                    target=target,
                                    penalty=penalty,
                                    limit=limit,
                                    weights=weights.tolist(),
                                ),
                                validation=ev,
                            ),
                        )
        res = best[1]

    text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
