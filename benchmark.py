"""Benchmark detector.py on an official FakeSV temporal split (val or test)."""
import argparse
import hashlib
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

import detector


def _run_one(item):
    vid, title, ocr, y, video_dir = item
    vpath = Path(video_dir) / f"{vid}.mp4"
    exists = vpath.exists()
    t0 = time.perf_counter()
    if exists:
        res = detector.detect(str(vpath), title, ocr)
    else:
        res = dict(detector.classify(title, ocr, 0.5), partial_decode=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return dict(
        id=vid,
        y=y,
        exists=exists,
        dt_ms=round(dt_ms, 2),
        label=res["label"],
        score_real=res["score_real"],
        formula=res["formula"],
        correction=res["correction"],
        partial_decode=bool(res["partial_decode"]),
    )


def compute_metrics(y, pred, score_fake):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    s = np.asarray(score_fake, dtype=float)
    tn, fp, fn, tp = np.bincount(2 * y + pred, minlength=4).tolist()
    n = len(y)
    acc = (tn + tp) / n if n else 0.0
    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f0 = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    p1 = tp / (tp + fp) if (tp + fp) else 0.0
    r1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) and len(neg):
        diff = pos[:, None] - neg[None, :]
        auroc = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
    else:
        auroc = None
    return dict(
        n=n,
        cm=dict(tn_real_ok=tn, fp_real_as_fake=fp, fn_fake_as_real=fn, tp_fake_ok=tp),
        correct=tn + tp,
        accuracy=acc,
        macro_f1=0.5 * (f0 + f1),
        auroc=auroc,
        real_0=dict(precision=p0, recall=r0, f1=f0, support=tn + fp),
        fake_1=dict(precision=p1, recall=r1, f1=f1, support=fn + tp),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_root",
        type=Path,
        help="Root directory containing fakesv/fake_sv.json, fakesv/video/, and data/FakeSV/data-split/",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run on the first 10 samples only")
    parser.add_argument("--output", type=Path, help="Optional JSONL path to save per-video predictions")
    parser.add_argument("--scores", type=Path, help="Optional JSON path to save summary metrics")
    args = parser.parse_args()

    split_file = args.data_root / "data/FakeSV/data-split" / f"vid_time3_{args.split}.txt"
    jsonl_path = args.data_root / "fakesv/fake_sv.json"
    video_dir = args.data_root / "fakesv/video"

    order = split_file.read_text(encoding="utf-8").split()
    allowed = set(order)
    if len(order) != len(allowed):
        raise ValueError(f"Duplicate video IDs in {split_file}")

    rows = {}
    seen = set()
    excluded_debunk = 0
    with jsonl_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            vid = str(rec["video_id"])
            if vid not in allowed:
                continue
            seen.add(vid)
            ann = rec["annotation"]
            if ann == "辟谣":
                excluded_debunk += 1
                continue
            if ann not in ("真", "假"):
                raise ValueError(f"Unexpected annotation {ann!r} for {vid}")
            rows[vid] = (
                vid,
                rec.get("title") or "",
                rec.get("ocr") or "",
                0 if ann == "真" else 1,
                str(video_dir),
            )

    missing_meta = sorted(allowed - seen)
    items = [rows[vid] for vid in order if vid in rows]
    if args.smoke:
        items = items[:10]

    t_wall0 = time.perf_counter()
    if args.workers <= 1:
        outputs = [_run_one(item) for item in items]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            outputs = list(pool.imap(_run_one, items))
    wall_s = time.perf_counter() - t_wall0

    predictions_sha256 = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as out:
            for row in outputs:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        predictions_sha256 = hashlib.sha256(args.output.read_bytes()).hexdigest()

    y = np.array([o["y"] for o in outputs], dtype=int)
    pred_lite = np.array([1 if o["label"] == "假" else 0 for o in outputs], dtype=int)
    pred_raw = np.array([1 if o["formula"] <= 0.5 else 0 for o in outputs], dtype=int)
    raw_scores = np.array([o["formula"] for o in outputs], dtype=float)
    in_band = (raw_scores >= 0.40) & (raw_scores <= 0.60)
    dts = np.array([o["dt_ms"] for o in outputs], dtype=float)

    summary = dict(
        split=args.split,
        smoke=args.smoke,
        split_file=f"data/FakeSV/data-split/vid_time3_{args.split}.txt",
        total_ids=len(order),
        excluded_debunk=excluded_debunk,
        evaluated=len(outputs),
        missing_meta=missing_meta,
        missing_video_files=sum(not o["exists"] for o in outputs),
        partial_decode_count=sum(o["partial_decode"] for o in outputs),
        class_counts=dict(real_0=int((y == 0).sum()), fake_1=int((y == 1).sum())),
        lite_v2=compute_metrics(y, pred_lite, [1.0 - o["score_real"] for o in outputs]),
        raw_formula=compute_metrics(y, pred_raw, [1.0 - o["formula"] for o in outputs]),
        delta=dict(
            fixed=int(((pred_raw != y) & (pred_lite == y)).sum()),
            introduced=int(((pred_raw == y) & (pred_lite != y)).sum()),
            changed=int((pred_raw != pred_lite).sum()),
        ),
        adjustable_band_040_060=dict(
            count=int(in_band.sum()),
            raw_acc=float((pred_raw[in_band] == y[in_band]).mean()) if in_band.any() else None,
            lite_acc=float((pred_lite[in_band] == y[in_band]).mean()) if in_band.any() else None,
        ),
        timing=dict(
            workers=args.workers,
            wall_seconds=round(wall_s, 3),
            per_video_ms_mean=round(float(dts.mean()), 2) if len(dts) else 0.0,
            per_video_ms_p50=round(float(np.percentile(dts, 50)), 2) if len(dts) else 0.0,
            per_video_ms_p95=round(float(np.percentile(dts, 95)), 2) if len(dts) else 0.0,
        ),
    )
    if predictions_sha256:
        summary["predictions_sha256"] = predictions_sha256

    text = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.scores:
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        args.scores.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
