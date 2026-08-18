#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build sparse class->frame detector postings for fast routed object search.")
    p.add_argument("--index-dir", default="data/index_objects")
    p.add_argument("--min-score", type=float, default=0.20)
    p.add_argument("--replace", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.index_dir)
    root = root if root.is_absolute() else ROOT / root
    offsets_path = root / "offsets.npy"
    class_ids_path = root / "class_ids.npy"
    scores_path = root / "scores.npy"
    classes_path = root / "classes.json"
    for path in (offsets_path, class_ids_path, scores_path, classes_path):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    out_dir = root / "postings"
    outputs = [
        out_dir / "class_offsets.npy",
        out_dir / "frame_ids.npy",
        out_dir / "max_scores.npy",
        out_dir / "counts.npy",
        out_dir / "model_info.json",
    ]
    if any(p.exists() for p in outputs) and not args.replace:
        raise SystemExit(f"Postings already exist: {out_dir}. Use --replace to rebuild.")
    out_dir.mkdir(parents=True, exist_ok=True)

    offsets = np.load(offsets_path, mmap_mode="r")
    class_ids = np.asarray(np.load(class_ids_path, mmap_mode="r"))
    scores = np.asarray(np.load(scores_path, mmap_mode="r"), dtype=np.float32)
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    nframes = len(offsets) - 1
    nclasses = max(len(classes), int(class_ids.max()) + 1 if class_ids.size else 0)
    counts_per_frame = np.diff(np.asarray(offsets, dtype=np.int64))
    if int(counts_per_frame.sum()) != len(class_ids) or len(scores) != len(class_ids):
        raise SystemExit("Object index offsets/detection arrays are inconsistent")

    frames = np.repeat(np.arange(nframes, dtype=np.int32), counts_per_frame)
    keep = scores >= float(args.min_score)
    frames = frames[keep]
    ids = class_ids[keep].astype(np.int64, copy=False)
    conf = scores[keep]

    if len(frames):
        composite = ids * int(nframes) + frames.astype(np.int64, copy=False)
        order = np.argsort(composite, kind="stable")
        composite = composite[order]
        frames = frames[order]
        ids = ids[order]
        conf = conf[order]
        starts = np.r_[0, np.flatnonzero(np.diff(composite)) + 1]
        unique_ids = ids[starts].astype(np.int32, copy=False)
        posting_frames = frames[starts].astype(np.int32, copy=False)
        max_scores = np.maximum.reduceat(conf, starts).astype(np.float16, copy=False)
        ends = np.r_[starts[1:], len(composite)]
        posting_counts = np.minimum(ends - starts, np.iinfo(np.uint16).max).astype(np.uint16)
    else:
        unique_ids = np.empty(0, dtype=np.int32)
        posting_frames = np.empty(0, dtype=np.int32)
        max_scores = np.empty(0, dtype=np.float16)
        posting_counts = np.empty(0, dtype=np.uint16)

    class_offsets = np.zeros(nclasses + 1, dtype=np.int64)
    if len(unique_ids):
        per_class = np.bincount(unique_ids, minlength=nclasses)
        class_offsets[1:] = np.cumsum(per_class, dtype=np.int64)

    temp = [p.with_suffix(p.suffix + ".tmp") for p in outputs[:4]]
    for p in temp:
        with p.open("wb") as f:
            arr = {
                "class_offsets.npy.tmp": class_offsets,
                "frame_ids.npy.tmp": posting_frames,
                "max_scores.npy.tmp": max_scores,
                "counts.npy.tmp": posting_counts,
            }[p.name]
            np.save(f, arr)
    for tmp, target in zip(temp, outputs[:4]):
        os.replace(tmp, target)

    info = {
        "version": 1,
        "min_score": float(args.min_score),
        "frames": int(nframes),
        "classes": int(nclasses),
        "detections_total": int(len(class_ids)),
        "detections_kept": int(keep.sum()),
        "frame_class_postings": int(len(posting_frames)),
    }
    tmp_info = outputs[4].with_suffix(".json.tmp")
    tmp_info.write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp_info, outputs[4])
    print(json.dumps(info, indent=2))
    print(f"Object postings PASS -> {out_dir}")


if __name__ == "__main__":
    main()
