#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.kis.metadata import normalize_keyframe_id, normalize_video_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Validate and import already-generated PE-Core embeddings into the "
            "canonical AIC row order. NO image inference is run."
        )
    )
    p.add_argument("--features", default="data/pecore/pecore_features.npy")
    p.add_argument("--metadata", default="data/pecore/pecore_metadata.jsonl")
    p.add_argument("--canonical-metadata", default="data/index_siglip2/metadata.jsonl")
    p.add_argument("--out-dir", default="data/index_pe_core")
    p.add_argument("--model", default="PE-Core-L14-336")
    p.add_argument("--expected-dim", type=int, default=1024)
    p.add_argument("--replace", action="store_true")
    return p.parse_args()


def resolve(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def key(row: dict[str, Any]) -> tuple[str, str]:
    return (
        normalize_video_id(row.get("video_id")),
        normalize_keyframe_id(row.get("keyframe_id")),
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"{path}:{line_no}: expected JSON object")
            rows.append(value)
    return rows


def build_unique(rows: list[dict[str, Any]], label: str) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int], list[tuple[str, str]]]:
    keys: list[tuple[str, str]] = []
    lookup: dict[tuple[str, str], int] = {}
    duplicates: list[tuple[str, str]] = []
    for i, row in enumerate(rows):
        k = key(row)
        if not all(k):
            raise RuntimeError(f"{label} row {i} has empty video/keyframe key: {row}")
        if k in lookup:
            duplicates.append(k)
        else:
            lookup[k] = i
        keys.append(k)
    return keys, lookup, duplicates


def main() -> None:
    args = parse_args()
    feature_path = resolve(args.features)
    raw_meta_path = resolve(args.metadata)
    canonical_path = resolve(args.canonical_metadata)
    out_dir = resolve(args.out_dir)

    for path in (feature_path, raw_meta_path, canonical_path):
        if not path.exists():
            raise SystemExit(f"Missing required file: {path}")

    started = time.perf_counter()
    features = np.load(feature_path, mmap_mode="r")
    if features.ndim != 2:
        raise SystemExit(f"PE features must be 2-D, got {features.shape}")
    if int(features.shape[1]) != int(args.expected_dim):
        raise SystemExit(f"PE dim {features.shape[1]} != expected {args.expected_dim}")

    raw_meta = read_jsonl(raw_meta_path)
    canonical = read_jsonl(canonical_path)
    if len(raw_meta) != int(features.shape[0]):
        raise SystemExit(f"PE metadata rows {len(raw_meta)} != feature rows {features.shape[0]}")

    raw_keys, raw_lookup, raw_dups = build_unique(raw_meta, "PE")
    canonical_keys, canonical_lookup, canonical_dups = build_unique(canonical, "canonical")
    if raw_dups or canonical_dups:
        raise SystemExit(
            f"Duplicate keys: PE={len(raw_dups)} canonical={len(canonical_dups)}; aborting"
        )

    raw_set = set(raw_lookup)
    canonical_set = set(canonical_lookup)
    missing = sorted(canonical_set - raw_set)
    extra = sorted(raw_set - canonical_set)
    matched = len(canonical_set & raw_set)
    order_mismatch = sum(a != b for a, b in zip(raw_keys, canonical_keys)) + abs(len(raw_keys) - len(canonical_keys))
    report = {
        "matched": matched,
        "canonical_rows": len(canonical),
        "pe_rows": len(raw_meta),
        "missing_in_pe": len(missing),
        "extra_in_pe": len(extra),
        "duplicate_pe": len(raw_dups),
        "duplicate_canonical": len(canonical_dups),
        "order_mismatch_rows": int(order_mismatch),
        "first_missing": [list(x) for x in missing[:10]],
        "first_extra": [list(x) for x in extra[:10]],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if missing or extra or len(canonical) != len(raw_meta):
        raise SystemExit("PE/Core canonical key sets are not exactly one-to-one; refusing unsafe import")

    # Finite/norm smoke check across evenly spaced rows. PE generation used
    # normalize=True, so norms should be close to one, but importer only rejects
    # non-finite/zero vectors to remain robust to implementation details.
    sample_idx = np.linspace(0, len(features) - 1, min(1024, len(features)), dtype=np.int64)
    sample = np.asarray(features[sample_idx], dtype=np.float32)
    if not np.isfinite(sample).all():
        raise SystemExit("PE feature sample contains NaN/Inf")
    norms = np.linalg.norm(sample, axis=1)
    if np.any(norms <= 1e-12):
        raise SystemExit("PE feature sample contains zero vectors")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_features = out_dir / "features.npy"
    out_meta = out_dir / "metadata.jsonl"
    out_info = out_dir / "model_info.json"
    if any(p.exists() for p in (out_features, out_meta, out_info)) and not args.replace:
        raise SystemExit(f"Output exists in {out_dir}. Re-run with --replace after reviewing it.")

    temp_features = out_dir / "features.npy.tmp"
    temp_meta = out_dir / "metadata.jsonl.tmp"
    temp_info = out_dir / "model_info.json.tmp"
    for p in (temp_features, temp_meta, temp_info):
        if p.exists():
            p.unlink()

    if order_mismatch == 0:
        # Copy, never move/modify the user's durable raw PE artifact.
        with feature_path.open("rb") as src, temp_features.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    else:
        # Reorder directly into an NPY memmap; RAM use remains bounded.
        out = np.lib.format.open_memmap(
            temp_features,
            mode="w+",
            dtype=features.dtype,
            shape=features.shape,
        )
        chunk = 4096
        for start in range(0, len(canonical_keys), chunk):
            end = min(start + chunk, len(canonical_keys))
            src_indices = [raw_lookup[k] for k in canonical_keys[start:end]]
            out[start:end] = np.asarray(features[src_indices])
        out.flush()
        del out

    with temp_meta.open("w", encoding="utf-8") as f:
        for row in canonical:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    info = {
        "version": 2,
        "model_name": args.model,
        "embedding_dim": int(features.shape[1]),
        "rows": int(features.shape[0]),
        "dtype": str(features.dtype),
        "complete": True,
        "alignment_verified": True,
        "alignment_report": report,
        "raw_features": str(feature_path),
        "raw_metadata": str(raw_meta_path),
        "canonical_metadata": str(canonical_path),
        "sample_norm_min": float(norms.min()),
        "sample_norm_max": float(norms.max()),
        "sample_norm_mean": float(norms.mean()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    temp_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    os.replace(temp_features, out_features)
    os.replace(temp_meta, out_meta)
    os.replace(temp_info, out_info)
    print(f"PE import PASS -> {out_dir}")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
