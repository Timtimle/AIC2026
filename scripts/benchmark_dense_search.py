#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.dense_search import DenseSearchMatrix


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark exact resident-matrix search backends without loading encoders.")
    p.add_argument("--features", default="data/index_siglip2/features.npy")
    p.add_argument("--backend", action="append", choices=("mmap", "ram", "cuda"), help="Repeatable; default mmap+ram")
    p.add_argument("--queries", type=int, default=24)
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--chunk-size", type=int, default=8192)
    p.add_argument("--out", default="outputs/benchmarks/dense_search.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.features)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        raise SystemExit(f"Missing feature matrix: {path}")
    features = np.load(path, mmap_mode="r")
    if features.ndim != 2:
        raise SystemExit(f"Expected 2-D features, got {features.shape}")
    qn = min(max(1, int(args.queries)), len(features))
    query_rows = np.linspace(0, len(features) - 1, qn, dtype=np.int64)
    queries = np.asarray(features[query_rows], dtype=np.float32)
    norms = np.linalg.norm(queries, axis=1, keepdims=True)
    queries = queries / np.maximum(norms, 1e-12)
    backends = args.backend or ["mmap", "ram"]

    baseline_indices = None
    results = []
    for backend in backends:
        print(f"\n=== {backend.upper()} ===")
        t0 = time.perf_counter()
        engine = DenseSearchMatrix(features, backend=backend, chunk_size=args.chunk_size, name=path.stem)
        init_s = time.perf_counter() - t0
        # Warm one query; record operator-visible warm steady-state afterwards.
        engine.topk(queries[0], args.top_k)
        timings = []
        batches = []
        for q in queries:
            started = time.perf_counter()
            idx, _ = engine.topk(q, args.top_k)
            timings.append(time.perf_counter() - started)
            batches.append(idx[0].copy())
        indices = np.stack(batches)
        if baseline_indices is None:
            baseline_indices = indices
            recall = 1.0
        else:
            # Top-k set agreement with first backend. RAM/mmap should be exact;
            # explicit fp16 CUDA may differ only near score ties.
            overlap = []
            for a, b in zip(baseline_indices, indices):
                overlap.append(len(set(map(int, a)) & set(map(int, b))) / len(a))
            recall = statistics.fmean(overlap)
        status = engine.status.to_dict()
        row = {
            "backend": backend,
            "initialization_seconds": init_s,
            "mean_seconds": statistics.fmean(timings),
            "p50_seconds": percentile(timings, 0.50),
            "p95_seconds": percentile(timings, 0.95),
            "topk_agreement_vs_first": recall,
            "status": status,
        }
        results.append(row)
        print(json.dumps(row, indent=2))
        del engine

    report = {
        "features": str(path),
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "queries": qn,
        "top_k": args.top_k,
        "results": results,
    }
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
