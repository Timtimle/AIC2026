#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CASES = ROOT / "benchmarks" / "kis_special_cases.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Warm KIS stage-latency benchmark (models load once).")
    p.add_argument("--profile", choices=("fast", "competition", "best"), default="competition")
    p.add_argument("--mode", choices=("fast", "auto", "dual", "pe"), default="auto", help="Live retrieval mode")
    p.add_argument("--cases", default=str(DEFAULT_CASES))
    p.add_argument("--query", action="append", help="Custom English query; repeatable")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--expand", action="store_true")
    p.add_argument("--out", default="outputs/kis_latency/latest.json")
    return p.parse_args()


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    x = (len(values) - 1) * p
    lo = int(x)
    hi = min(len(values) - 1, lo + 1)
    w = x - lo
    return values[lo] * (1 - w) + values[hi] * w


def load_queries(path: Path) -> list[str]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = payload.get("cases", []) if isinstance(payload, dict) else payload
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        q = str(row.get("query_en") or row.get("query") or "").strip()
        if q:
            out.append(q)
    return out


def main() -> None:
    args = parse_args()
    from src.tasks.kis import KISConfig, KISPipeline

    queries = list(args.query or []) or load_queries(Path(args.cases))
    if not queries:
        raise SystemExit("No benchmark queries")

    cfg = KISConfig.for_profile(
        args.profile,
        final_top_k=max(1, args.top_k),
        preview_k=min(20, max(1, args.top_k)),
        use_query_expansion=bool(args.expand),
    )

    init_start = time.perf_counter()
    kis = KISPipeline(cfg)
    init_seconds = time.perf_counter() - init_start
    print(f"[KIS LATENCY] init={init_seconds:.3f}s profile={args.profile} mode={args.mode}")
    print(json.dumps(kis.status(), ensure_ascii=False, indent=2))

    warmup = max(0, int(args.warmup))
    for i in range(warmup):
        q = queries[i % len(queries)]
        print(f"[warmup {i+1}/{warmup}] {q}")
        kis.search(
            q, top_k=args.top_k, search_mode=args.mode,
            include_debug_rankings=False, use_result_cache=False,
        )

    rows: list[dict[str, Any]] = []
    repeat = max(1, int(args.repeat))
    for rep in range(repeat):
        for qi, query in enumerate(queries, start=1):
            payload = kis.search(
                query, top_k=args.top_k, search_mode=args.mode,
                include_debug_rankings=False, use_result_cache=False,
            )
            timing = payload.get("timing_seconds") or {}
            row = {"repeat": rep + 1, "query_index": qi, "query": query}
            for key, value in timing.items():
                if isinstance(value, (int, float)):
                    row[key] = float(value)
            row["api_translation_used"] = bool(payload.get("api_translation_used"))
            row["translation_cache_hit"] = bool(payload.get("translation_cache_hit"))
            usage = payload.get("translation_usage") or {}
            row["translation_input_tokens"] = usage.get("input_tokens")
            row["translation_output_tokens"] = usage.get("output_tokens")
            row["translation_reasoning_tokens"] = usage.get("reasoning_tokens")
            row["active_auxiliary"] = (payload.get("diagnostics") or {}).get("active_auxiliary_branches") or []
            rows.append(row)
            print(f"[{len(rows)}] total={row.get('total',0):.3f}s | {query}")

    by_stage: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if key in {
                "repeat", "query_index", "query", "api_translation_used",
                "translation_cache_hit", "translation_input_tokens",
                "translation_output_tokens", "translation_reasoning_tokens",
                "active_auxiliary",
            }:
                continue
            if isinstance(value, (int, float)):
                by_stage[key].append(float(value))

    stats = {}
    for stage, values in sorted(by_stage.items()):
        stats[stage] = {
            "mean": statistics.fmean(values),
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
            "max": max(values),
        }

    report = {
        "profile": args.profile,
        "mode": args.mode,
        "runtime_status": kis.status(),
        "initialization_seconds": init_seconds,
        "queries": len(queries),
        "runs": len(rows),
        "translation_api_calls": sum(bool(r["api_translation_used"]) for r in rows),
        "translation_cache_hits": sum(bool(r["translation_cache_hit"]) for r in rows),
        "translation_input_tokens": sum(int(r.get("translation_input_tokens") or 0) for r in rows),
        "translation_output_tokens": sum(int(r.get("translation_output_tokens") or 0) for r in rows),
        "translation_reasoning_tokens": sum(int(r.get("translation_reasoning_tokens") or 0) for r in rows),
        "stages": stats,
        "rows": rows,
    }
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== LATENCY ===")
    for stage in ("query_build", "siglip_search", "object", "text_index", "pe_core", "neighbor_refine", "multimodal_fusion", "diversity_and_mapping", "total"):
        if stage in stats:
            s = stats[stage]
            print(f"{stage:22s} mean={s['mean']:.3f}s p50={s['p50']:.3f}s p95={s['p95']:.3f}s max={s['max']:.3f}s")
    print("Saved:", out)


if __name__ == "__main__":
    main()
