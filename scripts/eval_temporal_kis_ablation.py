from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.tasks.kis.config import KISConfig
from src.tasks.kis.pipeline import KISPipeline


def unique_video_rank(rows: list[dict[str, Any]], target: str) -> int | None:
    seen: set[str] = set()
    rank = 0
    for row in rows:
        video_id = str(row.get("video_id", "")).removesuffix(".mp4")
        if not video_id or video_id in seen:
            continue
        seen.add(video_id)
        rank += 1
        if video_id == target.removesuffix(".mp4"):
            return rank
    return None


def load_cases(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("cases", payload) if isinstance(payload, dict) else payload
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        query = str(row.get("query", "")).strip()
        gt = str(row.get("gt_video_id", row.get("video_id", ""))).strip()
        if query and gt:
            out.append({"id": str(row.get("id", len(out) + 1)), "query": query, "gt_video_id": gt})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-corpus KIS temporal branch A/B evaluator")
    parser.add_argument("cases", type=Path, help="JSON list or {cases:[...]} with query + gt_video_id")
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if not cases:
        raise SystemExit("No usable cases")

    # One warm pipeline. Toggle only the temporal branch object/config so model
    # initialization and index residency are shared across A/B runs.
    config = KISConfig.for_profile("competition", use_temporal_kis=True)
    pipeline = KISPipeline(config=config)
    temporal = pipeline.temporal_kis

    records = []
    for case in cases:
        query, gt = case["query"], case["gt_video_id"]
        pipeline._result_cache.clear()
        pipeline.temporal_kis = None
        start = time.perf_counter()
        base = pipeline.search(query, top_k=args.top_k, include_debug_rankings=True, use_result_cache=False)
        base_time = time.perf_counter() - start
        base_rank = unique_video_rank(base.get("fusion_results", []), gt)

        pipeline._result_cache.clear()
        pipeline.temporal_kis = temporal
        start = time.perf_counter()
        candidate = pipeline.search(query, top_k=args.top_k, include_debug_rankings=True, use_result_cache=False)
        cand_time = time.perf_counter() - start
        cand_rank = unique_video_rank(candidate.get("fusion_results", []), gt)

        record = {
            **case,
            "baseline_video_rank": base_rank,
            "temporal_video_rank": cand_rank,
            "baseline_seconds": base_time,
            "temporal_seconds": cand_time,
            "delta_rank": None if base_rank is None or cand_rank is None else base_rank - cand_rank,
            "temporal_diagnostics": candidate.get("diagnostics", {}).get("temporal_kis", {}),
        }
        records.append(record)
        print(f"{case['id']}: GT={gt} base={base_rank} temporal={cand_rank} time={base_time:.3f}->{cand_time:.3f}s")

    summary = {
        "cases": len(records),
        "improved": sum((r["delta_rank"] or 0) > 0 for r in records),
        "same": sum(r["delta_rank"] == 0 for r in records),
        "worsened": sum((r["delta_rank"] or 0) < 0 for r in records),
    }
    payload = {"summary": summary, "rows": records}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
