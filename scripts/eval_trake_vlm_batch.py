#!/usr/bin/env python
"""
Batch evaluator: DANTE vs VLM reranker for AIC2026 / TRAKE.

Loads TRAKE only once, then evaluates multiple (query, GT video) pairs.

Default suite:
- 1 hard L26_V442 query
- 3 hard/generic L21_V005 queries

Metrics:
- DANTE Top-1 / Top-5 / MRR
- VLM Top-1 / Top-5 / MRR
- Improved / Worsened / Same
- Mean / median rank gain
- Core, VLM, end-to-end latency
- Per-query DANTE rank -> VLM rank

Usage:
    python scripts/eval_trake_vlm_batch.py

Custom CSV:
    python scripts/eval_trake_vlm_batch.py --csv my_eval.csv

CSV columns:
    query,gt_video_id
Optional:
    name

Override model:
    python scripts/eval_trake_vlm_batch.py --model gpt-5.6-sol

Limit rows:
    python scripts/eval_trake_vlm_batch.py --limit 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.trake.pipeline import TrakePipeline


DEFAULT_CASES = [
    {
        "name": "L26 hard generic",
        "gt_video_id": "L26_V442",
        "query": (
            "A person mixes ingredients, later stirs something over heat, "
            "and finally adds several round items to a tall cold drink."
        ),
    },
    {
        "name": "L21 boats-police-boxes",
        "gt_video_id": "L21_V005",
        "query": (
            "A news report shows several small boats moving on a river, "
            "later police officers inspect a room, and afterward many "
            "cardboard boxes are laid out on the floor."
        ),
    },
    {
        "name": "L21 round-boats-officer-boxes",
        "gt_video_id": "L21_V005",
        "query": (
            "People travel across the water in round boats, later an officer "
            "questions a man indoors, and afterward the report shows a large "
            "pile of packaged boxes."
        ),
    },
    {
        "name": "L21 generic-hard",
        "gt_video_id": "L21_V005",
        "query": (
            "Several people move across water, later authorities investigate "
            "something inside a building, and afterward many small packages "
            "are displayed together."
        ),
    },
]


def clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def normalize_video_id(value: Any) -> str:
    text = clean(value)
    if text.lower().endswith(".mp4"):
        text = text[:-4]
    return text


def load_cases(csv_path: Path | None) -> list[dict[str, str]]:
    if csv_path is None:
        return [dict(row) for row in DEFAULT_CASES]

    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        required = {"query", "gt_video_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(
                f"CSV missing columns: {sorted(missing)}. "
                "Required: query, gt_video_id"
            )

        for i, row in enumerate(reader, start=1):
            query = clean(row.get("query"))
            gt = normalize_video_id(row.get("gt_video_id"))
            if not query or not gt:
                continue

            rows.append(
                {
                    "name": clean(row.get("name")) or f"Q{i}",
                    "query": query,
                    "gt_video_id": gt,
                }
            )

    if not rows:
        raise RuntimeError("Evaluation CSV contains no valid rows")

    return rows


def find_gt_result(
    results: list[dict[str, Any]],
    gt_video_id: str,
) -> tuple[int | None, dict[str, Any] | None]:
    target = normalize_video_id(gt_video_id)

    for rank, result in enumerate(results, start=1):
        if normalize_video_id(result.get("video_id")) == target:
            return rank, result

    return None, None


def extract_dante_rank(
    final_rank: int | None,
    gt_result: dict[str, Any] | None,
) -> int | None:
    if gt_result is None:
        return None

    value = gt_result.get("dante_rank_before_vlm")
    if value is not None:
        try:
            return int(value)
        except Exception:
            pass

    # If VLM was not applied, current final order is DANTE order.
    if gt_result.get("vlm_score") is None:
        return final_rank

    return None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None or rank <= 0 else 1.0 / rank


def hit_at(rank: int | None, k: int) -> int:
    return int(rank is not None and rank <= k)


def safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def fmt_rank(rank: int | None) -> str:
    return "MISS" if rank is None else f"#{rank}"


def evaluate_case(
    pipeline: TrakePipeline,
    case: dict[str, str],
    index: int,
    total: int,
) -> dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"[{index}/{total}] {case['name']}")
    print("GT   :", case["gt_video_id"])
    print("Query:", case["query"])
    print("=" * 80)

    wall_start = time.perf_counter()
    payload = pipeline.run(case["query"])
    wall_elapsed = time.perf_counter() - wall_start

    results = payload.get("results") or []
    final_rank, gt_result = find_gt_result(results, case["gt_video_id"])
    dante_rank = extract_dante_rank(final_rank, gt_result)

    timing = payload.get("timing_seconds") or {}

    if dante_rank is not None and final_rank is not None:
        rank_gain = dante_rank - final_rank
        if rank_gain > 0:
            outcome = "IMPROVED"
        elif rank_gain < 0:
            outcome = "WORSENED"
        else:
            outcome = "SAME"
    else:
        rank_gain = None
        if dante_rank is None and final_rank is not None:
            outcome = "VLM_FOUND"
        elif dante_rank is not None and final_rank is None:
            outcome = "VLM_MISS"
        else:
            outcome = "MISS"

    row = {
        "name": case["name"],
        "query": case["query"],
        "gt_video_id": case["gt_video_id"],
        "dante_rank": dante_rank,
        "vlm_rank": final_rank,
        "rank_gain": rank_gain,
        "outcome": outcome,
        "vlm_score": (
            safe_float(gt_result.get("vlm_score"))
            if gt_result is not None
            else None
        ),
        "vlm_phase": (
            gt_result.get("vlm_phase")
            if gt_result is not None
            else None
        ),
        "vlm_reason": (
            gt_result.get("vlm_reason")
            if gt_result is not None
            else None
        ),
        "dante_score": (
            safe_float(
                gt_result.get(
                    "dante_score_mean",
                    gt_result.get("dante_score"),
                )
            )
            if gt_result is not None
            else None
        ),
        "core_seconds": safe_float(
            timing.get("core_total", timing.get("total"))
        ),
        "vlm_seconds": safe_float(timing.get("vlm_rerank")),
        "end_to_end_seconds": safe_float(
            timing.get("total_end_to_end")
        ),
        "wall_seconds": wall_elapsed,
    }

    print(
        f"\nRESULT: DANTE {fmt_rank(dante_rank)} "
        f"-> VLM {fmt_rank(final_rank)}"
    )
    if rank_gain is not None:
        sign = "+" if rank_gain > 0 else ""
        print(f"GAIN  : {sign}{rank_gain} rank(s) | {outcome}")
    else:
        print("GAIN  : N/A |", outcome)

    if row["vlm_score"] is not None:
        print(f"VLM   : {row['vlm_score']:.1f}")
    if row["vlm_reason"]:
        print("WHY   :", row["vlm_reason"])

    e2e = row["end_to_end_seconds"]
    if e2e is not None:
        print(f"TIME  : {e2e:.2f}s end-to-end")

    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)

    dante_ranks = [row["dante_rank"] for row in rows]
    vlm_ranks = [row["vlm_rank"] for row in rows]

    comparable = [
        row
        for row in rows
        if row["dante_rank"] is not None and row["vlm_rank"] is not None
    ]

    gains = [
        float(row["rank_gain"])
        for row in comparable
        if row["rank_gain"] is not None
    ]

    improved = sum(row["outcome"] == "IMPROVED" for row in rows)
    worsened = sum(row["outcome"] == "WORSENED" for row in rows)
    same = sum(row["outcome"] == "SAME" for row in rows)

    core_times = [
        row["core_seconds"]
        for row in rows
        if row["core_seconds"] is not None
    ]
    vlm_times = [
        row["vlm_seconds"]
        for row in rows
        if row["vlm_seconds"] is not None
    ]
    e2e_times = [
        row["end_to_end_seconds"]
        for row in rows
        if row["end_to_end_seconds"] is not None
    ]

    return {
        "count": n,
        "comparable_count": len(comparable),
        "dante": {
            "top1": sum(hit_at(rank, 1) for rank in dante_ranks) / n,
            "top5": sum(hit_at(rank, 5) for rank in dante_ranks) / n,
            "mrr": sum(reciprocal_rank(rank) for rank in dante_ranks) / n,
            "mean_rank_found": mean(
                [float(rank) for rank in dante_ranks if rank is not None]
            ),
            "median_rank_found": median(
                [float(rank) for rank in dante_ranks if rank is not None]
            ),
            "misses": sum(rank is None for rank in dante_ranks),
        },
        "vlm": {
            "top1": sum(hit_at(rank, 1) for rank in vlm_ranks) / n,
            "top5": sum(hit_at(rank, 5) for rank in vlm_ranks) / n,
            "mrr": sum(reciprocal_rank(rank) for rank in vlm_ranks) / n,
            "mean_rank_found": mean(
                [float(rank) for rank in vlm_ranks if rank is not None]
            ),
            "median_rank_found": median(
                [float(rank) for rank in vlm_ranks if rank is not None]
            ),
            "misses": sum(rank is None for rank in vlm_ranks),
        },
        "pairwise": {
            "improved": improved,
            "worsened": worsened,
            "same": same,
            "mean_rank_gain": mean(gains),
            "median_rank_gain": median(gains),
        },
        "latency_seconds": {
            "core_mean": mean(core_times),
            "vlm_mean": mean(vlm_times),
            "end_to_end_mean": mean(e2e_times),
            "core_median": median(core_times),
            "vlm_median": median(vlm_times),
            "end_to_end_median": median(e2e_times),
        },
    }


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def fmt_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def print_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print("\n\n" + "#" * 80)
    print("=== TRAKE BATCH EVAL: DANTE vs VLM ===")
    print("#" * 80)

    print("\nPER QUERY")
    for i, row in enumerate(rows, start=1):
        gain = row["rank_gain"]
        gain_text = "N/A" if gain is None else f"{gain:+d}"
        print(
            f"{i:02d}. {row['name']:<32} "
            f"GT={row['gt_video_id']:<10} "
            f"DANTE={fmt_rank(row['dante_rank']):<6} "
            f"VLM={fmt_rank(row['vlm_rank']):<6} "
            f"gain={gain_text:<5} "
            f"{row['outcome']}"
        )

    d = summary["dante"]
    v = summary["vlm"]
    p = summary["pairwise"]
    t = summary["latency_seconds"]

    print("\nQUALITY")
    print(
        f"DANTE | Top-1={pct(d['top1'])} "
        f"| Top-5={pct(d['top5'])} "
        f"| MRR={d['mrr']:.4f} "
        f"| mean rank={fmt_number(d['mean_rank_found'], 2)} "
        f"| misses={d['misses']}"
    )
    print(
        f"VLM   | Top-1={pct(v['top1'])} "
        f"| Top-5={pct(v['top5'])} "
        f"| MRR={v['mrr']:.4f} "
        f"| mean rank={fmt_number(v['mean_rank_found'], 2)} "
        f"| misses={v['misses']}"
    )

    print("\nPAIRWISE")
    print(
        f"Improved={p['improved']} "
        f"| Worsened={p['worsened']} "
        f"| Same={p['same']} "
        f"| comparable={summary['comparable_count']}/{summary['count']}"
    )
    print(
        f"Mean rank gain={fmt_number(p['mean_rank_gain'], 2)} "
        f"| Median rank gain={fmt_number(p['median_rank_gain'], 2)}"
    )

    print("\nLATENCY")
    print(
        f"Core mean={fmt_number(t['core_mean'], 2)}s "
        f"| VLM mean={fmt_number(t['vlm_mean'], 2)}s "
        f"| End-to-end mean={fmt_number(t['end_to_end_mean'], 2)}s"
    )


def save_outputs(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    model: str,
) -> tuple[Path, Path]:
    out_dir = ROOT / "outputs" / "trake_vlm_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"trake_vlm_eval_{stamp}.json"
    csv_path = out_dir / f"trake_vlm_eval_{stamp}.csv"

    json_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "summary": summary,
        "rows": rows,
    }
    json_path.write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "name",
        "gt_video_id",
        "dante_rank",
        "vlm_rank",
        "rank_gain",
        "outcome",
        "vlm_score",
        "vlm_phase",
        "dante_score",
        "core_seconds",
        "vlm_seconds",
        "end_to_end_seconds",
        "wall_seconds",
        "vlm_reason",
        "query",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        help="Custom CSV with query,gt_video_id[,name]",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override VLM model for both coarse/refine in current pipeline",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N cases",
    )
    args = parser.parse_args()

    cases = load_cases(args.csv)
    if args.limit is not None:
        cases = cases[: max(1, args.limit)]

    print("AIC2026 / TRAKE Batch Evaluator")
    print("Cases:", len(cases))
    print("Loading pipeline ONCE...")

    load_start = time.perf_counter()
    pipeline = TrakePipeline()
    load_elapsed = time.perf_counter() - load_start

    if args.model:
        pipeline.config.vlm_model = args.model

    model = str(getattr(pipeline.config, "vlm_model", "unknown"))

    if not getattr(pipeline.config, "use_vlm_reranker", False):
        raise SystemExit(
            "VLM reranker is disabled in TrakeConfig. "
            "Enable use_vlm_reranker before running this evaluator."
        )

    print(f"Pipeline ready in {load_elapsed:.2f}s")
    print("VLM model:", model)
    print(
        "VLM config:",
        f"Top-{getattr(pipeline.config, 'vlm_top_k', '?')}",
        f"Refine-{getattr(pipeline.config, 'vlm_refine_top', '?')}",
    )

    rows = []
    for i, case in enumerate(cases, start=1):
        row = evaluate_case(pipeline, case, i, len(cases))
        rows.append(row)

    summary = summarize(rows)
    print_summary(summary, rows)

    json_path, csv_path = save_outputs(rows, summary, model)

    print("\nSaved:")
    print(" JSON:", json_path)
    print(" CSV :", csv_path)


if __name__ == "__main__":
    main()
