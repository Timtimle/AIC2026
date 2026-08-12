#!/usr/bin/env python
"""
TRAKE stability diagnostic.

Runs the same problematic queries multiple times with VLM OFF to measure:
- decomposition variability
- candidate aggregation hit rate
- full DANTE rank variability
- Top-20 survival rate

Why:
The same L26 medium-02 query was a MISS in one benchmark run but became
candidate #3 / DANTE #1 in a later diagnostic run. We must isolate
decomposer/retrieval nondeterminism before changing ranking logic.

Usage:
    python scripts/diagnose_trake_stability.py

More repeats:
    python scripts/diagnose_trake_stability.py --repeats 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.trake.pipeline import TrakePipeline


CASES = [
    {
        "name": "L26 medium 02",
        "gt_video_id": "L26_V442",
        "query": (
            "First ingredients are combined, then something is stirred during "
            "heating, and later small round items are placed into a tall beverage."
        ),
    },
    {
        "name": "L26 medium 03",
        "gt_video_id": "L26_V442",
        "query": (
            "Someone mixes food ingredients, subsequently stirs over heat, and "
            "finishes by adding round toppings or pieces to a cold drink."
        ),
    },
    {
        "name": "L21 generic 01",
        "gt_video_id": "L21_V005",
        "query": (
            "People move through an outdoor environment, later officials examine "
            "something indoors, and afterward many items are shown together."
        ),
    },
    {
        "name": "L21 generic 02",
        "gt_video_id": "L21_V005",
        "query": (
            "A group travels somewhere, later authorities investigate inside a "
            "building, and finally a large collection of objects is displayed."
        ),
    },
    {
        "name": "L21 generic 03",
        "gt_video_id": "L21_V005",
        "query": (
            "First several people are traveling, then an indoor official activity "
            "occurs, and later many small objects appear together."
        ),
    },
]


def norm_video(value: Any) -> str:
    text = str(value or "").strip()
    return text[:-4] if text.lower().endswith(".mp4") else text


def find_rank(rows: list[dict[str, Any]], gt: str) -> int | None:
    target = norm_video(gt)
    for rank, row in enumerate(rows, start=1):
        if norm_video(row.get("video_id")) == target:
            return rank
    return None


def normalize_decomposition(payload: dict[str, Any]) -> dict[str, Any]:
    decomp = payload.get("decomposition") or {}
    events = []

    for i, event in enumerate(decomp.get("events") or [], start=1):
        events.append(
            {
                "event_id": str(
                    event.get("event_id")
                    or event.get("id")
                    or f"E{i}"
                ),
                "anchor": str(event.get("anchor") or "").strip(),
                "visual": str(event.get("visual") or "").strip(),
                "focus": str(event.get("focus") or "").strip(),
                "objects": event.get("objects") or [],
            }
        )

    return {
        "query_english": str(decomp.get("query_english") or "").strip(),
        "context": str(decomp.get("context") or "").strip(),
        "events": events,
    }


def fingerprint(decomposition: dict[str, Any]) -> str:
    raw = json.dumps(
        decomposition,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def fmt_rank(rank: int | None) -> str:
    return "MISS" if rank is None else f"#{rank}"


def rank_stats(values: list[int | None]) -> dict[str, Any]:
    found = [int(x) for x in values if x is not None]
    return {
        "hits": len(found),
        "misses": len(values) - len(found),
        "hit_rate": len(found) / len(values) if values else 0.0,
        "mean_rank_found": (
            statistics.mean(found) if found else None
        ),
        "median_rank_found": (
            statistics.median(found) if found else None
        ),
        "min_rank_found": min(found) if found else None,
        "max_rank_found": max(found) if found else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    repeats = max(2, int(args.repeats))

    print("AIC2026 / TRAKE STABILITY DIAGNOSTIC")
    print("Cases   :", len(CASES))
    print("Repeats :", repeats)
    print("VLM     : OFF")
    print("Loading pipeline once...")

    load_start = time.perf_counter()
    pipeline = TrakePipeline()
    print(f"Pipeline ready in {time.perf_counter() - load_start:.2f}s")

    old_vlm = bool(getattr(pipeline.config, "use_vlm_reranker", False))
    old_final_k = int(getattr(pipeline.config, "final_video_k"))
    candidate_k = int(getattr(pipeline.config, "candidate_video_k"))

    pipeline.config.use_vlm_reranker = False
    pipeline.config.final_video_k = max(old_final_k, candidate_k)

    rows: list[dict[str, Any]] = []

    try:
        for case_index, case in enumerate(CASES, start=1):
            print("\n" + "=" * 88)
            print(f"[{case_index}/{len(CASES)}] {case['name']}")
            print("GT   :", case["gt_video_id"])
            print("Query:", case["query"])

            for run_index in range(1, repeats + 1):
                started = time.perf_counter()
                payload = pipeline.run(case["query"])
                elapsed = time.perf_counter() - started

                candidates = payload.get("candidate_videos") or []
                dante = payload.get("results") or []

                candidate_rank = find_rank(
                    candidates,
                    case["gt_video_id"],
                )
                dante_rank = find_rank(
                    dante,
                    case["gt_video_id"],
                )

                decomp = normalize_decomposition(payload)
                fp = fingerprint(decomp)

                survives_top20 = (
                    dante_rank is not None and dante_rank <= old_final_k
                )

                row = {
                    "name": case["name"],
                    "gt_video_id": case["gt_video_id"],
                    "run": run_index,
                    "decomposition_fingerprint": fp,
                    "candidate_rank": candidate_rank,
                    "dante_rank_full": dante_rank,
                    "survives_top20": survives_top20,
                    "elapsed_seconds": elapsed,
                    "decomposition": decomp,
                    "query": case["query"],
                }
                rows.append(row)

                print(
                    f"  run {run_index}: "
                    f"decomp={fp} "
                    f"| candidate={fmt_rank(candidate_rank)} "
                    f"| dante={fmt_rank(dante_rank)} "
                    f"| top20={'YES' if survives_top20 else 'NO'} "
                    f"| {elapsed:.2f}s"
                )

                for event in decomp["events"]:
                    print(
                        f"      {event['event_id']}: "
                        f"{event['anchor']}"
                    )

    finally:
        pipeline.config.use_vlm_reranker = old_vlm
        pipeline.config.final_video_k = old_final_k

    print("\n" + "#" * 88)
    print("STABILITY SUMMARY")
    print("#" * 88)

    summaries: list[dict[str, Any]] = []

    for case in CASES:
        case_rows = [
            row for row in rows if row["name"] == case["name"]
        ]

        fps = [row["decomposition_fingerprint"] for row in case_rows]
        unique_fp = len(set(fps))

        candidate_ranks = [
            row["candidate_rank"] for row in case_rows
        ]
        dante_ranks = [
            row["dante_rank_full"] for row in case_rows
        ]
        top20_rate = (
            sum(bool(row["survives_top20"]) for row in case_rows)
            / len(case_rows)
        )

        candidate_stats = rank_stats(candidate_ranks)
        dante_stats = rank_stats(dante_ranks)

        if unique_fp > 1:
            decomp_status = "UNSTABLE"
        else:
            decomp_status = "STABLE"

        if candidate_stats["hit_rate"] < 1.0:
            bottleneck = "CANDIDATE_RECALL_UNSTABLE"
        elif top20_rate < 1.0:
            bottleneck = "DANTE_TOP20_UNSTABLE"
        else:
            bottleneck = "STABLE_SURVIVAL"

        summary = {
            "name": case["name"],
            "gt_video_id": case["gt_video_id"],
            "unique_decompositions": unique_fp,
            "decomposition_status": decomp_status,
            "candidate_hit_rate": candidate_stats["hit_rate"],
            "candidate_rank_min": candidate_stats["min_rank_found"],
            "candidate_rank_max": candidate_stats["max_rank_found"],
            "dante_hit_rate": dante_stats["hit_rate"],
            "dante_rank_min": dante_stats["min_rank_found"],
            "dante_rank_max": dante_stats["max_rank_found"],
            "top20_survival_rate": top20_rate,
            "diagnosis": bottleneck,
        }
        summaries.append(summary)

        print(
            f"{case['name']:<18} "
            f"| decomp={decomp_status:<8} ({unique_fp} unique) "
            f"| candidate_hit={candidate_stats['hit_rate']:.0%} "
            f"[{candidate_stats['min_rank_found']},{candidate_stats['max_rank_found']}] "
            f"| dante_hit={dante_stats['hit_rate']:.0%} "
            f"[{dante_stats['min_rank_found']},{dante_stats['max_rank_found']}] "
            f"| top20={top20_rate:.0%} "
            f"| {bottleneck}"
        )

    out_dir = ROOT / "outputs" / "trake_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = out_dir / f"trake_stability_{stamp}.json"
    csv_path = out_dir / f"trake_stability_{stamp}.csv"

    json_path.write_text(
        json.dumps(
            {
                "repeats": repeats,
                "original_final_video_k": old_final_k,
                "candidate_video_k": candidate_k,
                "summaries": summaries,
                "runs": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    fieldnames = [
        "name",
        "gt_video_id",
        "unique_decompositions",
        "decomposition_status",
        "candidate_hit_rate",
        "candidate_rank_min",
        "candidate_rank_max",
        "dante_hit_rate",
        "dante_rank_min",
        "dante_rank_max",
        "top20_survival_rate",
        "diagnosis",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    print("\nSaved:")
    print(" JSON:", json_path)
    print(" CSV :", csv_path)


if __name__ == "__main__":
    main()
