#!/usr/bin/env python
"""
Diagnose TRAKE benchmark misses BEFORE VLM.

Purpose
-------
For each known MISS query:
1) Disable VLM.
2) Expand final_video_k to candidate_video_k so DANTE is not cut at Top-20.
3) Report:
   - GT candidate aggregation rank
   - GT full DANTE rank
   - whether the failure is UPSTREAM or only DANTE Top-K cutoff

No VLM API calls are made.

Usage:
    python scripts/diagnose_trake_misses.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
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


def norm(value: Any) -> str:
    text = str(value or "").strip()
    return text[:-4] if text.lower().endswith(".mp4") else text


def find_rank(rows: list[dict[str, Any]], gt: str) -> int | None:
    target = norm(gt)
    for rank, row in enumerate(rows, start=1):
        if norm(row.get("video_id")) == target:
            return rank
    return None


def main() -> None:
    print("AIC2026 / TRAKE MISS DIAGNOSTIC")
    print("Cases:", len(CASES))
    print("VLM: OFF")
    print("Loading pipeline once...")

    load_start = time.perf_counter()
    pipeline = TrakePipeline()
    print(f"Pipeline ready in {time.perf_counter() - load_start:.2f}s")

    original_vlm = bool(getattr(pipeline.config, "use_vlm_reranker", False))
    original_final_k = int(getattr(pipeline.config, "final_video_k"))
    candidate_k = int(getattr(pipeline.config, "candidate_video_k"))

    # We want the complete DANTE ordering over the existing candidate pool.
    expanded_final_k = max(original_final_k, candidate_k)

    pipeline.config.use_vlm_reranker = False
    pipeline.config.final_video_k = expanded_final_k

    print("Original final_video_k :", original_final_k)
    print("candidate_video_k      :", candidate_k)
    print("Diagnostic final_video_k:", expanded_final_k)

    rows: list[dict[str, Any]] = []

    try:
        for i, case in enumerate(CASES, start=1):
            print("\n" + "=" * 80)
            print(f"[{i}/{len(CASES)}] {case['name']}")
            print("GT   :", case["gt_video_id"])
            print("Query:", case["query"])

            started = time.perf_counter()
            payload = pipeline.run(case["query"])
            elapsed = time.perf_counter() - started

            candidates = payload.get("candidate_videos") or []
            dante_results = payload.get("results") or []

            candidate_rank = find_rank(candidates, case["gt_video_id"])
            dante_rank = find_rank(dante_results, case["gt_video_id"])

            if candidate_rank is None:
                diagnosis = "UPSTREAM_CANDIDATE_MISS"
            elif dante_rank is None:
                diagnosis = "DANTE_ALIGNMENT_MISS"
            elif dante_rank > original_final_k:
                diagnosis = "DANTE_TOPK_CUTOFF"
            else:
                diagnosis = "WOULD_SURVIVE_TOPK"

            row = {
                "name": case["name"],
                "gt_video_id": case["gt_video_id"],
                "candidate_rank": candidate_rank,
                "dante_rank_full": dante_rank,
                "original_final_video_k": original_final_k,
                "candidate_video_k": candidate_k,
                "diagnosis": diagnosis,
                "elapsed_seconds": elapsed,
                "query": case["query"],
            }
            rows.append(row)

            print("Candidate aggregation rank:", candidate_rank or "MISS")
            print("Full DANTE rank          :", dante_rank or "MISS")
            print("Diagnosis                :", diagnosis)
            print(f"Time                     : {elapsed:.2f}s")

    finally:
        pipeline.config.use_vlm_reranker = original_vlm
        pipeline.config.final_video_k = original_final_k

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["diagnosis"]] = counts.get(row["diagnosis"], 0) + 1

    print("\n" + "#" * 80)
    print("SUMMARY")
    print("#" * 80)
    for key, value in sorted(counts.items()):
        print(f"{key:28s}: {value}")

    print("\nPER CASE")
    for row in rows:
        c = row["candidate_rank"]
        d = row["dante_rank_full"]
        print(
            f"{row['name']:<18} "
            f"candidate={('#'+str(c)) if c else 'MISS':<6} "
            f"dante={('#'+str(d)) if d else 'MISS':<6} "
            f"{row['diagnosis']}"
        )

    out_dir = ROOT / "outputs" / "trake_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = out_dir / f"trake_miss_diagnostic_{stamp}.json"
    csv_path = out_dir / f"trake_miss_diagnostic_{stamp}.csv"

    json_path.write_text(
        json.dumps(
            {
                "original_final_video_k": original_final_k,
                "candidate_video_k": candidate_k,
                "diagnosis_counts": counts,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    fieldnames = [
        "name",
        "gt_video_id",
        "candidate_rank",
        "dante_rank_full",
        "original_final_video_k",
        "candidate_video_k",
        "diagnosis",
        "elapsed_seconds",
        "query",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:")
    print(" JSON:", json_path)
    print(" CSV :", csv_path)


if __name__ == "__main__":
    main()
