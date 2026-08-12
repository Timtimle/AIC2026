#!/usr/bin/env python
"""
TRAKE lightweight global SigLIP rescue diagnostic.

Goal
----
Test whether the ORIGINAL full query alone, encoded directly with the already
loaded SigLIP2 text encoder, can rescue problematic GT videos without calling
RetrievalEngine.search(), Qwen query rewriting, object reranking, or VLM.

For each case:
1) Run normal TRAKE with VLM OFF (for reference).
2) Encode the full original query once with SigLIP2.
3) Score all 177k image features directly.
4) Rank unique videos by their best matching frame.
5) Report GT global-video rank + frame rank + latency.

Usage:
    python scripts/diagnose_trake_global_siglip.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.trake.pipeline import TrakePipeline


CASES = [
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
    if text.lower().endswith(".mp4"):
        text = text[:-4]
    return text


def find_rank(rows: list[dict[str, Any]], gt: str) -> int | None:
    target = norm_video(gt)
    for rank, row in enumerate(rows, start=1):
        if norm_video(row.get("video_id")) == target:
            return rank
    return None


def metadata_video_id(row: dict[str, Any]) -> str:
    return norm_video(
        row.get("video_id")
        or row.get("video")
        or row.get("video_name")
        or row.get("source_video")
    )


def metadata_keyframe_id(row: dict[str, Any]) -> str:
    return str(
        row.get("keyframe_id")
        or row.get("keyframe")
        or row.get("frame_id")
        or ""
    )


def score_full_query(
    pipeline: TrakePipeline,
    query: str,
) -> tuple[np.ndarray, float]:
    siglip = pipeline.retrieval.siglip
    features = siglip.features

    started = time.perf_counter()

    q = siglip.encode_texts([query])
    q = np.asarray(q, dtype=np.float32)
    if q.ndim == 2:
        if q.shape[0] != 1:
            raise RuntimeError(f"Expected one query vector, got shape={q.shape}")
        q = q[0]
    elif q.ndim != 1:
        raise RuntimeError(f"Unexpected query vector shape={q.shape}")

    n = int(features.shape[0])
    scores = np.empty(n, dtype=np.float32)

    chunk_size = int(
        getattr(
            pipeline.retrieval.config,
            "chunk_size",
            8192,
        )
        or 8192
    )

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = np.asarray(features[start:end], dtype=np.float32)
        scores[start:end] = block @ q

    elapsed = time.perf_counter() - started
    return scores, elapsed


def rank_unique_videos(
    scores: np.ndarray,
    metadata: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    order = np.argsort(scores)[::-1]

    seen: set[str] = set()
    videos: list[dict[str, Any]] = []

    for frame_rank0, index in enumerate(order):
        index = int(index)
        row = metadata[index]
        vid = metadata_video_id(row)
        if not vid or vid in seen:
            continue

        seen.add(vid)
        videos.append(
            {
                "video_id": vid,
                "score": float(scores[index]),
                "best_frame_rank": frame_rank0 + 1,
                "index": index,
                "keyframe_id": metadata_keyframe_id(row),
            }
        )

    return videos, order


def best_gt_frame_rank(
    order: np.ndarray,
    metadata: list[dict[str, Any]],
    gt: str,
) -> tuple[int | None, dict[str, Any] | None]:
    target = norm_video(gt)

    for rank0, index in enumerate(order):
        index = int(index)
        row = metadata[index]
        if metadata_video_id(row) == target:
            return rank0 + 1, {
                "index": index,
                "keyframe_id": metadata_keyframe_id(row),
            }

    return None, None


def main() -> None:
    print("AIC2026 / TRAKE LIGHTWEIGHT GLOBAL SIGLIP DIAGNOSTIC")
    print("Cases:", len(CASES))
    print("VLM: OFF")
    print("Qwen rewrite: OFF")
    print("Object rerank: OFF")
    print("Full RetrievalEngine.search(): OFF")
    print("Loading pipeline once...")

    t0 = time.perf_counter()
    pipeline = TrakePipeline()
    print(f"Pipeline ready in {time.perf_counter() - t0:.2f}s")

    metadata = list(pipeline.retrieval.siglip.metadata)
    features = pipeline.retrieval.siglip.features

    print("Index shape:", getattr(features, "shape", None))
    print("Metadata:", len(metadata))

    old_vlm = bool(getattr(pipeline.config, "use_vlm_reranker", False))
    old_final_k = int(getattr(pipeline.config, "final_video_k"))
    candidate_k = int(getattr(pipeline.config, "candidate_video_k"))

    pipeline.config.use_vlm_reranker = False
    pipeline.config.final_video_k = max(old_final_k, candidate_k)

    outputs: list[dict[str, Any]] = []

    try:
        for i, case in enumerate(CASES, start=1):
            print("\n" + "=" * 88)
            print(f"[{i}/{len(CASES)}] {case['name']}")
            print("GT   :", case["gt_video_id"])
            print("Query:", case["query"])

            start = time.perf_counter()
            normal = pipeline.run(case["query"])
            normal_elapsed = time.perf_counter() - start

            normal_candidate = find_rank(
                normal.get("candidate_videos") or [],
                case["gt_video_id"],
            )
            normal_dante = find_rank(
                normal.get("results") or [],
                case["gt_video_id"],
            )

            print(
                "NORMAL:",
                f"candidate={('#'+str(normal_candidate)) if normal_candidate else 'MISS'}",
                f"| dante={('#'+str(normal_dante)) if normal_dante else 'MISS'}",
                f"| {normal_elapsed:.2f}s",
            )

            scores, siglip_elapsed = score_full_query(
                pipeline,
                case["query"],
            )

            videos, frame_order = rank_unique_videos(
                scores,
                metadata,
            )

            global_video_rank = find_rank(
                videos,
                case["gt_video_id"],
            )
            gt_frame_rank, gt_frame = best_gt_frame_rank(
                frame_order,
                metadata,
                case["gt_video_id"],
            )

            global_video_row = (
                videos[global_video_rank - 1]
                if global_video_rank is not None
                else None
            )

            print(
                "GLOBAL SIGLIP:",
                f"video_rank={('#'+str(global_video_rank)) if global_video_rank else 'MISS'}",
                f"| best_frame_rank={('#'+str(gt_frame_rank)) if gt_frame_rank else 'MISS'}",
                f"| {siglip_elapsed:.3f}s",
            )

            if global_video_row:
                print(
                    "  best GT frame:",
                    f"KF={global_video_row['keyframe_id']}",
                    f"| score={global_video_row['score']:.6f}",
                )

            if global_video_rank is not None and global_video_rank <= 30:
                diagnosis = "LIGHTWEIGHT_RESCUE_STRONG"
            elif global_video_rank is not None and global_video_rank <= 100:
                diagnosis = "LIGHTWEIGHT_RESCUE_USEFUL"
            elif global_video_rank is not None and global_video_rank <= 150:
                diagnosis = "LIGHTWEIGHT_RESCUE_WEAK"
            else:
                diagnosis = "LIGHTWEIGHT_RESCUE_FAIL"

            outputs.append(
                {
                    "name": case["name"],
                    "gt_video_id": case["gt_video_id"],
                    "query": case["query"],
                    "normal_candidate_rank": normal_candidate,
                    "normal_dante_rank_full": normal_dante,
                    "global_siglip_video_rank": global_video_rank,
                    "global_siglip_best_frame_rank": gt_frame_rank,
                    "global_siglip_best_keyframe_id": (
                        global_video_row["keyframe_id"]
                        if global_video_row
                        else None
                    ),
                    "global_siglip_best_score": (
                        global_video_row["score"]
                        if global_video_row
                        else None
                    ),
                    "normal_elapsed_seconds": normal_elapsed,
                    "global_siglip_elapsed_seconds": siglip_elapsed,
                    "diagnosis": diagnosis,
                }
            )

    finally:
        pipeline.config.use_vlm_reranker = old_vlm
        pipeline.config.final_video_k = old_final_k

    print("\n" + "#" * 88)
    print("LIGHTWEIGHT RESCUE SUMMARY")
    print("#" * 88)

    strong_or_useful = 0

    for row in outputs:
        rank = row["global_siglip_video_rank"]
        if row["diagnosis"] in (
            "LIGHTWEIGHT_RESCUE_STRONG",
            "LIGHTWEIGHT_RESCUE_USEFUL",
        ):
            strong_or_useful += 1

        print(
            f"{row['name']:<18} "
            f"| normal={('#'+str(row['normal_candidate_rank'])) if row['normal_candidate_rank'] else 'MISS':<6} "
            f"| global_siglip={('#'+str(rank)) if rank else 'MISS':<6} "
            f"| {row['diagnosis']}"
        )

    mean_siglip = sum(
        row["global_siglip_elapsed_seconds"] for row in outputs
    ) / len(outputs)

    print(
        f"\nRescue useful/strong: {strong_or_useful}/{len(outputs)}"
    )
    print(f"Mean global-SigLIP latency: {mean_siglip:.3f}s")

    out_dir = ROOT / "outputs" / "trake_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"trake_global_siglip_{stamp}.json"

    out_path.write_text(
        json.dumps(
            {
                "cases": len(CASES),
                "mean_global_siglip_latency_seconds": mean_siglip,
                "rows": outputs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
