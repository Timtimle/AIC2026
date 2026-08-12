#!/usr/bin/env python
"""
Diagnose whether a GLOBAL / ORIGINAL-QUERY retrieval branch can rescue
TRAKE candidate misses.

For each known problematic query:
- VLM OFF
- run normal TRAKE once
- search the original full query directly through RetrievalEngine
- report GT video rank in several returned retrieval lists
- aggregate frame hits to a unique-video ranking by best score / first hit

No VLM API calls.

Usage:
    python scripts/diagnose_trake_global_rescue.py
"""

from __future__ import annotations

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
    if text.lower().endswith(".mp4"):
        text = text[:-4]
    return text


def locate_retrieval(pipeline: Any) -> Any:
    # Known/common locations first.
    candidates = [
        getattr(pipeline, "retrieval", None),
        getattr(pipeline, "retrieval_engine", None),
        getattr(getattr(pipeline, "event_retriever", None), "retrieval", None),
        getattr(getattr(pipeline, "event_retrieval", None), "retrieval", None),
    ]
    for item in candidates:
        if item is not None and callable(getattr(item, "search", None)):
            return item

    # Conservative one-level discovery fallback.
    for name in dir(pipeline):
        if name.startswith("_"):
            continue
        try:
            value = getattr(pipeline, name)
        except Exception:
            continue
        if value is not None and callable(getattr(value, "search", None)):
            return value
        try:
            nested = getattr(value, "retrieval", None)
        except Exception:
            nested = None
        if nested is not None and callable(getattr(nested, "search", None)):
            return nested

    raise RuntimeError("Could not locate RetrievalEngine inside TrakePipeline")


def video_id_from_row(row: dict[str, Any], retrieval: Any) -> str:
    for key in ("video_id", "video", "video_name", "source_video"):
        value = row.get(key)
        if value:
            return norm(value)

    meta = row.get("metadata")
    if isinstance(meta, dict):
        for key in ("video_id", "video", "video_name", "source_video"):
            value = meta.get(key)
            if value:
                return norm(value)

    idx = row.get("index")
    if idx is None:
        idx = row.get("frame_index")

    if idx is not None:
        try:
            idx = int(idx)
            metadata = getattr(retrieval, "metadata", None)
            if metadata is None:
                siglip = getattr(retrieval, "siglip", None)
                metadata = getattr(siglip, "metadata", None)
            if metadata is not None and 0 <= idx < len(metadata):
                m = metadata[idx]
                if isinstance(m, dict):
                    return norm(
                        m.get("video_id")
                        or m.get("video")
                        or m.get("video_name")
                    )
        except Exception:
            pass

    return ""


def score_from_row(row: dict[str, Any]) -> float:
    for key in (
        "score",
        "final_score",
        "similarity",
        "semantic_score",
        "fusion_score",
        "rerank_score",
    ):
        if key in row:
            try:
                return float(row[key])
            except Exception:
                pass
    return 0.0


def unique_video_first_hit(
    rows: list[dict[str, Any]],
    retrieval: Any,
) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for frame_rank, row in enumerate(rows, start=1):
        vid = video_id_from_row(row, retrieval)
        if not vid or vid in seen:
            continue
        seen.add(vid)
        out.append(
            {
                "video_id": vid,
                "score": score_from_row(row),
                "first_frame_rank": frame_rank,
            }
        )
    return out


def unique_video_best_score(
    rows: list[dict[str, Any]],
    retrieval: Any,
) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for frame_rank, row in enumerate(rows, start=1):
        vid = video_id_from_row(row, retrieval)
        if not vid:
            continue
        score = score_from_row(row)
        old = best.get(vid)
        if old is None or score > old["score"]:
            best[vid] = {
                "video_id": vid,
                "score": score,
                "best_frame_rank": frame_rank,
            }
    return sorted(
        best.values(),
        key=lambda x: (x["score"], -x["best_frame_rank"]),
        reverse=True,
    )


def rank_video(rows: list[dict[str, Any]], gt: str) -> int | None:
    target = norm(gt)
    for rank, row in enumerate(rows, start=1):
        if norm(row.get("video_id")) == target:
            return rank
    return None


def normal_candidate_rank(payload: dict[str, Any], gt: str) -> int | None:
    return rank_video(payload.get("candidate_videos") or [], gt)


def normal_dante_rank(payload: dict[str, Any], gt: str) -> int | None:
    return rank_video(payload.get("results") or [], gt)


def main() -> None:
    print("AIC2026 / TRAKE GLOBAL-QUERY RESCUE DIAGNOSTIC")
    print("Cases:", len(CASES))
    print("VLM  : OFF")
    print("Loading pipeline once...")

    t0 = time.perf_counter()
    pipeline = TrakePipeline()
    retrieval = locate_retrieval(pipeline)
    print(f"Pipeline ready in {time.perf_counter() - t0:.2f}s")
    print("Retrieval:", type(retrieval).__name__)

    old_vlm = bool(getattr(pipeline.config, "use_vlm_reranker", False))
    old_final_k = int(getattr(pipeline.config, "final_video_k"))
    candidate_k = int(getattr(pipeline.config, "candidate_video_k"))

    pipeline.config.use_vlm_reranker = False
    pipeline.config.final_video_k = max(old_final_k, candidate_k)

    # Large frame pool, but still reasonable for a diagnostic.
    direct_top_k = 5000

    outputs = []

    try:
        for i, case in enumerate(CASES, start=1):
            print("\n" + "=" * 88)
            print(f"[{i}/{len(CASES)}] {case['name']}")
            print("GT   :", case["gt_video_id"])
            print("Query:", case["query"])

            start = time.perf_counter()
            payload = pipeline.run(case["query"])
            normal_elapsed = time.perf_counter() - start

            candidate_rank = normal_candidate_rank(payload, case["gt_video_id"])
            dante_rank = normal_dante_rank(payload, case["gt_video_id"])

            print(
                f"NORMAL: candidate={candidate_rank or 'MISS'} "
                f"| dante={dante_rank or 'MISS'} "
                f"| {normal_elapsed:.2f}s"
            )

            start = time.perf_counter()
            direct = retrieval.search(case["query"], top_k=direct_top_k)
            direct_elapsed = time.perf_counter() - start

            branches = {}
            for key in (
                "semantic_results",
                "results",
                "diverse_results",
            ):
                value = direct.get(key)
                if not isinstance(value, list):
                    continue

                first = unique_video_first_hit(value, retrieval)
                best = unique_video_best_score(value, retrieval)

                branches[key] = {
                    "frame_count": len(value),
                    "unique_video_count": len(first),
                    "gt_rank_first_hit": rank_video(first, case["gt_video_id"]),
                    "gt_rank_best_score": rank_video(best, case["gt_video_id"]),
                }

                print(
                    f"GLOBAL {key:<18}: "
                    f"first-hit={branches[key]['gt_rank_first_hit'] or 'MISS'} "
                    f"| best-score={branches[key]['gt_rank_best_score'] or 'MISS'} "
                    f"| videos={len(first)}"
                )

            print(f"GLOBAL retrieval time: {direct_elapsed:.2f}s")

            outputs.append(
                {
                    "name": case["name"],
                    "gt_video_id": case["gt_video_id"],
                    "query": case["query"],
                    "normal_candidate_rank": candidate_rank,
                    "normal_dante_rank_full": dante_rank,
                    "global_branches": branches,
                    "normal_elapsed_seconds": normal_elapsed,
                    "global_elapsed_seconds": direct_elapsed,
                }
            )
    finally:
        pipeline.config.use_vlm_reranker = old_vlm
        pipeline.config.final_video_k = old_final_k

    print("\n" + "#" * 88)
    print("RESCUE SUMMARY")
    print("#" * 88)

    for row in outputs:
        best_global = None
        best_label = None
        for branch, info in row["global_branches"].items():
            for mode in ("gt_rank_first_hit", "gt_rank_best_score"):
                rank = info.get(mode)
                if rank is not None and (best_global is None or rank < best_global):
                    best_global = rank
                    best_label = f"{branch}/{mode}"

        rescue = (
            "GLOBAL_RESCUE_PROMISING"
            if best_global is not None and best_global <= 100
            else "GLOBAL_RESCUE_WEAK"
        )

        print(
            f"{row['name']:<18} "
            f"| normal_candidate={row['normal_candidate_rank'] or 'MISS':<4} "
            f"| best_global={best_global or 'MISS':<4} "
            f"| {best_label or '-':<42} "
            f"| {rescue}"
        )

    out_dir = ROOT / "outputs" / "trake_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"trake_global_rescue_{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "direct_top_k": direct_top_k,
                "rows": outputs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nSaved:", path)


if __name__ == "__main__":
    main()
