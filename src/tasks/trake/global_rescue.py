from __future__ import annotations

import time
from typing import Any

import numpy as np


def _video_id(row: dict[str, Any]) -> str:
    value = (
        row.get("video_id")
        or row.get("video")
        or row.get("video_name")
        or row.get("source_video")
        or ""
    )
    text = str(value).strip()
    if text.lower().endswith(".mp4"):
        text = text[:-4]
    return text


def _score_full_query(retrieval: Any, query: str) -> np.ndarray:
    siglip = retrieval.siglip
    features = siglip.features

    q = np.asarray(siglip.encode_texts([query]), dtype=np.float32)
    if q.ndim == 2:
        if q.shape[0] != 1:
            raise RuntimeError(f"Expected one text vector, got shape={q.shape}")
        q = q[0]
    elif q.ndim != 1:
        raise RuntimeError(f"Unexpected text vector shape={q.shape}")

    n = int(features.shape[0])
    scores = np.empty(n, dtype=np.float32)
    chunk_size = int(getattr(retrieval.config, "chunk_size", 8192) or 8192)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = np.asarray(features[start:end], dtype=np.float32)
        scores[start:end] = block @ q

    return scores


def _top_unique_videos(
    retrieval: Any,
    scores: np.ndarray,
    top_k: int,
) -> list[dict[str, Any]]:
    metadata = retrieval.siglip.metadata
    order = np.argsort(scores)[::-1]

    seen: set[str] = set()
    output: list[dict[str, Any]] = []

    for frame_rank0, raw_index in enumerate(order):
        index = int(raw_index)
        row = metadata[index]
        video_id = _video_id(row)
        if not video_id or video_id in seen:
            continue

        seen.add(video_id)
        output.append(
            {
                "video_id": video_id,
                "global_rescue_rank": len(output) + 1,
                "global_rescue_score": float(scores[index]),
                "global_rescue_best_frame_rank": frame_rank0 + 1,
                "global_rescue_best_index": index,
                "global_rescue_best_keyframe_id": str(
                    row.get("keyframe_id")
                    or row.get("keyframe")
                    or row.get("frame_id")
                    or ""
                ),
            }
        )

        if len(output) >= top_k:
            break

    return output


def merge_global_siglip_rescue(
    *,
    retrieval: Any,
    query: str,
    candidates: list[dict[str, Any]],
    n_events: int,
    rescue_k: int = 30,
    rescue_coverage_ratio: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Add a lightweight full-query SigLIP rescue branch.

    Existing event candidates are never removed or reordered.

    New rescue-only candidates receive an *effective* shortlist coverage prior
    so they are allowed to compete in the existing coverage-first DANTE final
    sort. DANTE still performs ordered event alignment before any candidate can
    reach the final Top-K.
    """
    started = time.perf_counter()

    rescue_k = max(1, int(rescue_k))
    n_events = max(1, int(n_events))
    rescue_coverage_ratio = max(
        0.0,
        min(1.0, float(rescue_coverage_ratio)),
    )

    scores = _score_full_query(retrieval, query)
    global_rows = _top_unique_videos(
        retrieval,
        scores,
        rescue_k,
    )

    merged = [dict(row) for row in candidates]
    by_video = {
        str(row.get("video_id")): row
        for row in merged
    }

    added = 0
    overlap = 0

    synthetic_coverage = max(
        1,
        min(
            n_events,
            int(round(rescue_coverage_ratio * n_events)),
        ),
    )

    for global_row in global_rows:
        video_id = global_row["video_id"]
        current = by_video.get(video_id)

        if current is not None:
            overlap += 1
            current.update(global_row)
            current["candidate_source"] = "event+global_siglip"
            current["global_rescue_only"] = False
            continue

        # Rescue-only candidate.  We preserve explicit provenance so benchmark
        # output can distinguish it from true event-aggregation coverage.
        candidate = {
            "video_id": video_id,
            "aggregate_score": 0.0,
            "coverage": synthetic_coverage,
            "coverage_ratio": rescue_coverage_ratio,
            "event_rrf": [0.0] * n_events,
            "event_best_rank": [None] * n_events,
            "event_best_frame": [None] * n_events,
            "candidate_source": "global_siglip_rescue",
            "global_rescue_only": True,
            **global_row,
        }
        merged.append(candidate)
        by_video[video_id] = candidate
        added += 1

    elapsed = time.perf_counter() - started

    return merged, {
        "enabled": True,
        "query": query,
        "rescue_k": rescue_k,
        "rescue_coverage_ratio": rescue_coverage_ratio,
        "event_candidate_count": len(candidates),
        "merged_candidate_count": len(merged),
        "added_candidates": added,
        "overlap_candidates": overlap,
        "elapsed_seconds": elapsed,
        "top_global_videos": global_rows,
    }
