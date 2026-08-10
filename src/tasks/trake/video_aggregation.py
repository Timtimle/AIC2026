from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def aggregate_candidate_videos(
    event_rankings: list[list[dict[str, Any]]],
    candidate_k: int,
    rrf_k: float = 60.0,
) -> list[dict[str, Any]]:
    if not event_rankings:
        return []

    n_events = len(event_rankings)
    per_video: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "event_rrf": [0.0] * n_events,
            "event_best_rank": [None] * n_events,
            "event_best_frame": [None] * n_events,
        }
    )

    for event_index, ranking in enumerate(event_rankings):
        for rank, result in enumerate(ranking, start=1):
            video_id = str(result["video_id"])
            evidence = 1.0 / (rrf_k + rank)
            record = per_video[video_id]
            if evidence <= record["event_rrf"][event_index]:
                continue

            record["event_rrf"][event_index] = evidence
            record["event_best_rank"][event_index] = rank
            record["event_best_frame"][event_index] = {
                "index": int(result["index"]),
                "keyframe_id": str(result["keyframe_id"]),
                "score": float(result.get("final_score", result["fusion_score"])),
            }

    candidates: list[dict[str, Any]] = []
    for video_id, record in per_video.items():
        evidence = np.asarray(record["event_rrf"], dtype=np.float32)
        hit_mask = evidence > 0
        coverage = int(np.count_nonzero(hit_mask))
        coverage_ratio = coverage / max(1, n_events)
        hit_values = evidence[hit_mask]
        mean_hit = float(hit_values.mean()) if hit_values.size else 0.0
        weakest_hit = float(evidence.min()) if coverage == n_events else 0.0

        # This score is only a shortlist prior. DANTE decides temporal alignment.
        aggregate_score = 2.0 * coverage_ratio + 25.0 * mean_hit + 10.0 * weakest_hit
        candidates.append(
            {
                "video_id": video_id,
                "aggregate_score": aggregate_score,
                "coverage": coverage,
                "coverage_ratio": coverage_ratio,
                **record,
            }
        )

    candidates.sort(
        key=lambda item: (
            item["coverage_ratio"],
            item["aggregate_score"],
        ),
        reverse=True,
    )
    return candidates[: max(1, int(candidate_k))]
