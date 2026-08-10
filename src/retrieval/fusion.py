from __future__ import annotations

from typing import Any

from .config import RetrievalConfig


def anchor_safe_fusion(
    branches: list[dict[str, Any]],
    results_by_branch: dict[str, list[dict[str, Any]]],
    config: RetrievalConfig,
) -> list[dict[str, Any]]:
    fused: dict[int, dict[str, Any]] = {}

    for branch in branches:
        branch_name = branch["name"]
        weight = float(branch["weight"])
        kind = branch["kind"]

        for rank, result in enumerate(results_by_branch[branch_name], start=1):
            index = int(result["index"])
            contribution = weight / (config.rrf_k + rank)

            if index not in fused:
                item = result.copy()
                item["branch_ranks"] = {}
                item["branch_cosines"] = {}
                item["branch_contributions"] = {}
                item["anchor_rank"] = None
                fused[index] = item

            item = fused[index]
            item["branch_ranks"][branch_name] = rank
            item["branch_cosines"][branch_name] = result["cosine_score"]
            item["branch_contributions"][branch_name] = contribution
            if kind == "anchor":
                item["anchor_rank"] = rank

    for item in fused.values():
        contributions = sorted(
            item["branch_contributions"].values(), reverse=True
        )
        strongest = contributions[0]
        agreement = sum(contributions[1:])
        item["fusion_score"] = (
            strongest + config.fusion_agreement_bonus * agreement
        )
        item["branch_hits"] = len(contributions)
        item["best_branch_rank"] = min(item["branch_ranks"].values())

    return sorted(
        fused.values(),
        key=lambda item: (
            item["fusion_score"],
            item["anchor_rank"] is not None,
            max(item["branch_cosines"].values()),
        ),
        reverse=True,
    )


def add_display_fields(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for rank, result in enumerate(results, start=1):
        item = result.copy()
        item["rank"] = rank
        item["score"] = item.get("final_score", item["fusion_score"])
        output.append(item)
    return output


def select_raw_results(
    ranked_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    return add_display_fields(ranked_results[:top_k])


def select_diverse_results(
    ranked_results: list[dict[str, Any]],
    top_k: int,
    max_frames_per_video: int | None,
) -> list[dict[str, Any]]:
    if max_frames_per_video is None:
        return select_raw_results(ranked_results, top_k)

    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for result in ranked_results:
        video_id = result["video_id"]
        if counts.get(video_id, 0) >= max_frames_per_video:
            continue
        counts[video_id] = counts.get(video_id, 0) + 1
        selected.append(result)
        if len(selected) >= top_k:
            break
    return add_display_fields(selected)
