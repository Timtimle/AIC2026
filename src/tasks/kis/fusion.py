from __future__ import annotations

from typing import Any


def multimodal_rrf(
    base_results: list[dict[str, Any]],
    auxiliary: list[tuple[str, list[dict[str, Any]], float]],
    *,
    rrf_k: int = 60,
    agreement_bonus: float = 0.10,
    auxiliary_only_discount: float = 0.75,
) -> list[dict[str, Any]]:
    """Conservative weighted Reciprocal Rank Fusion for heterogeneous evidence.

    The visual/faithful-query ranking is always the base branch with weight 1.
    OCR, objects, captions, ASR or a second backbone are *rescue* branches.
    Scores from different models are never added directly.

    An auxiliary-only candidate is discounted so one detector/OCR hit cannot
    jump above the strongest visual results merely because its raw score scale
    differs. Candidates supported by visual + auxiliary evidence receive the
    normal weighted-RRF sum plus a small agreement bonus.
    """

    k0 = max(1, int(rrf_k))
    fused: dict[int, dict[str, Any]] = {}

    def add_ranking(name: str, rows: list[dict[str, Any]], weight: float, is_base: bool) -> None:
        for rank, row in enumerate(rows, start=1):
            try:
                index = int(row["index"])
            except Exception:
                continue
            item = fused.get(index)
            if item is None:
                item = dict(row)
                item["index"] = index
                item["modality_ranks"] = {}
                item["modality_contributions"] = {}
                item["base_rank"] = None
                fused[index] = item
            contribution = float(weight) / float(k0 + rank)
            item["modality_ranks"][name] = rank
            item["modality_contributions"][name] = contribution
            if is_base:
                item["base_rank"] = rank
                item["base_score"] = float(
                    row.get("score", row.get("fusion_score", row.get("cosine_score", 0.0)))
                )

    add_ranking("visual", base_results, 1.0, True)
    for name, rows, weight in auxiliary:
        if rows and float(weight) > 0:
            add_ranking(str(name), rows, float(weight), False)

    for item in fused.values():
        contributions: dict[str, float] = item["modality_contributions"]
        base_present = item.get("base_rank") is not None
        base_part = float(contributions.get("visual", 0.0))
        aux_parts = [float(v) for name, v in contributions.items() if name != "visual"]
        aux_sum = sum(aux_parts)

        if base_present:
            # Standard weighted RRF; auxiliary evidence can improve rank but the
            # literal visual query always contributes its full base score.
            score = base_part + aux_sum
            if aux_parts:
                score += float(agreement_bonus) * min(base_part, max(aux_parts))
        else:
            # Rescue candidates are allowed, but conservatively.
            score = float(auxiliary_only_discount) * aux_sum
            if len(aux_parts) >= 2:
                score *= 1.0 + min(0.20, float(agreement_bonus) * (len(aux_parts) - 1))

        item["multimodal_score"] = float(score)
        item["fusion_score"] = float(score)
        item["score"] = float(score)
        item["modality_hits"] = len(contributions)
        item["fusion_modalities"] = sorted(contributions)

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            float(item.get("multimodal_score", 0.0)),
            item.get("base_rank") is not None,
            -int(item.get("base_rank") or 10**9),
        ),
        reverse=True,
    )
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked
