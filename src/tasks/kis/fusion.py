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


def query_adaptive_auxiliary_weights(
    base_results: list[dict[str, Any]],
    auxiliary: list[tuple[str, list[dict[str, Any]], float]],
    *,
    query_route: dict[str, bool] | None = None,
    agreement_top_k: int = 100,
    max_multiplier: float = 1.35,
) -> tuple[list[tuple[str, list[dict[str, Any]], float]], dict[str, dict[str, float]]]:
    """Zero-shot query-adaptive mixture for *research/best* KIS mode.

    This is deliberately conservative and never creates a new branch or raises
    one beyond ``max_multiplier`` times its validated base weight.  Reliability
    comes from two query-local signals that do not require fitting on benchmark
    labels:

    1. route relevance (e.g. literal-text intent for OCR, speech intent for
       ASR, explicit count/spatial intent for detector evidence); and
    2. top-list agreement with the faithful visual branch.

    The production ``competition`` profile keeps fixed weights.  ``best`` may
    enable this policy for ablation, inspired by mixture-of-retrievers systems
    where heterogeneous retrievers are weighted per query rather than globally.
    """
    route = dict(query_route or {})
    cap = max(1.0, float(max_multiplier))
    depth = max(1, int(agreement_top_k))
    base_ids = {
        int(row["index"])
        for row in base_results[:depth]
        if row.get("index") is not None
    }

    adapted: list[tuple[str, list[dict[str, Any]], float]] = []
    diagnostics: dict[str, dict[str, float]] = {}
    for raw_name, rows, raw_weight in auxiliary:
        name = str(raw_name)
        weight = max(0.0, float(raw_weight))
        route_bonus = 0.0
        if name.startswith("ocr") and route.get("ocr"):
            route_bonus = 0.16 if name == "ocr_exact" else (0.10 if name == "ocr_strong" else 0.05)
        elif name == "asr" and route.get("speech"):
            route_bonus = 0.12
        elif name == "object" and (route.get("count") or route.get("spatial")):
            route_bonus = 0.10
        elif name == "pe_core" and route.get("long_query"):
            route_bonus = 0.06

        branch_ids = {
            int(row["index"])
            for row in rows[:depth]
            if row.get("index") is not None
        }
        denom = max(1, min(len(branch_ids), len(base_ids)))
        overlap = len(base_ids & branch_ids) / float(denom) if base_ids and branch_ids else 0.0
        # Agreement can only provide a modest extra confidence boost. Exact OCR
        # rescues remain useful even when they are absent from the visual top-k.
        agreement_bonus = 0.12 * (overlap ** 0.5)
        multiplier = min(cap, 1.0 + route_bonus + agreement_bonus)
        effective = weight * multiplier
        adapted.append((name, rows, effective))
        diagnostics[name] = {
            "base_weight": weight,
            "route_bonus": route_bonus,
            "top_overlap": overlap,
            "agreement_bonus": agreement_bonus,
            "multiplier": multiplier,
            "effective_weight": effective,
        }
    return adapted, diagnostics
