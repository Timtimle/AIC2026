from src.tasks.kis.fusion import multimodal_rrf


def row(index: int) -> dict:
    return {"index": index, "video_id": f"V{index}", "keyframe_id": "001"}


def test_visual_top_is_anchor_safe_against_single_soft_object_hit() -> None:
    base = [row(i) for i in range(1, 401)]
    obj = [row(999)]
    ranked = multimodal_rrf(base, [("object", obj, 0.22)], rrf_k=60)
    assert ranked[0]["index"] == 1
    # Soft object evidence may rescue a candidate, but not to the top.
    rescued_rank = next(i for i, value in enumerate(ranked, start=1) if value["index"] == 999)
    assert rescued_rank > 50


def test_cross_modal_agreement_promotes_existing_visual_candidate() -> None:
    base = [row(i) for i in range(1, 201)]
    ocr = [row(80), row(999)]
    ranked = multimodal_rrf(base, [("ocr", ocr, 0.38)], rrf_k=60)
    rank_80 = next(i for i, value in enumerate(ranked, start=1) if value["index"] == 80)
    assert rank_80 < 80
    assert "ocr" in next(value for value in ranked if value["index"] == 80)["fusion_modalities"]


def test_query_adaptive_fusion_only_boosts_bounded_relevant_branches() -> None:
    from src.tasks.kis.fusion import query_adaptive_auxiliary_weights

    base = [{"index": i} for i in range(1, 6)]
    ocr = [{"index": 99}, {"index": 2}]
    pe = [{"index": 1}, {"index": 3}, {"index": 8}]
    adapted, diag = query_adaptive_auxiliary_weights(
        base,
        [("ocr_exact", ocr, 1.6), ("pe_core", pe, 0.42)],
        query_route={"ocr": True, "long_query": True},
        max_multiplier=1.25,
    )
    weights = {name: weight for name, _, weight in adapted}
    assert 1.6 < weights["ocr_exact"] <= 1.6 * 1.25
    assert 0.42 < weights["pe_core"] <= 0.42 * 1.25
    assert 1.0 <= diag["ocr_exact"]["multiplier"] <= 1.25
    assert diag["pe_core"]["top_overlap"] > 0


def test_query_adaptive_fusion_never_changes_zero_weight_or_creates_branch() -> None:
    from src.tasks.kis.fusion import query_adaptive_auxiliary_weights

    adapted, _ = query_adaptive_auxiliary_weights(
        [{"index": 1}],
        [("object", [{"index": 1}], 0.0)],
        query_route={"count": True},
    )
    assert len(adapted) == 1
    assert adapted[0][0] == "object"
    assert adapted[0][2] == 0.0
