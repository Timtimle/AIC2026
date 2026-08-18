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
