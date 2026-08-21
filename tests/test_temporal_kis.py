from __future__ import annotations

import numpy as np

from src.tasks.kis.config import KISConfig
from src.tasks.kis.temporal import TemporalKISRetriever, TemporalQueryPlan, TemporalStage, analyze_temporal_kis


def test_normal_single_scene_stays_base():
    plan = analyze_temporal_kis(
        "Three cyclists in white jerseys ride in a straight line next to a yellow barrier."
    )
    assert not plan.is_temporal


def test_next_to_is_not_temporal_marker():
    plan = analyze_temporal_kis("A woman stands next to a red car and holds a bag.")
    assert not plan.is_temporal


def test_vietnamese_enumeration_cuoi_cung_is_not_false_positive():
    plan = analyze_temporal_kis(
        "Ba tay đua đi thành một đường thẳng: người đầu đội nón trắng, người thứ hai nón đỏ và tay đua cuối cùng đội nón đen."
    )
    assert not plan.is_temporal


def test_official_style_pancake_routes_four_stages():
    plan = analyze_temporal_kis(
        "Phân cảnh bắt đầu là một chiếc đĩa trên khay. "
        "Phân cảnh tiếp theo cho thấy đầu bếp đặt hai chiếc bánh lên đĩa. "
        "Bước đầu tiên là rưới chocolate lên bánh. "
        "Sau đó đầu bếp đặt các lát chuối và dâu tây lên bánh."
    )
    assert plan.is_temporal
    assert plan.confidence >= 0.85
    assert len(plan.stages) == 4


def test_camera_cleaning_routes_three_stages():
    plan = analyze_temporal_kis(
        "Công đoạn này bắt đầu bằng việc tháo rời máy ảnh. Tiếp theo, ống kính được đặt trên khăn tím hồng. "
        "Phân cảnh cuối cùng là vệ sinh ống kính bằng tăm bông."
    )
    assert plan.is_temporal
    assert len(plan.stages) == 3


def test_sequential_state_change_routes_without_sau_do():
    plan = analyze_temporal_kis(
        "Trên đĩa tròn có 1 ly panna cotta. Có một bàn tay lần lượt đặt thêm 2 ly panna cotta nữa vào đĩa."
    )
    assert plan.is_temporal
    assert len(plan.stages) == 2


def test_explicit_dynamic_event_count():
    for n in (1, 2, 3, 6, 12):
        text = " ".join(f"E{i}: action number {i}." for i in range(1, n + 1))
        plan = analyze_temporal_kis(text, max_stages=12)
        assert len(plan.stages) == n
        assert plan.is_temporal is (n >= 2)


def test_profiles_gate_temporal_kis():
    assert KISConfig.for_profile("fast").use_temporal_kis is False
    assert KISConfig.for_profile("competition").use_temporal_kis is True
    assert KISConfig.for_profile("best").use_temporal_kis is True


class FakeSiglip:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def score_texts(self, queries):
        assert len(queries) == self.scores.shape[0]
        return self.scores.copy()


def test_ordered_video_beats_reversed_video():
    # Video A frames 0..3 contain E1 then E2. Video B frames 4..7 contain the
    # same two strong events in reverse order. Per-stage global recall is equal;
    # only ordered local verification should separate them.
    metadata = []
    for vid in ("A", "B"):
        for k in range(4):
            metadata.append({"video_id": vid, "keyframe_id": f"{k:03d}"})
    scores = np.zeros((2, 8), dtype=np.float32)
    scores[0, 0] = 0.95  # A E1 early
    scores[1, 3] = 0.95  # A E2 late
    scores[0, 7] = 0.95  # B E1 late
    scores[1, 4] = 0.95  # B E2 early (reversed)
    # small background variation so robust normalization is well-defined
    scores += np.asarray([[.01,.02,.03,.04,.01,.02,.03,.04],[.04,.03,.02,.01,.04,.03,.02,.01]], dtype=np.float32)

    plan = TemporalQueryPlan(True, 0.99, [TemporalStage("E1", "first action"), TemporalStage("E2", "second action")])
    retriever = TemporalKISRetriever(FakeSiglip(scores), metadata)
    rows, diagnostics = retriever.search(
        plan,
        [{"video_id": "A", "index": 0}, {"video_id": "B", "index": 4}],
        stage_top_k=8,
        candidate_video_k=2,
        global_rescue_videos=2,
        frames_per_video=1,
        dante_candidate_top_k=8,
        dante_nms_radius=0,
    )
    assert diagnostics["top_videos"][0]["video_id"] == "A"
    assert rows[0]["video_id"] == "A"
