from __future__ import annotations

import numpy as np

from src.tasks.trake.dante import dante_align


def test_dante_keeps_temporal_order() -> None:
    scores = np.asarray(
        [
            [0.9, 0.2, 0.1, 0.0, 0.0],
            [0.1, 0.8, 0.9, 0.2, 0.0],
            [0.0, 0.1, 0.2, 0.8, 0.9],
        ],
        dtype=np.float32,
    )
    result = dante_align(scores, penalty_lambda=0.0)
    assert result is not None
    positions = result["frame_positions"]
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)
    assert positions[0] < positions[1] < positions[2]


def test_dante_requires_enough_frames() -> None:
    scores = np.ones((4, 3), dtype=np.float32)
    assert dante_align(scores) is None


def test_dante_default_does_not_penalize_large_semantic_gap() -> None:
    """AIC2026 judges each event moment, not sequence compactness.

    The last event has a much stronger semantic frame far later in the video.
    With the FINAL-v2 default (zero gap penalty), DANTE must keep that frame.
    """
    scores = np.asarray(
        [
            [1.00, 0.20, 0.10, 0.00],
            [0.00, 0.55, 0.50, 1.00],
        ],
        dtype=np.float32,
    )
    positions = np.asarray([0.0, 1.0, 2.0, 100.0], dtype=np.float64)
    result = dante_align(scores, positions=positions, candidate_top_k=4, nms_radius=0)
    assert result is not None
    assert result["gap_penalty_lambda"] == 0.0
    assert result["frame_positions"] == [0, 3]


def test_large_legacy_gap_penalty_can_prefer_wrong_near_frame() -> None:
    """Regression guard documenting the failure mode seen on L26_V406."""
    scores = np.asarray(
        [
            [1.00, 0.20, 0.10, 0.00],
            [0.00, 0.55, 0.50, 1.00],
        ],
        dtype=np.float32,
    )
    positions = np.asarray([0.0, 1.0, 2.0, 100.0], dtype=np.float64)
    legacy_like = dante_align(
        scores,
        positions=positions,
        penalty_lambda=0.01,
        candidate_top_k=4,
        nms_radius=0,
    )
    assert legacy_like is not None
    assert legacy_like["frame_positions"] == [0, 1]
