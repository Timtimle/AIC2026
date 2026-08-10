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
