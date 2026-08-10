from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np


def _keyframe_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    keyframe_id = str(row.get("keyframe_id", ""))
    match = re.search(r"(\d+)", keyframe_id)
    number = int(match.group(1)) if match else 10**12
    return number, keyframe_id


class VideoFrameIndex:
    """Map each video to its keyframes in temporal order.

    v1 uses the numeric keyframe id because mapping CSV schema has not yet been
    integrated. Exact source timestamps can replace this ordering later without
    changing DANTE or the rest of the pipeline.
    """

    def __init__(self, metadata: list[dict[str, Any]]):
        grouped: dict[str, list[int]] = defaultdict(list)
        for global_index, row in enumerate(metadata):
            grouped[str(row["video_id"])].append(global_index)

        self.by_video: dict[str, np.ndarray] = {}
        self.positions: dict[str, np.ndarray] = {}
        for video_id, indices in grouped.items():
            indices.sort(key=lambda index: _keyframe_sort_key(metadata[index]))
            array = np.asarray(indices, dtype=np.int64)
            self.by_video[video_id] = array
            self.positions[video_id] = np.arange(len(array), dtype=np.float64)

    def get(self, video_id: str) -> tuple[np.ndarray, np.ndarray] | None:
        frames = self.by_video.get(video_id)
        if frames is None:
            return None
        return frames, self.positions[video_id]


def slice_video_score_matrix(
    event_scores: np.ndarray,
    frame_indices: np.ndarray,
) -> np.ndarray:
    if event_scores.ndim != 2:
        raise ValueError("event_scores must be a 2D array")
    return np.asarray(event_scores[:, frame_indices], dtype=np.float32)
