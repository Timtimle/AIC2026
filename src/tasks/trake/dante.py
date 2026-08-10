from __future__ import annotations

from typing import Any

import numpy as np


def dante_align(
    score_matrix: np.ndarray,
    positions: np.ndarray | None = None,
    penalty_lambda: float = 0.003,
) -> dict[str, Any] | None:
    """Align ordered events to ordered keyframes in O(events * frames).

    The recurrence maximizes event evidence while enforcing a strict increase in
    keyframe position and applying a linear penalty to large temporal gaps.
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("score_matrix must have shape [events, frames]")

    n_events, n_frames = scores.shape
    if n_events == 0 or n_frames < n_events:
        return None

    if positions is None:
        positions_array = np.arange(n_frames, dtype=np.float64)
    else:
        positions_array = np.asarray(positions, dtype=np.float64)
        if positions_array.shape != (n_frames,):
            raise ValueError("positions must have shape [frames]")
        if np.any(np.diff(positions_array) <= 0):
            raise ValueError("positions must be strictly increasing")

    dp_prev = scores[0].copy()
    parents = np.full((n_events, n_frames), -1, dtype=np.int32)

    for event_index in range(1, n_events):
        dp_cur = np.full(n_frames, -np.inf, dtype=np.float64)
        running_best = -np.inf
        running_arg = -1

        for current_frame in range(1, n_frames):
            previous_frame = current_frame - 1
            candidate = (
                dp_prev[previous_frame]
                + penalty_lambda * positions_array[previous_frame]
            )
            if candidate > running_best:
                running_best = candidate
                running_arg = previous_frame

            if running_arg >= 0 and np.isfinite(running_best):
                dp_cur[current_frame] = (
                    scores[event_index, current_frame]
                    + running_best
                    - penalty_lambda * positions_array[current_frame]
                )
                parents[event_index, current_frame] = running_arg

        dp_prev = dp_cur

    end_frame = int(np.argmax(dp_prev))
    best_score = float(dp_prev[end_frame])
    if not np.isfinite(best_score):
        return None

    aligned_positions = [end_frame]
    current = end_frame
    for event_index in range(n_events - 1, 0, -1):
        current = int(parents[event_index, current])
        if current < 0:
            return None
        aligned_positions.append(current)
    aligned_positions.reverse()

    return {
        "score": best_score,
        "score_mean": best_score / n_events,
        "frame_positions": aligned_positions,
    }
