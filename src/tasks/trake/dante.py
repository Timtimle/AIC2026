from __future__ import annotations

from typing import Any

import numpy as np


def _robust_event_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize each event *within a candidate video* for frame selection.

    The returned values are used only to choose the semantic keyframe. Final
    video ranking still reports/uses the raw event evidence, so a weak video is
    not made artificially strong just because it has an internal maximum.
    """
    x = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    for i, row in enumerate(x):
        if row.size < 8:
            lo, hi = float(np.min(row)), float(np.max(row))
        else:
            lo = float(np.quantile(row, 0.10))
            hi = float(np.quantile(row, 0.99))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
            continue
        out[i] = np.clip((row - lo) / (hi - lo), 0.0, 1.0)
    return out


def _temporal_peak_mask(
    normalized_scores: np.ndarray,
    *,
    top_k: int,
    nms_radius: int,
) -> np.ndarray:
    """Keep a temporally diverse set of strong candidates for each event.

    Dense adjacent keyframes from one sub-scene should not monopolize an event
    candidate set (e.g. many near-identical frying frames while the later
    sandwich-assembly moment is ignored). NMS is per-event only; different
    events may still be adjacent when that is semantically correct.
    """
    n_events, n_frames = normalized_scores.shape
    mask = np.ones((n_events, n_frames), dtype=bool)
    k = max(1, int(top_k))
    radius = max(0, int(nms_radius))
    if n_frames <= k or radius <= 0:
        return mask

    mask[:] = False
    for event_index in range(n_events):
        order = np.argsort(normalized_scores[event_index])[::-1]
        selected: list[int] = []
        for idx_value in order:
            idx = int(idx_value)
            if any(abs(idx - prev) <= radius for prev in selected):
                continue
            selected.append(idx)
            mask[event_index, idx] = True
            if len(selected) >= k:
                break
        # Safety: should never be empty, but keep the best frame if numerical
        # oddities or an unusual array shape occur.
        if not selected and n_frames:
            mask[event_index, int(order[0])] = True
    return mask


def _run_dp(
    selector_scores: np.ndarray,
    positions: np.ndarray,
    *,
    penalty_lambda: float,
) -> tuple[float, list[int]] | None:
    n_events, n_frames = selector_scores.shape
    dp_prev = selector_scores[0].copy()
    parents = np.full((n_events, n_frames), -1, dtype=np.int32)

    for event_index in range(1, n_events):
        dp_cur = np.full(n_frames, -np.inf, dtype=np.float64)
        running_best = -np.inf
        running_arg = -1

        for current_frame in range(1, n_frames):
            previous_frame = current_frame - 1
            candidate = dp_prev[previous_frame] + penalty_lambda * positions[previous_frame]
            if candidate > running_best:
                running_best = candidate
                running_arg = previous_frame

            current_score = selector_scores[event_index, current_frame]
            if (
                running_arg >= 0
                and np.isfinite(running_best)
                and np.isfinite(current_score)
            ):
                dp_cur[current_frame] = (
                    current_score
                    + running_best
                    - penalty_lambda * positions[current_frame]
                )
                parents[event_index, current_frame] = running_arg
        dp_prev = dp_cur

    end_frame = int(np.argmax(dp_prev))
    best_objective = float(dp_prev[end_frame])
    if not np.isfinite(best_objective):
        return None

    aligned_positions = [end_frame]
    current = end_frame
    for event_index in range(n_events - 1, 0, -1):
        current = int(parents[event_index, current])
        if current < 0:
            return None
        aligned_positions.append(current)
    aligned_positions.reverse()
    return best_objective, aligned_positions


def dante_align(
    score_matrix: np.ndarray,
    positions: np.ndarray | None = None,
    penalty_lambda: float = 0.0,
    *,
    candidate_top_k: int = 64,
    nms_radius: int = 1,
) -> dict[str, Any] | None:
    """Align ordered events to ordered semantic keyframes in O(E*F).

    FINAL-v2 behavior is intentionally aligned with the AIC2026 scoring rule:
    temporal distance itself is not rewarded or penalized; each event is judged
    by whether its submitted frame lands inside that event's short GT interval.
    Therefore the default gap penalty is ZERO. Only monotonic event order is a
    hard constraint.

    A temporally-diverse per-event candidate mask prevents a dense cluster of
    near-duplicate frames from consuming the whole candidate set. Robustly
    normalized scores are used for frame *selection* while raw semantic scores
    are returned for video ranking.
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

    normalized = _robust_event_normalize(scores)
    mask = _temporal_peak_mask(
        normalized,
        top_k=candidate_top_k,
        nms_radius=nms_radius,
    )
    selector = normalized.copy()
    selector[~mask] = -np.inf

    result = _run_dp(
        selector,
        positions_array,
        penalty_lambda=max(0.0, float(penalty_lambda)),
    )
    # If NMS happened to remove every feasible ordered path, fail open to all
    # frames rather than dropping a candidate video.
    if result is None:
        result = _run_dp(
            normalized,
            positions_array,
            penalty_lambda=max(0.0, float(penalty_lambda)),
        )
    if result is None:
        return None

    selection_objective, aligned_positions = result
    raw_event_scores = [float(scores[i, pos]) for i, pos in enumerate(aligned_positions)]
    normalized_event_scores = [float(normalized[i, pos]) for i, pos in enumerate(aligned_positions)]
    raw_score = float(sum(raw_event_scores))

    return {
        "score": raw_score,
        "score_mean": raw_score / n_events,
        "selection_objective": float(selection_objective),
        "selection_objective_mean": float(selection_objective) / n_events,
        "frame_positions": aligned_positions,
        "event_scores": raw_event_scores,
        "event_selection_scores": normalized_event_scores,
        "gap_penalty_lambda": max(0.0, float(penalty_lambda)),
        "candidate_top_k": int(candidate_top_k),
        "nms_radius": int(nms_radius),
    }
