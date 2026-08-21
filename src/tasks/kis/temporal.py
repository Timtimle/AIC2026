from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.tasks.trake.dante import dante_align


_WS_RE = re.compile(r"\s+")
_EXPLICIT_EVENT_RE = re.compile(
    r"(?is)(?:^|\s)(?:e|event|sự\s*kiện)\s*(\d{1,2})\s*[:.)-]\s*"
)

# High-precision transition boundaries.  Deliberately exclude bare ``next``
# because phrases such as ``next to`` are spatial, not temporal.  Bare
# ``bắt đầu``/``starts with`` are start-state cues and are not sufficient by
# themselves to route a query into temporal KIS.
_TRANSITION_RE = re.compile(
    r"(?is)(?:"
    r"\bphân\s+cảnh\s+tiếp\s+theo\b|"
    r"\bphân\s+cảnh\s+cuối\s+cùng\b|"
    r"\bbước\s+(?:đầu\s+tiên|tiếp\s+theo|cuối\s+cùng)\b|"
    r"\b(?:sau\s+đó|tiếp\s+theo|kế\s+tiếp|sau\s+cùng)\b|"
    r"\b(?:later|afterwards?|subsequently|finally)\b|"
    r"\bthen\b"
    r")"
)
_START_CUE_RE = re.compile(
    r"(?is)\b(?:phân\s+cảnh\s+bắt\s+đầu|công\s+đoạn\s+này\s+bắt\s+đầu|"
    r"đoạn\s+(?:clip|video)\s+(?:cần\s+tìm\s+)?bắt\s+đầu|"
    r"bắt\s+đầu\s+(?:bằng|với)|starts?\s+with|begins?\s+with|initially|first)\b"
)
_SEQUENTIAL_ADD_RE = re.compile(
    r"(?is)\b(?:lần\s+lượt|one\s+by\s+one|sequentially)\b.{0,80}"
    r"\b(?:đặt|thêm|add|place|put)\w*\b"
)
_TEMPORAL_INTENT_RE = re.compile(
    r"(?is)\b(?:suốt\s+đoạn\s+đường\s+còn\s+lại|đến\s+đích|"
    r"remains?\s+(?:in\s+)?(?:the\s+)?lead|until\s+the\s+finish|"
    r"throughout\s+the\s+rest)\b"
)


def _clean(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "").strip())


def _trim_stage(text: str) -> str:
    text = _clean(text)
    text = re.sub(r"^[,;:.\-–—]+\s*", "", text)
    # Keep lexical content but drop purely connective wrappers.
    text = re.sub(
        r"(?is)^(?:cho\s+thấy|là\s+việc|là|the\s+video\s+shows?|shows?)\s+",
        "",
        text,
    )
    return _clean(text)


def _explicit_blocks(text: str) -> list[str]:
    matches = list(_EXPLICIT_EVENT_RE.finditer(text))
    if not matches:
        return []
    blocks: list[str] = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = _trim_stage(text[start:end])
        if block:
            blocks.append(block)
    return blocks


def _transition_blocks(text: str) -> tuple[list[str], int]:
    matches = list(_TRANSITION_RE.finditer(text))
    if not matches:
        return [_trim_stage(text)] if _trim_stage(text) else [], 0

    pieces: list[str] = []
    cursor = 0
    for match in matches:
        before = _trim_stage(text[cursor:match.start()])
        if before:
            pieces.append(before)
        cursor = match.end()
    tail = _trim_stage(text[cursor:])
    if tail:
        pieces.append(tail)

    # Consecutive transition phrases can create tiny/noisy fragments.  Merge
    # fragments that do not contain enough lexical material into a neighbor.
    merged: list[str] = []
    for piece in pieces:
        token_count = len(re.findall(r"[\wÀ-ỹ]+", piece, flags=re.UNICODE))
        if token_count < 3 and merged:
            merged[-1] = _clean(f"{merged[-1]} {piece}")
        else:
            merged.append(piece)
    return merged, len(matches)


def _panna_cotta_like_blocks(text: str) -> list[str]:
    """Handle a common state-change form without hard-coding an object name.

    Pattern: an initial count/state is stated in one sentence, followed by a
    hand/person that *sequentially adds/places* more items.  This is a genuine
    temporal transition but may contain no word such as "sau đó".
    """
    if not _SEQUENTIAL_ADD_RE.search(text):
        return []
    sentences = [
        _trim_stage(part)
        for part in re.split(r"(?<=[.!?])\s+|\n+", text)
        if _trim_stage(part)
    ]
    if len(sentences) < 2:
        return []
    for i, sentence in enumerate(sentences[1:], start=1):
        if _SEQUENTIAL_ADD_RE.search(sentence):
            first = _clean(" ".join(sentences[:i]))
            second = _clean(sentence)
            return [first, second] if first and second else []
    return []


@dataclass(slots=True)
class TemporalStage:
    id: str
    text: str


@dataclass(slots=True)
class TemporalQueryPlan:
    is_temporal: bool
    confidence: float
    stages: list[TemporalStage] = field(default_factory=list)
    reason: str = ""
    explicit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_temporal": bool(self.is_temporal),
            "confidence": float(self.confidence),
            "reason": self.reason,
            "explicit": bool(self.explicit),
            "stage_count": len(self.stages),
            "stages": [{"id": s.id, "text": s.text} for s in self.stages],
        }


def analyze_temporal_kis(text: str, *, max_stages: int = 12) -> TemporalQueryPlan:
    """Conservatively detect KIS descriptions that require ordered evidence.

    The router intentionally favors precision over recall: a false-positive
    temporal branch can perturb a strong ordinary KIS ranking, while a missed
    temporal query simply falls back to the proven frame-centric baseline.
    """
    original = str(text or "").strip()
    cleaned = _clean(original)
    if not cleaned:
        return TemporalQueryPlan(False, 0.0, reason="empty")

    explicit = _explicit_blocks(original)
    if explicit:
        stages = explicit[: max(1, int(max_stages))]
        # Explicit E1..EN blocks are authoritative even for a single event, but
        # one event does not need temporal retrieval.
        routed = len(stages) >= 2
        return TemporalQueryPlan(
            routed,
            1.0 if routed else 0.25,
            [TemporalStage(f"E{i}", stage) for i, stage in enumerate(stages, start=1)],
            reason="explicit_event_blocks",
            explicit=True,
        )

    blocks, transition_count = _transition_blocks(original)
    if transition_count > 0 and len(blocks) >= 2:
        # Require meaningful material on both sides of transitions.
        stages = blocks[: max(1, int(max_stages))]
        confidence = min(0.99, 0.86 + 0.04 * min(3, transition_count))
        if _START_CUE_RE.search(original):
            confidence = min(0.99, confidence + 0.02)
        if _TEMPORAL_INTENT_RE.search(original):
            confidence = min(0.99, confidence + 0.03)
        return TemporalQueryPlan(
            True,
            confidence,
            [TemporalStage(f"E{i}", stage) for i, stage in enumerate(stages, start=1)],
            reason="ordered_transition_markers",
        )

    sequential = _panna_cotta_like_blocks(original)
    if len(sequential) >= 2:
        return TemporalQueryPlan(
            True,
            0.90,
            [TemporalStage(f"E{i}", stage) for i, stage in enumerate(sequential, start=1)],
            reason="sequential_state_change",
        )

    return TemporalQueryPlan(
        False,
        0.20 if _START_CUE_RE.search(original) else 0.05,
        [],
        reason="insufficient_ordered_evidence",
    )


def choose_scoring_plan(
    query_original: str,
    anchor_query: str,
    *,
    max_stages: int = 12,
) -> TemporalQueryPlan:
    """Route from the original query, but prefer English stage text if aligned.

    Vietnamese KIS is normally translated once before retrieval.  Reusing that
    already-produced English anchor avoids extra API calls and keeps temporal
    stage scoring in the same embedding language as the baseline.
    """
    original_plan = analyze_temporal_kis(query_original, max_stages=max_stages)
    if not original_plan.is_temporal:
        return original_plan

    anchor = _clean(anchor_query)
    if anchor and anchor != _clean(query_original):
        anchor_plan = analyze_temporal_kis(anchor, max_stages=max_stages)
        if anchor_plan.is_temporal and len(anchor_plan.stages) == len(original_plan.stages):
            anchor_plan.confidence = max(anchor_plan.confidence, original_plan.confidence)
            anchor_plan.reason = f"{original_plan.reason}+translated_anchor"
            return anchor_plan
    return original_plan


class TemporalKISRetriever:
    """Lightweight ordered-evidence branch over the existing SigLIP2 bank.

    No new index/model is loaded.  Stage texts are encoded as one batch, exact
    scores are computed against the existing 177k image bank, candidate videos
    are formed from per-stage top lists plus the ordinary KIS rescue list, and
    DANTE is reused only inside those candidate videos to verify chronology.
    """

    def __init__(self, siglip, metadata: list[dict[str, Any]]) -> None:
        self.siglip = siglip
        self.metadata = metadata
        self.video_rows: dict[str, np.ndarray] = {}
        temp: dict[str, list[int]] = {}
        for index, row in enumerate(metadata):
            video_id = str(row.get("video_id", "")).removesuffix(".mp4")
            if video_id:
                temp.setdefault(video_id, []).append(index)
        for video_id, indices in temp.items():
            # Metadata is canonical index order; keyframes of each video are
            # already chronological in the prepared AIC corpus.  Sorting by
            # integer keyframe id adds a safe guard for imported metadata.
            def sort_key(idx: int) -> tuple[int, int]:
                raw = str(metadata[idx].get("keyframe_id", ""))
                try:
                    return (int(raw), idx)
                except Exception:
                    return (10**9, idx)

            self.video_rows[video_id] = np.asarray(sorted(indices, key=sort_key), dtype=np.int64)

    @staticmethod
    def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError("stage score row must be one-dimensional")
        k = min(max(1, int(k)), values.size)
        if k >= values.size:
            return np.argsort(values)[::-1]
        part = np.argpartition(values, -k)[-k:]
        return part[np.argsort(values[part])[::-1]]

    @staticmethod
    def _rank_quality(rank: int | None) -> float:
        if rank is None or rank <= 0:
            return 0.0
        # Smooth rank signal: rank 1 ~= .59, rank 100 ~= .18, rank 1000 ~= .13.
        return 1.0 / (1.0 + math.log1p(float(rank)))

    def search(
        self,
        plan: TemporalQueryPlan,
        base_results: list[dict[str, Any]],
        *,
        stage_top_k: int = 1000,
        candidate_video_k: int = 120,
        global_rescue_videos: int = 40,
        frames_per_video: int = 3,
        dante_candidate_top_k: int = 64,
        dante_nms_radius: int = 1,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not plan.is_temporal or len(plan.stages) < 2:
            return [], {"routed": False, "plan": plan.to_dict()}

        stage_queries = [_clean(stage.text) for stage in plan.stages if _clean(stage.text)]
        if len(stage_queries) < 2:
            return [], {"routed": False, "plan": plan.to_dict(), "reason": "too_few_stage_queries"}

        score_matrix = np.asarray(self.siglip.score_texts(stage_queries), dtype=np.float32)
        if score_matrix.ndim != 2 or score_matrix.shape[0] != len(stage_queries):
            raise RuntimeError(f"Temporal KIS score matrix has invalid shape: {score_matrix.shape}")

        # Per-stage first frame rank for every video in the global top-k.
        stage_video_ranks: list[dict[str, int]] = []
        candidate_ids: set[str] = set()
        top_stage_frames: list[list[dict[str, Any]]] = []
        for event_index in range(score_matrix.shape[0]):
            order = self._top_indices(score_matrix[event_index], stage_top_k)
            ranks: dict[str, int] = {}
            debug_rows: list[dict[str, Any]] = []
            for frame_rank, idx_value in enumerate(order, start=1):
                idx = int(idx_value)
                row = self.metadata[idx]
                video_id = str(row.get("video_id", "")).removesuffix(".mp4")
                if video_id and video_id not in ranks:
                    ranks[video_id] = frame_rank
                    if len(debug_rows) < 8:
                        debug_rows.append(
                            {
                                "video_id": video_id,
                                "keyframe_id": row.get("keyframe_id"),
                                "frame_rank": frame_rank,
                                "score": float(score_matrix[event_index, idx]),
                            }
                        )
                if video_id:
                    candidate_ids.add(video_id)
            stage_video_ranks.append(ranks)
            top_stage_frames.append(debug_rows)

        # Ordinary whole-query results are a small rescue path.  This mirrors
        # retrieve->verify behavior from agentic retrieval systems without
        # loading any heavy verifier over the full corpus.
        base_video_rank: dict[str, int] = {}
        for rank, row in enumerate(base_results, start=1):
            video_id = str(row.get("video_id", "")).removesuffix(".mp4")
            if not video_id or video_id in base_video_rank:
                continue
            base_video_rank[video_id] = rank
            if len(base_video_rank) <= max(0, int(global_rescue_videos)):
                candidate_ids.add(video_id)

        n_events = len(stage_queries)
        preliminary: list[tuple[str, float, int, float, int | None]] = []
        for video_id in candidate_ids:
            ranks = [stage_ranks.get(video_id) for stage_ranks in stage_video_ranks]
            coverage = sum(rank is not None for rank in ranks)
            coverage_ratio = coverage / float(n_events)
            rank_quality = sum(self._rank_quality(rank) for rank in ranks) / float(n_events)
            global_rank = base_video_rank.get(video_id)
            global_quality = self._rank_quality(global_rank)
            prelim_score = 0.72 * coverage_ratio + 0.23 * rank_quality + 0.05 * global_quality
            preliminary.append((video_id, prelim_score, coverage, rank_quality, global_rank))

        preliminary.sort(key=lambda row: (row[1], row[2], row[3]), reverse=True)
        verify = preliminary[: max(1, int(candidate_video_k))]

        verified: list[dict[str, Any]] = []
        for video_id, prelim_score, coverage, rank_quality, global_rank in verify:
            rows = self.video_rows.get(video_id)
            if rows is None or rows.size < n_events:
                continue
            local_matrix = score_matrix[:, rows]
            alignment = dante_align(
                local_matrix,
                positions=np.arange(rows.size, dtype=np.float64),
                candidate_top_k=max(n_events, int(dante_candidate_top_k)),
                nms_radius=max(0, int(dante_nms_radius)),
            )
            if alignment is None:
                continue

            order_quality = float(alignment.get("selection_objective_mean", 0.0))
            coverage_ratio = coverage / float(n_events)
            global_quality = self._rank_quality(global_rank)
            # Absolute semantics enters indirectly through per-stage global
            # ranks; DANTE contributes chronology/local peak quality.  This
            # avoids comparing raw cosine scales across queries/events.
            temporal_score = (
                0.50 * coverage_ratio
                + 0.24 * rank_quality
                + 0.21 * order_quality
                + 0.05 * global_quality
            )
            aligned_local = [int(x) for x in alignment["frame_positions"]]
            aligned_global = [int(rows[pos]) for pos in aligned_local]
            verified.append(
                {
                    "video_id": video_id,
                    "score": temporal_score,
                    "coverage": coverage,
                    "coverage_ratio": coverage_ratio,
                    "rank_quality": rank_quality,
                    "order_quality": order_quality,
                    "global_rank": global_rank,
                    "preliminary_score": prelim_score,
                    "alignment": alignment,
                    "aligned_global_indices": aligned_global,
                }
            )

        verified.sort(
            key=lambda row: (
                float(row["score"]),
                int(row["coverage"]),
                float(row["order_quality"]),
                -int(row["global_rank"] or 10**9),
            ),
            reverse=True,
        )

        branch_rows: list[dict[str, Any]] = []
        per_video = max(1, int(frames_per_video))
        for video_rank, candidate in enumerate(verified, start=1):
            alignment = candidate["alignment"]
            aligned_indices = candidate["aligned_global_indices"]
            selection_scores = [float(x) for x in alignment.get("event_selection_scores", [])]
            raw_scores = [float(x) for x in alignment.get("event_scores", [])]
            choices = list(range(len(aligned_indices)))
            # First output is the strongest representative stage.  Additional
            # aligned stages hedge short KIS GT intervals while the existing
            # max-frames-per-video cap prevents one video from flooding Top100.
            choices.sort(
                key=lambda i: (
                    selection_scores[i] if i < len(selection_scores) else 0.0,
                    raw_scores[i] if i < len(raw_scores) else -1e9,
                ),
                reverse=True,
            )
            for event_index in choices[: min(per_video, len(choices))]:
                idx = aligned_indices[event_index]
                row = dict(self.metadata[idx])
                row.update(
                    index=idx,
                    score=float(candidate["score"]),
                    temporal_kis_score=float(candidate["score"]),
                    temporal_video_rank=video_rank,
                    temporal_event_id=plan.stages[event_index].id,
                    temporal_event_index=event_index,
                    temporal_event_score=(raw_scores[event_index] if event_index < len(raw_scores) else None),
                    temporal_event_selection_score=(
                        selection_scores[event_index] if event_index < len(selection_scores) else None
                    ),
                    temporal_coverage=int(candidate["coverage"]),
                    temporal_stage_count=n_events,
                )
                branch_rows.append(row)

        diagnostics = {
            "routed": True,
            "plan": plan.to_dict(),
            "stage_top_k": int(stage_top_k),
            "candidate_video_k": int(candidate_video_k),
            "verified_videos": len(verified),
            "branch_rows": len(branch_rows),
            "top_stage_frames": top_stage_frames,
            "top_videos": [
                {
                    "video_id": row["video_id"],
                    "score": float(row["score"]),
                    "coverage": int(row["coverage"]),
                    "stage_count": n_events,
                    "order_quality": float(row["order_quality"]),
                    "global_rank": row["global_rank"],
                    "aligned_keyframes": [self.metadata[idx].get("keyframe_id") for idx in row["aligned_global_indices"]],
                }
                for row in verified[:10]
            ],
        }
        return branch_rows, diagnostics


__all__ = [
    "TemporalStage",
    "TemporalQueryPlan",
    "TemporalKISRetriever",
    "analyze_temporal_kis",
    "choose_scoring_plan",
]
