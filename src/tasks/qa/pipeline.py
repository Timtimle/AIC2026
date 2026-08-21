from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np


class QAPipeline:
    """AIC2026 evidence-grounded Q&A pipeline.

    AIC2026 Q&A is not plain VQA: the task first identifies the event/video,
    then requires one frame inside the answer moment *and* a semantic answer.
    This implementation therefore follows a two-stage retrieval/localization
    path:

      1. event description -> high-recall candidate videos (reuse warm KIS)
      2. question -> question-aware frame localization *inside* those videos

    OCR/ASR evidence is re-ranked toward the candidate videos instead of being
    allowed to flood the panel with globally unrelated transcript hits. The
    optional VLM only sees the localized frames and returns both an answer and
    the best supporting frame for direct competition submission.
    """

    _WH_PREFIX = re.compile(
        r"^(what|which|who|whom|whose|where|when|why|how|"
        r"cai gi|gi|ai|o dau|khi nao|tai sao|bao nhieu)\b[\s,:-]*",
        flags=re.IGNORECASE,
    )

    def __init__(self, kis_pipeline) -> None:
        self.kis = kis_pipeline
        self.model = os.getenv("AIC_QA_MODEL", "gpt-4.1").strip() or "gpt-4.1"
        self.max_images = max(1, min(12, int(os.getenv("AIC_QA_MAX_IMAGES", "8"))))
        self.image_detail = os.getenv("AIC_QA_IMAGE_DETAIL", "high").strip().lower() or "high"
        if self.image_detail not in {"low", "high", "auto"}:
            self.image_detail = "high"
        self.max_candidate_videos = max(3, min(20, int(os.getenv("AIC_QA_VIDEO_K", "10"))))
        self.max_frames_per_video = max(2, min(20, int(os.getenv("AIC_QA_FRAMES_PER_VIDEO", "8"))))
        self.temporal_nms_radius = max(0, min(12, int(os.getenv("AIC_QA_TEMPORAL_NMS", "2"))))
        # Local text evidence is a cheap indexed lookup around already localized
        # visual peaks. It fixes answer strings (names/numbers/lower-thirds)
        # that cannot be found by lexical question->OCR matching alone.
        self.text_temporal_radius = max(0, min(12, int(os.getenv("AIC_QA_TEXT_TEMPORAL_RADIUS", "4"))))
        self.text_temporal_centers = max(1, min(24, int(os.getenv("AIC_QA_TEXT_TEMPORAL_CENTERS", "12"))))
        # Q&A needs a second, video-scoped text path because an answer can be
        # visible elsewhere in the already-correct candidate video (e.g. a
        # lower-third shown before the visually strongest interview frame).
        # This remains a pure SQLite lookup: no extra model/API call.
        self.text_context_videos = max(1, min(4, int(os.getenv("AIC_QA_TEXT_CONTEXT_VIDEOS", "2"))))
        self.text_context_salient = max(4, min(20, int(os.getenv("AIC_QA_TEXT_CONTEXT_SALIENT", "8"))))
        self.text_context_segments = max(4, min(16, int(os.getenv("AIC_QA_TEXT_CONTEXT_SEGMENTS", "8"))))
        self.text_context_chars = max(240, min(1200, int(os.getenv("AIC_QA_TEXT_CONTEXT_CHARS", "520"))))
        self.text_anchor_images = max(0, min(6, int(os.getenv("AIC_QA_TEXT_ANCHOR_IMAGES", "3"))))
        # Research-only evidence-conditioned video reranking.  The event-level
        # KIS candidate list remains the high-recall gate; when enabled, strong
        # question-aware evidence *inside those already-retrieved videos* may
        # reorder near-tied candidates.  It is intentionally off by default
        # until a larger local dev/holdout benchmark validates the trade-off.
        self.rerank_candidate_videos = os.getenv("AIC_QA_RERANK_CANDIDATE_VIDEOS", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self.rerank_candidate_alpha = max(0.0, min(0.70, float(os.getenv("AIC_QA_RERANK_ALPHA", "0.40"))))
        self.rerank_candidate_top_frames = max(1, min(8, int(os.getenv("AIC_QA_RERANK_TOP_FRAMES", "3"))))
        self._client = None
        self._video_indices: dict[str, np.ndarray] | None = None

    @staticmethod
    def _plain_text(value: Any) -> str:
        return " ".join(str(value or "").strip().split())

    @staticmethod
    def _vid(value: Any) -> str:
        text = str(value or "").strip()
        return text[:-4] if text.lower().endswith(".mp4") else text

    @staticmethod
    def _robust01(values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float32)
        if x.size == 0:
            return x
        if x.size < 8:
            lo, hi = float(x.min()), float(x.max())
        else:
            lo = float(np.quantile(x, 0.10))
            hi = float(np.quantile(x, 0.99))
        if not math.isfinite(lo) or not math.isfinite(hi) or hi - lo < 1e-7:
            return np.zeros_like(x, dtype=np.float32)
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32, copy=False)

    @classmethod
    def _question_focus(cls, question: str) -> str:
        value = cls._plain_text(question).rstrip("?.! ")
        value = cls._WH_PREFIX.sub("", value)
        value = re.sub(r"\b(is|are|was|were|does|do|did|the|a|an)\b", " ", value, flags=re.I)
        value = " ".join(value.split())
        return value or cls._plain_text(question)

    @staticmethod
    def _temporal_bias(question: str, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0,), dtype=np.float32)
        q = f" {question.casefold()} "
        rel = np.linspace(0.0, 1.0, n, dtype=np.float32)
        late = (
            " near the end ", " at the end ", " towards the end ", " toward the end ",
            " later ", " afterwards ", " afterward ", " finally ", " cuối ", " sau đó ",
            " về sau ", " cuối cùng ",
        )
        early = (
            " at the beginning ", " near the beginning ", " initially ", " first ",
            " ban đầu ", " lúc đầu ", " đầu tiên ",
        )
        if any(token in q for token in late):
            return 0.10 * rel
        if any(token in q for token in early):
            return 0.10 * (1.0 - rel)
        return np.zeros((n,), dtype=np.float32)

    def _ensure_video_indices(self) -> dict[str, np.ndarray]:
        if self._video_indices is not None:
            return self._video_indices
        siglip = getattr(self.kis, "siglip", None)
        metadata = getattr(siglip, "metadata", None)
        if not isinstance(metadata, list):
            self._video_indices = {}
            return self._video_indices
        tmp: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(metadata):
            if not isinstance(row, dict):
                continue
            vid = self._vid(row.get("video_id"))
            if vid:
                tmp[vid].append(i)
        self._video_indices = {
            vid: np.asarray(indices, dtype=np.int64) for vid, indices in tmp.items()
        }
        return self._video_indices

    def _candidate_videos(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_video: dict[str, dict[str, Any]] = {}
        for rank, row in enumerate(rows, start=1):
            vid = self._vid(row.get("video_id"))
            if not vid:
                continue
            rec = by_video.setdefault(
                vid,
                {"video_id": vid, "rrf": 0.0, "first_rank": rank, "hits": 0},
            )
            rec["rrf"] += 1.0 / (40.0 + rank)
            rec["first_rank"] = min(int(rec["first_rank"]), rank)
            rec["hits"] += 1
        values = list(by_video.values())
        values.sort(key=lambda r: (float(r["rrf"]), -int(r["first_rank"])), reverse=True)
        for i, rec in enumerate(values, start=1):
            rec["video_rank"] = i
        return values[: self.max_candidate_videos]

    @staticmethod
    def _rerank_videos_with_local_evidence(
        candidate_videos: list[dict[str, Any]],
        *,
        video_slices: dict[str, tuple[int, int]],
        local_scores: np.ndarray,
        alpha: float = 0.40,
        top_frames: int = 3,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Blend event-level video evidence with question-local frame evidence.

        This operates only on videos that already passed the event/KIS recall
        stage.  The secondary signal is the mean of a few strongest *pure local*
        question scores inside each video (before any candidate-rank prior), so
        it cannot create a new video candidate and does not form a circular
        self-reinforcing score.  The method is deliberately bounded and is used
        only by the opt-in research path until larger dev/holdout evaluation
        justifies enabling it in competition mode.
        """
        if len(candidate_videos) < 2 or not video_slices:
            return [dict(r) for r in candidate_videos], {"enabled": False, "reason": "insufficient_candidates"}

        a = max(0.0, min(0.70, float(alpha)))
        top_n = max(1, int(top_frames))
        if a <= 0.0:
            return [dict(r) for r in candidate_videos], {"enabled": False, "reason": "alpha_zero"}

        rrf = np.asarray([float(r.get("rrf", 0.0)) for r in candidate_videos], dtype=np.float32)
        if rrf.size and float(rrf.max() - rrf.min()) > 1e-12:
            rrf01 = (rrf - float(rrf.min())) / float(rrf.max() - rrf.min())
        else:
            rrf01 = np.ones_like(rrf, dtype=np.float32)

        rows: list[dict[str, Any]] = []
        for i, rec in enumerate(candidate_videos):
            item = dict(rec)
            vid = str(item.get("video_id") or "")
            start, end = video_slices.get(vid, (0, 0))
            segment = np.asarray(local_scores[start:end], dtype=np.float32) if end > start else np.zeros((0,), dtype=np.float32)
            if segment.size:
                n = min(top_n, int(segment.size))
                if n == int(segment.size):
                    strongest = segment
                else:
                    strongest = np.partition(segment, int(segment.size) - n)[-n:]
                local_evidence = float(np.mean(strongest))
            else:
                local_evidence = 0.0
            combined = (1.0 - a) * float(rrf01[i]) + a * local_evidence
            item["qa_original_video_rank"] = int(item.get("video_rank", i + 1))
            item["qa_event_rrf_normalized"] = float(rrf01[i])
            item["qa_local_video_evidence"] = local_evidence
            item["qa_video_rerank_score"] = float(combined)
            rows.append(item)

        rows.sort(
            key=lambda r: (
                float(r.get("qa_video_rerank_score", 0.0)),
                float(r.get("rrf", 0.0)),
                -int(r.get("qa_original_video_rank", 10**9)),
            ),
            reverse=True,
        )
        moved = 0
        for rank, item in enumerate(rows, start=1):
            if int(item.get("qa_original_video_rank", rank)) != rank:
                moved += 1
            item["video_rank"] = rank
            item["rank"] = rank

        return rows, {
            "enabled": True,
            "alpha": a,
            "top_frames": top_n,
            "moved_candidates": moved,
            "top_video": rows[0].get("video_id") if rows else None,
        }

    def _localize_frames(
        self,
        event_description: str,
        question: str,
        visual_rows: list[dict[str, Any]],
        *,
        top_k: int,
        search_mode: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        candidate_videos = self._candidate_videos(visual_rows)
        siglip = getattr(self.kis, "siglip", None)
        metadata = getattr(siglip, "metadata", None)
        features = getattr(siglip, "features", None)
        encode_texts = getattr(siglip, "encode_texts", None)
        video_indices = self._ensure_video_indices()

        if (
            siglip is None
            or not isinstance(metadata, list)
            or features is None
            or not callable(encode_texts)
            or not candidate_videos
            or not video_indices
        ):
            return visual_rows[:top_k], candidate_videos, {"localized": False, "reason": "siglip_localizer_unavailable"}

        selected_indices: list[int] = []
        video_slices: dict[str, tuple[int, int]] = {}
        for rec in candidate_videos:
            vid = str(rec["video_id"])
            idx = video_indices.get(vid)
            if idx is None or idx.size == 0:
                continue
            start = len(selected_indices)
            selected_indices.extend(int(x) for x in idx)
            video_slices[vid] = (start, len(selected_indices))

        if not selected_indices:
            return visual_rows[:top_k], candidate_videos, {"localized": False, "reason": "no_candidate_video_frames"}

        pool_idx = np.asarray(selected_indices, dtype=np.int64)
        pool_features = np.asarray(features[pool_idx], dtype=np.float32)

        question_focus = self._question_focus(question)
        queries: list[str] = []
        weights: list[float] = []
        for text, weight in (
            (question, 0.25),
            (f"{event_description}. {question}", 0.55),
            (question_focus, 0.20),
        ):
            text = self._plain_text(text)
            if not text:
                continue
            if text.casefold() in {q.casefold() for q in queries}:
                continue
            queries.append(text)
            weights.append(weight)
        total_w = sum(weights) or 1.0
        weights = [w / total_w for w in weights]

        qvecs = np.asarray(encode_texts(queries), dtype=np.float32)
        raw = qvecs @ pool_features.T
        local_score = np.zeros(pool_idx.shape[0], dtype=np.float32)
        for qi, weight in enumerate(weights):
            local_score += float(weight) * self._robust01(raw[qi])

        # Optional PE local evidence. AUTO never triggers a surprise 2.68GB model
        # download: it uses PE only if the text tower is already resident. DUAL/PE
        # explicitly request it and may load the cached model.
        pe_used = False
        pe = getattr(self.kis, "pe", None)
        pe_ready = bool(pe is not None and getattr(pe, "ready", False) and getattr(pe, "features", None) is not None)
        explicit_pe = str(search_mode or "auto").lower() in {"dual", "pe"}
        warm_pe = bool(pe is not None and getattr(pe, "model", None) is not None)
        if pe_ready and (explicit_pe or warm_pe):
            try:
                pe_vec = np.asarray(pe.encode_text(f"{event_description}. {question}"), dtype=np.float32)
                pe_pool = np.asarray(pe.features[pool_idx], dtype=np.float32)
                pe_score = self._robust01(pe_pool @ pe_vec)
                local_score = 0.80 * local_score + 0.20 * pe_score
                pe_used = True
            except Exception:
                pe_used = False

        # Event-description retrieval decides *which video*; question-aware local
        # similarity decides *which moment inside that video*. This mirrors the
        # competition's retrieve-then-answer structure and prevents a generic
        # question from jumping to an unrelated video.
        frame_prior: dict[int, float] = {}
        for rank, row in enumerate(visual_rows, start=1):
            try:
                idx = int(row.get("index"))
            except Exception:
                continue
            frame_prior[idx] = max(frame_prior.get(idx, 0.0), 1.0 / math.log2(rank + 2.0))

        video_rank = {str(r["video_id"]): int(r["video_rank"]) for r in candidate_videos}
        video_count = max(1, len(candidate_videos))
        final_scores = local_score.copy()

        for vid, (start, end) in video_slices.items():
            vr = video_rank.get(vid, video_count)
            prior = 1.0 - (vr - 1) / max(1, video_count)
            final_scores[start:end] = 0.82 * final_scores[start:end] + 0.18 * float(prior)
            final_scores[start:end] += self._temporal_bias(question, end - start)

        for pos, global_idx in enumerate(pool_idx):
            if int(global_idx) in frame_prior:
                final_scores[pos] += 0.06 * float(frame_prior[int(global_idx)])

        order = np.argsort(final_scores)[::-1]
        per_video: dict[str, int] = defaultdict(int)
        selected_temporal: dict[str, list[int]] = defaultdict(list)
        # Translate pool/global rows to each video's temporal ordinal once.
        temporal_ordinal: dict[int, int] = {}
        for vid, idx in video_indices.items():
            if vid not in video_slices:
                continue
            for ordinal, global_value in enumerate(idx):
                temporal_ordinal[int(global_value)] = int(ordinal)

        localized: list[dict[str, Any]] = []
        deferred: list[int] = []

        def append_position(pos: int, *, enforce_diversity: bool) -> bool:
            global_idx = int(pool_idx[pos])
            row = dict(metadata[global_idx])
            vid = self._vid(row.get("video_id"))
            if per_video[vid] >= self.max_frames_per_video:
                return False
            ordinal = temporal_ordinal.get(global_idx, -10_000)
            if enforce_diversity and self.temporal_nms_radius > 0:
                if any(abs(ordinal - previous) <= self.temporal_nms_radius for previous in selected_temporal[vid]):
                    return False
            row["video_id"] = vid
            row["index"] = global_idx
            row["qa_local_score"] = float(final_scores[pos])
            row["score"] = float(final_scores[pos])
            row["qa_temporal_ordinal"] = ordinal
            mods = ["visual", "qa_localize"]
            if pe_used:
                mods.append("pe_core")
            row["fusion_modalities"] = mods
            localized.append(row)
            per_video[vid] += 1
            selected_temporal[vid].append(ordinal)
            return True

        # First pass: temporally diverse semantic peaks.  This avoids spending
        # all visual evidence slots on near-duplicate keyframes from one instant.
        for pos_value in order:
            pos = int(pos_value)
            if not append_position(pos, enforce_diversity=True):
                deferred.append(pos)
            if len(localized) >= max(1, int(top_k)):
                break

        # Fail-open fill: if NMS leaves too few frames, add best remaining hits.
        if len(localized) < max(1, int(top_k)):
            selected_global = {int(row["index"]) for row in localized}
            for pos in deferred:
                if int(pool_idx[pos]) in selected_global:
                    continue
                if append_position(pos, enforce_diversity=False):
                    selected_global.add(int(pool_idx[pos]))
                if len(localized) >= max(1, int(top_k)):
                    break

        video_rerank_diag: dict[str, Any] = {"enabled": False}
        if self.rerank_candidate_videos:
            candidate_videos, video_rerank_diag = self._rerank_videos_with_local_evidence(
                candidate_videos,
                video_slices=video_slices,
                local_scores=local_score,
                alpha=self.rerank_candidate_alpha,
                top_frames=self.rerank_candidate_top_frames,
            )

        mapping = getattr(self.kis, "mapping", None)
        enrich_many = getattr(mapping, "enrich_many", None)
        if callable(enrich_many):
            try:
                localized = enrich_many(localized)
            except Exception:
                pass

        return localized or visual_rows[:top_k], candidate_videos, {
            "localized": True,
            "pool_frames": int(pool_idx.size),
            "candidate_videos": len(candidate_videos),
            "queries": queries,
            "pe_local_used": pe_used,
            "temporal_nms_radius": self.temporal_nms_radius,
            "candidate_video_rerank": video_rerank_diag,
        }

    def _collect_temporal_text_evidence(
        self,
        localized_rows: list[dict[str, Any]],
        *,
        candidate_videos: list[dict[str, Any]],
        text_top_k: int,
    ) -> list[dict[str, Any]]:
        """Read OCR/ASR attached to localized answer neighborhoods.

        Each localized visual peak contributes at most one compact evidence
        bundle.  The bundle keeps the primary frame identity but also carries
        a few OCR/ASR snippets from its immediate temporal neighbors.  This is
        important for lower-thirds, names and numbers that often appear one
        sampled keyframe before/after the visually strongest interview frame.

        The lookup is still a cheap SQLite B-tree read: no additional model,
        embedding or corpus-wide search is introduced, so KIS/TRAKE behavior
        and the expensive Q&A stages remain unchanged.
        """
        text_index = getattr(self.kis, "text_index", None)
        fetch_rows = getattr(text_index, "evidence_for_row_indices", None)
        if text_index is None or not getattr(text_index, "ready", False) or not callable(fetch_rows):
            return []
        if self.text_temporal_radius < 0 or not localized_rows:
            return []

        video_indices = self._ensure_video_indices()
        if not video_indices:
            return []

        preferred_rank = {str(r["video_id"]): int(r["video_rank"]) for r in candidate_videos}
        # Keep the full small window for every localized visual center.  v10
        # fetched only the first ``text_top_k * 4`` rows, which could silently
        # truncate later centers before their +/-4 neighbors were read.
        row_priority: dict[int, tuple[int, int, int]] = {}
        center_windows: dict[int, list[tuple[int, int]]] = {}
        center_info: dict[int, tuple[str, str, int]] = {}
        centers_used = 0
        for visual_rank, row in enumerate(localized_rows, start=1):
            if centers_used >= self.text_temporal_centers:
                break
            try:
                center = int(row.get("index"))
            except Exception:
                continue
            vid = self._vid(row.get("video_id"))
            indices = video_indices.get(vid)
            if indices is None or indices.size == 0:
                continue

            pos = int(np.searchsorted(indices, center))
            if pos >= int(indices.size) or int(indices[pos]) != center:
                continue
            centers_used += 1
            lo = max(0, pos - self.text_temporal_radius)
            hi = min(int(indices.size), pos + self.text_temporal_radius + 1)
            v_rank = preferred_rank.get(vid, 10_000)
            window: list[tuple[int, int]] = []
            for ordinal in range(lo, hi):
                idx = int(indices[ordinal])
                distance = abs(ordinal - pos)
                window.append((idx, distance))
                priority = (visual_rank, distance, v_rank)
                old = row_priority.get(idx)
                if old is None or priority < old:
                    row_priority[idx] = priority
            center_windows[visual_rank] = window
            center_info[visual_rank] = (vid, self._plain_text(row.get("keyframe_id")), int(v_rank))

        if not row_priority:
            return []

        ordered_indices = sorted(row_priority, key=lambda idx: row_priority[idx])
        local_budget = max(1, int(text_top_k))
        # Fetch the complete bounded neighborhood.  With defaults this is at
        # most 12 centers * 9 rows * 2 modalities ~= 216 records, which is tiny
        # compared with model inference and avoids the v10 center truncation.
        fetch_limit = max(local_budget * 4, len(ordered_indices) * 2 + 8, 24)
        try:
            raw = fetch_rows(ordered_indices, ["ocr", "asr"], limit=fetch_limit)
        except Exception:
            return []

        rows_by_index: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in raw:
            text = self._plain_text(row.get("text_evidence"))
            if not text:
                continue
            try:
                idx = int(row.get("index"))
            except Exception:
                continue
            rows_by_index[idx].append(row)

        if not rows_by_index:
            return []

        # One bundle per visual center preserves center diversity while making
        # the immediate +/-N context visible to the verifier.  We prefer OCR
        # before ASR at equal distance because visible lower-thirds are often
        # the most direct evidence, then keep ASR as complementary context.
        output: list[dict[str, Any]] = []
        seen_bundle_text: set[tuple[str, str]] = set()
        max_context_chars = max(240, min(1200, int(os.getenv("AIC_QA_TEMPORAL_CONTEXT_CHARS", "800"))))
        max_context_pieces = max(2, min(8, int(os.getenv("AIC_QA_TEMPORAL_CONTEXT_PIECES", "4"))))

        for visual_rank in sorted(center_windows):
            if len(output) >= local_budget:
                break
            vid, center_kid, v_rank = center_info[visual_rank]
            candidates: list[tuple[int, int, int, dict[str, Any]]] = []
            for idx, distance in center_windows[visual_rank]:
                for row in rows_by_index.get(idx, []):
                    source_vid = self._vid(row.get("video_id"))
                    source_kid = self._plain_text(row.get("keyframe_id"))
                    if not source_vid or source_vid != vid or not source_kid:
                        continue
                    modality = self._plain_text(row.get("text_modality")) or "text"
                    # OCR first at the same distance, then deterministic row idx.
                    modality_rank = 0 if modality == "ocr" else 1
                    candidates.append((int(distance), modality_rank, int(idx), row))
            if not candidates:
                continue
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))

            primary_distance, _, primary_index, primary = candidates[0]
            primary_modality = self._plain_text(primary.get("text_modality")) or "text"
            primary_kid = self._plain_text(primary.get("keyframe_id")) or center_kid

            pieces: list[str] = []
            support_ids: list[str] = []
            source_frames: list[dict[str, Any]] = []
            seen_piece_text: set[str] = set()
            used_chars = 0
            for distance, _, source_index, row in candidates:
                text = self._plain_text(row.get("text_evidence"))
                if not text or text.casefold() in seen_piece_text:
                    continue
                modality = self._plain_text(row.get("text_modality")) or "text"
                kid = self._plain_text(row.get("keyframe_id"))
                source_vid = self._vid(row.get("video_id"))
                label = f"{modality.upper()} KF{kid}"
                prefix = f"[{label}] "
                remaining = max_context_chars - used_chars
                if remaining <= len(prefix) + 16:
                    break
                clipped = text[: max(0, remaining - len(prefix))]
                piece = prefix + clipped
                pieces.append(piece)
                support_ids.append(kid)
                source_frames.append(
                    {
                        "index": int(source_index),
                        "video_id": source_vid,
                        "keyframe_id": kid,
                        "modality": modality,
                        "text_excerpt": clipped[:240],
                        "timestamp_seconds": row.get("text_timestamp_seconds"),
                        "start_sec": row.get("text_start_sec"),
                        "end_sec": row.get("text_end_sec"),
                        "temporal_distance": int(distance),
                    }
                )
                seen_piece_text.add(text.casefold())
                used_chars += len(piece) + 3
                if len(pieces) >= max_context_pieces or used_chars >= max_context_chars:
                    break

            if not pieces:
                continue
            bundled_text = " | ".join(pieces)
            bundle_key = (vid, bundled_text.casefold())
            if bundle_key in seen_bundle_text:
                continue
            seen_bundle_text.add(bundle_key)

            output.append(
                {
                    "modality": primary_modality,
                    "rank": len(output) + 1,
                    "query_source": "localized_temporal",
                    "video_id": vid,
                    "keyframe_id": primary_kid,
                    "index": int(primary_index),
                    "text": bundled_text,
                    "timestamp_seconds": primary.get("text_timestamp_seconds"),
                    "start_sec": primary.get("text_start_sec"),
                    "end_sec": primary.get("text_end_sec"),
                    "qa_local_visual_rank": int(visual_rank),
                    "qa_temporal_distance": int(primary_distance),
                    "qa_candidate_video_rank": int(v_rank),
                    "qa_center_keyframe_id": center_kid,
                    "qa_temporal_support_keyframes": support_ids,
                    "source_frames": source_frames,
                }
            )

        for rank, row in enumerate(output, start=1):
            row["rank"] = rank
        return output

    @staticmethod
    def _context_tokens(text: str) -> list[str]:
        # Unicode-aware lightweight tokenization.  It deliberately avoids a
        # language-specific NER model so this path remains fast and generic for
        # Vietnamese/English/mixed OCR and ASR.
        return [
            token for token in re.findall(r"[^\W_]+", str(text or "").casefold(), flags=re.UNICODE)
            if len(token) >= 2
        ]

    def _collect_candidate_video_context(
        self,
        event_description: str,
        question: str,
        localized_rows: list[dict[str, Any]],
        *,
        candidate_videos: list[dict[str, Any]],
        text_top_k: int,
    ) -> list[dict[str, Any]]:
        """Expose salient OCR/ASR from the *whole* candidate video.

        Temporal +/-N evidence is intentionally local.  Some answers are shown
        in a lower-third/title card well before or after the visually strongest
        answer frame, so a hard temporal radius can still miss them.  Once the
        event retrieval has already identified a small set of candidate videos,
        scanning their text rows is cheap and much safer than corpus-wide
        lexical search.

        Selection is generic rather than query-specific special-casing:
          * candidate-video rank keeps event grounding;
          * soft distance to localized visual peaks rewards nearby evidence but
            never hard-excludes far evidence;
          * candidate-pool IDF rewards informative/rare text and suppresses
            repeated watermarks/subtitles;
          * modest event/question token overlap helps when context is present;
          * temporal-stratified slots preserve coverage across the full video.

        No OCR, embedding, VLM or API inference is run here.
        """
        text_index = getattr(self.kis, "text_index", None)
        fetch_rows = getattr(text_index, "evidence_for_row_indices", None)
        if text_index is None or not getattr(text_index, "ready", False) or not callable(fetch_rows):
            return []

        video_indices = self._ensure_video_indices()
        if not video_indices or not candidate_videos:
            return []

        query_tokens = set(self._context_tokens(f"{event_description} {question}"))
        localized_by_video: dict[str, list[int]] = defaultdict(list)
        for row in localized_rows:
            vid = self._vid(row.get("video_id"))
            try:
                idx = int(row.get("index"))
            except Exception:
                continue
            if vid:
                localized_by_video[vid].append(idx)

        output: list[dict[str, Any]] = []
        max_bundles = max(1, min(6, int(text_top_k)))

        for candidate in candidate_videos[: self.text_context_videos]:
            if len(output) >= max_bundles:
                break
            vid = self._vid(candidate.get("video_id"))
            indices = video_indices.get(vid)
            if not vid or indices is None or indices.size == 0:
                continue

            # Fetch enough rows to retain OCR and ASR for every sampled
            # metadata row.  Existing idx_records_row makes this a bounded
            # B-tree lookup over only the candidate video, not a corpus scan.
            fetch_limit = max(64, int(indices.size) * 2 + 16)
            try:
                raw = fetch_rows((int(x) for x in indices), ["ocr", "asr"], limit=fetch_limit)
            except Exception:
                continue

            prepared: list[dict[str, Any]] = []
            exact_seen: set[tuple[str, str]] = set()
            token_df: defaultdict[str, int] = defaultdict(int)
            index_to_ordinal = {int(idx): pos for pos, idx in enumerate(indices)}

            for row in raw:
                text = self._plain_text(row.get("text_evidence"))
                if not text:
                    continue
                modality = self._plain_text(row.get("text_modality")) or "text"
                norm = " ".join(self._context_tokens(text))
                if not norm:
                    continue
                # Exact repeats (station bugs/watermarks) do not need multiple
                # slots, but keep the same string once per modality.
                exact_key = (modality, norm)
                if exact_key in exact_seen:
                    continue
                exact_seen.add(exact_key)
                try:
                    idx = int(row.get("index"))
                except Exception:
                    continue
                if idx not in index_to_ordinal:
                    continue
                tokens = set(norm.split())
                for token in tokens:
                    token_df[token] += 1
                prepared.append(
                    {
                        "row": row,
                        "text": text,
                        "modality": modality,
                        "index": idx,
                        "ordinal": index_to_ordinal[idx],
                        "tokens": tokens,
                    }
                )

            if not prepared:
                continue

            n_docs = max(1, len(prepared))
            query_weight = 0.0
            for token in query_tokens:
                df = token_df.get(token, 0)
                if df:
                    query_weight += math.log((n_docs + 2.0) / (df + 1.0)) + 1.0
            query_weight = max(1e-6, query_weight)

            center_ordinals: list[int] = []
            for idx in localized_by_video.get(vid, []):
                ordinal = index_to_ordinal.get(int(idx))
                if ordinal is not None:
                    center_ordinals.append(int(ordinal))

            for item in prepared:
                tokens = item["tokens"]
                idf_values = [
                    math.log((n_docs + 2.0) / (token_df.get(token, 0) + 1.0)) + 1.0
                    for token in tokens
                ]
                informativeness = sum(idf_values) / max(1, len(idf_values))
                overlap = sum(
                    math.log((n_docs + 2.0) / (token_df.get(token, 0) + 1.0)) + 1.0
                    for token in (tokens & query_tokens)
                ) / query_weight

                text = item["text"]
                letters = [ch for ch in text if ch.isalpha()]
                upper_ratio = sum(1 for ch in letters if ch.isupper()) / max(1, len(letters))
                token_count = len(self._context_tokens(text))
                # Medium-size strings tend to be signs/lower-thirds/concise ASR;
                # very long OCR dumps remain eligible but get less preference.
                length_score = min(1.0, token_count / 12.0) - max(0.0, token_count - 70.0) / 160.0
                if center_ordinals:
                    distance = min(abs(int(item["ordinal"]) - center) for center in center_ordinals)
                    proximity = 1.0 / (1.0 + distance / 16.0)
                else:
                    proximity = 0.0
                modality_bonus = 0.08 if item["modality"] == "ocr" else 0.04
                item["score"] = (
                    1.20 * informativeness
                    + 1.35 * overlap
                    + 0.30 * upper_ratio
                    + 0.22 * length_score
                    + 0.38 * proximity
                    + modality_bonus
                )

            # Hybrid selection: globally salient rows rescue answer-bearing
            # title/lower-third text, while temporal buckets prevent one scene
            # from monopolizing the context budget.
            selected: list[dict[str, Any]] = []
            selected_keys: set[tuple[int, str]] = set()
            for item in sorted(prepared, key=lambda x: float(x["score"]), reverse=True)[: self.text_context_salient]:
                key = (int(item["index"]), str(item["modality"]))
                if key not in selected_keys:
                    selected_keys.add(key)
                    selected.append(item)

            seg_count = min(self.text_context_segments, max(1, int(indices.size)))
            buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for item in prepared:
                segment = min(seg_count - 1, int(item["ordinal"]) * seg_count // max(1, int(indices.size)))
                buckets[segment].append(item)
            for segment in range(seg_count):
                bucket = buckets.get(segment) or []
                if not bucket:
                    continue
                item = max(bucket, key=lambda x: float(x["score"]))
                key = (int(item["index"]), str(item["modality"]))
                if key not in selected_keys:
                    selected_keys.add(key)
                    selected.append(item)

            # Most useful text first so answer-bearing OCR/ASR remains a
            # concise standalone evidence item instead of being buried inside
            # a large transcript bundle.  This is critical for VLM grounding:
            # each Txx now points to one exact keyframe/timestamp.
            selected.sort(key=lambda x: float(x["score"]), reverse=True)
            total_context_limit = max(2, min(8, int(text_top_k)))
            videos_considered = max(1, min(self.text_context_videos, len(candidate_videos)))
            per_video_limit = max(2, int(math.ceil(total_context_limit / videos_considered)))
            v_rank = int(candidate.get("video_rank", 10_000))
            emitted = 0
            for item in selected:
                if emitted >= per_video_limit or len(output) >= total_context_limit:
                    break
                row = item["row"]
                text = self._plain_text(item["text"])
                if not text:
                    continue
                kid = self._plain_text(row.get("keyframe_id"))
                output.append(
                    {
                        "modality": self._plain_text(item.get("modality")) or "text",
                        "rank": len(output) + 1,
                        "query_source": "candidate_video_context",
                        "video_id": vid,
                        "keyframe_id": kid,
                        "index": int(item["index"]),
                        "text": text[: self.text_context_chars],
                        "timestamp_seconds": row.get("text_timestamp_seconds"),
                        "start_sec": row.get("text_start_sec"),
                        "end_sec": row.get("text_end_sec"),
                        "qa_candidate_video_rank": v_rank,
                        "qa_context_score": float(item["score"]),
                        "qa_context_ordinal": int(item["ordinal"]),
                    }
                )
                emitted += 1

        for rank, row in enumerate(output, start=1):
            row["rank"] = rank
        return output

    def _augment_visual_with_text_anchors(
        self,
        localized_rows: list[dict[str, Any]],
        text_evidence: list[dict[str, Any]],
        *,
        top_k: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Promote a few text-bearing frames into the Q&A visual set.

        Text may come from a title card/lower-third far from the visual
        localizer's strongest frame, or from a neighboring frame bundled into
        temporal context. Supplying the exact source frame to the *existing*
        VLM call lets it verify both the answer and competition frame without
        another retrieval or model. Original visual leaders are preserved;
        anchors only replace a few low-ranked tail frames in Q&A.
        """
        limit = max(1, int(top_k))
        if self.text_anchor_images <= 0 or not localized_rows or not text_evidence:
            return localized_rows[:limit], 0
        siglip = getattr(self.kis, "siglip", None)
        metadata = getattr(siglip, "metadata", None)
        if not isinstance(metadata, list):
            return localized_rows[:limit], 0

        head_count = min(len(localized_rows), max(3, min(5, limit // 2)))
        preserved_head: set[tuple[str, str]] = {
            (self._vid(row.get("video_id")), self._plain_text(row.get("keyframe_id")))
            for row in localized_rows[:head_count]
        }
        localized_by_index: dict[int, dict[str, Any]] = {}
        for row in localized_rows:
            try:
                localized_by_index[int(row.get("index"))] = row
            except Exception:
                continue
        temporal_candidate_keys = set(preserved_head)
        context_candidate_keys = set(preserved_head)
        temporal_candidates: list[dict[str, Any]] = []
        context_candidates: list[dict[str, Any]] = []
        for evidence in text_evidence:
            query_source = self._plain_text(evidence.get("query_source"))
            if query_source == "localized_temporal":
                candidate_keys = temporal_candidate_keys
            elif query_source == "candidate_video_context":
                candidate_keys = context_candidate_keys
            else:
                continue
            sources = evidence.get("source_frames")
            if not isinstance(sources, list) or not sources:
                # Backward-compatible fallback for exact context rows created
                # before structured source provenance was added.
                sources = [evidence] if evidence.get("query_source") == "candidate_video_context" else []
            bundle_candidates: list[dict[str, Any]] = []
            for source in sources:
                if not isinstance(source, dict):
                    continue
                try:
                    idx = int(source.get("index"))
                except Exception:
                    continue
                if idx < 0 or idx >= len(metadata):
                    continue
                metadata_item = dict(metadata[idx])
                metadata_vid = self._vid(metadata_item.get("video_id"))
                metadata_kid = self._plain_text(metadata_item.get("keyframe_id"))
                source_vid = self._vid(source.get("video_id"))
                source_kid = self._plain_text(source.get("keyframe_id"))
                if not source_vid or not source_kid or not metadata_vid or not metadata_kid:
                    continue
                if source_vid != metadata_vid:
                    continue
                if source_kid != metadata_kid:
                    continue
                vid = metadata_vid
                kid = metadata_kid
                key = (vid, kid)
                if key in candidate_keys:
                    continue
                localized_item = localized_by_index.get(idx)
                if (
                    localized_item is not None
                    and self._vid(localized_item.get("video_id")) == vid
                    and self._plain_text(localized_item.get("keyframe_id")) == kid
                ):
                    item = dict(localized_item)
                else:
                    item = metadata_item
                try:
                    anchor_score = float(item.get("score", evidence.get("qa_context_score", 0.0)))
                except Exception:
                    anchor_score = 0.0
                source_text = self._plain_text(source.get("text_excerpt") or source.get("text"))
                source_token_count = min(24, len(self._context_tokens(source_text)))
                try:
                    temporal_distance = max(0, int(source.get("temporal_distance", 10_000)))
                except Exception:
                    temporal_distance = 10_000
                item.update(
                    index=idx,
                    video_id=vid,
                    keyframe_id=kid,
                    score=anchor_score,
                    qa_text_anchor=True,
                    qa_text_anchor_source=query_source,
                    qa_text_anchor_modality=self._plain_text(source.get("modality")) or "text",
                    qa_text_anchor_evidence_rank=evidence.get("rank"),
                    qa_text_anchor_source_token_count=source_token_count,
                    qa_text_anchor_temporal_distance=temporal_distance,
                )
                bundle_candidates.append(item)

            if not bundle_candidates:
                continue
            # One source per temporal bundle preserves center diversity. Prefer
            # exact OCR, then bounded information density versus distance; this
            # prevents a localized tail center from hiding a stronger neighbor.
            bundle_candidates.sort(
                key=lambda item: (
                    1 if item.get("qa_text_anchor_modality") == "ocr" else 0,
                    float(item.get("qa_text_anchor_source_token_count", 0))
                    / (
                        1.0
                        + 0.5 * float(item.get("qa_text_anchor_temporal_distance", 10_000))
                    ),
                    -int(item.get("qa_text_anchor_temporal_distance", 10_000)),
                ),
                reverse=True,
            )
            chosen = bundle_candidates[0]
            chosen_key = (
                self._vid(chosen.get("video_id")),
                self._plain_text(chosen.get("keyframe_id")),
            )
            candidate_keys.add(chosen_key)
            query_source = self._plain_text(chosen.get("qa_text_anchor_source"))
            if query_source == "localized_temporal":
                temporal_candidates.append(chosen)
            elif query_source == "candidate_video_context":
                context_candidates.append(chosen)

        anchor_limit = self.text_anchor_images
        anchors: list[dict[str, Any]] = []
        def select_temporal(slots: int) -> list[dict[str, Any]]:
            if slots <= 0 or not temporal_candidates:
                return []
            chosen = [temporal_candidates[0]]
            remaining = temporal_candidates[1:]
            remaining.sort(
                key=lambda item: (
                    float(item.get("qa_text_anchor_source_token_count", 0))
                    / (
                        1.0
                        + 0.25
                        * max(0, int(item.get("qa_text_anchor_temporal_distance", 0) or 0))
                    )
                    / math.sqrt(
                        max(
                            1,
                            int(item.get("qa_text_anchor_evidence_rank", 10_000) or 10_000),
                        )
                    ),
                    1 if item.get("qa_text_anchor_modality") == "ocr" else 0,
                    -int(item.get("qa_text_anchor_evidence_rank", 10_000) or 10_000),
                ),
                reverse=True,
            )
            chosen.extend(remaining[: max(0, slots - 1)])
            return chosen

        if temporal_candidates and context_candidates and anchor_limit >= 2:
            # Keep the existing whole-video rescue alive while adding temporal
            # provenance. One temporal slot follows localizer order; remaining
            # temporal capacity favors concise, information-bearing source text
            # with a bounded penalty for later parent peaks.
            temporal_slots = anchor_limit - 1
            anchors.extend(select_temporal(temporal_slots))
            selected_keys = {
                (self._vid(row.get("video_id")), self._plain_text(row.get("keyframe_id")))
                for row in anchors
            }
            context_anchor = next(
                (
                    row
                    for row in context_candidates
                    if (
                        self._vid(row.get("video_id")),
                        self._plain_text(row.get("keyframe_id")),
                    )
                    not in selected_keys
                ),
                None,
            )
            if context_anchor is not None:
                anchors.append(context_anchor)
        elif temporal_candidates:
            anchors.extend(select_temporal(anchor_limit))
        else:
            anchors.extend(context_candidates[:anchor_limit])

        if len(anchors) < anchor_limit:
            selected_keys = {
                (self._vid(row.get("video_id")), self._plain_text(row.get("keyframe_id")))
                for row in anchors
            }
            for item in temporal_candidates + context_candidates:
                key = (self._vid(item.get("video_id")), self._plain_text(item.get("keyframe_id")))
                if key in selected_keys:
                    continue
                selected_keys.add(key)
                anchors.append(item)
                if len(anchors) >= anchor_limit:
                    break

        if not anchors:
            return localized_rows[:limit], 0

        mapping = getattr(self.kis, "mapping", None)
        enrich_many = getattr(mapping, "enrich_many", None)
        if callable(enrich_many):
            try:
                anchors = enrich_many(anchors)
            except Exception:
                pass

        # Preserve the strongest visual evidence and insert exact text anchors
        # before the tail.  With the default 20 results / 8 VLM images, the
        # anchors become visible to the verifier without removing the top scene.
        combined = list(localized_rows[:head_count]) + anchors + list(localized_rows[head_count:])
        output: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for row in combined:
            key = (self._vid(row.get("video_id")), self._plain_text(row.get("keyframe_id")))
            if not key[0] or not key[1] or key in seen:
                continue
            seen.add(key)
            output.append(row)
            if len(output) >= limit:
                break
        return output, len(anchors)

    def _collect_text_evidence(
        self,
        event_description: str,
        question: str,
        *,
        candidate_videos: list[dict[str, Any]],
        localized_rows: list[dict[str, Any]],
        text_top_k: int,
    ) -> list[dict[str, Any]]:
        text_index = getattr(self.kis, "text_index", None)
        if text_index is None or not getattr(text_index, "ready", False):
            return []

        temporal_rows = self._collect_temporal_text_evidence(
            localized_rows,
            candidate_videos=candidate_videos,
            text_top_k=text_top_k,
        )
        context_rows = self._collect_candidate_video_context(
            event_description,
            question,
            localized_rows,
            candidate_videos=candidate_videos,
            text_top_k=text_top_k,
        )
        preferred_rank = {str(r["video_id"]): int(r["video_rank"]) for r in candidate_videos}
        query_plan: list[tuple[str, str]] = []
        for source, q in (("question", question), ("event", event_description)):
            q = self._plain_text(q)
            if q and q.casefold() not in {x[1].casefold() for x in query_plan}:
                query_plan.append((source, q))

        gathered: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        fetch_k = max(text_top_k * 4, 30)
        for modality in ("asr", "ocr"):
            if not text_index.has(modality):
                continue
            for source, query in query_plan:
                try:
                    rows = (
                        text_index.search_ocr(query, top_k=fetch_k)
                        if modality == "ocr"
                        else text_index.search(query, [modality], top_k=fetch_k)
                    )
                except Exception:
                    rows = []
                for rank, row in enumerate(rows, start=1):
                    vid = self._vid(row.get("video_id"))
                    kid = self._plain_text(row.get("keyframe_id"))
                    text = self._plain_text(row.get("text_evidence"))
                    key = (modality, vid, kid, text)
                    candidate = {
                        "modality": modality,
                        "rank": rank,
                        "query_source": source,
                        "video_id": vid,
                        "keyframe_id": kid,
                        "text": text,
                        "timestamp_seconds": row.get("text_timestamp_seconds"),
                        "start_sec": row.get("text_start_sec"),
                        "end_sec": row.get("text_end_sec"),
                    }
                    # Prefer transcript/OCR from videos already supported by the
                    # event description. Question hits are a secondary tie-breaker.
                    v_rank = preferred_rank.get(vid, 10_000)
                    candidate["qa_evidence_priority"] = (
                        0 if v_rank < 10_000 else 1,
                        v_rank,
                        0 if source == "question" else 1,
                        rank,
                    )
                    old = gathered.get(key)
                    if old is None or tuple(candidate["qa_evidence_priority"]) < tuple(old["qa_evidence_priority"]):
                        gathered[key] = candidate

        global_rows = list(gathered.values())
        global_rows.sort(key=lambda r: tuple(r["qa_evidence_priority"]))
        for row in global_rows:
            row.pop("qa_evidence_priority", None)

        # Temporal evidence gets a reserved budget, but the old global lexical
        # path remains intact and fills the rest. This prevents the fix from
        # degrading existing OCR/ASR question matches while exposing text that
        # only becomes relevant after visual localization.
        output: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        final_limit = max(1, int(text_top_k) * 2)
        for source_rows in (temporal_rows, context_rows, global_rows):
            for row in source_rows:
                key = (
                    self._plain_text(row.get("modality")),
                    self._vid(row.get("video_id")),
                    self._plain_text(row.get("keyframe_id")),
                    self._plain_text(row.get("text")),
                )
                if key in seen:
                    continue
                seen.add(key)
                output.append(row)
                if len(output) >= final_limit:
                    break
            if len(output) >= final_limit:
                break

        for i, row in enumerate(output, start=1):
            row["rank"] = i
        return output

    def collect_evidence(
        self,
        event_description: str,
        question: str | None = None,
        *,
        top_k: int = 20,
        search_mode: str = "auto",
        text_top_k: int = 10,
    ) -> dict[str, Any]:
        # Backward compatibility: an old caller may pass only one string. Real
        # AIC2026 use should provide both fields because the official task does.
        event_description = self._plain_text(event_description)
        question = self._plain_text(question if question is not None else event_description)
        if not event_description:
            raise ValueError("Event description is empty")
        if not question:
            raise ValueError("Question is empty")

        started = time.perf_counter()
        retrieval_top_k = min(100, max(int(top_k) * 4, 50))
        base = self.kis.search(
            event_description,
            top_k=retrieval_top_k,
            search_mode=search_mode,
            include_debug_rankings=False,
        )
        base_rows = list(base.get("results") or [])

        local_started = time.perf_counter()
        results, candidate_videos, local_diag = self._localize_frames(
            event_description,
            question,
            base_rows,
            top_k=max(1, int(top_k)),
            search_mode=search_mode,
        )
        local_seconds = time.perf_counter() - local_started

        text_started = time.perf_counter()
        text_evidence = self._collect_text_evidence(
            event_description,
            question,
            candidate_videos=candidate_videos,
            localized_rows=results,
            text_top_k=text_top_k,
        )
        results, text_anchor_count = self._augment_visual_with_text_anchors(
            results,
            text_evidence,
            top_k=max(1, int(top_k)),
        )
        text_seconds = time.perf_counter() - text_started

        timing = dict(base.get("timing_seconds") or {})
        timing["qa_localization"] = local_seconds
        timing["qa_text_evidence"] = text_seconds
        timing["qa_total"] = time.perf_counter() - started

        diagnostics = dict(base.get("diagnostics") or {})
        diagnostics["qa_localizer"] = local_diag
        diagnostics["qa_candidate_videos"] = candidate_videos
        diagnostics["qa_temporal_text_hits"] = sum(
            1 for row in text_evidence if row.get("query_source") == "localized_temporal"
        )
        diagnostics["qa_candidate_context_hits"] = sum(
            1 for row in text_evidence if row.get("query_source") == "candidate_video_context"
        )
        diagnostics["qa_text_anchor_frames"] = int(text_anchor_count)

        return {
            "task": "qa_evidence",
            "event_description": event_description,
            "question": question,
            "retrieval_query": event_description,
            "search_mode": search_mode,
            "results": results,
            "text_evidence": text_evidence,
            "candidate_videos": candidate_videos,
            "timing_seconds": timing,
            "diagnostics": diagnostics,
        }

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set; Q&A evidence search still works without it")
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError("OpenAI SDK missing. Install requirements.txt") from exc
        self._client = OpenAI()
        return self._client

    @staticmethod
    def _data_url(path: Path) -> str:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    @staticmethod
    def _extract_output_text(response: Any) -> str:
        text = getattr(response, "output_text", "") or ""
        if text:
            return str(text)
        parts: list[str] = []
        for item in getattr(response, "output", []) or []:
            for piece in getattr(item, "content", []) or []:
                value = getattr(piece, "text", None)
                if value:
                    parts.append(str(value))
        return "\n".join(parts)

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        raw = str(text or "").strip()
        try:
            value = json.loads(raw)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
        start, end = raw.find("{"), raw.rfind("}")
        if 0 <= start < end:
            try:
                value = json.loads(raw[start : end + 1])
                if isinstance(value, dict):
                    return value
            except Exception:
                pass
        return {
            "answer": raw or "Insufficient evidence.",
            "confidence": 0.0,
            "evidence": [],
            "best_image_id": None,
            "justification": "Model response was not structured JSON.",
        }

    def answer(
        self,
        event_description: str,
        question: str | None = None,
        *,
        candidates: list[dict[str, Any]],
        text_evidence: list[dict[str, Any]],
        image_resolver: Callable[[str, str], Path | None],
    ) -> dict[str, Any]:
        event_description = self._plain_text(event_description)
        question = self._plain_text(question if question is not None else event_description)
        if not event_description:
            raise ValueError("Event description is empty")
        if not question:
            raise ValueError("Question is empty")

        selected = []
        seen: set[tuple[str, str]] = set()
        for row in candidates:
            vid = self._vid(row.get("video_id"))
            kid = self._plain_text(row.get("keyframe_id"))
            if not vid or not kid or (vid, kid) in seen:
                continue
            path = image_resolver(vid, kid)
            if path is None or not path.exists():
                continue
            seen.add((vid, kid))
            selected.append((vid, kid, path, row))
            if len(selected) >= self.max_images:
                break

        image_map: dict[str, dict[str, Any]] = {}
        image_id_by_frame: dict[tuple[str, str], str] = {}
        image_labels = []
        for i, (vid, kid, _, row) in enumerate(selected, start=1):
            image_id = f"I{i:02d}"
            frame_id = row.get("frame_id")
            ts = row.get("timestamp_seconds")
            image_map[image_id] = {
                "video_id": vid,
                "keyframe_id": kid,
                "frame_id": frame_id,
                "timestamp_seconds": ts,
            }
            image_id_by_frame[(vid, kid)] = image_id
            image_labels.append(
                f"{image_id}={vid}/{kid} frame={frame_id if frame_id is not None else '?'} "
                f"t={float(ts):.2f}s" if isinstance(ts, (int, float)) else f"{image_id}={vid}/{kid} frame={frame_id if frame_id is not None else '?'}"
            )

        speech_lines = []
        source_metadata = getattr(getattr(self.kis, "siglip", None), "metadata", None)
        for i, row in enumerate(text_evidence[:24], start=1):
            text = self._plain_text(row.get("text"))
            if not text:
                continue
            ts = row.get("timestamp_seconds")
            when = f" t={float(ts):.2f}s" if isinstance(ts, (int, float)) else ""
            raw_sources = row.get("source_frames")
            structured_sources = isinstance(raw_sources, list) and bool(raw_sources)
            sources = raw_sources if structured_sources else [row]
            source_labels: list[str] = []
            for source in sources:
                if not isinstance(source, dict):
                    continue
                source_vid = self._vid(source.get("video_id"))
                source_kid = self._plain_text(source.get("keyframe_id"))
                if not source_vid or not source_kid:
                    continue
                if structured_sources:
                    try:
                        source_index = int(source.get("index"))
                    except Exception:
                        continue
                    if (
                        not isinstance(source_metadata, list)
                        or source_index < 0
                        or source_index >= len(source_metadata)
                    ):
                        continue
                    canonical = source_metadata[source_index]
                    if not isinstance(canonical, dict):
                        continue
                    if self._vid(canonical.get("video_id")) != source_vid:
                        continue
                    if self._plain_text(canonical.get("keyframe_id")) != source_kid:
                        continue
                modality = self._plain_text(source.get("modality")) or "text"
                label = f"{modality.upper()} {source_vid}/{source_kid}"
                if modality == "asr":
                    start_sec = source.get("start_sec")
                    end_sec = source.get("end_sec")
                    if isinstance(start_sec, (int, float)) and isinstance(end_sec, (int, float)):
                        label += f" span={float(start_sec):.2f}-{float(end_sec):.2f}s"
                image_id = image_id_by_frame.get((source_vid, source_kid))
                if image_id:
                    label += f"={image_id}"
                source_labels.append(label)
            source_note = f" sources=[{'; '.join(source_labels)}]" if source_labels else ""
            speech_lines.append(
                f"T{i:02d} [{row.get('modality','text')}] {row.get('video_id')}/{row.get('keyframe_id')}{when}{source_note}: {text}"
            )

        prompt = f"""
You are the final evidence verifier for the AIC2026 video Q&A task.

Event description used to retrieve the correct video:
{event_description}

Question to answer:
{question}

Localized visual candidates:
{chr(10).join(image_labels) if image_labels else '(none)'}

Retrieved OCR/ASR evidence:
{chr(10).join(speech_lines) if speech_lines else '(none)'}

Competition requirements:
- The submission needs the correct video, a frame inside the answer moment, and a semantically correct short answer.
- Use ONLY the supplied visual/OCR/ASR evidence.
- Select the image that most directly proves the answer, not merely a nearby scene.
- For bundled text, sources identify the exact OCR keyframe or an ASR segment's mapped keyframe. Select a mapped Ixx only when the image itself supports the answer; otherwise treat ASR start/end times as interval evidence.
- Do not invent a name, number, object, color, action, or text that is not supported.
- If evidence is insufficient/conflicting, say "Insufficient evidence." rather than guessing.
- Evidence IDs may only use supplied Ixx/Txx IDs.
- Answer with the MINIMAL answer span only: the entity/name, number, object, color, action, or short phrase that directly answers the question. Do not restate the question or wrap a short answer in a sentence.
- Omit filler such as "A/An/The", "It is", or "The answer is" unless it is genuinely part of a proper name/title.
- When visible OCR gives the answer text, preserve its spelling/diacritics exactly when legible instead of paraphrasing it.
- Keep the answer short enough for direct competition submission (<=100 characters whenever the supported answer permits).
- justification is a short visible evidence summary, not hidden reasoning.

Return JSON ONLY:
{{
  "answer": "minimal answer span",
  "confidence": 0.0,
  "best_image_id": "I01",
  "evidence": ["I01", "T02"],
  "justification": "brief evidence summary"
}}
Confidence is 0..1.
""".strip()

        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for i, (vid, kid, path, row) in enumerate(selected, start=1):
            image_id = f"I{i:02d}"
            content.append(
                {
                    "type": "input_text",
                    "text": f"Image {image_id}: {vid}/{kid}, frame={row.get('frame_id')}, t={row.get('timestamp_seconds')}",
                }
            )
            content.append(
                {
                    "type": "input_image",
                    "image_url": self._data_url(path),
                    "detail": self.image_detail,
                }
            )

        client = self._get_client()
        response = client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": content}],
        )
        parsed = self._parse_json(self._extract_output_text(response))
        try:
            confidence = float(parsed.get("confidence", 0.0))
        except Exception:
            confidence = 0.0
        parsed["confidence"] = max(0.0, min(1.0, confidence))
        evidence_ids = parsed.get("evidence")
        if not isinstance(evidence_ids, list):
            parsed["evidence"] = []

        best_id = self._plain_text(parsed.get("best_image_id"))
        if best_id not in image_map:
            best_id = next((str(x) for x in parsed.get("evidence", []) if str(x) in image_map), "")
        submission = None
        if best_id in image_map:
            submission = dict(image_map[best_id])
            submission["answer"] = self._plain_text(parsed.get("answer"))
            submission["evidence_id"] = best_id
        parsed["best_image_id"] = best_id or None
        parsed["submission"] = submission
        parsed.update(
            {
                "model": self.model,
                "visual_candidates_sent": len(selected),
                "text_evidence_sent": len(speech_lines),
            }
        )
        return parsed
