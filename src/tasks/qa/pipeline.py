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
        }

    def _collect_text_evidence(
        self,
        event_description: str,
        question: str,
        *,
        candidate_videos: list[dict[str, Any]],
        text_top_k: int,
    ) -> list[dict[str, Any]]:
        text_index = getattr(self.kis, "text_index", None)
        if text_index is None or not getattr(text_index, "ready", False):
            return []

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

        output = list(gathered.values())
        output.sort(key=lambda r: tuple(r["qa_evidence_priority"]))
        for i, row in enumerate(output, start=1):
            row["rank"] = i
            row.pop("qa_evidence_priority", None)
        return output[: max(1, int(text_top_k) * 2)]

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
            text_top_k=text_top_k,
        )
        text_seconds = time.perf_counter() - text_started

        timing = dict(base.get("timing_seconds") or {})
        timing["qa_localization"] = local_seconds
        timing["qa_text_evidence"] = text_seconds
        timing["qa_total"] = time.perf_counter() - started

        diagnostics = dict(base.get("diagnostics") or {})
        diagnostics["qa_localizer"] = local_diag
        diagnostics["qa_candidate_videos"] = candidate_videos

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

        speech_lines = []
        for i, row in enumerate(text_evidence[:24], start=1):
            text = self._plain_text(row.get("text"))
            if not text:
                continue
            ts = row.get("timestamp_seconds")
            when = f" t={float(ts):.2f}s" if isinstance(ts, (int, float)) else ""
            speech_lines.append(
                f"T{i:02d} [{row.get('modality','text')}] {row.get('video_id')}/{row.get('keyframe_id')}{when}: {text}"
            )

        image_map: dict[str, dict[str, Any]] = {}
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
            image_labels.append(
                f"{image_id}={vid}/{kid} frame={frame_id if frame_id is not None else '?'} "
                f"t={float(ts):.2f}s" if isinstance(ts, (int, float)) else f"{image_id}={vid}/{kid} frame={frame_id if frame_id is not None else '?'}"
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
- Do not invent a name, number, object, color, action, or text that is not supported.
- If evidence is insufficient/conflicting, say "Insufficient evidence." rather than guessing.
- Evidence IDs may only use supplied Ixx/Txx IDs.
- Keep the answer short enough for direct competition submission.
- justification is a short visible evidence summary, not hidden reasoning.

Return JSON ONLY:
{{
  "answer": "short direct answer",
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
