from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.kis.object_branch import ObjectRetrievalBranch
from src.tasks.kis.pe_backend import PECoreBackend
from src.tasks.kis.text_index import AuxiliaryTextIndex
from src.tasks.kis.text_utils import extract_ocr_search_text, normalize_search_text

from .schemas import TrakeEvent


@dataclass(slots=True)
class EventEvidence:
    modality: str
    rows: list[dict[str, Any]]
    weight: float
    query: str
    available: bool = True
    error: str | None = None


class TrakeMultimodalEvidence:
    """Evidence-gated multimodal rescue for TRAKE event retrieval.

    SigLIP2 remains the always-on base score. OCR / ASR / caption / object /
    PE-Core are sparse rescue signals. Their raw scores are never mixed with
    SigLIP cosine scores. Instead, branch ranks become bounded additive bonuses
    on the event score matrix. Missing or weak modalities never penalize a
    semantic candidate.
    """

    def __init__(self, retrieval_engine, config) -> None:
        self.retrieval = retrieval_engine
        self.config = config
        self.root = Path(self.retrieval.config.project_root).resolve()
        metadata = self.retrieval.siglip.metadata

        def shared_optional(attr: str, factory):
            existing = getattr(self.retrieval, attr, None)
            if existing is not None:
                return existing
            value = factory()
            setattr(self.retrieval, attr, value)
            return value

        self.text_index = shared_optional(
            "_aic_text_index",
            lambda: AuxiliaryTextIndex(
                self.root,
                self.config.text_index_path,
                metadata,
            ),
        )
        self.object_branch = shared_optional(
            "_aic_object_branch",
            lambda: ObjectRetrievalBranch(
                self.root,
                metadata,
                min_score=self.config.object_min_score,
                max_constraints=self.config.object_max_constraints,
            ),
        )
        self.pe_backend = shared_optional(
            "_aic_pe_core_backend",
            lambda: PECoreBackend(
                self.root,
                metadata,
                index_dir=self.config.pe_index_dir,
                model_name=self.config.pe_model_name,
                device=self.config.pe_device,
                chunk_size=self.retrieval.config.chunk_size,
            ),
        )

        self.last_event_evidence: list[dict[int, dict[str, Any]]] = []
        self.last_event_branches: list[list[dict[str, Any]]] = []
        self.last_status: dict[str, Any] = {}
        self._runtime_disabled: set[str] = set()
        self._prefetched_pe_rows: dict[str, tuple[str, list[dict[str, Any]]]] = {}

    def status(self) -> dict[str, Any]:
        status = {
            "enabled": bool(self.config.use_multimodal_evidence),
            "ocr": bool(self.config.use_ocr and self.text_index.has("ocr") and "ocr" not in self._runtime_disabled),
            "asr": bool(self.config.use_asr and self.text_index.has("asr") and "asr" not in self._runtime_disabled),
            "caption": bool(self.config.use_caption and self.text_index.has("caption") and "caption" not in self._runtime_disabled),
            "object": bool(self.config.use_object and self.object_branch.ready and "object" not in self._runtime_disabled),
            "pe_core": bool(self.config.use_pe_core and self.pe_backend.ready and "pe_core" not in self._runtime_disabled),
            "text_index_schema": int(getattr(self.text_index, "schema_version", 0) or 0),
            "text_modalities": sorted(getattr(self.text_index, "modalities", set())),
            "pe_error": self.pe_backend.error,
        }
        self.last_status = status
        return status

    @staticmethod
    def _object_query(event: TrakeEvent) -> str:
        pieces: list[str] = []
        for obj in event.objects:
            label = str(obj.get("label") or "").strip()
            if not label:
                continue
            count = obj.get("count")
            if count is not None:
                pieces.append(f"{int(count)} {label}")
            else:
                pieces.append(label)
        return " ".join(pieces) if pieces else f"{event.anchor} {event.focus}"

    def _ocr_query(self, event: TrakeEvent) -> str:
        literal = str(getattr(event, "ocr_text", "") or "").strip()
        if literal:
            return literal
        return extract_ocr_search_text(event.anchor, event.visual)

    @staticmethod
    def _text_exact(query: str, row: dict[str, Any]) -> bool:
        query_norm = normalize_search_text(query)
        evidence_norm = normalize_search_text(
            row.get("text_norm") or row.get("text_evidence") or ""
        )
        return bool(query_norm and query_norm in evidence_norm)

    def _collect_event(self, event: TrakeEvent) -> list[EventEvidence]:
        output: list[EventEvidence] = []
        modalities = {str(value).lower() for value in event.modalities}

        if self.config.use_ocr and self.text_index.has("ocr") and "ocr" in modalities:
            query = self._ocr_query(event)
            if query:
                try:
                    rows = self.text_index.search_ocr(query, top_k=self.config.ocr_top_k)
                    output.append(EventEvidence("ocr", rows, self.config.ocr_weight, query))
                except Exception as exc:
                    self._runtime_disabled.add("ocr")
                    output.append(EventEvidence("ocr", [], 0.0, query, error=str(exc)))

        if self.config.use_asr and self.text_index.has("asr") and "asr" in modalities:
            query = str(getattr(event, "asr_text", "") or event.anchor).strip()
            if query:
                try:
                    rows = self.text_index.search(query, ["asr"], top_k=self.config.asr_top_k)
                    output.append(EventEvidence("asr", rows, self.config.asr_weight, query))
                except Exception as exc:
                    self._runtime_disabled.add("asr")
                    output.append(EventEvidence("asr", [], 0.0, query, error=str(exc)))

        # Offline captions are cheap and can rescue visually describable events.
        # They are intentionally low weight because caption quality varies.
        if self.config.use_caption and self.text_index.has("caption"):
            query = event.visual or event.anchor
            try:
                rows = self.text_index.search(query, ["caption"], top_k=self.config.caption_top_k)
                output.append(EventEvidence("caption", rows, self.config.caption_weight, query))
            except Exception as exc:
                self._runtime_disabled.add("caption")
                output.append(EventEvidence("caption", [], 0.0, query, error=str(exc)))

        if self.config.use_object and self.object_branch.ready and (
            "object" in modalities or bool(event.objects)
        ):
            query = self._object_query(event)
            try:
                rows, constraints = self.object_branch.search(query, top_k=self.config.object_top_k)
                for row in rows:
                    row["object_constraints"] = [item.to_dict() for item in constraints]
                output.append(EventEvidence("object", rows, self.config.object_weight, query))
            except Exception as exc:
                self._runtime_disabled.add("object")
                output.append(EventEvidence("object", [], 0.0, query, error=str(exc)))

        if self.config.use_pe_core and self.pe_backend.ready:
            query = event.focus or event.visual or event.anchor
            prefetched = self._prefetched_pe_rows.get(str(event.event_id))
            if prefetched is not None and prefetched[0] == query:
                output.append(EventEvidence("pe_core", prefetched[1], self.config.pe_weight, query))
            else:
                try:
                    rows = self.pe_backend.search(query, top_k=self.config.pe_top_k)
                    output.append(EventEvidence("pe_core", rows, self.config.pe_weight, query))
                except Exception as exc:
                    self._runtime_disabled.add("pe_core")
                    output.append(EventEvidence("pe_core", [], 0.0, query, error=str(exc)))

        return output

    def _prefetch_pe(self, events: list[TrakeEvent]) -> None:
        """Batch PE retrieval for all TRAKE events without changing scoring.

        The prefetch is fail-open: if batching is unavailable or fails, the
        normal per-event search path remains active.
        """
        self._prefetched_pe_rows = {}
        if (
            not getattr(self.config, "use_pe_core", False)
            or "pe_core" in self._runtime_disabled
            or not getattr(self.pe_backend, "ready", False)
            or not events
        ):
            return
        search_many = getattr(self.pe_backend, "search_many", None)
        if not callable(search_many):
            return
        queries = [event.focus or event.visual or event.anchor for event in events]
        try:
            rows_by_event = search_many(queries, top_k=self.config.pe_top_k)
        except Exception:
            # Do not disable PE here: the legacy per-event path may still work.
            return
        if len(rows_by_event) != len(events):
            return
        for event, query, rows in zip(events, queries, rows_by_event):
            self._prefetched_pe_rows[str(event.event_id)] = (query, rows)

    def _quality(self, branch: EventEvidence, row: dict[str, Any]) -> tuple[float, bool]:
        modality = branch.modality
        exact = False
        if modality == "ocr":
            exact = bool(row.get("text_match_exact")) or self._text_exact(branch.query, row)
            coverage = float(row.get("text_token_coverage", 0.0) or 0.0)
            adaptive = float(row.get("text_adaptive_coverage", 0.0) or 0.0)
            strong = max(coverage, adaptive)
            if exact:
                return 1.75, True
            if strong >= 0.90:
                return 1.35, False
            if strong >= 0.65:
                return 1.05, False
            return 0.75, False

        if modality == "asr":
            exact = self._text_exact(branch.query, row)
            return (1.45 if exact else 1.0), exact

        if modality == "object":
            score = max(0.0, min(1.0, float(row.get("object_score", row.get("cosine_score", 0.0)) or 0.0)))
            return 0.60 + 0.40 * score, False

        return 1.0, False

    def augment(
        self,
        events: list[TrakeEvent],
        semantic_scores: np.ndarray,
    ) -> np.ndarray:
        if not self.config.use_multimodal_evidence:
            self.last_event_evidence = [{} for _ in events]
            self.last_event_branches = [[] for _ in events]
            self.status()
            return semantic_scores.copy()

        output = semantic_scores.copy()
        all_event_evidence: list[dict[int, dict[str, Any]]] = []
        all_branch_debug: list[list[dict[str, Any]]] = []

        self._prefetch_pe(events)
        for event_index, event in enumerate(events):
            branches = self._collect_event(event)
            evidence_by_frame: dict[int, dict[str, Any]] = {}
            branch_debug: list[dict[str, Any]] = []

            for branch in branches:
                branch_debug.append(
                    {
                        "modality": branch.modality,
                        "query": branch.query,
                        "weight": float(branch.weight),
                        "hits": len(branch.rows),
                        "error": branch.error,
                    }
                )
                if not branch.rows or branch.weight <= 0:
                    continue

                for rank, row in enumerate(branch.rows, start=1):
                    try:
                        index = int(row["index"])
                    except Exception:
                        continue
                    if index < 0 or index >= output.shape[1]:
                        continue

                    quality, exact = self._quality(branch, row)
                    rank_factor = 1.0 / math.log2(rank + 1.0)
                    contribution = float(branch.weight) * quality * rank_factor

                    frame = evidence_by_frame.setdefault(
                        index,
                        {
                            "contributions": {},
                            "rows": {},
                            "exact_text": False,
                        },
                    )
                    frame["contributions"][branch.modality] = max(
                        contribution,
                        float(frame["contributions"].get(branch.modality, 0.0)),
                    )
                    frame["rows"][branch.modality] = {
                        "rank": rank,
                        "query": branch.query,
                        "evidence": row.get("text_evidence"),
                        "score": row.get("object_score", row.get("pe_score", row.get("cosine_score"))),
                        "exact": exact,
                    }
                    frame["exact_text"] = bool(frame["exact_text"] or exact)

            if evidence_by_frame:
                base = semantic_scores[event_index]
                p90 = float(np.percentile(base, 90.0))
                p995 = float(np.percentile(base, 99.5))
                semantic_scale = max(
                    float(self.config.multimodal_min_scale),
                    p995 - p90,
                    0.50 * float(np.std(base)),
                )

                # Exact OCR/ASR evidence must be able to enter the event top-K
                # shortlist even when visual similarity is weak. This is a floor,
                # not a hard filter or raw-score replacement.
                k = min(max(1, int(self.config.event_top_k)), base.shape[0])
                shortlist_threshold = float(np.partition(base, -k)[-k])

                for index, frame in evidence_by_frame.items():
                    contributions = frame["contributions"]
                    combined = float(sum(contributions.values()))
                    if len(contributions) >= 2:
                        combined *= 1.0 + min(
                            0.30,
                            float(self.config.multimodal_agreement_bonus)
                            * (len(contributions) - 1),
                        )
                    bounded = min(float(self.config.multimodal_boost_cap), combined)
                    bonus = (
                        semantic_scale
                        * float(self.config.multimodal_boost_strength)
                        * bounded
                    )
                    output[event_index, index] = float(base[index]) + float(bonus)

                    if frame["exact_text"]:
                        rescue = shortlist_threshold + (
                            semantic_scale
                            * float(self.config.exact_text_rescue_margin)
                            * min(1.0, bounded)
                        )
                        output[event_index, index] = max(
                            float(output[event_index, index]),
                            float(rescue),
                        )

                    frame["combined_evidence"] = combined
                    frame["multimodal_bonus"] = float(
                        output[event_index, index] - base[index]
                    )

            all_event_evidence.append(evidence_by_frame)
            all_branch_debug.append(branch_debug)

        self.last_event_evidence = all_event_evidence
        self.last_event_branches = all_branch_debug
        self.status()
        return output

    def evidence_for(self, event_index: int, frame_index: int) -> dict[str, Any]:
        if event_index < 0 or event_index >= len(self.last_event_evidence):
            return {}
        return dict(self.last_event_evidence[event_index].get(int(frame_index), {}))
