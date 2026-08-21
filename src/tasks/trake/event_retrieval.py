from __future__ import annotations

from typing import Any

import numpy as np

from .config import TrakeConfig
from .multimodal import TrakeMultimodalEvidence
from .schemas import TrakeEvent


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(max(1, int(k)), scores.shape[0])
    if k == scores.shape[0]:
        return np.argsort(scores)[::-1]
    indices = np.argpartition(scores, -k)[-k:]
    return indices[np.argsort(scores[indices])[::-1]]


def _build_text_plan(
    events: list[TrakeEvent],
) -> tuple[list[str], list[dict[str, int]]]:
    texts: list[str] = []
    global_lookup: dict[str, int] = {}
    plans: list[dict[str, int]] = []

    for event in events:
        plan: dict[str, int] = {}
        for field_name in ("anchor", "visual", "focus"):
            text = getattr(event, field_name)
            key = text.casefold().strip()
            index = global_lookup.get(key)
            if index is None:
                index = len(texts)
                texts.append(text)
                global_lookup[key] = index
            plan[field_name] = index
        plans.append(plan)
    return texts, plans


class EventRetriever:
    def __init__(self, retrieval_engine, config: TrakeConfig):
        self.retrieval = retrieval_engine
        self.config = config
        self.multimodal = TrakeMultimodalEvidence(retrieval_engine, config)
        self.last_semantic_scores: np.ndarray | None = None
        self.last_global_query_scores: np.ndarray | None = None
        self.last_global_query: str | None = None

    def compute_score_matrix(
        self,
        events: list[TrakeEvent],
        *,
        global_query: str | None = None,
    ) -> np.ndarray:
        if not events:
            raise ValueError("events must not be empty")

        texts, plans = _build_text_plan(events)
        global_index: int | None = None
        normalized_global = " ".join(str(global_query or "").strip().split())
        if normalized_global:
            key = normalized_global.casefold()
            lookup = {text.casefold().strip(): i for i, text in enumerate(texts)}
            global_index = lookup.get(key)
            if global_index is None:
                global_index = len(texts)
                texts.append(normalized_global)

        # Batch all unique event rewrites *and* the optional full-query rescue
        # through one persistent SigLIP pass. The full-query row is retained for
        # global rescue, eliminating a second exhaustive corpus score pass.
        text_scores = self.retrieval.siglip.score_texts(texts)  # (unique_texts, frames)
        semantic_scores = np.empty((len(events), text_scores.shape[1]), dtype=np.float32)
        self.last_global_query = normalized_global or None
        self.last_global_query_scores = (
            np.asarray(text_scores[global_index], dtype=np.float32).copy()
            if global_index is not None
            else None
        )

        for event_index, plan in enumerate(plans):
            anchor = text_scores[plan["anchor"]]
            visual = text_scores[plan["visual"]]
            focus = text_scores[plan["focus"]]

            # Anchor-safe semantic fusion. Rewrites may add evidence but never
            # replace a stronger faithful anchor score.
            score = anchor.copy()
            score += self.config.event_visual_boost * np.maximum(0.0, visual - anchor)
            score += self.config.event_focus_boost * np.maximum(0.0, focus - anchor)
            semantic_scores[event_index] = score

        self.last_semantic_scores = semantic_scores.copy()
        return self.multimodal.augment(events, semantic_scores)

    def build_rankings(
        self,
        events: list[TrakeEvent],
        event_scores: np.ndarray,
    ) -> list[list[dict[str, Any]]]:
        metadata = self.retrieval.siglip.metadata
        rankings: list[list[dict[str, Any]]] = []

        for event_index, event in enumerate(events):
            indices = _top_indices(event_scores[event_index], self.config.event_top_k)
            ranking: list[dict[str, Any]] = []
            for index_value in indices:
                index = int(index_value)
                item = metadata[index].copy()
                final_score = float(event_scores[event_index, index])
                semantic_score = (
                    float(self.last_semantic_scores[event_index, index])
                    if self.last_semantic_scores is not None
                    else final_score
                )
                evidence = self.multimodal.evidence_for(event_index, index)
                item.update(
                    {
                        "index": index,
                        "fusion_score": final_score,
                        "semantic_score": semantic_score,
                        "multimodal_bonus": final_score - semantic_score,
                        "multimodal_evidence": evidence,
                        "final_score": final_score,
                    }
                )
                ranking.append(item)

            # Legacy object multiplicative rerank intentionally remains OFF.
            # Object evidence now enters through the conservative multimodal
            # rank-based rescue above and therefore also affects DANTE.
            rankings.append(ranking)

        return rankings
