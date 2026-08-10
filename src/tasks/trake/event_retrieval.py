from __future__ import annotations

from typing import Any

import numpy as np

from .config import TrakeConfig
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

    def compute_score_matrix(self, events: list[TrakeEvent]) -> np.ndarray:
        if not events:
            raise ValueError("events must not be empty")

        texts, plans = _build_text_plan(events)
        query_vectors = self.retrieval.siglip.encode_texts(texts)
        features = self.retrieval.siglip.features
        chunk_size = self.retrieval.config.chunk_size

        event_scores = np.empty((len(events), features.shape[0]), dtype=np.float32)

        for start in range(0, features.shape[0], chunk_size):
            end = min(start + chunk_size, features.shape[0])
            block = np.asarray(features[start:end], dtype=np.float32)
            branch_scores = block @ query_vectors.T

            for event_index, plan in enumerate(plans):
                anchor = branch_scores[:, plan["anchor"]]
                visual = branch_scores[:, plan["visual"]]
                focus = branch_scores[:, plan["focus"]]

                # Anchor-safe fusion: rewrites may add evidence but never replace
                # a stronger event anchor score.
                score = anchor.copy()
                score += self.config.event_visual_boost * np.maximum(
                    0.0, visual - anchor
                )
                score += self.config.event_focus_boost * np.maximum(
                    0.0, focus - anchor
                )
                event_scores[event_index, start:end] = score

        return event_scores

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
                score = float(event_scores[event_index, index])
                item.update(
                    {
                        "index": index,
                        "fusion_score": score,
                        "semantic_score": score,
                        "final_score": score,
                    }
                )
                ranking.append(item)

            if (
                self.config.use_object_shortlist
                and self.retrieval.objects.ready
                and event.objects
            ):
                plan = self.retrieval.objects.build_query_plan(event.objects)
                if plan:
                    ranking = self.retrieval.objects.rerank(ranking, plan)

            rankings.append(ranking)

        return rankings
