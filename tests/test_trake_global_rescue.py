from types import SimpleNamespace

import numpy as np

from src.retrieval.dense_search import DenseSearchMatrix
from src.tasks.trake.global_rescue import _score_full_query, _top_unique_videos


class FakeSiglip:
    def __init__(self) -> None:
        self.metadata = [
            {"video_id": "V1", "keyframe_id": "001"},
            {"video_id": "V1", "keyframe_id": "002"},
            {"video_id": "V2", "keyframe_id": "001"},
            {"video_id": "V3", "keyframe_id": "001"},
        ]
        self.search_matrix = SimpleNamespace(top_indices=DenseSearchMatrix.top_indices)

    def score_texts(self, queries):
        assert queries == ["whole event query"]
        return np.asarray([[0.95, 0.94, 0.90, 0.80]], dtype=np.float32)


def test_global_rescue_uses_persistent_siglip_score_path() -> None:
    retrieval = SimpleNamespace(siglip=FakeSiglip())
    scores = _score_full_query(retrieval, "whole event query")
    assert np.allclose(scores, [0.95, 0.94, 0.90, 0.80])


def test_global_rescue_collects_best_distinct_videos_without_full_sort_contract() -> None:
    retrieval = SimpleNamespace(siglip=FakeSiglip())
    scores = np.asarray([0.95, 0.94, 0.90, 0.80], dtype=np.float32)
    rows = _top_unique_videos(retrieval, scores, top_k=2)
    assert [row["video_id"] for row in rows] == ["V1", "V2"]
    assert rows[0]["global_rescue_best_index"] == 0
    assert rows[1]["global_rescue_best_index"] == 2


def test_global_rescue_accepts_precomputed_event_batch_scores() -> None:
    class NoSecondPassSiglip(FakeSiglip):
        def score_texts(self, queries):
            raise AssertionError("global rescue must reuse event-batch scores")

    from src.tasks.trake.global_rescue import merge_global_siglip_rescue

    retrieval = SimpleNamespace(siglip=NoSecondPassSiglip())
    candidates, meta = merge_global_siglip_rescue(
        retrieval=retrieval,
        query="whole event query",
        candidates=[],
        precomputed_scores=np.asarray([0.95, 0.94, 0.90, 0.80], dtype=np.float32),
        n_events=3,
        rescue_k=2,
    )
    assert [row["video_id"] for row in candidates] == ["V1", "V2"]
    assert meta["score_source"] == "event_batch_reuse"
