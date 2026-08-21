from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.retrieval.dense_search import DenseSearchMatrix
from src.tasks.kis.pe_backend import PECoreBackend
from src.tasks.trake.event_retrieval import EventRetriever
from src.tasks.trake.schemas import TrakeEvent


def test_pe_search_many_matches_individual_exact_topk() -> None:
    features = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.8, 0.6, 0.0],
        ],
        dtype=np.float32,
    )
    features /= np.linalg.norm(features, axis=1, keepdims=True)

    backend = object.__new__(PECoreBackend)
    backend.ready = True
    backend.features = features
    backend.search_matrix = DenseSearchMatrix(features, backend="ram", name="test-pe")
    backend.metadata = [
        {"video_id": "V", "keyframe_id": f"{i:03d}"} for i in range(len(features))
    ]

    query_vectors = {
        "x": np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        "y": np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
    }
    backend.encode_texts = lambda queries: np.stack([query_vectors[q] for q in queries])

    batched = backend.search_many(["x", "y"], top_k=3)
    for query, batch_rows in zip(["x", "y"], batched):
        indices, values = backend.search_matrix.topk(query_vectors[query], 3)
        expected = [(int(i), float(v)) for i, v in zip(indices[0], values[0])]
        actual = [(int(row["index"]), float(row["pe_score"])) for row in batch_rows]
        assert [i for i, _ in actual] == [i for i, _ in expected]
        assert np.allclose([v for _, v in actual], [v for _, v in expected])


def test_event_retriever_batches_full_query_with_event_texts() -> None:
    calls: list[list[str]] = []

    class FakeSiglip:
        def score_texts(self, texts):
            calls.append(list(texts))
            rows = []
            for i, _ in enumerate(texts):
                rows.append(np.asarray([0.1 + i, 0.2 + i, 0.3 + i], dtype=np.float32))
            return np.stack(rows)

    retriever = object.__new__(EventRetriever)
    retriever.retrieval = SimpleNamespace(siglip=FakeSiglip())
    retriever.config = SimpleNamespace(event_visual_boost=0.25, event_focus_boost=0.15)
    retriever.multimodal = SimpleNamespace(augment=lambda events, scores: scores.copy())
    retriever.last_semantic_scores = None
    retriever.last_global_query_scores = None
    retriever.last_global_query = None

    events = [
        TrakeEvent("E1", "slice salmon", "salmon sliced", "slicing"),
        TrakeEvent("E2", "fry salmon", "salmon in pan", "frying"),
    ]
    matrix = retriever.compute_score_matrix(events, global_query="full sequence query")

    assert matrix.shape == (2, 3)
    assert len(calls) == 1
    assert "full sequence query" in calls[0]
    global_index = calls[0].index("full sequence query")
    expected = np.asarray([0.1 + global_index, 0.2 + global_index, 0.3 + global_index], dtype=np.float32)
    assert np.allclose(retriever.last_global_query_scores, expected)
    assert retriever.last_global_query == "full sequence query"
