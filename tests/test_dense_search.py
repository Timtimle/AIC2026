from __future__ import annotations

import numpy as np

from src.retrieval.dense_search import DenseSearchMatrix


def _normalized(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    x = rng.normal(size=shape).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def test_dense_search_ram_matches_numpy_exact() -> None:
    rng = np.random.default_rng(7)
    features = _normalized(rng, (257, 32)).astype(np.float16)
    queries = _normalized(rng, (4, 32))
    engine = DenseSearchMatrix(features, backend="ram", chunk_size=64, name="test")

    got = engine.score(queries)
    expected = (features.astype(np.float32) @ queries.T).T
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    indices, values = engine.topk(queries, 11)
    for i in range(len(queries)):
        expected_idx = np.argsort(expected[i])[::-1][:11]
        np.testing.assert_array_equal(indices[i], expected_idx)
        np.testing.assert_allclose(values[i], expected[i, expected_idx], rtol=1e-6, atol=1e-6)


def test_dense_search_mmap_matches_ram_and_vector() -> None:
    rng = np.random.default_rng(9)
    features = _normalized(rng, (301, 24)).astype(np.float16)
    query = _normalized(rng, (1, 24))[0]
    ram = DenseSearchMatrix(features, backend="ram", chunk_size=73)
    mmap = DenseSearchMatrix(features, backend="mmap", chunk_size=73)

    ri, rv = ram.topk(query, 25)
    mi, mv = mmap.topk(query, 25)
    np.testing.assert_array_equal(mi, ri)
    np.testing.assert_allclose(mv, rv, rtol=1e-6, atol=1e-6)

    vec = mmap.vector(17)
    assert vec.shape == (24,)
    np.testing.assert_allclose(np.linalg.norm(vec), 1.0, rtol=1e-6, atol=1e-6)
