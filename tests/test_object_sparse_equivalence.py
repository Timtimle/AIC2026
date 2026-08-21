from __future__ import annotations

import numpy as np

from src.tasks.kis.object_branch import ObjectConstraint, ObjectRetrievalBranch


def _branch() -> ObjectRetrievalBranch:
    branch = object.__new__(ObjectRetrievalBranch)
    branch.ready = True
    branch.postings_ready = True
    branch.metadata = [{"video_id": "V", "keyframe_id": f"{i:03d}"} for i in range(8)]
    # class 0 -> frames 0,2,5 ; class 1 -> 1,2,5,7
    branch.posting_class_offsets = np.array([0, 3, 7], dtype=np.int64)
    branch.posting_frames = np.array([0, 2, 5, 1, 2, 5, 7], dtype=np.int64)
    branch.posting_scores = np.array([0.9, 0.7, 0.4, 0.8, 0.6, 0.5, 0.3], dtype=np.float32)
    branch.posting_counts = np.array([1, 3, 2, 1, 2, 4, 1], dtype=np.int16)
    return branch


def _dense_reference(branch: ObjectRetrievalBranch, constraints: list[ObjectConstraint]) -> np.ndarray:
    vectors = [branch._constraint_vector(c) for c in constraints]
    stack = np.stack(vectors, axis=0)
    coverage = (stack > 0).mean(axis=0)
    mean_score = stack.mean(axis=0)
    return mean_score * (0.60 + 0.40 * coverage)


def test_sparse_posting_fusion_matches_dense_reference() -> None:
    branch = _branch()
    constraints = [
        ObjectConstraint(label="A", class_id=0),
        ObjectConstraint(label="B", class_id=1),
    ]
    expected = _dense_reference(branch, constraints)
    ranked = branch._search_sparse_postings(constraints, top_k=8)
    got = {idx: score for idx, score in ranked}
    positive = np.flatnonzero(expected > 0)
    assert set(got) == set(map(int, positive))
    for idx in positive:
        assert np.isclose(got[int(idx)], expected[int(idx)], rtol=1e-6, atol=1e-7)


def test_sparse_posting_fusion_preserves_count_quality() -> None:
    branch = _branch()
    constraints = [
        ObjectConstraint(label="A", class_id=0, count=2, count_mode="exact"),
        ObjectConstraint(label="B", class_id=1, count=1, count_mode="exact"),
    ]
    expected = _dense_reference(branch, constraints)
    ranked = branch._search_sparse_postings(constraints, top_k=3)
    expected_order = sorted(np.flatnonzero(expected > 0), key=lambda i: (-expected[i], int(i)))[:3]
    assert [idx for idx, _ in ranked] == [int(i) for i in expected_order]
    for idx, score in ranked:
        assert np.isclose(score, expected[idx], rtol=1e-6, atol=1e-7)
