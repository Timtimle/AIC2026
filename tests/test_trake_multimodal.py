from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.tasks.trake.multimodal import EventEvidence, TrakeMultimodalEvidence
from src.tasks.trake.schemas import TrakeEvent


def _bare_adapter() -> TrakeMultimodalEvidence:
    obj = object.__new__(TrakeMultimodalEvidence)
    obj.config = SimpleNamespace(
        use_multimodal_evidence=True,
        multimodal_min_scale=0.01,
        multimodal_agreement_bonus=0.12,
        multimodal_boost_cap=1.5,
        multimodal_boost_strength=0.65,
        exact_text_rescue_margin=0.2,
        event_top_k=2,
    )
    obj.last_event_evidence = []
    obj.last_event_branches = []
    obj.status = lambda: {}
    return obj


def test_exact_text_can_rescue_into_shortlist_without_penalizing_base() -> None:
    adapter = _bare_adapter()
    adapter._collect_event = lambda event: [
        EventEvidence(
            "ocr",
            [
                {
                    "index": 3,
                    "text_match_exact": True,
                    "text_token_coverage": 1.0,
                    "text_evidence": "DAO DIEN HOAN PHUC",
                }
            ],
            1.2,
            "DAO DIEN HOAN PHUC",
        )
    ]
    adapter._quality = TrakeMultimodalEvidence._quality.__get__(adapter)
    adapter._text_exact = TrakeMultimodalEvidence._text_exact

    base = np.asarray([[0.90, 0.80, 0.20, 0.10]], dtype=np.float32)
    event = TrakeEvent("E1", "credits", "credits", "credits", ["ocr"], [], "DAO DIEN HOAN PHUC", "")
    out = adapter.augment([event], base)

    assert np.all(out >= base)
    assert out[0, 3] > base[0, 3]
    top2 = set(np.argsort(out[0])[-2:].tolist())
    assert 3 in top2


def test_multimodal_missing_is_identity() -> None:
    adapter = _bare_adapter()
    adapter._collect_event = lambda event: []
    base = np.asarray([[0.4, 0.3, 0.2]], dtype=np.float32)
    event = TrakeEvent("E1", "walk", "walk", "walk")
    out = adapter.augment([event], base)
    assert np.allclose(out, base)
