from __future__ import annotations

from types import SimpleNamespace

from src.tasks.qa.pipeline import QAPipeline
from src.tasks.trake.config import TrakeConfig
from src.tasks.trake.decomposer import (
    TrakeDecomposer,
    _extract_explicit_event_blocks,
    _schema_for_query,
)


LION_QUERY = (
    "Context: A yellow, black and white lion performs a lion dance on poles. "
    "E1: The first moment the lion begins rotating on pole number 4 while supported by its two front legs. "
    "E2: The first moment all four of the lion's feet completely touch the ground after landing. "
    "E3: The first moment the two lion performers at the end bow to the judges. "
    "E4: The lion then approaches a dragon to greet it; find the first moment the dragon begins moving its head."
)


def test_explicit_event_blocks_make_e4_atomic_even_with_then_inside() -> None:
    blocks = _extract_explicit_event_blocks(LION_QUERY)
    assert len(blocks) == 4
    assert [b["source_label"] for b in blocks] == ["E1", "E2", "E3", "E4"]
    assert "approaches a dragon" in blocks[3]["text"]
    assert "dragon begins moving its head" in blocks[3]["text"]


def test_explicit_event_schema_hard_locks_exact_count() -> None:
    schema = _schema_for_query(LION_QUERY)
    events = schema["properties"]["events"]
    assert events["minItems"] == 4
    assert events["maxItems"] == 4


def test_duplicate_source_labels_still_preserve_block_count() -> None:
    query = "Context: cooking. E1: cut mushroom. E2: cut water chestnut. E2: cut tofu. E4: flame first appears."
    blocks = _extract_explicit_event_blocks(query)
    assert len(blocks) == 4
    assert [b["source_label"] for b in blocks] == ["E1", "E2", "E2", "E4"]
    schema = _schema_for_query(query)
    assert schema["properties"]["events"]["minItems"] == 4
    assert schema["properties"]["events"]["maxItems"] == 4


def test_decompose_normalizes_explicit_blocks_to_e1_through_e4(monkeypatch) -> None:
    obj = object.__new__(TrakeDecomposer)
    obj.retrieval = None
    obj.model_id = "gpt-5.6-sol"
    obj.last_usage = {}
    obj.last_attempts = 1

    parsed = {
        "query_english": LION_QUERY,
        "context": "lion dance on poles",
        "events": [
            {
                "anchor": block["text"],
                "visual": block["text"],
                "focus": block["text"],
                "modalities": ["visual"],
                "ocr_text": "",
                "asr_text": "",
                "objects": [],
            }
            for block in _extract_explicit_event_blocks(LION_QUERY)
        ],
    }
    monkeypatch.setattr(obj, "_validated_generate", lambda _: parsed)
    result = obj.decompose(LION_QUERY)
    assert len(result.events) == 4
    assert [e.event_id for e in result.events] == ["E1", "E2", "E3", "E4"]
    assert "dragon begins moving its head" in result.events[-1].anchor



def test_explicit_event_contract_is_dynamic_for_arbitrary_n() -> None:
    for n in (1, 2, 3, 5, 6, 8, 12):
        query = "Context: synthetic temporal test. " + " ".join(
            f"E{i}: event number {i}." for i in range(1, n + 1)
        )
        blocks = _extract_explicit_event_blocks(query)
        assert len(blocks) == n
        schema = _schema_for_query(query)
        events = schema["properties"]["events"]
        assert events["minItems"] == n
        assert events["maxItems"] == n


def test_explicit_event_contract_uses_block_order_not_label_number() -> None:
    query = (
        "Context: typo-tolerant test. "
        "E1: first event. "
        "E3: second event despite label typo. "
        "E3: third event duplicate label. "
        "E9: fourth event odd label."
    )
    blocks = _extract_explicit_event_blocks(query)
    assert len(blocks) == 4
    assert [b["source_label"] for b in blocks] == ["E1", "E3", "E3", "E9"]
    schema = _schema_for_query(query)
    assert schema["properties"]["events"]["minItems"] == 4
    assert schema["properties"]["events"]["maxItems"] == 4

def test_trake_vlm_defaults_to_gpt56_and_env_override(monkeypatch) -> None:
    monkeypatch.delenv("TRAKE_VLM_MODEL", raising=False)
    cfg = TrakeConfig.from_env()
    assert cfg.vlm_model == "gpt-5.6-sol"
    assert cfg.vlm_reasoning_coarse == "low"
    assert cfg.vlm_reasoning_refine == "medium"

    monkeypatch.setenv("TRAKE_VLM_MODEL", "gpt-5.6-terra")
    monkeypatch.setenv("TRAKE_VLM_REASONING_REFINE", "high")
    cfg2 = TrakeConfig.from_env()
    assert cfg2.vlm_model == "gpt-5.6-terra"
    assert cfg2.vlm_reasoning_refine == "high"


def test_qa_defaults_to_gpt56(monkeypatch) -> None:
    monkeypatch.delenv("AIC_QA_MODEL", raising=False)
    qa = QAPipeline(SimpleNamespace())
    assert qa.model == "gpt-5.6-sol"
    assert qa.reasoning_effort == "medium"
