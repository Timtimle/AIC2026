from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_fast_vietnamese_path_bypasses_api_translation_contract() -> None:
    source = (ROOT / "src" / "tasks" / "kis" / "pipeline.py").read_text(encoding="utf-8")
    assert 'allow_api_translation=(mode != "fast")' in source
    assert 'translation_provider": "siglip_multilingual_fast_path"' in source
    assert '"name": "vi_original_fast"' in source
