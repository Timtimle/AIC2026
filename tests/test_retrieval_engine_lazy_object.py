from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace


def test_legacy_object_index_is_lazy_and_cached(monkeypatch) -> None:
    # The lightweight CI sandbox intentionally does not install open_clip; the
    # test replaces the concrete backends before instantiation, so only a stub
    # module is needed for import-time type definitions.
    sys.modules.setdefault("open_clip", types.ModuleType("open_clip"))
    engine_module = importlib.import_module("src.retrieval.engine")

    constructed = {"objects": 0}

    class FakeSigLIP:
        def __init__(self, config):
            self.config = config

    class FakeQuery:
        def __init__(self, config):
            self.config = config

    class FakeObjects:
        def __init__(self, config, siglip):
            constructed["objects"] += 1
            self.config = config
            self.siglip = siglip

    monkeypatch.setattr(engine_module, "SigLIPBackend", FakeSigLIP)
    monkeypatch.setattr(engine_module, "QueryProcessor", FakeQuery)
    monkeypatch.setattr(engine_module, "ObjectIndex", FakeObjects)

    cfg = SimpleNamespace()
    engine = engine_module.RetrievalEngine(cfg)
    assert constructed["objects"] == 0

    first = engine.objects
    second = engine.objects
    assert first is second
    assert constructed["objects"] == 1
