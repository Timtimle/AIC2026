from __future__ import annotations

from pathlib import Path

import src.tasks.trake.vlm_reranker as vr


def test_metadata_resolver_reuses_in_memory_metadata_without_jsonl(tmp_path, monkeypatch) -> None:
    image = tmp_path / "001.jpg"
    image.write_bytes(b"x")
    metadata = [
        {"index": 0, "video_id": "V1", "keyframe_id": "001", "keyframe_path": str(image)},
        {"index": 1, "video_id": "V1", "keyframe_id": "002", "keyframe_path": str(image)},
    ]
    monkeypatch.setattr(vr, "META_PATH", tmp_path / "does-not-exist.jsonl")
    resolver = vr._MetadataResolver(metadata=metadata)
    assert resolver.resolve({"index": 0, "keyframe_id": "001"}, "V1") == image.resolve()
    nearby = resolver.nearby({"local_position": 0, "keyframe_id": "001"}, "V1", count=2, radius=1)
    assert [kid for kid, _ in nearby] == ["001", "002"]
