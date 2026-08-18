from __future__ import annotations

from pathlib import Path

from src.tasks.kis.metadata import FrameMappingResolver


def test_mapping_resolves_original_frame_not_keyframe(tmp_path: Path) -> None:
    mapping = tmp_path / "data" / "mapping" / "map-keyframes"
    mapping.mkdir(parents=True)
    (mapping / "L01_V001.csv").write_text(
        "n,pts_time,fps,frame_idx\n1,0.0,30,0\n2,3.0,30,90\n",
        encoding="utf-8",
    )
    metadata = [
        {"row": 0, "video_id": "L01_V001", "keyframe_id": "001", "keyframe_path": "a.jpg"},
        {"row": 1, "video_id": "L01_V001", "keyframe_id": "002", "keyframe_path": "b.jpg"},
    ]
    resolver = FrameMappingResolver(tmp_path, metadata)
    row = resolver.enrich(metadata[1])
    assert row["keyframe_id"] == "002"
    assert row["frame_id"] == 90
    assert row["timestamp_seconds"] == 3.0
    assert row["frame_mapping_valid"] is True


def test_mapping_missing_never_substitutes_keyframe_id(tmp_path: Path) -> None:
    metadata = [{"row": 0, "video_id": "L01_V001", "keyframe_id": "123"}]
    resolver = FrameMappingResolver(tmp_path, metadata)
    row = resolver.enrich(metadata[0])
    assert row["keyframe_id"] == "123"
    assert row["frame_id"] is None
    assert row["frame_mapping_valid"] is False
