from pathlib import Path

from src.api import server


def test_kis_export_writer_preserves_rank_and_filters_invalid(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ANSWER_DIR", tmp_path / "answer")
    rows = [
        {"video_id":"L01_V001", "frame_id":123, "frame_mapping_valid":True, "keyframe_id":"777"},
        {"video_id":"L01_V001", "frame_id":123, "frame_mapping_valid":True, "keyframe_id":"778"},
        {"video_id":"L02_V002", "frame_id":None, "frame_mapping_valid":False, "keyframe_id":"99999"},
        {"video_id":"L03_V003.mp4", "frame_id":456, "frame_mapping_valid":True, "keyframe_id":"456"},
    ]
    out = server._write_kis_top100_file("q", "auto", rows)
    path = Path(out["path"])
    assert path.exists()
    assert path.read_text(encoding="utf-8").splitlines() == ["L01_V001,123", "L03_V003,456"]
    assert out["count"] == 2
    assert out["skipped_unmapped"] == 1
    assert out["preview"] == ["L01_V001,123", "L03_V003,456"]


def test_kis_export_request_schema_defaults_auto():
    req = server.KISExportRequest(query="test")
    assert req.mode == "auto"
