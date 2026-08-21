from __future__ import annotations

import os
import re
from pathlib import Path

os.environ.setdefault("AIC_UI_DEMO", "1")

from fastapi.testclient import TestClient
from src.api import server


def test_submission_rows_are_ranked_mapped_and_deduplicated():
    rows = server._kis_submission_rows(
        [
            {"video_id": "L01_V001.mp4", "frame_id": "10", "frame_mapping_valid": True, "keyframe_id": "999"},
            {"video_id": "L01_V001", "frame_id": 10, "frame_mapping_valid": True, "keyframe_id": "998"},
            {"video_id": "L02_V002", "frame_id": 20, "frame_mapping_valid": True, "keyframe_id": "020"},
            {"video_id": "L03_V003", "frame_id": None, "frame_mapping_valid": False, "keyframe_id": "12345"},
        ],
        100,
    )
    assert rows == [("L01_V001", 10), ("L02_V002", 20)]
    assert all(frame_id != 12345 for _, frame_id in rows)


def test_submission_rows_cap_at_100():
    source = [
        {"video_id": f"L01_V{i:03d}", "frame_id": i, "frame_mapping_valid": True}
        for i in range(150)
    ]
    rows = server._kis_submission_rows(source, 100)
    assert len(rows) == 100
    assert rows[0] == ("L01_V000", 0)
    assert rows[-1] == ("L01_V099", 99)


def test_kis_ui_contains_prominent_export_control_and_v5_assets():
    html = (server.ROOT / "ui" / "kis.html").read_text(encoding="utf-8")
    assert 'id="kis-export-top100"' in html
    assert "Export Top 100" in html
    assert server.KIS_EXPORT_BUILD in html
    assert "<option selected>100</option>" in html


def test_live_kis_route_is_no_store_and_serves_v5_js():
    client = TestClient(server.app)
    page = client.get("/kis")
    assert page.status_code == 200
    assert "no-store" in page.headers.get("cache-control", "")
    assert page.headers.get("x-aic-kis-build") == server.KIS_EXPORT_BUILD
    assert 'id="kis-export-top100"' in page.text
    assert server.KIS_EXPORT_BUILD in page.text

    js = client.get(f"/assets/kis.js?v={server.KIS_EXPORT_BUILD}")
    assert js.status_code == 200
    assert server.KIS_EXPORT_BUILD in js.text
    assert "/api/kis/export-top100" in js.text
    assert "ensureExportControl" in js.text


def test_export_endpoint_writes_headerless_answer_file(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ANSWER_DIR", tmp_path)
    monkeypatch.setattr(server, "DEMO_MODE", True)
    result = server.kis_export_top100(server.KISExportRequest(query="demo query", mode="auto"))
    path = tmp_path / result["filename"]
    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == result["count"]
    assert 1 <= len(lines) <= 100
    assert all(re.fullmatch(r"[^,\r\n]+,\d+", line) for line in lines)
    assert all(not line.lower().startswith("video_id") for line in lines)
    assert result["ui_build"] == server.KIS_EXPORT_BUILD


def test_export_rejects_whitespace_query(monkeypatch):
    monkeypatch.setattr(server, "DEMO_MODE", True)
    try:
        server.kis_export_top100(server.KISExportRequest(query="   ", mode="auto"))
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 400
    else:
        raise AssertionError("Whitespace-only query must be rejected")
