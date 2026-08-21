from __future__ import annotations

import csv
from pathlib import Path

from src.api import server


def _result_item(video_id: str, frames: list[int]):
    return {
        "video_id": video_id,
        "sequence": [
            {"event_id": f"E{i+1}", "frame_id": frame, "frame_mapping_valid": True}
            for i, frame in enumerate(frames)
        ],
    }


def test_trake_exact_job_export_preserves_browser_prefix_and_appends_same_run_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ANSWER_DIR", tmp_path)

    # Simulate a final VLM UI order that differs from the raw DANTE tail.
    ui = [
        _result_item("L24_V029", [7108, 7697, 7812, 8218]),
        _result_item("L24_V038", [100, 200, 300, 400]),
        _result_item("L24_V033", [110, 210, 310, 410]),
    ]
    tail = [
        _result_item("L24_V035", [9963, 14783, 15320, 19010]),
        _result_item("L24_V037", [6384, 8360, 8664, 9690]),
        *ui,
    ]
    result = {
        "query": "lion dance test",
        "mode": "deep",
        "events": [{"event_id": f"E{i}"} for i in range(1, 5)],
        "results": ui,
        "export_results": tail,
    }
    job_id = server.jobs.create("lion dance test", task="trake")
    server.jobs.patch(job_id, status="done", stage="ready", result=result)

    # Browser prefix carries one manual operator frame edit for rank #1.
    request = server.TrakeTop100ExportRequest(
        query="lion dance test",
        mode="deep",
        query_no=16,
        job_id=job_id,
        visible_rows=[
            {"video_id": "L24_V029", "frame_ids": [7108, 7697, 7812, 9999]},
            {"video_id": "L24_V038", "frame_ids": [100, 200, 300, 400]},
            {"video_id": "L24_V033", "frame_ids": [110, 210, 310, 410]},
        ],
    )
    payload = server.trake_export_top100(request)

    assert payload["source_job_id"] == job_id
    assert payload["visible_top_video"] == "L24_V029"
    assert payload["export_top_video"] == "L24_V029"
    assert payload["strategy"] == "exact_job_exact_ui_prefix_plus_same_run_tail"

    path = tmp_path / "query-16-trake.csv"
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == ["L24_V029", "7108", "7697", "7812", "9999"]
    assert rows[1][0] == "L24_V038"
    assert rows[2][0] == "L24_V033"
    # Only after the exact visible prefix may the DANTE tail appear.
    assert rows[3][0] == "L24_V035"
    assert rows[4][0] == "L24_V037"


def test_trake_exact_job_export_rejects_stale_visible_video(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ANSWER_DIR", tmp_path)
    result = {
        "query": "q",
        "mode": "deep",
        "events": [{"event_id": "E1"}],
        "results": [_result_item("L24_V029", [10])],
        "export_results": [_result_item("L24_V029", [10])],
    }
    job_id = server.jobs.create("q", task="trake")
    server.jobs.patch(job_id, status="done", result=result)
    req = server.TrakeTop100ExportRequest(
        query="q", mode="deep", query_no=1, job_id=job_id,
        visible_rows=[{"video_id": "L99_V999", "frame_ids": [10]}],
    )
    try:
        server.trake_export_top100(req)
    except server.HTTPException as exc:
        assert exc.status_code == 409
    else:
        raise AssertionError("stale browser row should be rejected")
