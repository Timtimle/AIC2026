from __future__ import annotations

import pytest

from src.api import server


def test_query_id_supports_trial_package_prefix() -> None:
    assert server._official_submission_filename(19, "qa", "p1-19") == "query-p1-19-qa.csv"
    assert server._official_submission_filename(19, "qa", "query-p1-19-qa.txt") == "query-p1-19-qa.csv"
    assert server._official_submission_filename(19, "qa", None) == "query-19-qa.csv"


def test_qa_export_rejects_more_than_100_characters() -> None:
    with pytest.raises(ValueError, match="100-character"):
        server._submission_export_lines(
            "qa",
            [{"video_id": "L01_V001", "frame_id": 10, "answer": "x" * 101}],
        )


def test_qa_export_preserves_internal_newline_and_quotes() -> None:
    rows = server._submission_export_lines(
        "qa",
        [{"video_id": "L01_V001", "frame_id": 10, "answer": 'line 1\nline "2"'}],
    )
    assert rows == ['L01_V001,10,"line 1\nline ""2"""']


def test_trake_export_rejects_reverse_time_order() -> None:
    with pytest.raises(ValueError, match="chronological order"):
        server._submission_export_lines(
            "trake",
            [{"video_id": "L01_V001", "frame_ids": [100, 90, 120]}],
        )


def test_export_ui_accepts_package_query_ids() -> None:
    hotfix = (server.ROOT / "ui" / "task_export_hotfix.js").read_text(encoding="utf-8")
    kis = (server.ROOT / "ui" / "kis.js").read_text(encoding="utf-8")
    assert "p1-19" in hotfix and "query_id" in hotfix
    assert "p1-19" in kis and "query_id" in kis
