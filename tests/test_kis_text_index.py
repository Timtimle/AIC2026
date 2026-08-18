from __future__ import annotations

import sqlite3
from pathlib import Path

from src.tasks.kis.text_index import AuxiliaryTextIndex


def build_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE records (id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL, "
        "video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL, text TEXT NOT NULL)"
    )
    con.execute(
        "CREATE VIRTUAL TABLE records_fts USING fts5(text, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='unicode61 remove_diacritics 2')"
    )
    con.execute(
        "INSERT INTO records(row_index,video_id,keyframe_id,modality,text) VALUES (0,'L01_V001','001','ocr','WELCOME CITY HALL')"
    )
    con.execute(
        "INSERT INTO records(row_index,video_id,keyframe_id,modality,text) VALUES (1,'L01_V002','001','caption','a person cooking salmon')"
    )
    con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    con.commit()
    con.close()


def test_fts_search_returns_aligned_frame(tmp_path: Path) -> None:
    db = tmp_path / "kis.sqlite3"
    build_db(db)
    metadata = [
        {"video_id": "L01_V001", "keyframe_id": "001"},
        {"video_id": "L01_V002", "keyframe_id": "001"},
    ]
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    assert index.ready
    rows = index.search("welcome city hall", ["ocr"], top_k=10)
    assert rows
    assert rows[0]["index"] == 0
    assert rows[0]["video_id"] == "L01_V001"


def test_direct_row_evidence_keeps_ocr_and_asr_at_same_frame(tmp_path: Path) -> None:
    db = tmp_path / "kis_direct.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE records (id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL, "
        "video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL, text TEXT NOT NULL)"
    )
    con.execute("CREATE INDEX idx_records_row ON records(row_index)")
    con.execute(
        "CREATE VIRTUAL TABLE records_fts USING fts5(text, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='unicode61 remove_diacritics 2')"
    )
    con.executemany(
        "INSERT INTO records(row_index,video_id,keyframe_id,modality,text) VALUES (?,?,?,?,?)",
        [
            (1, "L30_V012", "077", "ocr", "HUYNH THANH THAO"),
            (1, "L30_V012", "077", "asr", "Minh ten ho day du la Huynh Thanh Thao"),
            (2, "L30_V012", "078", "ocr", "unrelated watermark"),
        ],
    )
    con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    con.commit()
    con.close()

    metadata = [
        {"video_id": "L30_V012", "keyframe_id": "076"},
        {"video_id": "L30_V012", "keyframe_id": "077"},
        {"video_id": "L30_V012", "keyframe_id": "078"},
    ]
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    rows = index.evidence_for_row_indices([1], ["ocr", "asr"], limit=10)
    assert len(rows) == 2
    assert {row["text_modality"] for row in rows} == {"ocr", "asr"}
    assert {row["text_evidence"] for row in rows} == {
        "HUYNH THANH THAO",
        "Minh ten ho day du la Huynh Thanh Thao",
    }
