from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

from src.tasks.kis.text_index import AuxiliaryTextIndex


def _load_builder_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_kis_text_index.py"
    spec = importlib.util.spec_from_file_location("build_kis_text_index_for_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_asr_schema_uses_segment_midpoint() -> None:
    mod = _load_builder_module()
    raw = {
        "video_id": "L01_V001",
        "segment_id": 3,
        "start_sec": 12.0,
        "end_sec": 16.0,
        "text": "The speaker says hello world",
        "language": "en",
        "modality": "asr",
        "asr_model": "whisper-large-v3",
    }
    rec = mod.as_record(raw, "asr", Path("asr.jsonl"))
    assert rec is not None
    assert rec["video_id"] == "L01_V001"
    assert rec["modality"] == "asr"
    assert rec["timestamp_seconds"] == 14.0
    assert rec["start_sec"] == 12.0
    assert rec["end_sec"] == 16.0


def test_text_index_v5_returns_asr_timestamp_provenance(tmp_path: Path) -> None:
    db = tmp_path / "text.sqlite3"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE records (
          id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL,
          video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL,
          text TEXT NOT NULL, text_norm TEXT NOT NULL, text_compact TEXT NOT NULL,
          timestamp_seconds REAL, start_sec REAL, end_sec REAL
        );
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO metadata VALUES ('schema_version','5');
        CREATE VIRTUAL TABLE records_fts USING fts5(
          text_norm, modality UNINDEXED, content='records', content_rowid='id', tokenize='unicode61'
        );
        """
    )
    con.execute(
        "INSERT INTO records VALUES (1,0,'L01_V001','0001','asr',?,?,?,?,?,?)",
        ("hello world", "hello world", "helloworld", 14.0, 12.0, 16.0),
    )
    con.execute("INSERT INTO records_fts(records_fts) VALUES ('rebuild')")
    con.commit()
    con.close()

    metadata = [{"video_id": "L01_V001", "keyframe_id": "0001"}]
    idx = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    assert idx.ready
    assert idx.schema_version == 5
    rows = idx.search("hello world", ["asr"], top_k=5)
    assert len(rows) == 1
    assert rows[0]["text_timestamp_seconds"] == 14.0
    assert rows[0]["text_start_sec"] == 12.0
    assert rows[0]["text_end_sec"] == 16.0
