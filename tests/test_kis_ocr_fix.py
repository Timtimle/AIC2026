from __future__ import annotations

import sqlite3
from pathlib import Path

from src.tasks.kis.routing import extract_ocr_search_text, route_query
from src.tasks.kis.text_index import AuxiliaryTextIndex
from src.tasks.kis.text_utils import normalize_search_text


def build_v2_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE records (id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL, "
        "video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL, "
        "text TEXT NOT NULL, text_norm TEXT NOT NULL)"
    )
    con.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("INSERT INTO metadata VALUES ('schema_version','2')")
    con.execute(
        "CREATE VIRTUAL TABLE records_fts USING fts5(text_norm, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='unicode61')"
    )
    rows = [
        (0, "L21_V013", "300", "ocr", "ĐẠO DIỄN: HOÀN PHÚC"),
        (1, "L99_V001", "001", "ocr", "ĐẠO DIỄN CHƯƠNG TRÌNH TRUYỀN HÌNH"),
        (2, "L99_V002", "002", "ocr", "HOÀN THÀNH PHÚC LỢI XÃ HỘI"),
    ]
    for index, vid, kid, modality, text in rows:
        con.execute(
            "INSERT INTO records(row_index,video_id,keyframe_id,modality,text,text_norm) VALUES (?,?,?,?,?,?)",
            (index, vid, kid, modality, text, normalize_search_text(text)),
        )
    con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    con.commit()
    con.close()


def test_vietnamese_exact_ocr_phrase_ranks_first(tmp_path: Path) -> None:
    db = tmp_path / "kis.sqlite3"
    build_v2_db(db)
    metadata = [
        {"video_id": "L21_V013", "keyframe_id": "300"},
        {"video_id": "L99_V001", "keyframe_id": "001"},
        {"video_id": "L99_V002", "keyframe_id": "002"},
    ]
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    rows = index.search_ocr("ĐẠO DIỄN: HOÀN PHÚC", top_k=10)
    assert rows
    assert rows[0]["video_id"] == "L21_V013"
    assert rows[0]["text_match_exact"] is True
    assert rows[0]["text_token_coverage"] == 1.0


def test_ascii_query_matches_vietnamese_d_stroke_and_accents(tmp_path: Path) -> None:
    db = tmp_path / "kis.sqlite3"
    build_v2_db(db)
    metadata = [
        {"video_id": "L21_V013", "keyframe_id": "300"},
        {"video_id": "L99_V001", "keyframe_id": "001"},
        {"video_id": "L99_V002", "keyframe_id": "002"},
    ]
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    rows = index.search_ocr("DAO DIEN HOAN PHUC", top_k=10)
    assert rows[0]["video_id"] == "L21_V013"


def test_ocr_literal_is_taken_from_original_query_not_translation() -> None:
    original = 'Khung hình có dòng chữ "ĐẠO DIỄN: HOÀN PHÚC".'
    translated = 'A frame displays the credit text "DIRECTOR: HOAN PHUC".'
    assert extract_ocr_search_text(original, translated) == "ĐẠO DIỄN: HOÀN PHÚC"
    assert route_query(original).ocr is True


def test_exact_ocr_weight_can_outrank_visual_noise() -> None:
    from src.tasks.kis.fusion import multimodal_rrf

    base = [
        {"index": i, "video_id": f"L00_V{i:03d}", "keyframe_id": "001"}
        for i in range(1, 201)
    ]
    exact = [{"index": 999, "video_id": "L21_V013", "keyframe_id": "264"}]
    ranked = multimodal_rrf(base, [("ocr_exact", exact, 1.60)], rrf_k=60)
    assert ranked[0]["index"] == 999
