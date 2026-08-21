from __future__ import annotations

import sqlite3
from pathlib import Path

from src.tasks.kis.text_index import AuxiliaryTextIndex
from src.tasks.kis.text_utils import extract_ocr_search_text, normalize_search_text


def _build_db(path: Path) -> list[dict[str, str]]:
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
        (0, "L21_V013", "264", "HTV 9 HD DAO DIEN HOAN PHUC DAN CHUONG TRINH PHAM THANH MY KHOI"),
        (1, "L99_V001", "001", "NEWS CREDIT SCREEN SHOWING SPECIAL REPORT"),
        (2, "L99_V002", "002", "DAO DIEN HOAN PHUC PHAM THANH HONG LOAN"),
        # Simulate an older v2 index that stored a compact alpha/digit token.
        (3, "L99_V003", "003", "HTV9 SPECIAL"),
        (4, "L99_V004", "004", "STARBUCKS COFFEE"),
    ]
    metadata: list[dict[str, str]] = []
    for idx, vid, kid, text in rows:
        # Row 3 intentionally uses the OLD normalization to validate backwards
        # compatibility with already-built v2 OCR indexes.
        text_norm = "htv9 special" if idx == 3 else normalize_search_text(text)
        con.execute(
            "INSERT INTO records(row_index,video_id,keyframe_id,modality,text,text_norm) "
            "VALUES (?,?,?,?,?,?)",
            (idx, vid, kid, "ocr", text, text_norm),
        )
        metadata.append({"video_id": vid, "keyframe_id": kid})
    con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    con.commit()
    con.close()
    return metadata


def test_natural_query_extracts_literal_anchors_without_role_word_rules() -> None:
    query = (
        "An HTV9 news credit screen showing director Hoàn Phúc and "
        "presenters Phạm Thanh and Mỹ Khôi."
    )
    assert extract_ocr_search_text(query, query) == "htv 9 hoan phuc pham thanh my khoi"


def test_general_proper_name_and_identifier_extraction() -> None:
    assert (
        extract_ocr_search_text(
            "A BBC2 documentary frame showing Alice Smith and Bob Jones.", ""
        )
        == "bbc 2 alice smith bob jones"
    )
    assert extract_ocr_search_text("A building sign showing Starbucks Coffee.", "") == "starbucks coffee"
    assert extract_ocr_search_text("A license plate 51F-123.45 is visible.", "") == "51 f 123 45"


def test_lowercase_query_is_handled_by_adaptive_cooccurrence_not_special_cases(tmp_path: Path) -> None:
    db = tmp_path / "kis.sqlite3"
    metadata = _build_db(db)
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    # Deliberately pass a full lowercase natural-language-like OCR query direct
    # to the index. The target does not contain news/credit/director/presenters,
    # while an unrelated row contains some of those wrapper words.
    rows = index.search_ocr(
        "news credit director hoan phuc presenters pham thanh my khoi",
        top_k=10,
    )
    assert rows
    assert rows[0]["video_id"] == "L21_V013"
    assert rows[0]["text_match_high_confidence"] is True
    assert rows[0]["text_matched_tokens"] >= 6


def test_old_compact_alpha_digit_index_is_still_searchable(tmp_path: Path) -> None:
    db = tmp_path / "kis.sqlite3"
    metadata = _build_db(db)
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    rows = index.search_ocr("HTV9 SPECIAL", top_k=10)
    assert any(row["video_id"] == "L99_V003" for row in rows)


def test_exact_literal_behavior_is_preserved(tmp_path: Path) -> None:
    db = tmp_path / "kis.sqlite3"
    metadata = _build_db(db)
    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    rows = index.search_ocr("DAO DIEN HOAN PHUC", top_k=10)
    assert rows[0]["video_id"] == "L21_V013" or rows[0]["video_id"] == "L99_V002"
    assert rows[0]["text_match_exact"] is True


def test_schema_v4_trigram_handles_ocr_word_merging(tmp_path: Path) -> None:
    db = tmp_path / "kis_v4.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE records (id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL, "
        "video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL, "
        "text TEXT NOT NULL, text_norm TEXT NOT NULL, text_compact TEXT NOT NULL)"
    )
    con.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("INSERT INTO metadata VALUES ('schema_version','4')")
    con.execute(
        "CREATE VIRTUAL TABLE records_fts USING fts5(text_norm, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='unicode61')"
    )
    con.execute(
        "CREATE VIRTUAL TABLE records_trigram USING fts5(text_compact, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='trigram')"
    )
    rows = [
        (0, "L30_V028", "001", "tuoitreTV tv.tuoitre.vn"),
        (1, "L99_V001", "001", "WHITE RED SPECIAL"),
    ]
    metadata = []
    for idx, vid, kid, text in rows:
        norm = normalize_search_text(text)
        con.execute(
            "INSERT INTO records(row_index,video_id,keyframe_id,modality,text,text_norm,text_compact) "
            "VALUES (?,?,?,?,?,?,?)",
            (idx, vid, kid, "ocr", text, norm, norm.replace(" ", "")),
        )
        metadata.append({"video_id": vid, "keyframe_id": kid})
    con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    con.execute("INSERT INTO records_trigram(records_trigram) VALUES('rebuild')")
    con.commit()
    con.close()

    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    assert index.has_trigram is True
    rows = index.search_ocr("tuoi tre tv", top_k=10)
    assert rows
    assert rows[0]["video_id"] == "L30_V028"
    assert rows[0]["text_match_compact_exact"] is True


def test_unicode_normalization_preserves_non_latin_scripts() -> None:
    # Latin/Vietnamese stays accent-insensitive and identifier splitting remains
    # exactly compatible with the previous behavior.
    assert normalize_search_text("Huỳnh Thanh Thảo HTV9") == "huynh thanh thao htv 9"
    # Non-Latin scripts must no longer collapse to the empty string.
    assert normalize_search_text("東京 テレビ") == "東京 テレビ"
    assert normalize_search_text("장애인 인터뷰") == "장애인 인터뷰"
    assert normalize_search_text("Москва 24") == "москва 24"


def test_schema_v6_unicode_ocr_is_searchable_with_trigram(tmp_path: Path) -> None:
    db = tmp_path / "kis_v6.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE records (id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL, "
        "video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL, "
        "text TEXT NOT NULL, text_norm TEXT NOT NULL, text_compact TEXT NOT NULL, "
        "timestamp_seconds REAL, start_sec REAL, end_sec REAL)"
    )
    con.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute("INSERT INTO metadata VALUES ('schema_version','6')")
    con.execute(
        "CREATE VIRTUAL TABLE records_fts USING fts5(text_norm, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='unicode61')"
    )
    con.execute(
        "CREATE VIRTUAL TABLE records_trigram USING fts5(text_compact, modality UNINDEXED, "
        "content='records', content_rowid='id', tokenize='trigram')"
    )
    rows = [
        (0, "VJP", "001", "東京 テレビ ニュース"),
        (1, "VKR", "001", "장애인 인터뷰"),
    ]
    metadata = []
    for idx, vid, kid, text in rows:
        norm = normalize_search_text(text)
        assert norm
        con.execute(
            "INSERT INTO records(row_index,video_id,keyframe_id,modality,text,text_norm,text_compact) "
            "VALUES (?,?,?,?,?,?,?)",
            (idx, vid, kid, "ocr", text, norm, norm.replace(" ", "")),
        )
        metadata.append({"video_id": vid, "keyframe_id": kid})
    con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    con.execute("INSERT INTO records_trigram(records_trigram) VALUES('rebuild')")
    con.commit()
    con.close()

    index = AuxiliaryTextIndex(tmp_path, str(db), metadata)
    assert index.schema_version == 6
    assert any(row["video_id"] == "VJP" for row in index.search_ocr("東京テレビ", top_k=5))
    assert any(row["video_id"] == "VKR" for row in index.search_ocr("장애인 인터뷰", top_k=5))
