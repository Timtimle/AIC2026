#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.kis.metadata import FrameMappingResolver, normalize_keyframe_id, normalize_video_id
from src.tasks.kis.text_utils import normalize_search_text

META_PATH = ROOT / "data" / "index_siglip2" / "metadata.jsonl"
DEFAULT_DB = ROOT / "data" / "index_kis_text" / "kis_text.sqlite3"
AUTO_DIRS = {
    "ocr": [ROOT / "data" / "ocr"],
    "asr": [ROOT / "data" / "asr", ROOT / "data" / "transcripts"],
    "caption": [ROOT / "data" / "captions", ROOT / "data" / "summaries"],
}
SUPPORTED = {".json", ".jsonl", ".csv", ".tsv", ".txt"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build the offline SQLite FTS5 side-index used by KIS for OCR, "
            "ASR/transcript and caption retrieval. No vision/audio model is "
            "run by this script."
        )
    )
    p.add_argument("inputs", nargs="*", help="Files/directories to ingest")
    p.add_argument("--auto", action="store_true", help="Scan standard data/{ocr,asr,transcripts,captions,summaries} folders")
    p.add_argument("--out", default=str(DEFAULT_DB))
    p.add_argument("--default-modality", choices=("ocr", "asr", "caption"))
    p.add_argument("--replace", action="store_true", help="Replace existing database")
    return p.parse_args()


def clean_text(value: Any) -> str:
    text = str(value or "")
    text = text.replace("\x00", " ")
    return " ".join(text.split())


def load_metadata() -> tuple[list[dict[str, Any]], dict[tuple[str, str], int], dict[str, list[int]]]:
    if not META_PATH.exists():
        raise FileNotFoundError(f"Missing SigLIP metadata: {META_PATH}")
    rows: list[dict[str, Any]] = []
    by_pair: dict[tuple[str, str], int] = {}
    by_video: dict[str, list[int]] = {}
    with META_PATH.open("r", encoding="utf-8") as f:
        for fallback, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            idx = int(row.get("row", fallback))
            if idx != fallback:
                # Feature alignment is file order. Keep it canonical.
                idx = fallback
            rows.append(row)
            vid = normalize_video_id(row.get("video_id"))
            kid = normalize_keyframe_id(row.get("keyframe_id"))
            if vid and kid:
                by_pair[(vid, kid)] = idx
                by_video.setdefault(vid, []).append(idx)
    return rows, by_pair, by_video


def infer_modality(path: Path, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    s = "/".join(part.casefold() for part in path.parts)
    name = path.name.casefold()
    if "ocr" in s:
        return "ocr"
    if "asr" in s or "transcript" in s or "subtitle" in s or "speech" in s:
        return "asr"
    if "caption" in s or "summary" in s or "description" in name:
        return "caption"
    return None


def iter_paths(inputs: Iterable[str], auto: bool) -> list[tuple[Path, str | None]]:
    roots: list[tuple[Path, str | None]] = []
    for raw in inputs:
        roots.append((Path(raw), None))
    if auto:
        for modality, paths in AUTO_DIRS.items():
            for path in paths:
                if path.exists():
                    roots.append((path, modality))

    files: list[tuple[Path, str | None]] = []
    seen: set[Path] = set()
    for root, modality in roots:
        root = root if root.is_absolute() else ROOT / root
        if root.is_file() and root.suffix.casefold() in SUPPORTED:
            p = root.resolve()
            if p not in seen:
                files.append((p, modality))
                seen.add(p)
        elif root.is_dir():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.casefold() in SUPPORTED:
                    rp = p.resolve()
                    if rp not in seen:
                        files.append((rp, modality))
                        seen.add(rp)
    return files


def as_record(raw: dict[str, Any], modality_hint: str | None, path: Path) -> dict[str, Any] | None:
    video_id = normalize_video_id(
        raw.get("video_id") or raw.get("video") or raw.get("vid") or raw.get("video_name")
    )
    keyframe_id = normalize_keyframe_id(
        raw.get("keyframe_id") or raw.get("keyframe") or raw.get("kf") or raw.get("n")
    )
    text = clean_text(
        raw.get("text")
        or raw.get("ocr_text")
        or raw.get("transcript")
        or raw.get("caption")
        or raw.get("summary")
        or raw.get("description")
    )
    modality = clean_text(raw.get("modality") or modality_hint or infer_modality(path, None)).casefold()
    if modality not in {"ocr", "asr", "caption"}:
        return None
    if not video_id or not text:
        return None
    # Preserve timestamp provenance. The real Whisper output used by AIC2026 is
    # segment-level JSONL with `start_sec` / `end_sec`; previous schema-v4 code
    # did not recognize those fields and therefore attached every ASR segment
    # to the video's middle keyframe. Use segment midpoint for nearest-frame
    # mapping while retaining both boundaries for Q&A/operator evidence.
    def as_float(value: Any) -> float | None:
        try:
            return float(value) if value not in (None, "") else None
        except Exception:
            return None

    start_sec = as_float(raw.get("start_sec"))
    if start_sec is None:
        start_sec = as_float(raw.get("start_time", raw.get("start")))
    end_sec = as_float(raw.get("end_sec"))
    if end_sec is None:
        end_sec = as_float(raw.get("end_time", raw.get("end")))

    timestamp = as_float(raw.get("timestamp_seconds"))
    if timestamp is None:
        timestamp = as_float(raw.get("timestamp"))
    if timestamp is None and start_sec is not None and end_sec is not None:
        timestamp = 0.5 * (start_sec + end_sec)
    elif timestamp is None:
        timestamp = start_sec

    return {
        "video_id": video_id,
        "keyframe_id": keyframe_id,
        "text": text,
        "modality": modality,
        "timestamp_seconds": timestamp,
        "start_sec": start_sec,
        "end_sec": end_sec,
    }


def iter_records(path: Path, modality_hint: str | None) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.casefold()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except Exception:
                    continue
                if isinstance(raw, dict):
                    rec = as_record(raw, modality_hint, path)
                    if rec:
                        yield rec
        return

    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            return
        values: list[Any]
        if isinstance(payload, list):
            values = payload
        elif isinstance(payload, dict):
            for key in ("records", "items", "results", "frames", "segments"):
                if isinstance(payload.get(key), list):
                    values = payload[key]
                    break
            else:
                values = [payload]
        else:
            return
        for raw in values:
            if isinstance(raw, dict):
                rec = as_record(raw, modality_hint, path)
                if rec:
                    yield rec
        return

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for raw in csv.DictReader(f, delimiter=delimiter):
                rec = as_record(dict(raw), modality_hint, path)
                if rec:
                    yield rec
        return

    # .txt fallback. Expected filename convention: VIDEOID_KEYFRAMEID*.txt
    text = clean_text(path.read_text(encoding="utf-8-sig", errors="ignore"))
    if not text:
        return
    match = re.search(r"(L\d+_V\d+)[_\- ]+(\d+)", path.stem, flags=re.IGNORECASE)
    if not match:
        return
    rec = as_record(
        {
            "video_id": match.group(1),
            "keyframe_id": match.group(2),
            "text": text,
        },
        modality_hint,
        path,
    )
    if rec:
        yield rec


def main() -> None:
    args = parse_args()
    files = iter_paths(args.inputs, args.auto)
    if not files:
        raise SystemExit("No input text metadata found. Use --auto or pass files/directories.")

    metadata, by_pair, by_video = load_metadata()
    mapping = FrameMappingResolver(ROOT, metadata)
    timed_rows: dict[str, list[tuple[float, int, str]]] = {}

    def nearest_row(video_id: str, timestamp: float | None) -> tuple[int, str] | None:
        indices = by_video.get(video_id, [])
        if not indices:
            return None
        if timestamp is None:
            idx = indices[len(indices) // 2]
            return idx, normalize_keyframe_id(metadata[idx].get("keyframe_id"))
        candidates = timed_rows.get(video_id)
        if candidates is None:
            candidates = []
            for idx in indices:
                kid = normalize_keyframe_id(metadata[idx].get("keyframe_id"))
                mapped = mapping.resolve(video_id, kid)
                ts = mapped.get("timestamp_seconds")
                if ts is not None:
                    candidates.append((float(ts), idx, kid))
            timed_rows[video_id] = candidates
        if not candidates:
            idx = indices[len(indices) // 2]
            return idx, normalize_keyframe_id(metadata[idx].get("keyframe_id"))
        _, idx, kid = min(candidates, key=lambda item: abs(item[0] - float(timestamp)))
        return idx, kid
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and args.replace:
        out.unlink()
    if out.exists() and not args.replace:
        raise SystemExit(f"Output exists: {out}. Use --replace to rebuild.")

    con = sqlite3.connect(out)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute(
            "CREATE TABLE records ("
            "id INTEGER PRIMARY KEY, row_index INTEGER NOT NULL, "
            "video_id TEXT NOT NULL, keyframe_id TEXT, modality TEXT NOT NULL, "
            "text TEXT NOT NULL, text_norm TEXT NOT NULL, text_compact TEXT NOT NULL, "
            "timestamp_seconds REAL, start_sec REAL, end_sec REAL)"
        )
        con.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        con.execute("INSERT INTO metadata(key,value) VALUES ('schema_version','6')")
        con.execute("CREATE INDEX idx_records_row ON records(row_index)")
        con.execute("CREATE INDEX idx_records_modality ON records(modality)")
        # Q&A repeatedly asks for text constrained by both a localized frame
        # neighborhood and modality.  The composite keys avoid intersecting two
        # single-column indexes and also make candidate-video context scans
        # cheap. They do not change retrieval semantics.
        con.execute("CREATE INDEX idx_records_row_modality ON records(row_index, modality)")
        con.execute("CREATE INDEX idx_records_video_modality ON records(video_id, modality)")
        con.execute(
            "CREATE VIRTUAL TABLE records_fts USING fts5("
            "text_norm, modality UNINDEXED, content='records', content_rowid='id', "
            "tokenize='unicode61')"
        )
        # OCR often merges or splits visible words unpredictably (e.g.
        # ``tuoitreTV`` vs ``tuoi tre TV``). A compact trigram side index gives
        # spacing-agnostic substring recall without running any model at query
        # time. It is fused only inside the OCR branch.
        con.execute(
            "CREATE VIRTUAL TABLE records_trigram USING fts5("
            "text_compact, modality UNINDEXED, content='records', content_rowid='id', "
            "tokenize='trigram')"
        )

        inserted = 0
        skipped_unmapped = 0
        per_modality: dict[str, int] = {"ocr": 0, "asr": 0, "caption": 0}
        batch: list[tuple[int, str, str, str, str, str, str, float | None, float | None, float | None]] = []

        def flush() -> None:
            nonlocal inserted
            if not batch:
                return
            con.executemany(
                "INSERT INTO records(row_index,video_id,keyframe_id,modality,text,text_norm,text_compact,timestamp_seconds,start_sec,end_sec) VALUES (?,?,?,?,?,?,?,?,?,?)",
                batch,
            )
            inserted += len(batch)
            batch.clear()

        for path, hint in files:
            modality_hint = args.default_modality or hint or infer_modality(path, None)
            for rec in iter_records(path, modality_hint):
                vid = rec["video_id"]
                kid = rec["keyframe_id"]
                row_index: int | None = None
                if kid:
                    row_index = by_pair.get((vid, kid))
                # Segment-level ASR/caption with no keyframe can be attached to
                # every keyframe of that video only if one exact row is not known.
                if row_index is None and not kid:
                    nearest = nearest_row(vid, rec.get("timestamp_seconds"))
                    if nearest is not None:
                        row_index, kid = nearest
                if row_index is None:
                    skipped_unmapped += 1
                    continue
                text_norm = normalize_search_text(rec["text"])
                if not text_norm:
                    continue
                text_compact = text_norm.replace(" ", "")
                batch.append((
                    int(row_index), vid, kid, rec["modality"], rec["text"],
                    text_norm, text_compact, rec.get("timestamp_seconds"),
                    rec.get("start_sec"), rec.get("end_sec"),
                ))
                per_modality[rec["modality"]] += 1
                if len(batch) >= 5000:
                    flush()
        flush()
        con.commit()
        con.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
        con.execute("INSERT INTO records_trigram(records_trigram) VALUES('rebuild')")
        con.commit()

        meta = {
            "version": 6,
            "normalization": "unicode-aware accent-insensitive Latin folding; preserves non-Latin scripts; split letter/digit boundaries",
            "compact_index": "space-free normalized text with FTS5 trigram tokenizer",
            "timestamp_provenance": "schema v6 stores timestamp_seconds/start_sec/end_sec; ASR start_sec+end_sec maps by midpoint",
            "records": inserted,
            "skipped_unmapped": skipped_unmapped,
            "modalities": per_modality,
            "siglip_rows": len(metadata),
            "source_files": [str(path) for path, _ in files],
        }
        (out.parent / "model_info.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Built: {out}")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    finally:
        con.close()


if __name__ == "__main__":
    main()
