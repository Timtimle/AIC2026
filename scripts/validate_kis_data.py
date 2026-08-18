#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def fail(message: str) -> None:
    raise SystemExit("[FAIL] " + message)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate KIS indexes and exact frame mapping")
    p.add_argument(
        "--allow-unmapped",
        action="store_true",
        help="Warn instead of failing when keyframe->original-frame mapping is incomplete",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sig = DATA / "index_siglip2"
    features_path = sig / "features.npy"
    metadata_path = sig / "metadata.jsonl"
    info_path = sig / "model_info.json"
    for path in (features_path, metadata_path, info_path):
        if not path.exists():
            fail(f"Missing {path}")

    features = np.load(features_path, mmap_mode="r")
    metadata = []
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                metadata.append(json.loads(line))
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if features.ndim != 2 or features.shape[0] != len(metadata):
        fail(f"SigLIP alignment mismatch: features={features.shape}, metadata={len(metadata)}")
    if int(info.get("total_vectors", len(metadata))) != len(metadata):
        fail("model_info total_vectors does not match metadata")
    print(f"[OK] SigLIP2: {features.shape}, dtype={features.dtype}, model={info.get('model_id')}")

    mapping_dir = DATA / "mapping" / "map-keyframes"
    missing_files = 0
    missing_ids = 0
    checked = 0
    cache: dict[str, set[str]] = {}
    for row in metadata:
        vid = str(row.get("video_id", "")).removesuffix(".mp4")
        kid = str(row.get("keyframe_id", "")).strip()
        try:
            kid = f"{int(kid):03d}"
        except Exception:
            pass
        if vid not in cache:
            path = mapping_dir / f"{vid}.csv"
            if not path.exists():
                cache[vid] = set()
                missing_files += 1
            else:
                ids = set()
                with path.open("r", encoding="utf-8-sig", newline="") as f:
                    for raw in csv.DictReader(f):
                        try:
                            ids.add(f"{int(float(raw['n'])):03d}")
                        except Exception:
                            pass
                cache[vid] = ids
        checked += 1
        if kid not in cache[vid]:
            missing_ids += 1
    if missing_files or missing_ids:
        message = (
            f"Mapping incomplete: missing_video_files={missing_files}, "
            f"missing_keyframe_rows={missing_ids}/{checked}"
        )
        if args.allow_unmapped:
            print("[WARN] " + message)
        else:
            fail(message + ". Exact KIS submission requires original frame IDs.")
    else:
        print(f"[OK] Mapping: {checked}/{checked} keyframes map to original-frame metadata")

    obj = DATA / "index_objects"
    if obj.exists():
        required = [obj / x for x in ("offsets.npy", "class_ids.npy", "scores.npy", "boxes.npy", "classes.json")]
        if all(p.exists() for p in required):
            offsets = np.load(obj / "offsets.npy", mmap_mode="r")
            class_ids = np.load(obj / "class_ids.npy", mmap_mode="r")
            scores = np.load(obj / "scores.npy", mmap_mode="r")
            boxes = np.load(obj / "boxes.npy", mmap_mode="r")
            classes = json.loads((obj / "classes.json").read_text(encoding="utf-8"))
            ok = (
                len(offsets) == len(metadata) + 1
                and int(offsets[-1]) == len(class_ids) == len(scores) == len(boxes)
            )
            if not ok:
                fail(
                    "Object index alignment mismatch: "
                    f"offsets={len(offsets)}, det={len(class_ids)}/{len(scores)}/{len(boxes)}, metadata={len(metadata)}"
                )
            print(f"[OK] Objects: frames={len(metadata)}, detections={len(class_ids)}, classes={len(classes)}")
            postings = obj / "postings"
            pinfo = postings / "model_info.json"
            if pinfo.exists():
                try:
                    post_info = json.loads(pinfo.read_text(encoding="utf-8"))
                    poff = np.load(postings / "class_offsets.npy", mmap_mode="r")
                    pframes = np.load(postings / "frame_ids.npy", mmap_mode="r")
                    pscores = np.load(postings / "max_scores.npy", mmap_mode="r")
                    pcounts = np.load(postings / "counts.npy", mmap_mode="r")
                    if int(post_info.get("frames", -1)) != len(metadata):
                        fail("Object postings frame count does not match canonical metadata")
                    if not (len(pframes) == len(pscores) == len(pcounts)):
                        fail("Object postings arrays have inconsistent lengths")
                    if len(poff) < 2 or int(poff[-1]) != len(pframes):
                        fail("Object postings class_offsets are inconsistent")
                    print(f"[OK] Object postings: frame-class pairs={len(pframes)}")
                except FileNotFoundError:
                    print("[WARN] Object postings model_info exists but arrays are incomplete")
            else:
                print("[INFO] Object postings absent; build once with python scripts\build_object_postings.py --replace")
        else:
            print("[WARN] Object index exists but is incomplete")
    else:
        print("[INFO] Object index absent (optional)")

    text_db = DATA / "index_kis_text" / "kis_text.sqlite3"
    if text_db.exists():
        with sqlite3.connect(text_db) as con:
            count = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            mods = [r[0] for r in con.execute("SELECT DISTINCT modality FROM records ORDER BY modality")]
            columns = {r[1] for r in con.execute("PRAGMA table_info(records)")}
            try:
                row = con.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
                schema_version = int(row[0]) if row else (2 if "text_norm" in columns else 1)
            except Exception:
                schema_version = 2 if "text_norm" in columns else 1
            ocr_count = con.execute("SELECT COUNT(*) FROM records WHERE modality='ocr'").fetchone()[0]
        print(
            f"[OK] Text side-index: records={count}, modalities={mods}, "
            f"schema=v{schema_version}, ocr_records={ocr_count}"
        )
        if schema_version < 5:
            print(
                f"[WARN] Text-index schema v{schema_version} is older than v5. Rebuild with "
                "python scripts\build_kis_text_index.py --auto --replace so ASR start_sec/end_sec "
                "timestamps map to the nearest canonical keyframe."
            )
        if ocr_count == 0:
            print(
                "[WARN] Text DB contains no real OCR rows. Build them with "
                "python scripts\build_kis_ocr.py --build-index"
            )
    else:
        print(
            "[INFO] OCR/ASR/caption side-index absent. For REAL OCR run: "
            "python scripts\build_kis_ocr.py --build-index"
        )

    pe = DATA / "index_pe_core"
    if (pe / "features.npy").exists():
        pe_features = np.load(pe / "features.npy", mmap_mode="r")
        if pe_features.ndim != 2 or pe_features.shape[0] != len(metadata):
            fail(f"PE alignment mismatch: {pe_features.shape} vs metadata={len(metadata)}")
        pe_info = json.loads((pe / "model_info.json").read_text(encoding="utf-8")) if (pe / "model_info.json").exists() else {}
        if pe_info.get("complete") is not True:
            fail(f"PE-Core prepared index is not marked complete: {pe_info.get('built_range')}")
        if pe_info.get("alignment_verified") is not True:
            fail("PE-Core prepared index has not passed canonical (video_id,keyframe_id) alignment verification")
        if str(pe_info.get("model_name")) != "PE-Core-L14-336":
            fail(f"Unexpected PE model: {pe_info.get('model_name')} (expected PE-Core-L14-336)")
        if pe_features.shape[1] != 1024:
            fail(f"Unexpected PE embedding dimension: {pe_features.shape[1]} (expected 1024)")
        print(
            f"[OK] PE-Core: {pe_features.shape}, model={pe_info.get('model_name')}, "
            f"alignment_verified={pe_info.get('alignment_verified')}"
        )
    else:
        print("[INFO] PE-Core index absent (optional)")

    print("\nKIS data validation complete.")


if __name__ == "__main__":
    main()
