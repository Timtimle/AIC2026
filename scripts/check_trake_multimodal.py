from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    metadata_path = ROOT / "data" / "index_siglip2" / "metadata.jsonl"
    if not metadata_path.exists():
        print("[FAIL] Missing SigLIP metadata:", metadata_path)
        raise SystemExit(2)

    metadata_rows = sum(1 for line in metadata_path.open("r", encoding="utf-8") if line.strip())
    print(f"SigLIP rows : {metadata_rows:,}")

    text_db = ROOT / "data" / "index_kis_text" / "kis_text.sqlite3"
    if text_db.exists():
        try:
            with sqlite3.connect(text_db) as conn:
                rows = conn.execute(
                    "SELECT modality, COUNT(*) FROM records GROUP BY modality ORDER BY modality"
                ).fetchall()
                try:
                    schema = conn.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()
                    schema_v = schema[0] if schema else "?"
                except Exception:
                    schema_v = "?"
            print(f"Text index   : READY (schema={schema_v})")
            found = {str(mod): int(count) for mod, count in rows}
            for mod in ("ocr", "asr", "caption"):
                count = found.get(mod, 0)
                state = "READY" if count else "MISSING"
                print(f"  {mod.upper():7s}: {state:7s} records={count:,}")
        except Exception as exc:
            print("Text index   : ERROR", exc)
    else:
        print("Text index   : MISSING")
        print("  OCR/ASR/Caption will fail-open to SigLIP2.")

    obj = ROOT / "data" / "index_objects"
    required = [obj / "offsets.npy", obj / "class_ids.npy", obj / "scores.npy", obj / "classes.json"]
    if all(path.exists() for path in required):
        offsets = np.load(required[0], mmap_mode="r")
        class_ids = np.load(required[1], mmap_mode="r")
        scores = np.load(required[2], mmap_mode="r")
        classes = json.loads(required[3].read_text(encoding="utf-8"))
        aligned = len(offsets) == metadata_rows + 1
        print(
            f"Object index : {'READY' if aligned else 'MISALIGNED'} "
            f"classes={len(classes):,} detections={len(class_ids):,} scores={len(scores):,}"
        )
    else:
        print("Object index : MISSING")

    pe = ROOT / "data" / "index_pe_core"
    feature = pe / "features.npy"
    info = pe / "model_info.json"
    if feature.exists() and info.exists():
        try:
            features = np.load(feature, mmap_mode="r")
            meta = json.loads(info.read_text(encoding="utf-8"))
            aligned = features.ndim == 2 and features.shape[0] == metadata_rows
            complete = meta.get("complete") is not False
            print(
                f"PE-Core      : {'READY' if aligned and complete else 'INVALID'} "
                f"shape={tuple(features.shape)} model={meta.get('model_name', '?')}"
            )
        except Exception as exc:
            print("PE-Core      : ERROR", exc)
    else:
        print("PE-Core      : MISSING (optional; TRAKE skips it automatically)")

    print("\nNormal command:")
    print(r"  python scripts\run_trake.py")
    print("No --ocr/--objects flags are needed; TRAKE v3 routes modalities per event automatically.")


if __name__ == "__main__":
    main()
