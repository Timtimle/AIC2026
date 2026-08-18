from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_pecore_import_reorders_to_canonical_rows(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    canonical = [
        {"video_id": "L01_V001", "keyframe_id": "0001"},
        {"video_id": "L01_V001", "keyframe_id": "0002"},
        {"video_id": "L02_V001", "keyframe_id": "0001"},
    ]
    raw_meta = [canonical[2], canonical[0], canonical[1]]
    # Each row has a unique marker so incorrect row-order assumptions are obvious.
    features = np.zeros((3, 1024), dtype=np.float16)
    features[0, 0] = 30
    features[1, 0] = 10
    features[2, 0] = 20
    # Importer rejects zero vectors; keep all rows nonzero without obscuring marker.
    features[:, 1] = 1

    feature_path = tmp_path / "pecore_features.npy"
    raw_meta_path = tmp_path / "pecore_metadata.jsonl"
    canonical_path = tmp_path / "canonical.jsonl"
    out = tmp_path / "prepared"
    np.save(feature_path, features)
    _write_jsonl(raw_meta_path, raw_meta)
    _write_jsonl(canonical_path, canonical)

    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "import_pecore_index.py"),
            "--features", str(feature_path),
            "--metadata", str(raw_meta_path),
            "--canonical-metadata", str(canonical_path),
            "--out-dir", str(out),
            "--replace",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )

    prepared = np.load(out / "features.npy")
    np.testing.assert_array_equal(prepared[:, 0], np.array([10, 20, 30], dtype=np.float16))
    info = json.loads((out / "model_info.json").read_text(encoding="utf-8"))
    assert info["alignment_verified"] is True
    assert info["alignment_report"]["matched"] == 3
    assert info["alignment_report"]["order_mismatch_rows"] > 0
    assert info["model_name"] == "PE-Core-L14-336"


def test_pecore_import_rejects_missing_key(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    canonical = [
        {"video_id": "L01_V001", "keyframe_id": "0001"},
        {"video_id": "L01_V001", "keyframe_id": "0002"},
    ]
    raw_meta = [
        canonical[0],
        {"video_id": "L99_V999", "keyframe_id": "9999"},
    ]
    features = np.ones((2, 1024), dtype=np.float16)
    feature_path = tmp_path / "f.npy"
    raw_meta_path = tmp_path / "raw.jsonl"
    canonical_path = tmp_path / "canonical.jsonl"
    np.save(feature_path, features)
    _write_jsonl(raw_meta_path, raw_meta)
    _write_jsonl(canonical_path, canonical)

    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "import_pecore_index.py"),
            "--features", str(feature_path),
            "--metadata", str(raw_meta_path),
            "--canonical-metadata", str(canonical_path),
            "--out-dir", str(tmp_path / "out"),
            "--replace",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "one-to-one" in (proc.stdout + proc.stderr)
