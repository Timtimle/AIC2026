#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "One-time AIC2026 runtime preparation: validate existing raw ASR/PE, "
            "align/import PE, rebuild OCR+ASR FTS v5, and build sparse object postings."
        )
    )
    p.add_argument("--skip-pe", action="store_true")
    p.add_argument("--skip-text", action="store_true")
    p.add_argument("--skip-object-postings", action="store_true")
    p.add_argument("--no-replace", action="store_true", help="Refuse to replace prepared indexes")
    return p.parse_args()


def run(*args: str) -> None:
    cmd = [PYTHON, *args]
    print("\n>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def validate_raw() -> dict[str, object]:
    report: dict[str, object] = {}
    asr = ROOT / "data" / "asr" / "asr.jsonl"
    pe_feat = ROOT / "data" / "pecore" / "pecore_features.npy"
    pe_meta = ROOT / "data" / "pecore" / "pecore_metadata.jsonl"
    sig_meta = ROOT / "data" / "index_siglip2" / "metadata.jsonl"

    report["asr_exists"] = asr.exists()
    report["pe_features_exists"] = pe_feat.exists()
    report["pe_metadata_exists"] = pe_meta.exists()
    report["siglip_metadata_exists"] = sig_meta.exists()

    if asr.exists():
        rows = 0
        bad = 0
        non_object = 0
        missing_video = 0
        missing_text = 0
        bad_time_range = 0
        videos: set[str] = set()
        first = None
        with asr.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                try:
                    value = json.loads(line)
                except Exception:
                    bad += 1
                    continue
                if not isinstance(value, dict):
                    non_object += 1
                    continue
                if first is None:
                    first = value
                vid = str(value.get("video_id") or "").strip()
                text = str(value.get("text") or "").strip()
                if not vid:
                    missing_video += 1
                else:
                    videos.add(vid.removesuffix(".mp4"))
                if not text:
                    missing_text += 1
                try:
                    start = value.get("start_sec")
                    end = value.get("end_sec")
                    if start is not None and end is not None and float(end) < float(start):
                        bad_time_range += 1
                except Exception:
                    bad_time_range += 1
        report["asr_rows"] = rows
        report["asr_bad_json"] = bad
        report["asr_non_object"] = non_object
        report["asr_missing_video"] = missing_video
        report["asr_missing_text"] = missing_text
        report["asr_bad_time_range"] = bad_time_range
        report["asr_unique_videos"] = len(videos)
        if isinstance(first, dict):
            report["asr_fields"] = sorted(first.keys())

    if pe_feat.exists():
        arr = np.load(pe_feat, mmap_mode="r")
        report["pe_shape"] = list(arr.shape)
        report["pe_dtype"] = str(arr.dtype)
    if pe_meta.exists():
        with pe_meta.open("r", encoding="utf-8-sig") as f:
            report["pe_metadata_rows"] = sum(1 for line in f if line.strip())
    if sig_meta.exists():
        with sig_meta.open("r", encoding="utf-8") as f:
            report["siglip_metadata_rows"] = sum(1 for line in f if line.strip())
    return report


def main() -> None:
    args = parse_args()
    report = validate_raw()
    print("=== RAW DATA CHECK ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("asr_bad_json", 0) or report.get("asr_non_object", 0):
        raise SystemExit("ASR JSONL contains malformed/non-object rows; refusing to prepare runtime")
    if report.get("asr_missing_video", 0) or report.get("asr_bad_time_range", 0):
        raise SystemExit("ASR JSONL has missing video IDs or invalid segment time ranges; refusing unsafe import")

    replace = [] if args.no_replace else ["--replace"]
    if not args.skip_pe:
        if not (report.get("pe_features_exists") and report.get("pe_metadata_exists")):
            print("[SKIP] Raw PE files missing: data/pecore/pecore_{features.npy,metadata.jsonl}")
        else:
            run("scripts/import_pecore_index.py", *replace)

    if not args.skip_text:
        if not report.get("asr_exists"):
            print("[WARN] ASR missing; --auto will still build from any OCR/caption data present")
        run("scripts/build_kis_text_index.py", "--auto", *replace)

    if not args.skip_object_postings:
        object_root = ROOT / "data" / "index_objects"
        if (object_root / "offsets.npy").exists():
            run("scripts/build_object_postings.py", "--min-score", "0.20", *replace)
        else:
            print("[SKIP] Object detector index missing")

    print("\n=== FINAL INDEX VALIDATION ===")
    run("scripts/validate_kis_data.py")

    print("\n=== PREPARED RUNTIME PASS ===")
    print("Next: python scripts/run_ui.py")
    try:
        import core.vision_encoder.pe  # type: ignore  # noqa: F401
        print("PE query encoder: installed")
    except Exception:
        print("PE query encoder: NOT installed")
        print("Install once with: python scripts/install_pecore_runtime.py")
        print("KIS still fails open to SigLIP/OCR/ASR/Object until PE runtime is installed.")


if __name__ == "__main__":
    main()
