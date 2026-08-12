#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src" / "tasks" / "trake" / "pipeline.py"
BACKUP = PIPELINE.with_suffix(PIPELINE.suffix + ".pre_final_dedupe.bak")

MARKER = "TRAKE_FINAL_VIDEO_DEDUPE_V1"
DEDUPE_BLOCK = '        # TRAKE_FINAL_VIDEO_DEDUPE_V1\n        if __vlm_results:\n            __deduped_results: list[dict[str, Any]] = []\n            __seen_video_ids: set[str] = set()\n\n            for __item in __vlm_results:\n                __video_id = str(__item.get("video_id") or "").strip()\n                if __video_id.lower().endswith(".mp4"):\n                    __video_id = __video_id[:-4]\n\n                if not __video_id or __video_id in __seen_video_ids:\n                    continue\n\n                __seen_video_ids.add(__video_id)\n                __deduped_results.append(__item)\n\n            __vlm_results = __deduped_results\n\n'


def check_text(text: str) -> None:
    compile(text, str(PIPELINE), "exec")


def patch(source: str) -> str:
    if MARKER in source:
        return source

    anchor = "        # TRAKE_FINAL_OUTPUT_TIMING_V4\n"
    count = source.count(anchor)
    if count != 1:
        raise RuntimeError(
            f"Could not uniquely find final-output marker; found {count}"
        )

    return source.replace(anchor, DEDUPE_BLOCK + anchor, 1)


def restore() -> None:
    if not BACKUP.exists():
        raise SystemExit("No final-dedupe backup found.")

    shutil.copy2(BACKUP, PIPELINE)
    check_text(PIPELINE.read_text(encoding="utf-8"))
    print("Restored:", PIPELINE)
    print("RESTORE PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        restore()
        return

    if not PIPELINE.exists():
        raise SystemExit(f"Missing: {PIPELINE}")

    source = PIPELINE.read_text(encoding="utf-8")

    try:
        new_source = patch(source)
        check_text(new_source)
    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    print("TRAKE final video dedupe installer")
    print("Patch  : PASS")
    print("Syntax : PASS")

    if args.dry_run:
        print("DRY RUN PASS - no file changed")
        return

    if not BACKUP.exists():
        shutil.copy2(PIPELINE, BACKUP)

    old = PIPELINE.read_bytes()
    try:
        PIPELINE.write_text(new_source, encoding="utf-8")
        check_text(PIPELINE.read_text(encoding="utf-8"))
    except Exception:
        PIPELINE.write_bytes(old)
        raise

    print("INSTALLED: PASS")
    print("Policy: keep first/highest-ranked occurrence of each video_id")


if __name__ == "__main__":
    main()
