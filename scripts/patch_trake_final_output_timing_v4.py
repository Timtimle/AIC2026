#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src" / "tasks" / "trake" / "pipeline.py"

MARKER = "TRAKE_FINAL_OUTPUT_TIMING_V4"
BACKUP = PIPELINE.with_suffix(PIPELINE.suffix + ".pre_final_v4.bak")


def syntax_check_text(text: str) -> None:
    compile(text, str(PIPELINE), "exec")


def syntax_check_file() -> None:
    syntax_check_text(PIPELINE.read_text(encoding="utf-8"))


def patch_vlm_block(source: str) -> str:
    if MARKER in source:
        return source

    old = """        # TRAKE_VLM_PIPELINE
        __vlm_results = aligned_results
        if getattr(self.config, 'use_vlm_reranker', False):
            from .vlm_reranker import rerank_dante_results
            __vlm_results, __vlm_meta = rerank_dante_results(
                query=query,
                decomposition=decomposition.to_dict(),
                results=aligned_results,
                config=self.config,
            )
"""

    new = """        # TRAKE_VLM_PIPELINE
        __vlm_results = aligned_results
        __vlm_meta = {"elapsed_seconds": 0.0}
        if getattr(self.config, 'use_vlm_reranker', False):
            from .vlm_reranker import rerank_dante_results
            __vlm_results, __vlm_meta = rerank_dante_results(
                query=query,
                decomposition=decomposition.to_dict(),
                results=aligned_results,
                config=self.config,
            )

        # TRAKE_FINAL_OUTPUT_TIMING_V4
        timing["core_total"] = timing["total"]
        timing["vlm_rerank"] = float(
            __vlm_meta.get("elapsed_seconds", 0.0) or 0.0
        )
        timing["total_end_to_end"] = time.perf_counter() - total_start
"""

    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 installed TRAKE VLM block, found {count}"
        )

    return source.replace(old, new, 1)


def patch_summary(source: str) -> str:
    old_heading = 'print("\\n=== DANTE TOP VIDEOS ===")'
    count = source.count(old_heading)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 DANTE summary heading, found {count}"
        )

    source = source.replace(
        old_heading,
        'print("\\n=== TRAKE FINAL TOP VIDEOS ===")',
        1,
    )

    # Locate only the result loop inside print_summary(), after the new heading.
    heading_pos = source.index("=== TRAKE FINAL TOP VIDEOS ===")
    tail = source[heading_pos:]

    pattern = re.compile(
        r'(?m)^(?P<indent>[ \t]*)for\s+rank\s*,\s*result\s+in\s+enumerate\('
        r'payload\["results"\]\s*,\s*start\s*=\s*1\s*\)\s*:\s*$'
    )
    match = pattern.search(tail)
    if match is None:
        # Accept payload.get(...) variant too.
        pattern2 = re.compile(
            r'(?m)^(?P<indent>[ \t]*)for\s+rank\s*,\s*result\s+in\s+enumerate\('
            r'payload\.get\("results"\)[^)]*\)\s*:\s*$'
        )
        match = pattern2.search(tail)

    if match is None:
        raise RuntimeError(
            "Could not find final result loop in TrakePipeline.print_summary()"
        )

    absolute_start = heading_pos + match.start()
    line_end = source.find("\n", absolute_start)
    if line_end < 0:
        raise RuntimeError("Could not find result-loop line ending")

    indent = match.group("indent")
    body = indent + "    "

    insertion = (
        "\n"
        + f"{body}if result.get('vlm_score') is not None:\n"
        + f"{body}    __before = result.get('dante_rank_before_vlm')\n"
        + f"{body}    __before_text = f'#{{__before}}' if __before is not None else '?'\n"
        + f"{body}    print(\n"
        + f"{body}        f'    [VLM] score={{float(result.get(\"vlm_score\", 0.0)):.1f}} '\n"
        + f"{body}        f'| DANTE_RANK={{__before_text}} '\n"
        + f"{body}        f'| phase={{result.get(\"vlm_phase\", \"?\")}}'\n"
        + f"{body}    )\n"
        + f"{body}    if result.get('vlm_reason'):\n"
        + f"{body}        print(f'    [VLM] {{result[\"vlm_reason\"]}}')"
    )

    return source[:line_end] + insertion + source[line_end:]


def restore() -> None:
    if not BACKUP.exists():
        raise SystemExit(f"Backup not found: {BACKUP}")
    shutil.copy2(BACKUP, PIPELINE)
    syntax_check_file()
    print("RESTORED: PASS")
    print("Target:", PIPELINE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    if args.restore:
        restore()
        return

    print("TRAKE final output + timing patch v4")

    if not PIPELINE.exists():
        raise SystemExit(f"Missing: {PIPELINE}")

    source = PIPELINE.read_text(encoding="utf-8")

    try:
        patched = patch_vlm_block(source)
        print("VLM timing block .... PASS")

        patched = patch_summary(patched)
        print("Final summary ....... PASS")

        syntax_check_text(patched)
        print("Syntax check ........ PASS")
    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    if args.dry_run:
        print("\nDRY RUN PASS - no file changed")
        return

    if not BACKUP.exists():
        shutil.copy2(PIPELINE, BACKUP)

    original = PIPELINE.read_bytes()
    try:
        PIPELINE.write_text(patched, encoding="utf-8")
        syntax_check_file()
    except Exception:
        PIPELINE.write_bytes(original)
        raise

    print("\nPATCHED: PASS")
    print("Target :", PIPELINE)
    print("Backup :", BACKUP)
    print("\nNow run:")
    print(r"  python scripts\run_trake.py")


if __name__ == "__main__":
    main()
