#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "src" / "tasks" / "trake" / "pipeline.py"
RUN = ROOT / "scripts" / "run_trake.py"

MARKER_TIMING = "TRAKE_VLM_TIMING_V3"
MARKER_PRINT = "TRAKE_FINAL_PRINT_V3"


def bak(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".pre_final_v3.bak")


def compile_text(text: str, path: Path) -> None:
    compile(text, str(path), "exec")


def compile_file(path: Path) -> None:
    compile_text(path.read_text(encoding="utf-8"), path)


def find_call_end(source: str, start: int) -> int:
    open_pos = source.find("(", start)
    if open_pos < 0:
        raise RuntimeError("Could not find '(' for rerank_dante_results call")

    depth = 0
    quote = None
    escaped = False

    for i in range(open_pos, len(source)):
        ch = source[i]

        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue

        if ch in ("'", '"'):
            quote = ch
            continue

        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1

    raise RuntimeError("Unclosed rerank_dante_results(...) call")


def patch_pipeline(source: str) -> str:
    if MARKER_TIMING in source:
        print("Timing already patched.")
        return source

    needle = "__vlm_results, __vlm_meta = rerank_dante_results("
    count = source.count(needle)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 direct VLM rerank call, found {count}"
        )

    matches = re.findall(
        r'["\']timing["\']\s*:\s*([A-Za-z_][A-Za-z0-9_]*)',
        source,
    )
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely discover timing variable; found {matches}"
        )
    timing_var = matches[0]

    start = source.index(needle)
    call_end = find_call_end(source, start)

    newline = source.find("\n", call_end)
    if newline < 0:
        newline = call_end

    line_start = source.rfind("\n", 0, start) + 1
    assignment_line = source[line_start:start]
    indent = assignment_line[: len(assignment_line) - len(assignment_line.lstrip())]

    block = (
        "\n"
        + f"{indent}# {MARKER_TIMING}\n"
        + f"{indent}__core_total = float({timing_var}.get('total', 0.0) or 0.0)\n"
        + f"{indent}__vlm_seconds = float(__vlm_meta.get('elapsed_seconds', 0.0) or 0.0)\n"
        + f"{indent}{timing_var}['core_total'] = __core_total\n"
        + f"{indent}{timing_var}['vlm_rerank'] = __vlm_seconds\n"
        + f"{indent}{timing_var}['total_end_to_end'] = __core_total + __vlm_seconds"
    )

    return source[:newline] + block + source[newline:]


def patch_run(source: str) -> str:
    if MARKER_PRINT in source:
        print("Final output already patched.")
        return source

    old_heading = "=== DANTE TOP VIDEOS ==="
    count = source.count(old_heading)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly 1 DANTE heading, found {count}"
        )

    source = source.replace(
        old_heading,
        "=== TRAKE FINAL TOP VIDEOS ===",
        1,
    )

    heading_pos = source.index("=== TRAKE FINAL TOP VIDEOS ===")
    tail = source[heading_pos:]

    loop_match = re.search(
        r'(?m)^(?P<indent>[ \t]*)for\s+rank\s*,\s*result\s+in\s+enumerate\([^\n]+\):\s*$',
        tail,
    )
    if not loop_match:
        raise RuntimeError(
            "Could not find `for rank, result in enumerate(...):` after final heading"
        )

    absolute_start = heading_pos + loop_match.start()
    line_end = source.find("\n", absolute_start)
    if line_end < 0:
        raise RuntimeError("Could not find end of result loop line")

    indent = loop_match.group("indent")
    body = indent + "    "

    insertion = (
        "\n"
        + f"{body}# {MARKER_PRINT}\n"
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
    restored = 0
    for path in (PIPELINE, RUN):
        backup = bak(path)
        if backup.exists():
            shutil.copy2(backup, path)
            compile_file(path)
            print("Restored:", path)
            restored += 1
    if restored == 0:
        raise SystemExit("No v3 backups found.")
    print("RESTORE PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        restore()
        return

    print("TRAKE final output + timing patch v3", flush=True)

    if not PIPELINE.exists():
        raise SystemExit(f"Missing: {PIPELINE}")
    if not RUN.exists():
        raise SystemExit(f"Missing: {RUN}")

    try:
        p_source = PIPELINE.read_text(encoding="utf-8")
        r_source = RUN.read_text(encoding="utf-8")
        print("Read files .......... PASS", flush=True)

        p_new = patch_pipeline(p_source)
        print("Direct VLM timing ... PASS", flush=True)

        r_new = patch_run(r_source)
        print("Final output ........ PASS", flush=True)

        compile_text(p_new, PIPELINE)
        compile_text(r_new, RUN)
        print("Syntax checks ....... PASS", flush=True)
    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    if args.dry_run:
        print("\nDRY RUN PASS - no file changed")
        return

    for path in (PIPELINE, RUN):
        backup = bak(path)
        if not backup.exists():
            shutil.copy2(path, backup)

    old_p = PIPELINE.read_bytes()
    old_r = RUN.read_bytes()

    try:
        PIPELINE.write_text(p_new, encoding="utf-8")
        RUN.write_text(r_new, encoding="utf-8")
        compile_file(PIPELINE)
        compile_file(RUN)
    except Exception:
        PIPELINE.write_bytes(old_p)
        RUN.write_bytes(old_r)
        raise

    print("\nPATCHED: PASS")
    print("Now run:")
    print(r"  python scripts\run_trake.py")


if __name__ == "__main__":
    main()
