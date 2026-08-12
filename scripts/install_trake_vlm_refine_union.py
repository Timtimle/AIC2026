#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAKE = ROOT / "src" / "tasks" / "trake"
CONFIG = TRAKE / "config.py"
VLM = TRAKE / "vlm_reranker.py"

CONFIG_BAK = CONFIG.with_suffix(CONFIG.suffix + ".pre_refine_union.bak")
VLM_BAK = VLM.with_suffix(VLM.suffix + ".pre_refine_union.bak")

MARKER = "TRAKE_VLM_REFINE_UNION_V1"


def check_text(text: str, path: Path) -> None:
    compile(text, str(path), "exec")


def check_file(path: Path) -> None:
    check_text(path.read_text(encoding="utf-8"), path)


def patch_config(source: str) -> str:
    if "vlm_refine_dante_top" in source:
        return source

    anchors = [
        "    vlm_refine_frame_radius: int = 4",
        "    vlm_refine_frames_per_event: int = 3",
        "    vlm_refine_top: int = 5",
    ]
    anchor = next((a for a in anchors if source.count(a) == 1), None)
    if anchor is None:
        raise RuntimeError("Could not uniquely find VLM config insertion point")

    addition = (
        anchor
        + "\n    vlm_refine_dante_top: int = 5"
        + "\n    vlm_refine_pool_max: int = 8"
    )
    return source.replace(anchor, addition, 1)


def patch_runtime_config(source: str) -> str:
    if "refine_dante_top = max(" in source:
        return source

    anchor = '''    refine_frame_radius = max(
        1,
        int(getattr(config, "vlm_refine_frame_radius", 4)),
    )
'''
    if source.count(anchor) != 1:
        raise RuntimeError(
            "Could not uniquely find multi-frame runtime config block"
        )

    addition = anchor + '''    refine_dante_top = max(
        0,
        int(getattr(config, "vlm_refine_dante_top", 5)),
    )
    refine_pool_max = max(
        refine_top,
        int(getattr(config, "vlm_refine_pool_max", 8)),
    )
'''
    return source.replace(anchor, addition, 1)


def patch_refine_pool(source: str) -> str:
    if MARKER in source:
        return source

    old = '''        for coarse_row in coarse_rows[:refine_top]:
            refine_row = dict(coarse_row)
'''
    if source.count(old) != 1:
        raise RuntimeError(
            "Could not uniquely find current multi-frame refine loop; "
            f"found {source.count(old)} matches"
        )

    new = '''        # TRAKE_VLM_REFINE_UNION_V1
        __dante_top_video_ids = {
            _video_id(item.get("video_id"))
            for item in results[:refine_dante_top]
        }

        __refine_pool: list[dict[str, Any]] = []
        __seen_refine_videos: set[str] = set()

        def __add_refine_row(row: dict[str, Any]) -> None:
            if len(__refine_pool) >= refine_pool_max:
                return
            vid = _video_id(row["result"].get("video_id"))
            if not vid or vid in __seen_refine_videos:
                return
            __seen_refine_videos.add(vid)
            __refine_pool.append(row)

        for __row in coarse_rows[:refine_top]:
            __add_refine_row(__row)

        for __row in coarse_rows:
            if len(__refine_pool) >= refine_pool_max:
                break
            __vid = _video_id(__row["result"].get("video_id"))
            if __vid in __dante_top_video_ids:
                __add_refine_row(__row)

        print(
            f"[VLM] refine union pool: {len(__refine_pool)} candidate(s) "
            f"| coarse_top={refine_top} "
            f"| dante_top={refine_dante_top} "
            f"| cap={refine_pool_max}"
        )

        for coarse_row in __refine_pool:
            refine_row = dict(coarse_row)
'''
    return source.replace(old, new, 1)


def patch_meta(source: str) -> str:
    if '"refine_dante_top": refine_dante_top' in source:
        return source

    anchor = '''        "refine_frame_radius": refine_frame_radius,
        "elapsed_seconds": elapsed,
'''
    if source.count(anchor) != 1:
        return source

    replacement = '''        "refine_frame_radius": refine_frame_radius,
        "refine_dante_top": refine_dante_top,
        "refine_pool_max": refine_pool_max,
        "elapsed_seconds": elapsed,
'''
    return source.replace(anchor, replacement, 1)


def restore() -> None:
    restored = 0

    if CONFIG_BAK.exists():
        shutil.copy2(CONFIG_BAK, CONFIG)
        check_file(CONFIG)
        print("Restored:", CONFIG)
        restored += 1

    if VLM_BAK.exists():
        shutil.copy2(VLM_BAK, VLM)
        check_file(VLM)
        print("Restored:", VLM)
        restored += 1

    if not restored:
        raise SystemExit("No refine-union backups found.")

    print("RESTORE PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        restore()
        return

    print("TRAKE VLM refine-union installer")

    for path in (CONFIG, VLM):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    config_source = CONFIG.read_text(encoding="utf-8")
    vlm_source = VLM.read_text(encoding="utf-8")

    try:
        new_config = patch_config(config_source)
        print("Config fields ......... PASS")

        new_vlm = patch_runtime_config(vlm_source)
        print("Runtime config ........ PASS")

        new_vlm = patch_refine_pool(new_vlm)
        print("Refine union hook ..... PASS")

        new_vlm = patch_meta(new_vlm)

        check_text(new_config, CONFIG)
        check_text(new_vlm, VLM)
        print("Syntax checks ......... PASS")

    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    if args.dry_run:
        print("\nDRY RUN PASS - no files changed")
        print("Expected refine pool: coarse Top-5 U DANTE Top-5, cap=8")
        return

    if not CONFIG_BAK.exists():
        shutil.copy2(CONFIG, CONFIG_BAK)
    if not VLM_BAK.exists():
        shutil.copy2(VLM, VLM_BAK)

    old_config = CONFIG.read_bytes()
    old_vlm = VLM.read_bytes()

    try:
        CONFIG.write_text(new_config, encoding="utf-8")
        VLM.write_text(new_vlm, encoding="utf-8")
        check_file(CONFIG)
        check_file(VLM)
    except Exception:
        CONFIG.write_bytes(old_config)
        VLM.write_bytes(old_vlm)
        raise

    print("\nINSTALLED: PASS")
    print("  coarse Top-20        : unchanged")
    print("  refine pool          : coarse Top-5 U DANTE Top-5")
    print("  refine pool cap      : 8")
    print("  multi-frame evidence : unchanged (3 frames/event)")
    print("  Global SigLIP rescue : unchanged")
    print("  models               : unchanged")
    print("\nRun exactly one benchmark:")
    print(r"  python scripts\eval_trake_vlm_benchmark24.py")


if __name__ == "__main__":
    main()
