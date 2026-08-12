#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAKE = ROOT / "src" / "tasks" / "trake"
CONFIG = TRAKE / "config.py"
PIPELINE = TRAKE / "pipeline.py"

CONFIG_BAK = CONFIG.with_suffix(CONFIG.suffix + ".pre_dante_safety.bak")
PIPELINE_BAK = PIPELINE.with_suffix(PIPELINE.suffix + ".pre_dante_safety.bak")

MARKER = "TRAKE_DANTE_TOP3_SAFETY_V1"
PIPELINE_BLOCK = '        # TRAKE_DANTE_TOP3_SAFETY_V1\n        if (\n            getattr(self.config, "use_vlm_reranker", False)\n            and getattr(self.config, "use_dante_topk_safety", True)\n            and __vlm_results\n            and aligned_results\n        ):\n            __protect_k = max(\n                0,\n                int(getattr(self.config, "dante_safety_top_k", 3)),\n            )\n            __final_k = max(\n                __protect_k,\n                int(getattr(self.config, "dante_safety_final_k", 5)),\n            )\n            __final_k = min(__final_k, len(__vlm_results))\n\n            def __vid(item: dict[str, Any]) -> str:\n                value = str(item.get("video_id") or "").strip()\n                if value.lower().endswith(".mp4"):\n                    value = value[:-4]\n                return value\n\n            __protected_order = [\n                __vid(item)\n                for item in aligned_results[:__protect_k]\n                if __vid(item)\n            ]\n            __protected = set(__protected_order)\n\n            __top = list(__vlm_results[:__final_k])\n            __top_ids = {__vid(item) for item in __top}\n\n            for __protected_id in __protected_order:\n                if __protected_id in __top_ids:\n                    continue\n\n                __candidate = next(\n                    (\n                        item\n                        for item in __vlm_results\n                        if __vid(item) == __protected_id\n                    ),\n                    None,\n                )\n                if __candidate is None:\n                    continue\n\n                __replace_index = None\n                for __j in range(len(__top) - 1, -1, -1):\n                    if __vid(__top[__j]) not in __protected:\n                        __replace_index = __j\n                        break\n\n                if __replace_index is None:\n                    break\n\n                __top_ids.discard(__vid(__top[__replace_index]))\n                __top[__replace_index] = __candidate\n                __top_ids.add(__protected_id)\n\n            __selected_ids = {__vid(item) for item in __top}\n            __remainder = [\n                item\n                for item in __vlm_results\n                if __vid(item) not in __selected_ids\n            ]\n            __vlm_results = __top + __remainder\n\n'


def check_text(text: str, path: Path) -> None:
    compile(text, str(path), "exec")


def check_file(path: Path) -> None:
    check_text(path.read_text(encoding="utf-8"), path)


def patch_config(source: str) -> str:
    if "use_dante_topk_safety" in source:
        return source

    anchors = [
        "    vlm_refine_pool_max: int = 8",
        "    vlm_refine_dante_top: int = 5",
        "    vlm_refine_top: int = 5",
    ]
    anchor = next((x for x in anchors if source.count(x) == 1), None)
    if anchor is None:
        raise RuntimeError("Could not find TrakeConfig VLM insertion point")

    replacement = (
        anchor
        + "\n    use_dante_topk_safety: bool = True"
        + "\n    dante_safety_top_k: int = 3"
        + "\n    dante_safety_final_k: int = 5"
    )
    return source.replace(anchor, replacement, 1)


def patch_pipeline(source: str) -> str:
    if MARKER in source:
        return source

    anchor = "        # TRAKE_FINAL_OUTPUT_TIMING_V4\n"
    count = source.count(anchor)
    if count != 1:
        raise RuntimeError(
            f"Could not uniquely find TRAKE_FINAL_OUTPUT_TIMING_V4 marker; found {count}"
        )

    return source.replace(anchor, PIPELINE_BLOCK + anchor, 1)


def restore() -> None:
    restored = 0

    if CONFIG_BAK.exists():
        shutil.copy2(CONFIG_BAK, CONFIG)
        check_file(CONFIG)
        print("Restored:", CONFIG)
        restored += 1

    if PIPELINE_BAK.exists():
        shutil.copy2(PIPELINE_BAK, PIPELINE)
        check_file(PIPELINE)
        print("Restored:", PIPELINE)
        restored += 1

    if not restored:
        raise SystemExit("No DANTE-safety backups found.")

    print("RESTORE PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        restore()
        return

    print("TRAKE DANTE Top-3 -> Final Top-5 safety installer")

    for path in (CONFIG, PIPELINE):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    config_source = CONFIG.read_text(encoding="utf-8")
    pipeline_source = PIPELINE.read_text(encoding="utf-8")

    try:
        new_config = patch_config(config_source)
        print("Config patch ....... PASS")

        new_pipeline = patch_pipeline(pipeline_source)
        print("Pipeline hook ...... PASS")

        check_text(new_config, CONFIG)
        check_text(new_pipeline, PIPELINE)
        print("Syntax checks ...... PASS")

    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    if args.dry_run:
        print("\nDRY RUN PASS - no files changed")
        return

    if not CONFIG_BAK.exists():
        shutil.copy2(CONFIG, CONFIG_BAK)
    if not PIPELINE_BAK.exists():
        shutil.copy2(PIPELINE, PIPELINE_BAK)

    old_config = CONFIG.read_bytes()
    old_pipeline = PIPELINE.read_bytes()

    try:
        CONFIG.write_text(new_config, encoding="utf-8")
        PIPELINE.write_text(new_pipeline, encoding="utf-8")
        check_file(CONFIG)
        check_file(PIPELINE)
    except Exception:
        CONFIG.write_bytes(old_config)
        PIPELINE.write_bytes(old_pipeline)
        raise

    print("\nINSTALLED: PASS")
    print("  VLM remains primary")
    print("  DANTE Top-3 protected inside Final Top-5")
    print("  VLM Top-1 is not forced")
    print("  No retrieval / DANTE / rescue / model changes")


if __name__ == "__main__":
    main()
