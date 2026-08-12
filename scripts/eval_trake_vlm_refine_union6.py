#!/usr/bin/env python
"""
TRAKE targeted 6-case regression test for refine-union patch.

Tests 3 prior regressions:
- L26 medium 01: DANTE #4 -> VLM #11
- L21 easy 02:   DANTE #2 -> VLM #3
- L21 medium 01: DANTE #3 -> VLM #6

Plus 3 controls that should remain good.

Requires:
    scripts/eval_trake_vlm_batch.py

Run:
    python scripts/eval_trake_vlm_refine_union6.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scripts" / "eval_trake_vlm_batch.py"

TEST_CASES = [{'name': 'REGRESSION L26 medium 01', 'gt_video_id': 'L26_V442', 'query': 'A person works with ingredients, later stirs a mixture while it is heated, and afterward drops several round objects into a cold drink.'}, {'name': 'REGRESSION L21 easy 02', 'gt_video_id': 'L21_V005', 'query': 'People cross the water in boats, then officers investigate indoors, and later a large number of packaged boxes are displayed.'}, {'name': 'REGRESSION L21 medium 01', 'gt_video_id': 'L21_V005', 'query': 'People travel over water, later an officer deals with a man inside a room, and afterward a collection of boxes is presented.'}, {'name': 'CONTROL L26 hard 01', 'gt_video_id': 'L26_V442', 'query': 'A person mixes ingredients, later stirs something over heat, and finally adds several round items to a tall cold drink.'}, {'name': 'CONTROL L26 medium 03 rescue', 'gt_video_id': 'L26_V442', 'query': 'Someone mixes food ingredients, subsequently stirs over heat, and finishes by adding round toppings or pieces to a cold drink.'}, {'name': 'CONTROL L21 hard 01', 'gt_video_id': 'L21_V005', 'query': 'A news report shows several small boats moving on a river, later police officers inspect a room, and afterward many cardboard boxes are laid out on the floor.'}]


def main() -> None:
    if not BASE.exists():
        raise SystemExit(
            "Missing scripts/eval_trake_vlm_batch.py"
        )

    spec = importlib.util.spec_from_file_location(
        "trake_vlm_batch_base",
        BASE,
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load evaluator: {BASE}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.DEFAULT_CASES = TEST_CASES

    print("TRAKE Refine-Union Targeted Regression Test")
    print("Cases:", len(TEST_CASES))
    print("3 regressions + 3 controls")
    print()
    module.main()


if __name__ == "__main__":
    main()
