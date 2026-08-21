#!/usr/bin/env python
"""
TRAKE Phase-1 robustness benchmark: 24 query variants.

This is NOT a global benchmark yet: it stress-tests two known GT videos
(L26_V442 and L21_V005) across easy/medium/hard/generic paraphrases.

It reuses scripts/eval_trake_vlm_batch.py, so the pipeline/index is loaded once.

Usage:
    python scripts/eval_trake_vlm_benchmark24.py

Quick smoke test:
    python scripts/eval_trake_vlm_benchmark24.py --limit 4

Model override still works:
    python scripts/eval_trake_vlm_benchmark24.py --model gpt-5.6-sol
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scripts" / "eval_trake_vlm_batch.py"

BENCHMARK_CASES = [{'name': 'L26 easy 01', 'gt_video_id': 'L26_V442', 'query': 'A person mixes ingredients, then stirs them while heating, and finally puts several round items into a tall cold drink.'}, {'name': 'L26 easy 02', 'gt_video_id': 'L26_V442', 'query': 'Someone prepares a mixture, later stirs something over a heat source, then adds multiple round pieces to a tall chilled beverage.'}, {'name': 'L26 easy 03', 'gt_video_id': 'L26_V442', 'query': 'A cooking sequence shows ingredients being mixed, something stirred over heat, and round items added to a tall cold beverage.'}, {'name': 'L26 medium 01', 'gt_video_id': 'L26_V442', 'query': 'A person works with ingredients, later stirs a mixture while it is heated, and afterward drops several round objects into a cold drink.'}, {'name': 'L26 medium 02', 'gt_video_id': 'L26_V442', 'query': 'First ingredients are combined, then something is stirred during heating, and later small round items are placed into a tall beverage.'}, {'name': 'L26 medium 03', 'gt_video_id': 'L26_V442', 'query': 'Someone mixes food ingredients, subsequently stirs over heat, and finishes by adding round toppings or pieces to a cold drink.'}, {'name': 'L26 hard 01', 'gt_video_id': 'L26_V442', 'query': 'A person mixes ingredients, later stirs something over heat, and finally adds several round items to a tall cold drink.'}, {'name': 'L26 hard 02', 'gt_video_id': 'L26_V442', 'query': 'Hands combine some ingredients, later work a mixture near a heat source, and eventually put multiple circular items into a chilled beverage.'}, {'name': 'L26 hard 03', 'gt_video_id': 'L26_V442', 'query': 'The sequence begins with preparing a mixture, continues with stirring during cooking, and ends with small rounded items being added to a drink.'}, {'name': 'L26 generic 01', 'gt_video_id': 'L26_V442', 'query': 'Someone prepares something, later works with it while heating, and afterward adds several small items to a beverage.'}, {'name': 'L26 generic 02', 'gt_video_id': 'L26_V442', 'query': 'A person handles ingredients, later does something over heat, and finally places multiple objects into a cold container of liquid.'}, {'name': 'L26 generic 03', 'gt_video_id': 'L26_V442', 'query': 'First there is food preparation, then a heated action, and finally several small objects are put into a drink.'}, {'name': 'L21 easy 01', 'gt_video_id': 'L21_V005', 'query': 'A news report shows people traveling in small boats on a river, later police inspect a room, and afterward many cardboard boxes are shown together.'}, {'name': 'L21 easy 02', 'gt_video_id': 'L21_V005', 'query': 'People cross the water in boats, then officers investigate indoors, and later a large number of packaged boxes are displayed.'}, {'name': 'L21 easy 03', 'gt_video_id': 'L21_V005', 'query': 'Several people move across a river in boats, later authorities examine something inside a building, then many boxes or packages are shown.'}, {'name': 'L21 medium 01', 'gt_video_id': 'L21_V005', 'query': 'People travel over water, later an officer deals with a man inside a room, and afterward a collection of boxes is presented.'}, {'name': 'L21 medium 02', 'gt_video_id': 'L21_V005', 'query': 'A group moves across water, authorities later inspect an indoor location, and many small packages are subsequently displayed together.'}, {'name': 'L21 medium 03', 'gt_video_id': 'L21_V005', 'query': 'The report first shows boats carrying people, then an indoor investigation, and finally numerous packaged items arranged together.'}, {'name': 'L21 hard 01', 'gt_video_id': 'L21_V005', 'query': 'A news report shows several small boats moving on a river, later police officers inspect a room, and afterward many cardboard boxes are laid out on the floor.'}, {'name': 'L21 hard 02', 'gt_video_id': 'L21_V005', 'query': 'People travel across the water in round boats, later an officer questions a man indoors, and afterward the report shows a large pile of packaged boxes.'}, {'name': 'L21 hard 03', 'gt_video_id': 'L21_V005', 'query': 'Several people move across water, later authorities investigate something inside a building, and afterward many small packages are displayed together.'}, {'name': 'L21 generic 01', 'gt_video_id': 'L21_V005', 'query': 'People move through an outdoor environment, later officials examine something indoors, and afterward many items are shown together.'}, {'name': 'L21 generic 02', 'gt_video_id': 'L21_V005', 'query': 'A group travels somewhere, later authorities investigate inside a building, and finally a large collection of objects is displayed.'}, {'name': 'L21 generic 03', 'gt_video_id': 'L21_V005', 'query': 'First several people are traveling, then an indoor official activity occurs, and later many small objects appear together.'}]


def main() -> None:
    if not BASE.exists():
        raise SystemExit(
            "Missing scripts/eval_trake_vlm_batch.py. "
            "Keep this benchmark script next to the evaluator."
        )

    spec = importlib.util.spec_from_file_location(
        "trake_vlm_batch_base",
        BASE,
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load evaluator: {BASE}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.DEFAULT_CASES = BENCHMARK_CASES

    print("TRAKE Phase-1 Robustness Benchmark")
    print("Cases:", len(BENCHMARK_CASES))
    print("GT videos: L26_V442, L21_V005")
    print("Buckets: easy / medium / hard / generic")
    print()
    print(
        "NOTE: This measures paraphrase/query robustness around two known GTs; "
        "it does not yet prove global generalization."
    )
    print()

    module.main()


if __name__ == "__main__":
    main()
