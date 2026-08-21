from __future__ import annotations

import argparse
from pathlib import Path

from src.tasks.kis.temporal import analyze_temporal_kis


def iter_queries(path: Path):
    if path.is_file():
        yield path
        return
    for item in sorted(path.rglob("*-kis.txt")):
        yield item


def main() -> int:
    parser = argparse.ArgumentParser(description="Dry-run the high-confidence temporal-KIS router.")
    parser.add_argument("path", nargs="?", default=".", help="KIS query file or directory")
    parser.add_argument("--min-confidence", type=float, default=0.85)
    args = parser.parse_args()

    root = Path(args.path)
    count = routed = 0
    for path in iter_queries(root):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        plan = analyze_temporal_kis(text)
        count += 1
        active = plan.is_temporal and plan.confidence >= args.min_confidence
        routed += int(active)
        print(f"[{ 'TEMP' if active else 'BASE' }] {path.name} conf={plan.confidence:.2f} reason={plan.reason}")
        if active:
            for stage in plan.stages:
                print(f"  {stage.id}: {stage.text}")
    print(f"\nTemporal routed: {routed}/{count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
