from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.trake import TrakePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TRAKE with fast core-only or deep VLM verification")
    p.add_argument("--mode", choices=("fast", "deep"), default="fast")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[TRAKE] optimized multimodal | mode={args.mode} | FAST skips VLM, DEEP verifies Top-N")
    pipeline = TrakePipeline()

    while True:
        query = input("\nTRAKE query Vietnamese/English (blank to exit): ").strip()
        if not query:
            break

        try:
            payload = pipeline.run(query, mode=args.mode)
            pipeline.print_summary(payload)
            output_path = pipeline.save(payload)
            print("\nSaved:", output_path)
        except Exception as exc:
            print("ERROR:", exc)


if __name__ == "__main__":
    main()
