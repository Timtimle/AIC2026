from __future__ import annotations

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


def main() -> None:
    print("[TRAKE] Modular core v2 - GPT-5.6 Sol decomposer")
    pipeline = TrakePipeline()

    while True:
        query = input("\nTRAKE query Vietnamese/English (blank to exit): ").strip()
        if not query:
            break

        try:
            payload = pipeline.run(query)
            pipeline.print_summary(payload)
            output_path = pipeline.save(payload)
            print("\nSaved:", output_path)
        except Exception as exc:
            print("ERROR:", exc)


if __name__ == "__main__":
    main()
