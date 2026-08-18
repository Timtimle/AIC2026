#!/usr/bin/env python
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "third_party" / "perception_models"


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    try:
        import core.vision_encoder.pe  # type: ignore  # noqa: F401
        print("PE-Core runtime already importable; nothing to do.")
        return
    except Exception:
        pass

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/perception_models.git", str(TARGET)])
    else:
        print(f"Using existing checkout: {TARGET}")
    run([sys.executable, "-m", "pip", "install", "-e", str(TARGET)])
    print("PE-Core runtime installed. No image embeddings were regenerated.")


if __name__ == "__main__":
    main()
