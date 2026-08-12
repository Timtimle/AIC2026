#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src" / "tasks" / "trake" / "event_retrieval.py"
BACKUP = TARGET.with_name(TARGET.name + ".object_on.bak")

TOKEN = "self.config.use_object_shortlist"
REPLACEMENT = "False  # TRAKE_OBJECT_RERANK_OFF"


def syntax_check(path: Path) -> None:
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def patch() -> None:
    if not TARGET.exists():
        raise SystemExit(f"Target not found: {TARGET}")

    source = TARGET.read_text(encoding="utf-8")

    print("TRAKE Event Object Rerank OFF v2")
    print("Target :", TARGET)

    if "TRAKE_OBJECT_RERANK_OFF" in source:
        print("Already patched.")
        return

    count = source.count(TOKEN)
    print(f"Found `{TOKEN}`:", count)

    if count != 1:
        raise SystemExit(
            f"SAFE ABORT: expected exactly 1 `{TOKEN}`, found {count}. "
            "No file changed."
        )

    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
        print("Backup :", BACKUP)
    else:
        print("Backup already exists:", BACKUP)

    original = TARGET.read_bytes()

    try:
        patched = source.replace(TOKEN, REPLACEMENT, 1)
        TARGET.write_text(patched, encoding="utf-8")
        syntax_check(TARGET)
    except Exception:
        TARGET.write_bytes(original)
        raise

    print("PATCHED: PASS")
    print("Syntax : PASS")
    print("TRAKE object rerank: OFF")


def restore() -> None:
    if not BACKUP.exists():
        raise SystemExit(f"Backup not found: {BACKUP}")
    shutil.copy2(BACKUP, TARGET)
    syntax_check(TARGET)
    print("RESTORED: PASS")
    print("TRAKE object rerank restored.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    if args.restore:
        restore()
    else:
        patch()


if __name__ == "__main__":
    main()
