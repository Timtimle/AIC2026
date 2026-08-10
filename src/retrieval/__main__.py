from __future__ import annotations

import os
import sys

from .engine import RetrievalEngine


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


SCRIPT_VERSION = "retrieval-package-v1-2026-08-10"
print(f"[retrieval] VERSION: {SCRIPT_VERSION}")

engine = RetrievalEngine()

while True:
    print()
    query = input("Query Vietnamese/English (blank to exit): ").strip()
    if not query:
        break

    payload = engine.search(query)
    engine.print_summary(payload, preview=100)
    saved = engine.save_debug_outputs(payload)

    print("\nSaved semantic image:", saved["semantic_image"])
    print("Saved object image:", saved["object_image"])
    print("Saved diverse image:", saved["diverse_image"])
    print("Saved semantic JSON:", saved["semantic_json"])
    print("Saved object JSON:", saved["object_json"])
    print("Saved diverse JSON:", saved["diverse_json"])

    if os.name == "nt":
        os.startfile(saved["object_image"])
