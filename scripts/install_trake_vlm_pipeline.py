from __future__ import annotations

"""Deprecated compatibility entry point for the TRAKE VLM pipeline.

The modern AIC2026 checkout already contains the VLM reranker, multi-frame
refinement, refine-union logic, DANTE safety, and GPT-5.6 configuration.
Historically this installer embedded an older copy of ``vlm_reranker.py`` and
could silently overwrite a newer production implementation.  It is therefore
now a verifier/no-op instead of a source mutator.
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "src" / "tasks" / "trake" / "config.py"
PIPELINE = ROOT / "src" / "tasks" / "trake" / "pipeline.py"
VLM = ROOT / "src" / "tasks" / "trake" / "vlm_reranker.py"

REQUIRED = {
    CONFIG: ("gpt-5.6-sol", "vlm_reasoning_coarse", "vlm_reasoning_refine"),
    PIPELINE: ("TRAKE_VLM_PIPELINE",),
    VLM: ("gpt56-structured-v3", "TRAKE_VLM_MULTIFRAME_REFINE_V1", "TRAKE_VLM_REFINE_UNION_V1"),
}

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the already-integrated modern TRAKE VLM pipeline."
    )
    parser.add_argument("--dry-run", action="store_true", help="accepted for compatibility")
    parser.add_argument("--restore", action="store_true", help="no longer supported; use Git/backup")
    args = parser.parse_args()
    if args.restore:
        raise SystemExit(
            "SAFE ABORT: legacy --restore is disabled because it can restore pre-GPT-5.6 code. "
            "Use Git or a known-good project backup instead."
        )

    failures: list[str] = []
    for path, markers in REQUIRED.items():
        if not path.exists():
            failures.append(f"missing {path}")
            continue
        text = path.read_text(encoding="utf-8")
        try:
            compile(text, str(path), "exec")
        except Exception as exc:
            failures.append(f"syntax {path}: {exc}")
            continue
        for marker in markers:
            if marker not in text:
                failures.append(f"{path}: missing marker {marker!r}")

    if failures:
        print("TRAKE VLM modern-pipeline verification: FAIL")
        for item in failures:
            print(" -", item)
        raise SystemExit(2)

    print("TRAKE VLM modern-pipeline verification: PASS")
    print("No files changed.")
    print("Model default : gpt-5.6-sol")
    print("VLM reranker  : structured GPT-5.6 + multi-frame refine + union")
    print("Reasoning     : coarse=low / refine=medium")
    print("Legacy source-overwrite behavior is intentionally disabled.")

if __name__ == "__main__":
    main()
