#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.kis.routing import extract_ocr_search_text
from src.tasks.kis.text_index import AuxiliaryTextIndex


def main() -> None:
    p = argparse.ArgumentParser(description="Test OCR retrieval only; does not load SigLIP or call any API")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--db", default="data/index_kis_text/kis_text.sqlite3")
    p.add_argument("--metadata", default="data/index_siglip2/metadata.jsonl")
    args = p.parse_args()

    meta_path = Path(args.metadata)
    if not meta_path.is_absolute():
        meta_path = ROOT / meta_path
    metadata = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                metadata.append(json.loads(line))

    index = AuxiliaryTextIndex(ROOT, args.db, metadata)
    if not index.ready:
        raise SystemExit(f"OCR text index not ready: {index.path}")
    if not index.has("ocr"):
        raise SystemExit("Text DB exists but contains no OCR records. Run scripts/build_kis_ocr.py first.")

    needle = extract_ocr_search_text(args.query, args.query)
    print("OCR search text:", needle)
    rows = index.search_ocr(needle, top_k=max(1, int(args.top_k)))
    for rank, row in enumerate(rows, start=1):
        evidence = str(row.get("text_evidence", ""))
        if len(evidence) > 180:
            evidence = evidence[:177] + "..."
        print(
            f"{rank:03d}. {row.get('video_id')} | KF={row.get('keyframe_id')} | "
            f"exact={row.get('text_match_exact')} cov={row.get('text_token_coverage')} "
            f"fuzzy={row.get('text_fuzzy_ratio')} | {evidence}"
        )


if __name__ == "__main__":
    main()
