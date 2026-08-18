AIC2026 KIS OCR TEMP INTEGRATION
================================

Drop/merge this ZIP directly into:
E:\Projects\AIC2026\AIC2026

Included:
- data\ocr\ocr.jsonl
- data\index_kis_text\kis_text.sqlite3
- data\index_kis_text\model_info.json

The SQLite FTS index was built from the supplied OCR JSONL using the
current aic_test(3).zip build_kis_text_index.py logic.

Index QA:
- SigLIP metadata rows: 177,321
- OCR index records: 168,202
- skipped_unmapped: 0
- modality: OCR only
- normalization: accent-insensitive Vietnamese (đ -> d)

Quick OCR-only check:
python scripts\check_kis_ocr.py "ĐẠO DIỄN HOÀN PHÚC" --top-k 20

Run KIS with OCR:
python scripts\run_kis.py --profile competition --ocr

Or:
python scripts\run_kis.py --profile competition --text-index

Note:
This is intentionally a TEMP integration because the OCR corpus is being
treated as provisional by the user. Replacing data\ocr\ocr.jsonl and rebuilding
the index later is safe:
python scripts\build_kis_text_index.py --auto --replace
