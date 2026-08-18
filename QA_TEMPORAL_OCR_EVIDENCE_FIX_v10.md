# AIC2026 Q&A Temporal OCR/ASR Evidence Fix v10

## Goal
Fix Q&A cases where visual localization finds the correct video/moment but lexical OCR/ASR search cannot retrieve the answer string because the answer itself is not present in the question (names, numbers, lower-thirds, labels).

Regression case from the full OCR corpus:
- video: `L30_V012`
- question: `Nguoi phu nu do ten la gi?`
- OCR contains `HUYNH THANH THAO`, including a hit at/near KF `078`.

## Design
This patch is intentionally additive and minimal:
1. Keep the existing event -> candidate-video -> question-aware visual localization unchanged.
2. Keep the existing global OCR/ASR FTS retrieval unchanged.
3. Add one direct SQLite lookup for OCR/ASR rows attached to localized visual peaks and +/-4 keyframes.
4. Merge local temporal text evidence with the existing global lexical evidence.
5. Reserve only half the text panel for temporal evidence, so old successful lexical matches are preserved.
6. Diversify temporal text across localized visual peaks so one text-heavy frame cannot crowd out another strong answer moment.

## Performance
The new path performs no model inference and no new GPU work. It uses the existing `idx_records_row` SQLite B-tree.
A synthetic 177,321-row benchmark with a 108-row temporal window measured approximately:
- median direct lookup: 0.72 ms
- p95: 1.02 ms
- max: 1.11 ms

This benchmark isolates the added DB lookup; real-machine timing can vary.

## Compatibility / isolation
- KIS search/fusion: unchanged.
- PE-Core/SigLIP: unchanged.
- Object search: unchanged.
- TRAKE/DANTE/UI: unchanged.
- Q&A visual localizer: unchanged.
- Existing global OCR/ASR FTS ranking: unchanged and retained.
- No OCR model retraining is required.
- No text-index schema rebuild is required specifically for the code change; however, if replacing the OCR corpus with the full 177,321-record file, rebuild `data/index_kis_text/kis_text.sqlite3` so the runtime can see the new OCR records.

## QA
- v9 baseline: 53 tests passed.
- v10: 55 tests passed.
- `python -m compileall -q src scripts`: PASS.
- `node --check ui/app.js`: PASS.
- `node --check ui/kis.js`: PASS.
- `node --check ui/qa.js`: PASS.

New regression tests cover:
- direct row-index text lookup preserving OCR and ASR at the same frame;
- Q&A recovering `HUYNH THANH THAO` from localized temporal text even when lexical question->OCR search returns nothing.
