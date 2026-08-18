# AIC2026 Q&A Temporal Context Fix v11

## Root cause confirmed from the real UI failure

v10 was active: the UI showed `LOCALIZED TEMPORAL` OCR evidence. However the text panel contained centers such as KF038, KF103, KF097, KF019 and KF090 while the answer-bearing visual candidate KF077 was rank 6.

The v10 implementation built +/-4-keyframe windows for up to 12 localized visual centers, but fetched only `text_top_k * 4` text rows (40 with the default settings). A +/-4 window can contribute up to 9 metadata rows per center, so the fetch could be exhausted by the first ~4-5 visual centers before rank-6 KF077/KF078 was ever read.

The uploaded full OCR corpus contains the answer in the missing neighborhood:

- L30_V012 / KF077: interview subtitle, no name
- L30_V012 / KF078: contains `Huynh Thanh Thao`

## v11 behavior

Only `src/tasks/qa/pipeline.py` changes in production.

1. Fetch the complete bounded temporal neighborhood for all configured centers (normally <= ~216 OCR/ASR records).
2. Keep one evidence bundle per localized visual center, preserving semantic-peak diversity.
3. Bundle up to 4 nearby OCR/ASR snippets (default max 800 chars) so a lower-third one sampled frame away is visible to the verifier.
4. Keep the existing global lexical OCR/ASR branch unchanged and merge it after local evidence exactly as before.
5. No new model call, embedding, OCR inference, or corpus-wide scan.

New optional environment knobs:

- `AIC_QA_TEMPORAL_CONTEXT_CHARS` default `800`
- `AIC_QA_TEMPORAL_CONTEXT_PIECES` default `4`

## Regression validation

A regression reproduces the real ranking shape:

`KF038, KF103, KF097, KF019, KF090, KF077, ...`

with the answer only at rank-6 center neighbor KF078. v11 confirms that the resulting localized temporal evidence includes `KF078` and `HUYNH THANH THAO`.

Validation:

- pytest: 56 passed
- Python compileall: PASS
- `node --check ui/qa.js`: PASS
- `node --check ui/kis.js`: PASS
- `node --check ui/app.js`: PASS
- synthetic temporal-evidence CPU microbenchmark: median ~0.44 ms, p95 ~0.71 ms

The uploaded real `ocr(1).jsonl` was also replayed for L30_V012 and the v11 rank-6 KF077 bundle includes the actual KF078 OCR string containing `Huynh Thanh Thao`.
