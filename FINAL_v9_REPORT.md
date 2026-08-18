# AIC2026 FINAL Consolidation v9

Canonical merge:
- FINAL_SOURCE_v2 backend and Q&A/TRAKE behavior.
- TRAKE semantic-peak UI v5 accepted fix.
- KIS image-first UI v8 plus final v9 cleanup.
- Rejected v7 unquoted-name special-case routing is intentionally NOT included.
- GPT query rewriting is intentionally NOT included.

## KIS UI final behavior
- Minimal AIC2026 KIS header; decorative subtitle removed.
- Full keyframe visible in every result card (`object-fit: contain`).
- Result cards keep 16:9 geometry and scroll; 50/100 results do not get vertically compressed into strips.
- Grid cards show only compact rank/video/frame/score/pin overlays.
- Detailed modality evidence remains in inspector rather than cluttering every thumbnail.
- Single click selects; double click opens the exact full keyframe.
- Inspector and temporal neighbors use full-image contain behavior.
- KIS assets use cache-bust version `kis-ui-v9-20260818`.

## TRAKE
- Keeps semantic-peak v5 stable interaction controller.
- Exact single-click peak selection and exact double-click peak opening remain intact.

## Q&A
- Keeps FINAL v2 event-description + question separation and evidence-first layout/pipeline.

## Rejected experiment cleanup
`src/tasks/kis/routing.py` and `src/tasks/kis/text_utils.py` are included in the overlay patch from the canonical FINAL v2 source specifically so a machine that previously applied v7 is restored to the general routing behavior.

## QA performed
- `python -m pytest -q`: **53 passed**
- `node --check ui/app.js`: PASS
- `node --check ui/kis.js`: PASS
- `node --check ui/qa.js`: PASS
- `python -m compileall -q src scripts`: PASS
- FastAPI demo health: PASS
- KIS demo search: PASS
- Q&A demo evidence endpoint: PASS
- TRAKE demo job: PASS
- KIS v9 cache-busted assets served by FastAPI: PASS

No claim is made here about real Recall@K or production latency on the 177,321-frame local corpus; those require the user's local data/indexes.
