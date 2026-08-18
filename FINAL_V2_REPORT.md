# AIC2026 FINAL v2 engineering report

## Why this revision was necessary

The official preliminary rules make two details decisive:

1. Q&A is not a generic question-only VQA task. The organizer provides an event description plus a question, and full credit requires the correct video, a frame inside the correct interval, and a semantically correct answer.
2. TRAKE does not reward events for being temporally close. Once the video is correct, each submitted event frame is checked against that event's narrow semantic interval. A linear distance penalty can therefore actively prefer the wrong frame.

The observed failures matched both problems: the old Q&A page searched a generic question globally and surfaced unrelated ASR/frames; the salmon TRAKE test collapsed all events around the frying segment although sandwich assembly existed later.

## Q&A architecture

FINAL v2 uses:

`EVENT -> KIS high-recall video retrieval -> candidate videos`

then

`QUESTION + EVENT context -> frame scoring only inside candidate videos -> temporal-diverse evidence`

then optional

`localized frames + candidate-video OCR/ASR -> VLM answer + best proving frame`.

This is deliberately evidence-first. The operator can answer manually and submit without invoking a VLM.

## TRAKE architecture

FINAL v2 uses a strict monotonic DP with no gap penalty by default. Per-event scores are robustly normalized only for frame selection; raw event evidence remains the video-ranking signal. Temporal NMS reduces duplicate-frame clusters. The UI exposes order-safe semantic alternatives so a human can select the exact semantic peak and queue multiple Top-k submissions without rerunning retrieval.

## UI

Q&A was reworked into a fixed-height competition workstation. The command deck stays visible; visual evidence and OCR/ASR evidence are independent scroll panes. Double-click still opens a full-resolution viewer with zoom/pan/prev/next.

TRAKE inspector now has semantic alternative thumbnails beneath each event in addition to neighbor stepping.

## Verification performed in the build environment

- 43 pytest tests passed.
- Python compileall passed.
- `node --check` passed for `ui/app.js`, `ui/kis.js`, `ui/qa.js`.
- FastAPI demo smoke passed for:
  - Q&A event+question evidence endpoint
  - optional answer endpoint
  - async TRAKE job
  - semantic alternatives in every demo event

## What is NOT claimed

The large 177,321-keyframe indexes and the user's local ASR/PE-Core files were not present in the source ZIP used for this build. Therefore FINAL v2 does **not** claim a measured real-dataset Recall@K or latency improvement. Those must be measured on the user's machine after applying the patch.
