# AIC2026 FINAL v2 changelog

## Q&A — rebuilt around the official task

- Replaced question-only global retrieval with **event retrieval -> answer-moment localization**.
- `/api/qa/evidence` now requires `event_description` and `question`.
- Q&A UI has distinct EVENT and QUESTION inputs.
- Candidate videos are formed from the EVENT search; the QUESTION is scored only across frames in those videos.
- Added temporally-diverse localized evidence so near-duplicate frames do not consume all visual evidence slots.
- Candidate-video ASR/OCR is ranked ahead of globally unrelated text hits.
- Optional VLM returns both answer and best proving image for direct `<video_id, frame_id, answer>` construction.
- Added manual answer, copy, queue and queue-copy workflow.
- Fixed Q&A layout so visual and text-evidence panes scroll internally instead of producing the broken page-level scroll.
- Full-image double-click viewer remains available.

## TRAKE — aligned to AIC2026 scoring

- Default `TRAKE_DANTE_LAMBDA` changed from `0.003` to **`0.0`**.
- DANTE no longer rewards compact event sequences by default; strict temporal order is retained.
- Added robust within-event normalization for keyframe selection without inflating video-level raw scores.
- Added per-event temporal NMS / diverse peak selection.
- Added order-safe semantic alternatives for every event in each final video sequence.
- TRAKE inspector now shows semantic alternative thumbnails; click selects, double-click opens full image.
- Added alignment diagnostics and runtime knobs:
  - `TRAKE_DANTE_CANDIDATE_TOP_K` (default 96)
  - `TRAKE_DANTE_NMS_RADIUS` (default 1)
  - `TRAKE_DANTE_ALT_TOP_K` (default 5)
  - `TRAKE_DANTE_ALT_NMS_RADIUS` (default 2)

## Regression / QA

- Added regression reproducing the legacy large-gap failure mode and proving zero-gap default chooses the stronger late semantic event.
- Added Q&A test proving question localization happens inside the event-retrieved video.
- Added Q&A test proving candidate-video ASR outranks a global lexical distractor.
- Added UI contracts for official event+question structure, independent Q&A scrolling and TRAKE semantic alternatives.
