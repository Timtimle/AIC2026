# TRAKE Semantic Peak UI Fix v5.1

This patch replaces the previous semantic-peak interaction with one deterministic controller.

## Fixed

- Single-click now selects the exact semantic peak and visibly shows `✓ SELECTED`.
- The same button owns both `click` and `dblclick`; the child image no longer has a competing event handler.
- Alternative selection is resolved by **event_id + stable alternative index + keyframe_id**. A mismatch fails instead of falling back to an older frame.
- Production full-image URL is canonicalized from `video_id/keyframe_id`.
- The event preview, KF label, submission frame ID, result-card thumbnail, and submission string all update from one selected-frame object.
- Double-click builds the viewer directly from the clicked alternative, never from the old/base event frame.
- UI asset URLs are cache-busted and the top bar displays `trake-ui-v5.1-2026-08-18`.

## Verification performed

- Full pytest suite: **49 passed**.
- `node --check ui/app.js`: PASS.
- `node --check ui/kis.js`: PASS.
- `node --check ui/qa.js`: PASS.
- `python -m compileall -q src scripts`: PASS.
- Real Chromium/Playwright DOM regression with mocked TRAKE result:
  - select ALT #2 -> exact preview/KF/frame update: PASS
  - double-click ALT #2 -> exact ALT #2 modal: PASS
  - switch to ALT #3 -> ALT #2 de-selected: PASS
  - double-click ALT #3 -> exact ALT #3 modal: PASS
  - browser page errors: 0

No retrieval model/data/index is changed by this patch.
