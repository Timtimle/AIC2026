# AIC2026 TRAKE Semantic Peak Exact-Image Fix v4

Fixes the semantic-peak inspector so clicking a thumbnail cannot select/display a different peak.

Changes:
- Select alternatives by stable `data-alt-index` plus keyframe-id verification.
- Reuse the clicked thumbnail's exact `currentSrc` for the selected event preview.
- Update the selected event DOM in place instead of re-rendering the whole inspector on single click.
- Keep the semantic-peak DOM stable so double-click cannot retarget to a neighboring thumbnail.
- Keep active-border geometry stable (no 1px -> 2px layout shift).
- Update the ranked sequence thumbnail, event metadata, frame-id input, and submission string immediately.
- Double-click opens the exact clicked semantic peak in the full-image viewer.

QA:
- `node --check ui/app.js` PASS
- `python -m pytest -q` => 46 passed
