# AIC2026 TRAKE Semantic Peak Click Fix v3

Fixes the TRAKE inspector semantic-peak interaction bug.

Changes:
- Single-clicking the visible semantic-peak thumbnail now selects that frame.
- Double-clicking the same thumbnail still opens the full-image viewer.
- The selected semantic frame now updates the visible sequence card as well as the inspector.
- The inspector scroll position is preserved when selecting E3/E4/etc. alternatives.
- Submission frame state continues to use the selected alternative without rerunning retrieval.

Install:
1. Stop the UI (`Ctrl+C`).
2. Extract this patch over the AIC2026 project root.
3. Start again with `python scripts\\run_ui.py`.
4. Hard refresh browser once (`Ctrl+F5`) so the old app.js is not cached.

Regression QA:
- `node --check ui/app.js` PASS
- Full Python suite: 45/45 PASS
