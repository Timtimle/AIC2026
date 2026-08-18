# KIS Workbench UI — VBS research synthesis

This UI pass intentionally changes the operator interface only. It does not
silently alter KIS retrieval scores or claim unsupported backend features.

## Research signals used

- **VISIONE 5.0 (VBS 2024 overall winner):** combines textual search, visual
  search modes and a refined interface. Earlier VISIONE interface material also
  emphasizes a dense keyframe grid, integrated playback, video summaries and a
  direct submission action.
- **Vibro (Best Textual KIS / Experts, VBS 2024):** optimized specifically for
  known-item search and evaluated embedding/retrieval choices against logged KIS
  queries. The UI implication for AIC is to keep textual KIS fast and direct,
  not bury it under an elaborate general-purpose dashboard.
- **PraK (Best Visual KIS / Experts, VBS 2024):** exposes result-set statistics
  and filters in a smart frontend while keeping dataset/backend details behind
  a clean data-service layer.
- **PraK V3 (VBS 2025):** task-specific views and localized sub-image search;
  the paper explicitly reports a redesigned frontend.
- **NII-UIT (VBS 2025 overall winner):** multimodal inputs plus dynamic temporal
  search; the temporal verification idea maps directly to an always-nearby
  context filmstrip for AIC KIS.
- **IMSearch 2.0 (VBS 2025):** user-centric interface with text/OCR/ASR and
  relevance-feedback-oriented interaction.
- **SnapSeek 2.0 (VBS 2025):** emphasizes interaction speed, scene sequencing,
  human feedback, and a minimalist interface.
- **Exquisitor (VBS 2025):** unifies search strategies in one pane and supports
  multiple tabbed search instances for faster exploration.
- **PraK V4 (VBS 2026 overall winner):** adds redesigned single-video browsing,
  task-adaptive UI, lower backend latency, and an updated keyframe layout.

## Design brief synthesized for AIC2026

Maximize **time-to-correct-frame**, not visual novelty. Keep the ranked image
field dense, put temporal verification one click/selection away, preserve exact
frame identity at every interaction, expose retrieval evidence without
requiring the operator to understand implementation details, and make common
competition actions keyboard-accessible.

## Implemented

- Dense adjustable ranked-keyframe grid (3–9 columns).
- One-result-per-video toggle for duplicate-heavy result sets.
- Mapped-only safety toggle; unmapped frames cannot be copied as submissions.
- Automatic temporal-neighbor filmstrip on selection.
- Integrated video preview starting near the selected timestamp.
- Multi-search tabs (up to eight live search instances).
- Query-route chips (OCR / ASR / color / spatial / count) and active auxiliary
  branch badges.
- Per-result modality badges plus RRF rank/contribution diagnostics when the
  backend supplies them.
- Client-side modality filtering.
- Candidate shortlist tray; copy one candidate or all pinned candidates.
- Keyboard-first navigation: `/`, J/K or arrows, C, P, V, U, `[`, `]`, Esc.
- No external JS/CSS dependencies and no online call added to the live UI.

## Deliberately not faked

- No UI button claims to perform relevance-feedback reranking because the
  current KIS API does not expose a feedback endpoint.
- No sub-image ROI search is shown because the current backend does not expose
  region-query retrieval.
- No direct DRES submission is shown because the AIC submission endpoint/schema
  is not established in this project; the UI copies validated `video_id,frame_id`.
