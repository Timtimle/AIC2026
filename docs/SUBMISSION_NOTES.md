# Submission notes

The supplied AIC2025 summary establishes the ranking/scoring behavior but explicitly does **not** confirm the exact Codabench ZIP filename, CSV/JSON header or 2026 phase schema.

Therefore this repository does not invent a fake `submission.csv` format.

Internally, every final KIS result preserves:

```text
video_id
keyframe_id
frame_id             # original video frame from official mapping CSV
timestamp_seconds
score/rank
```

When AIC2026 publishes a sample submission or exact phase instructions, implement the exporter as a thin adapter over these validated fields and add schema validation before ZIP creation.
