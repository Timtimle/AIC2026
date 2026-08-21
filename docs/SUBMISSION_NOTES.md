# Submission notes

The official AIC2026 preliminary-round document now confirms the **answer-line syntax** and the ranking policy:

- Textual KIS: `<video_id>, <frame_id>`
- Q&A: `<video_id>, <frame_id>, <answer>`
- TRAKE: `<video_id>, <frame_id_1>, ..., <frame_id_n>`
- Up to 100 ranked answers may be submitted for each query.

The document still does **not** specify a mandatory uploaded filename, CSV header, JSON schema, or ZIP container. Therefore the UI exporter writes **headerless UTF-8 `.txt` answer lists** whose lines follow the official answer syntax exactly; it does not invent a fake Codabench/OJ container schema.

KIS UI behavior:

1. Search results are requested as Top 100 by default.
2. `Export Top 100` (`E`) preserves the current final ranking.
3. If the current preview contains fewer than 100 results, the UI refreshes the same query/mode at Top 100 first.
4. Results without a validated original `frame_id` mapping are never exported.
5. Files are saved under `answer/`, e.g. `answer/KIS_20260820_012345_ab12cd.txt`.
6. The file contains no header, comments, query text, keyframe IDs, timestamps, or scores—only official KIS answer lines.

Internally, final KIS results continue to preserve:

```text
video_id
keyframe_id
frame_id             # original video frame from official mapping CSV
timestamp_seconds
score/rank
```

`keyframe_id` must never be submitted in place of the mapped original `frame_id`.

When the AIC2026 platform publishes an explicit upload/sample-file schema, add a second thin packaging adapter around these already-validated answer lines rather than changing retrieval output.
