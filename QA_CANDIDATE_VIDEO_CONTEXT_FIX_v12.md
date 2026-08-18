# AIC2026 Q&A Candidate-Video Text Context Fix v12

## Failure fixed
A correct candidate video can contain the answer text outside the hard +/-N neighborhood of the visually strongest localized frame. This is common for lower-thirds, title cards, names, dates, counts, signs, and labels. A pure question->OCR lexical search also cannot retrieve an unknown answer string.

v12 is generic: it does not contain any rule for a specific person, video, keyframe, or answer string.

## Additive Q&A path
1. Preserve the existing event->candidate-video retrieval.
2. Preserve question-aware visual localization.
3. Preserve v11 local temporal OCR/ASR context.
4. Add a candidate-video-scoped OCR/ASR context scan over only the top event-supported videos using the existing `row_index` SQLite B-tree.
5. Rank text rows by candidate-video grounding, soft distance to localized peaks, candidate-pool IDF/informativeness, modest event/question overlap, and temporal-stratified coverage.
6. Keep answer-bearing text as concise standalone evidence rows instead of burying it in large bundles.
7. Promote up to 3 high-value text-bearing keyframes into the Q&A visual set so the existing VLM sees the exact title/lower-third/sign frame.

No extra OCR inference, embedding model, PE-Core call, SigLIP call, or OpenAI/VLM call is added.

## Regression replay
Using the uploaded full OCR corpus and the real L30_V012 failure shape (visual centers 038, 103, 097, 019, 090, 077, ...), candidate-video context surfaces standalone answer-bearing OCR rows including 095, 078 and 009. The visual augmentation places an answer-bearing text frame inside the first 8 images sent to the existing VLM.

## QA
- 58/58 pytest tests pass.
- `python -m compileall -q src scripts` passes.
- `node --check ui/qa.js`, `ui/kis.js`, `ui/app.js` pass.
- Replay of candidate-video context on the uploaded L30_V012 OCR took about 10 ms for the scoring/selection path in this sandbox (not a claim about the user's full local runtime).
