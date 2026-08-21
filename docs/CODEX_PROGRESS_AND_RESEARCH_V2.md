# AIC2026 — Codex Progress and Research-V2 Audit

Date: 2026-08-18

## What was already measurably improved by Codex

The uploaded project contains three real-machine snapshots produced on the user's full local corpus. These are the only results in this repository that should currently be treated as measured end-to-end quality evidence.

| Metric | Original baseline | After Codex |
|---|---:|---:|
| KIS video R@1 | 2/7 = 28.57% | 2/7 = 28.57% |
| KIS video R@5/20/50/100 | 6/7 = 85.71% | unchanged |
| QA semantic answer accuracy | 2/2 = 100% | 2/2 = 100% |
| QA evidence R@20 | 1/2 = 50% | 2/2 = 100% |
| QA evidence R@50 | 1/2 = 50% | 2/2 = 100% |
| QA selected evidence frame | 1/2 = 50% | 2/2 = 100% |
| TRAKE video R@1 | 4/6 = 66.67% | unchanged |
| TRAKE event-frame accuracy | 0/4 = 0% | 3/4 = 75% |

The TRAKE gain came from preserving the normalized DANTE objective while using raw semantic score only as a tie-break. The Q&A gain came from preserving OCR/ASR source-frame provenance so the answer stage can inspect/cite the frame that truly contains the evidence.

These are material improvements, but the benchmark is small: seven protected KIS cases, two verified QA cases, and only one four-event TRAKE sequence with strict frame annotations. They are not sufficient for a publication claim or a confident estimate of competition performance.

## Research-V2 changes made on top of the uploaded ZIP

The Research-V2 source tree adds the following changes without claiming unmeasured Recall gains:

1. **Unicode OCR normalization / text-index schema v6**
   - Preserves Unicode alphanumeric text instead of deleting non-ASCII scripts.
   - Retains Vietnamese accent-insensitive matching while preserving CJK/Cyrillic/Korean content.
   - Adds validation for the upgraded index.
   - Requires a local index rebuild before real coverage/quality can be measured.

2. **Exact-equivalent sparse object fusion**
   - Uses prepared object postings directly instead of allocating one dense 177,321-frame vector per constraint.
   - Preserves the existing scoring formula; regression tests compare against a dense reference.

3. **Batched PE-Core event search for TRAKE**
   - Encodes/searches event queries together instead of repeating full exact searches one event at a time.
   - Exact-equivalence is unit tested.

4. **Reuse of the full-query SigLIP score row in TRAKE global rescue**
   - Folds the global query into the existing event batch and reuses the row later.
   - Removes a redundant full-corpus SigLIP search while preserving rescue semantics.

5. **VLM reranker metadata reuse**
   - Reuses canonical in-memory metadata and a prebuilt video-to-row map instead of reparsing/scanning the 177k-row metadata file repeatedly in DEEP mode.

6. **Thread/request-state safety**
   - Guards shared SigLIP/PE text caches/encoders.
   - Serializes a shared TRAKE pipeline instance so request-specific diagnostic state cannot bleed between concurrent requests.

7. **Submission correctness guard**
   - TRAKE UI no longer falls back from official original `frame_id` to `keyframe_id` when the mapping is missing.

8. **Nested video media resolver**
   - Resolves videos stored below collection subdirectories while retaining the flat-path fast path.

9. **Generic literal-text routing**
   - Orthographic signals such as quoted phrases, identifiers/acronyms, and multi-token proper-name-like spans can activate OCR retrieval.
   - No person, video, frame, benchmark query, or answer is hard-coded.

10. **Research-only query-adaptive multimodal fusion**
    - The `best` KIS profile can modestly adjust already-enabled OCR/ASR/object/PE branch weights from query route + branch agreement.
    - `competition` remains fixed until a real dev/holdout ablation accepts this method.

11. **Research-only QA evidence-conditioned candidate-video reranking**
    - Optional `AIC_QA_RERANK_CANDIDATE_VIDEOS=1` reranks only videos that already passed the event/KIS stage.
    - Uses the mean of the strongest pure question-local frame scores, blended with the original event-level video evidence.
    - Does not introduce new video candidates and does not feed the original video-rank prior back into the local-evidence signal.
    - Disabled by default until a larger QA dev/holdout set validates it.

12. **Lazy legacy object runtime**
    - `RetrievalEngine` no longer constructs the older dense object side-index at server startup unless legacy `RetrievalEngine.search()` actually needs it.
    - Modern KIS/TRAKE continue using the specialized shared sparse posting branch.
    - This targets startup/memory pressure without changing retrieval scores.

13. **Research validation tooling**
    - `scripts/run_research_validation.ps1` executes tests, validation, real local evaluation, optional Unicode-index rebuild, and research-best ablation.
    - `scripts/compare_research_snapshots.py` provides a clearly labeled quality-only comparison when the official gate correctly refuses incompatible snapshots (e.g. changed index fingerprint/profile).

## Current validation in the uploaded-data-free sandbox

The project can be validated structurally and with unit/synthetic tests here, but the 126+ GiB local corpus/models/indexes are not included in the ZIP. Therefore no new real-corpus Recall or latency value is claimed for Research-V2.

Run on the source tree after the changes:

- first-party pytest: **116 passed** after the Research-V2 changes;
- Python compile checks: passed;
- JavaScript syntax checks: passed.

## What must be measured on the real machine next

1. Run the current code against the existing saved baseline **before** rebuilding the text index.
2. If the production-code regression gate passes, rebuild OCR/ASR SQLite to schema v6 and create a new compatible baseline.
3. Run the `best` profile separately and compare quality, especially KIS R@1/R@5 and QA candidate-video R@1.
4. Expand annotations before fitting/adopting any learned or adaptive fusion policy.
5. Maintain a holdout set that is not used for weight or threshold selection.
