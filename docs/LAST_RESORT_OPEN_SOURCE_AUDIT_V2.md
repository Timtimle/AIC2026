# AIC2026 Last-Resort Open-Source Cross-Audit V2

Date: 2026-08-20

## Starting point

The supplied source snapshot already contains the accepted QA provenance fix and TRAKE DANTE raw-semantic secondary tie-break. Its saved `candidate-03-qa-provenance-final.json` reports:

- KIS protected video R@1: **2/7 = 0.2857**; R@5/20/50/100: **6/7 = 0.8571**; MRR: **0.5008**.
- QA video R@1: **0.50**; exact answer: **0.50**; semantic/concept correctness: **1.00**; selected-evidence accuracy: **1.00**.
- TRAKE video R@1: **4/6 = 0.6667**; R@5: **5/6 = 0.8333**; R@20+: **1.00**; event-count accuracy: **1.00**; the one verified event-frame sequence is **3/4 = 0.75** after the accepted DANTE tie-break.

The original source snapshot also had two first-party test failures caused only by a KIS UI/backend build-tag mismatch.

## External systems inspected

| Source | License / practical constraint | Transferable idea | Decision |
|---|---|---|---|
| `mlvlab/VideoSearch-R1` (ECCV 2026) | Apache-2.0; released inference expects much stronger hardware/storage than GTX 1650-class local use | retrieve -> verify -> refine -> temporal ground; query-conditioned local verification | **Idea only.** Reimplemented a lightweight existing-feature verification path; did not import the heavy agent/checkpoint. |
| `aimh-lab/visione` | Open source; full Docker/Lucene/FAISS stack would duplicate the current runtime | explicit temporal queries (`first this, then that`), multimodal retrieval | **Idea only.** Added a high-precision temporal KIS route rather than replacing the stack. |
| `leducthanhig/event-retrieval-system` (HCMC AIC 2025) | Open source but uses a separate OpenCLIP/FAISS/Elasticsearch stack | hybrid vector+lexical retrieval and temporal retrieval by chaining sequential query evidence | Existing OCR/ASR/vector hybrid already covers the lexical idea; adopted only sequential same-video evidence reasoning. |
| `gianghitran/HCMAIC25...Hybrid-Filtering` | HCMC AIC 2025 project | LLM decomposition + vector/lexical hybrid + OCR/ASR/object evidence | Already largely present in current code; no replacement justified. |
| `QwenLM/Qwen3-VL-Embedding` / Reranker | Apache-2.0; 2B/8B multimodal models, candidate reranker is attractive but memory/latency uncertain on 4GB VRAM | candidate-only cross-modal reranking | **Not made a production dependency.** Must be real-machine A/B tested first. |
| `MCG-NJU/TimeLens2` | Apache-2.0; 2B/4B/8B temporal-grounding MLLM | precise local temporal intervals after correct video retrieval | **Not integrated.** Too heavy/risky as a default on the target GPU; existing DANTE is retained. |
| NII-UIT VBS2025 dynamic temporal search / MADTempo-style multi-event retrieval | paper/system concepts | dynamic stage extraction + sequential evidence aggregation | **Adopted in lightweight form** using existing SigLIP2 scores + DANTE. |

## What was intentionally NOT changed

- Normal KIS video aggregation was not globally replaced with top-k mean/sum/logsumexp style aggregation. Saved-ranking replay showed that broad multi-frame aggregation can improve an isolated case while worsening multiple protected KIS cases; the current best-frame/unique-video behavior is retained for ordinary queries.
- Object evidence remains a routed soft rescue; it is not promoted to a hard global filter.
- No ANN, reduced candidate depth, fp16 ranking switch, new full-corpus captioning, or destructive reindex is introduced.
- No Qwen3-VL/TimeLens2/VideoSearch-R1 checkpoint is downloaded or required.
- TRAKE DANTE production logic is not retuned beyond the already accepted tie-break.

## Kept change 1: high-confidence Temporal KIS

A new `src/tasks/kis/temporal.py` implements:

1. deterministic high-precision temporal routing;
2. dynamic stage extraction (including explicit E1..EN blocks);
3. batched exact SigLIP2 scoring for all stages against the existing corpus;
4. per-stage candidate-video union plus whole-query rescue;
5. same-video chronological verification with the existing DANTE aligner;
6. temporal video ranking from stage coverage, global stage rank quality, monotonic alignment quality, and whole-query support;
7. up to three aligned representative frames/video as a conservative auxiliary RRF branch.

The branch needs no new model/index/API call. FAST remains unchanged and bypasses it.

### Router audit on all 18 official KIS queries available in the uploaded query pack

Routed exactly **5/18**:

- p1-12 pancake decoration
- p1-13 camera disassembly/cleaning
- p1-14 sand sculpture -> later pink smoke
- p1-20 panna-cotta sequential state change
- p1-25 cycling overtake -> lead -> finish

The other 13 remain on baseline KIS. In particular:

- p1-1/p1-6 have only a start cue, so they stay BASE;
- p1-24 contains `tay đua cuối cùng` as an enumeration, and stays BASE;
- `next to` is explicitly protected from being mistaken for temporal `next`.

All eight saved protected English KIS regression prompts also route BASE, so the new branch is not called for those benchmark cases.

## Kept change 2: Q&A exact-answer discipline

The final evidence verifier prompt now requires the **minimal answer span** rather than a sentence, forbids wrappers such as `It is...`, and tells the model to preserve visible OCR spelling/diacritics when legible. This directly targets the saved benchmark pattern where semantic correctness was 1.0 but exact-answer accuracy was only 0.5.

No aggressive post-processing is applied to model output, so proper names are not programmatically damaged.

## Kept change 3: KIS UI/backend build identity

The KIS HTML/JS build string now matches `server.KIS_EXPORT_BUILD = official-submission-v8-20260820`. The supplied snapshot previously failed two submission/export tests solely because UI still advertised the older v6 string.

## Verification in this environment

- Original snapshot: **124 passed, 2 failed** (both build-tag mismatch).
- Final source: **135 passed, 0 failed**.
- Python compile/compileall: PASS.
- `node --check ui/kis.js`: PASS.
- New temporal tests cover ordinary-query bypass, `next to`, Vietnamese enumeration false positive, official-style 3/4-stage queries, sequential state change, explicit dynamic 1/2/3/6/12 events, profile gating, and ordered-vs-reversed candidate verification.

## What cannot honestly be claimed here

The 177,321-frame feature banks are not inside this portable source snapshot, so this environment cannot run the real-machine temporal KIS A/B or claim a new Recall@K number. The patch therefore includes:

- `scripts/diagnose_temporal_kis.py`
- `scripts/eval_temporal_kis_ablation.py`
- `benchmarks/temporal_kis_manual_cases.json`

Run the real-machine A/B before treating a leaderboard gain as proven. The implementation is deliberately isolated/gated so it can be disabled with `use_temporal_kis=False` without affecting the rest of KIS.

## External source URLs

- https://github.com/mlvlab/VideoSearch-R1
- https://github.com/aimh-lab/visione
- https://github.com/leducthanhig/event-retrieval-system
- https://github.com/gianghitran/HCMAIC25_A-Multimodal-Video-Retrieval-Framework-with-LLM-Driven-Query-Expansion-and-Hybrid-Filtering
- https://github.com/QwenLM/Qwen3-VL-Embedding
- https://github.com/MCG-NJU/TimeLens2
- https://videobrowsershowdown.org/
