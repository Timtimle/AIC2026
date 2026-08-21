# AIC2026 Maximum-Performance Research Roadmap

Date: 2026-08-18

## Research objective

Build a competition-grade multimodal video retrieval system whose strongest validated mechanisms can later be isolated into publishable contributions. The system should optimize the official top-rank/exact-frame task rather than offline metrics that do not correspond to AIC2026 scoring.

## External evidence that should shape the next experiments

### Multi-granularity retrieval + temporal reranking

The CVPR 2025 IViSE paper *Towards Efficient and Robust Moment Retrieval System: A Unified Framework for Multi-Granularity Models and Temporal Reranking* combines coarse/fine visual models, representative keyframes, dual-query temporal localization, and neighboring-frame context reranking. This directly supports testing complementary encoders plus temporal context rather than relying on a single frame score.

### Global reranking + adaptive bidirectional temporal search

The CVPR 2025 IViSE paper *A Lightweight Moment Retrieval System with Global Re-Ranking and Robust Adaptive Bidirectional Temporal Search* introduces SuperGlobal reranking and adaptive bidirectional temporal search for large video corpora. This is especially relevant to TRAKE/event localization and KIS short-moment refinement.

### Query-adaptive mixtures of retrievers

The EMNLP 2025 paper *MoR: Better Handling Diverse Queries with a Mixture of Sparse, Dense, and Human Retrievers* shows that heterogeneous retrievers have query-dependent strengths and can be weighted per query. The AIC system has exactly this heterogeneity: SigLIP, PE-Core, OCR, ASR and objects. The current `best` profile is a conservative zero-shot starting point; a paper-worthy version requires a larger dev/holdout benchmark and stronger reliability estimation.

### Automated LLM-assisted video retrieval

The CVPR 2025 IViSE paper *Toward Automation in Text-based Video Retrieval with LLM Assistance* studies temporal assistance, query refinement, reranking and multimodal combination on VBS textual KIS. This justifies systematic ablation of query decomposition/refinement, but not enabling LLM rewriting by default without measured gains.

### Temporal grounding quality and benchmark quality

CVPR 2026 *TimeLens: Rethinking Video Temporal Grounding with Multimodal LLMs* reports that re-annotation quality can dramatically change model rankings. This is a strong warning for the current tiny/inconsistent benchmark: better ground truth is a research requirement, not administrative cleanup.

### Instructed temporal frame selection

CVPR 2026 *VideoITG: Multimodal Video Understanding with Instructed Temporal Grounding* uses retrieval and key-frame selection as part of an instructed temporal grounding pipeline. It motivates a later learned/MLLM temporal verifier when compute allows, but the current workstation should first exhaust cheaper exact-feature methods.

### Number-prompt temporal grounding

CVPR 2025 *Number it: Temporal Grounding Videos like Flipping Manga* demonstrates that explicit frame identifiers can improve Video-LLM temporal grounding. For this system, an inexpensive top-k contact-sheet verifier with visible stable candidate IDs is worth an ablation before attempting model fine-tuning.

### VBS systems

VBS 2025/2026 system lists and winners show continued emphasis on multimodal retrieval, LLM integration, dynamic temporal search, localized text, temporal queries, and VQA. The 2026 top systems include PraK V4, NII-UIT's VQA/multimodal system, and Exquisitor's temporal-query system. These are the closest ecosystem references for competition-system design.

## Ranked experiment program

### Tier 0 — evaluation expansion (mandatory before serious fitting)

Create at least:
- 200–500 development KIS queries with multi-positive/graded labels where ambiguity exists;
- 50–100 hidden KIS holdout queries;
- 50+ verified QA cases with answer aliases and exact evidence-frame intervals;
- 30+ TRAKE sequences with event intervals, not only video labels.

Stratify by failure type: action, object, person/name, OCR, ASR, count/spatial, scene, multilingual, temporal sequence, short events, same-video distractors.

### Tier 1 — highest expected return / low compute

1. Validate Unicode text-index v6.
2. Validate literal-text OCR routing on name/lower-third/identifier cases.
3. Validate QA local-evidence candidate-video reranking.
4. Tune only bounded adaptive branch reliability, not unrestricted global weights.
5. Evaluate temporal neighborhood cohesion around KIS/TRAKE peaks.
6. Run query-by-query failure clustering and branch-rescue accounting.

### Tier 2 — stronger adaptive retrieval

1. Learn/query-fit branch reliability on dev only, then freeze and evaluate holdout.
2. Compare:
   - fixed weighted RRF;
   - route-only adaptive RRF;
   - route + inter-retriever agreement;
   - lightweight learned fusion (logistic/LambdaMART if enough labels).
3. Calibrate score confidence without mixing incompatible raw score scales blindly.
4. Add query-type confidence and adaptive candidate/rerank depth.

### Tier 3 — temporal research

1. Anchor-aware neighborhood cohesion for moment peaks.
2. Bidirectional start/end search around strong anchors.
3. DANTE with event-specific uncertainty and candidate intervals, while preserving monotonic order.
4. Evaluate frame representative selection: peak vs plateau center vs boundary-aware center.
5. Compare strict frame accuracy and interval hit rate, not only video rank.

### Tier 4 — selective VLM verification

Only trigger on uncertain top results. Compare:
- no VLM;
- top-5/top-10 contact sheet;
- numbered-frame contact sheet;
- query-type conditional VLM;
- evidence-only VLM for Q&A.

Record point gain per second and per API dollar. Reject VLM stages that improve one cutoff while hurting broader Recall or interaction time.

## Strongest current paper candidates

### 1. Query-Adaptive Multimodal Retrieval Mixture for Exact-Frame Video Search

**Potential claim:** query-dependent reliability routing/fusion across visual, OCR, ASR and object retrievers improves top-rank exact-frame retrieval while staying lightweight.

**Novelty status:** unverified. MoR establishes adaptive heterogeneous retrieval in text/RAG; VBS systems already combine modalities. Publication value depends on the specific reliability formulation, exact-frame/temporal setting, and strong ablations.

**Required ablations:** fixed SigLIP; SigLIP+PE; each sparse modality; fixed RRF; route-only; agreement-only; full adaptive mixture; learned mixture; latency/cost.

### 2. Provenance-Preserving Evidence Retrieval for Video QA

**Observed seed result:** saved real-machine QA evidence R@20/R@50 and selected evidence-frame accuracy improved from 50% to 100% after preserving OCR/ASR source-frame lineage.

**Potential claim:** evidence aggregation in long-video QA must preserve the exact visual provenance of text/audio snippets, otherwise an answer may be semantically right but paired with an invalid competition frame.

**Novelty status:** potentially interesting but unverified; must compare against retrieval/evidence-chain long-video QA work.

### 3. Robust Monotonic Multi-Event Alignment with Calibrated Semantic Evidence

**Observed seed result:** DANTE raw-semantic tie-breaking improved strict event-frame accuracy from 0/4 to 3/4 on the only fully annotated sequence.

**Potential claim:** robust normalized scoring plus information-preserving secondary evidence and interval-aware refinement improves multi-event temporal alignment under sparse keyframe sampling.

**Novelty status:** current tie-break alone is incremental. It becomes research-worthy only if extended and demonstrated across a substantially larger temporal benchmark.

## Rules before making paper claims

- Do not report the 2-case QA or 1-sequence TRAKE improvement as statistically representative.
- Do not optimize on the KIS "formal meeting" case until its annotation is independently reviewed; prior audit found query/label inconsistency.
- Keep all competition tuning on dev; freeze before holdout.
- Publish exact data/index/model fingerprints and evaluator version.
- Include rejected ablations and failure clusters, not only winning configurations.
