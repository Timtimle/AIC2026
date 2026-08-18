# AIC2026 Final Optimization Report

## Scope

Source-level integration and optimization of the uploaded AIC2026 project with external local ASR/PE-Core artifacts expected under:

```text
data/asr/asr.jsonl
data/pecore/pecore_features.npy
data/pecore/pecore_metadata.jsonl
```

No large data was bundled or regenerated.

## Main bottlenecks found in the uploaded source

1. Full fp16 visual banks were repeatedly converted to fp32 in query-time loops.
2. TRAKE event retrieval and global rescue duplicated full-corpus score/cast work.
3. Full global score sorting was used where only a small number of unique videos was needed.
4. KIS and TRAKE could instantiate duplicate heavy retrieval runtimes.
5. Text SQLite connections were opened repeatedly.
6. Object-aware retrieval could scan all detector rows on every routed query.
7. UI hot searches enriched large diagnostic ranking lists that the operator never sees.
8. Mapping/metadata could be reparsed separately by the UI media path.
9. Vietnamese network translation was unavoidable even in the supposed FAST mode.
10. Raw PE row order could not safely be assumed to match canonical SigLIP row order.
11. Segment ASR timestamps were not handled with the current `start_sec/end_sec` schema.
12. Double-click did not satisfy the required full-image inspection workflow.

## Final architecture

```text
                    ┌──────────── FAST: local multilingual SigLIP2 ────────────┐
query ── router ────┤                                                          │
                    └─ AUTO/DUAL: SigLIP2 + verified PE-Core ─────────────────┤
                                      │                                        │
                                      ├─ routed OCR (SQLite FTS)               │
                                      ├─ routed ASR (SQLite FTS + timestamps)  │
                                      └─ routed sparse object postings         │
                                                                               ▼
                                                        conservative rank fusion
                                                                               │
                                                              diversity + mapping
                                                                               │
                                                                dense visual grid
                                                                               │
                                                   double-click full image/context
```

TRAKE reuses the same visual/text/object runtimes, performs event-level retrieval/temporal assembly, and exposes FAST (no VLM) vs DEEP (optional Top-N VLM) operation.

Q&A reuses KIS + OCR/ASR evidence locally; remote AI answer generation is optional/operator-triggered.

## Safety / correctness invariants

- PE index import aborts on missing/extra/duplicate canonical keys.
- Runtime refuses unverified/incomplete PE index metadata.
- Canonical `(video_id,keyframe_id)` identity is preserved.
- Keyframe ID is never silently substituted for original frame ID.
- ASR start/end timestamps are preserved.
- Optional modality failure does not remove the SigLIP fast fallback.
- Objects remain soft evidence, not a destructive hard filter.
- Caption generation is not enabled by this patch.

## Real-data measurements still required locally

Because the uploaded project intentionally excluded the large data/index files, real latency/Recall@K cannot be measured in this environment.

Run after overlaying the patch onto the actual project:

```cmd
python scripts\prepare_competition_runtime.py
python scripts\benchmark_dense_search.py --features data\index_siglip2\features.npy
python scripts\benchmark_dense_search.py --features data\index_pe_core\features.npy
python scripts\benchmark_kis_latency.py --profile competition --mode fast --repeat 3
python scripts\benchmark_kis_latency.py --profile competition --mode auto --repeat 3
```

For retrieval quality use the real GT file with `scripts/eval_kis.py` and compare `--search-mode fast`, `auto`, `dual`, `pe` before freezing competition defaults.

## Runtime tuning knobs

```cmd
set SIGLIP_SEARCH_BACKEND=auto
set PE_SEARCH_BACKEND=auto
set SIGLIP_DEVICE=auto
set AIC_WARMUP=1
set AIC_WARM_PE_TEXT=1
```

If RAM is constrained:

```cmd
set SIGLIP_SEARCH_BACKEND=mmap
set PE_SEARCH_BACKEND=mmap
```

Explicit CUDA dense banks should be selected only after `benchmark_dense_search.py --backend mmap --backend ram --backend cuda` proves worthwhile on the target GPU and top-k agreement is acceptable.

## Operator workflow

- Start with KIS FAST for the lowest-latency first attempt.
- Switch to AUTO/DUAL when additional semantic recall is useful.
- Use PE rescue when SigLIP phrasing misses.
- Use OCR/ASR queries naturally; the router activates relevant local evidence.
- Double-click any candidate to inspect it full-size.
- Press `S` on a candidate to search visually similar frames.
- Browse neighbors/video context before reformulating when the right video is near the top.
- Use TRAKE FAST first; DEEP only when optional VLM verification is worth extra time.
- Use Q&A evidence search before paying for an AI answer call.

## Acceptance rule

Do not call a fusion configuration “best” from intuition. Freeze the final live mode only after the local benchmark shows both acceptable p95 latency and better/equal Recall@K / GT rank on held-out cases.

## Source QA completed in the build environment

- original uploaded baseline: `21 passed` before the optimization work;
- optimized final regression suite: `37 passed`;
- `python -m compileall -q src scripts tests`: PASS;
- `node --check ui/kis.js`: PASS;
- `node --check ui/app.js`: PASS;
- `node --check ui/qa.js`: PASS;
- CLI parser smoke checks for preparation/import/benchmark/evaluator scripts: PASS;
- FastAPI demo integration: `/`, `/kis`, `/qa`, health, async KIS, image similarity, Q&A evidence, optional Q&A answer, async TRAKE: PASS.

The test suite includes contracts for PE row reordering/rejection, ASR schema-v5 timing, object postings equivalence, dense exact search, Q&A evidence, TRAKE global-rescue optimization, FAST Vietnamese network bypass, double-click full-image UI behavior, and stale-search protection.
