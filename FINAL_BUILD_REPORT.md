# AIC2026 Textual KIS — Final Build Report

## What changed

The KIS code was rebuilt around a competition-safe principle: preserve the already-working SigLIP2 semantic retriever, fix exact original-frame identity, then add research branches only as non-destructive, optional rescue paths.

Key changes:

1. **Exact frame mapping**
   - canonical resolver for `keyframe_id -> original frame_id + timestamp`
   - mapping CSV is the source of truth
   - no fallback that silently treats a keyframe number as an original frame ID

2. **Fast primary dense retrieval**
   - existing SigLIP2 model/index preserved
   - exact exhaustive search simplified to one global top-k selection per query branch

3. **Vietnamese input path**
   - cached VI -> EN faithful translation + concise visual rewrite
   - GPT-5.6 Luna only on cache miss
   - English evaluation uses zero translation API calls
   - translation failure immediately falls back to the original Vietnamese query through multilingual SigLIP2; it does not trigger a heavyweight emergency translator

4. **Soft object branch**
   - directly uses the existing frame-aligned detector index
   - optional, low-weight rescue; never hard-filters semantic results

5. **Offline text side-index**
   - OCR / ASR / captions stored in SQLite FTS5
   - query-time work is indexed text retrieval only
   - deterministic query routing gates OCR/ASR branches

6. **Optional PE-Core branch**
   - aligned offline index builder and runtime backend
   - not enabled in the frozen live profile until official-GT ablation wins

7. **Neighboring-keyframe refinement**
   - searches a tiny set of already-indexed neighboring keyframes inside candidate videos
   - no whole-video decode per query

8. **Safe multimodal fusion**
   - weighted rank fusion instead of mixing incomparable raw score scales
   - auxiliary-only candidates are discounted

9. **Evaluation and latency**
   - separates anchor, fused candidate rank and actual final diversified output
   - official-oriented exact frame R@1/5/20/50/100
   - per-video diversity ablation
   - warm p50/p95 timing tool

10. **Competition UI**
   - `/kis` route
   - ranked keyframe cards with exact original frame/timestamp and mapping status
   - copy action refuses unmapped frame IDs

## Supplied data validation performed during this build

The uploaded code-free data metadata/index subset was inspected directly:

- SigLIP2 metadata rows: **177,321**
- represented videos: **873**
- SigLIP2 feature dimension (from model_info): **1536**
- SigLIP2 model: `hf-hub:timm/ViT-gopt-16-SigLIP2-384`
- mapping CSVs required for represented videos: **all present**
- keyframe IDs missing from mapping CSVs: **0 / 177,321**
- object classes: **550**
- object detections: **2,448,333**
- object offsets aligned to all 177,321 metadata rows

The existing object arrays were also exercised directly during development; a sample object query over the ~2.45M detection index completed in a few hundredths of a second in this environment. This is only an index-branch microbenchmark, not end-to-end KIS latency.

## Existing regression baseline retained as evidence

The previously supplied 8-query English duplicate-aware run took 103.531 seconds total and used zero translation API calls. It reported 6 PASS, 1 ambiguous case and 1 duplicate-heavy exact-GT-low case. The current `competition` profile deliberately does not auto-enable new experimental branches because that small regression does not justify changing the live baseline by itself.

## What is intentionally NOT claimed

The final ZIP does **not** claim that PE-Core, OCR/ASR/caption fusion, object rescue, or neighbor refinement already beats the frozen baseline on official AIC2026 GT. That would require the actual held-out/official frame-level benchmark.

The uploaded data subset intentionally omitted `data/index_siglip2/features.npy`, so a full end-to-end SigLIP retrieval benchmark could not be rerun inside this build environment. The code includes reproducible commands to run the real ablation on the user's complete local project.

Similarly, a heavy Qwen3-VL reranker is not promoted into the live path without hardware/GT evidence. The base system must remain fast and reliable during competition.

## QA performed

- all Python source compiled successfully after the final fail-open/latency patch
- 9/9 unit tests pass; KIS tests cover exact frame mapping, safe fusion, query routing and FTS text retrieval
- FastAPI demo-mode KIS endpoint/UI smoke test passes (`/api/health`, `/kis`, `/api/kis/search`)
- no hardcoded Windows drive path is required by KIS source
- no API key is bundled
- optional indexes fail open to the base visual retriever

## Recommended first commands on the full local data

```powershell
python scripts\validate_kis_data.py
python scripts\run_kis.py --profile competition
python scripts\benchmark_kis_latency.py --profile competition
```

Then, with a real frame-level GT file:

```powershell
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition --max-frames-per-video 1
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition --max-frames-per-video 2
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition --max-frames-per-video 3
```

Only after freezing that baseline should optional branches be promoted one at a time.
