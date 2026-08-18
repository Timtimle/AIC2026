# AIC2026 Competition Workstation UI — Optimized v3

One local FastAPI server provides three operator workspaces. There is no npm build and no second backend process.

```text
http://127.0.0.1:8000/kis   Textual KIS
http://127.0.0.1:8000/qa    Q&A / VQA evidence workspace
http://127.0.0.1:8000/      TRAKE temporal retrieval
```

## One-time preparation

The large raw artifacts stay in your existing project and are never bundled into the code patch:

```text
data/asr/asr.jsonl
data/pecore/pecore_features.npy
data/pecore/pecore_metadata.jsonl
```

Prepare only lightweight/runtime indexes:

```cmd
cd E:\Projects\AIC2026\AIC2026
python scripts\prepare_competition_runtime.py
```

This command:

1. validates the existing ASR JSONL structure and segment time ranges;
2. validates PE-Core shape/metadata;
3. aligns PE-Core to the canonical SigLIP2 `(video_id,keyframe_id)` ordering (it aborts on missing/extra/duplicate keys);
4. builds text-index schema v5 with ASR segment timestamp provenance;
5. builds class→frame detector postings so object queries do not scan every detection;
6. runs final index/data validation before reporting PASS.

PE image embeddings are **not** regenerated. If the official PE query runtime is not installed:

```cmd
python scripts\install_pecore_runtime.py
```

## Run

```cmd
pip install -r requirements.txt
pip install -r requirements-ui.txt
python scripts\run_ui.py
```

The server warms the shared SigLIP2 runtime and, when available, the PE text encoder in a background startup worker. KIS and TRAKE share the same retrieval engine instead of loading duplicate SigLIP/PE banks.

## KIS workflow

Retrieval mode can be switched instantly:

- **AUTO** — SigLIP2 + PE-Core visual branch; OCR/ASR/object branches are query-routed.
- **FAST** — SigLIP2 only; Vietnamese queries stay local/multilingual and skip the network translation call.
- **DUAL** — force SigLIP2 + PE-Core visual retrieval.
- **PE rescue** — PE-Core only, useful when the primary backbone misses a semantic concept.

The ranked grid is deliberately dense for competition scanning. Single-click selects a frame. **Double-click always opens the full/highest-available keyframe** without launching another search. The viewer supports zoom, pan, previous/next result and `Esc` close. Press `S` on a selected/open frame to launch image-to-image similarity retrieval using the already indexed visual vectors.

KIS keyboard controls:

- `/` focus query
- `Enter` search
- `J/K` or arrows move through results
- `C` copy canonical `video_id,frame_id`
- `P` pin/unpin candidate
- `V` video context
- `S` image similarity
- double-click full image
- `U` one result per video
- `[` / `]` grid density
- `Esc` close overlay

Search sessions are retained in tabs. A completed stale/background request updates only its own history tab and cannot overwrite the currently visible result grid.

## Q&A / VQA workflow

Q&A is **evidence-first** to avoid unnecessary API latency/cost:

1. `Find evidence` reuses warm KIS plus the local OCR/ASR FTS index.
2. Visual candidates and timestamped OCR/ASR evidence appear immediately for manual inspection.
3. Double-click any visual candidate for the full image.
4. `Ask AI` / `A` is optional. Only then are the top evidence images/text sent to the configured multimodal OpenAI model.

The Q&A prompt is instructed to use only supplied evidence and return insufficient evidence instead of guessing. Set the optional model with:

```cmd
set AIC_QA_MODEL=gpt-4.1
```

`OPENAI_API_KEY` is required only for the optional AI-answer step, not local evidence retrieval.

## TRAKE workflow

TRAKE now exposes:

- **FAST** — core multimodal retrieval + temporal assembly, no VLM reranker.
- **DEEP** — optional Top-N VLM verification.

FAST is the recommended first attempt during live competition; switch to DEEP only when visual verification is worth the extra seconds/API call.

TRAKE result/event thumbnails also support double-click full-image inspection with zoom/pan and previous/next event navigation.

## Speed controls

Defaults avoid the previous repeated fp16→fp32 full-corpus cast. The exact normalized feature bank is materialized once into contiguous fp32 RAM when memory permits. Ranking remains exhaustive exact inner product; this change does not introduce ANN recall loss.

Useful environment variables:

```cmd
set SIGLIP_SEARCH_BACKEND=auto
set PE_SEARCH_BACKEND=auto
set SIGLIP_DEVICE=auto
set AIC_WARMUP=1
set AIC_WARM_PE_TEXT=1
```

If RAM is tight:

```cmd
set SIGLIP_SEARCH_BACKEND=mmap
set PE_SEARCH_BACKEND=mmap
```

Benchmark the actual competition machine rather than guessing:

```cmd
python scripts\benchmark_dense_search.py --features data\index_siglip2\features.npy
python scripts\benchmark_dense_search.py --features data\index_pe_core\features.npy
python scripts\benchmark_kis_latency.py --profile competition --mode auto --repeat 3
python scripts\benchmark_kis_latency.py --profile competition --mode fast --repeat 3
```

`benchmark_kis_latency.py` reports per-stage mean/p50/p95 and writes JSON under `outputs/`.

## Demo UI without data/models

```cmd
set AIC_UI_DEMO=1
python scripts\run_ui.py
```

This exercises KIS, similarity, Q&A evidence/answer UI, TRAKE and media interaction endpoints without loading the real corpus.
