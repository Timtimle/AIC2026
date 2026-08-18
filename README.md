# AIC2026 — Competition Video Retrieval

> **Optimized runtime update (2026-08):** ASR schema-v5 integration, safely aligned PE-Core-L14-336 second visual backbone, one-time exact dense-bank materialization, shared KIS/TRAKE runtime, sparse detector postings, evidence-first Q&A, FAST/DEEP TRAKE modes, and competition UI with double-click full-image inspection + image similarity. Run `python scripts\prepare_competition_runtime.py` once after placing the existing ASR/PE artifacts under `data/`. See `README_UI.md` and `OPTIMIZATION_CHANGELOG.md`.

Code-only AIC2026 repository for Textual KIS and TRAKE. Local datasets, videos, keyframes, feature indexes, model weights, generated outputs, and secrets are intentionally excluded from the final ZIP.

## Textual KIS: final architecture

The live-safe profile keeps the strongest already-tested path simple:

```text
English query
  -> SigLIP2 exact dense retrieval
  -> controlled per-video diversity
  -> exact keyframe -> original frame/timestamp mapping
  -> Top-K

Vietnamese query
  FAST -> direct multilingual SigLIP2 (zero network translation)
  AUTO/DUAL/PE -> persistent translation cache
               -> one compact API call only on cache miss
               -> faithful English + concise visual rewrite
               -> routed visual/text/object retrieval
               -> safe fusion
               -> diversity + exact frame mapping
```

The `competition` profile now **loads prepared local evidence once**, but query routing controls what actually runs per query:

- SigLIP2 is the primary visual baseline.
- PE-Core-L14-336 is the second visual/rescue backbone in `AUTO`/`DUAL`; `FAST` skips it.
- OCR/ASR/object evidence runs only when the query route indicates it is useful.
- Caption remains off by default.
- Neighbor refinement remains research-only (`best` profile).
- Fusion is conservative rank fusion; every modality keeps provenance for diagnostics.

DANTE and full-corpus VLM inference are not used by KIS. Expensive verification is isolated to optional TRAKE `DEEP` or operator-triggered Q&A.

## Profiles

| Profile | Purpose | Default modules |
|---|---|---|
| `fast` | minimal latency / fallback | SigLIP2 only |
| `competition` | live workstation | SigLIP2 + prepared PE-Core; OCR/ASR/object evidence is query-routed; exact frame mapping |
| `best` | research/ablation | object + text side-index + PE-Core + neighbor refinement when their indexes exist |

`best` means **research profile**, not “proven leaderboard-best”. Promote modules to the live profile only after real GT evaluation.

## Required local data

At minimum:

```text
data/
├─ index_siglip2/
│  ├─ features.npy
│  ├─ metadata.jsonl
│  └─ model_info.json
├─ mapping/
│  └─ map-keyframes/
│     ├─ Lxx_Vxxx.csv
│     └─ ...
└─ keyframes/
   └─ ...
```

The mapping CSV schema used by this project is:

```text
n,pts_time,fps,frame_idx
```

`n` is the keyframe number; `frame_idx` is the original video frame. They are **not interchangeable**.

Optional indexes:

```text
data/index_objects/       # existing detector index
data/index_kis_text/      # generated OCR/ASR/caption FTS index
data/index_pe_core/       # generated PE-Core dense index
```

Validate local data before a serious run:

```powershell
python scripts\validate_kis_data.py
```

## Setup

Install the PyTorch build appropriate for the machine first, then:

```powershell
pip install -r requirements.txt
```

UI:

```powershell
pip install -r requirements-ui.txt
```

One-time competition runtime preparation after the existing ASR/PE files are in `data/`:

```powershell
python scripts\prepare_competition_runtime.py
```

This validates/reorders PE-Core safely, rebuilds the OCR+ASR text index (schema v5), and builds sparse object postings. It never regenerates ASR or PE image embeddings. If preparation reports that the PE query encoder is missing, install the official runtime once:

```powershell
python scripts\install_pecore_runtime.py
```

Developer tests:

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

### GPU selection

The text encoder default is `auto`: CUDA when available, with automatic CPU fallback on CUDA failure. To force a device:

```powershell
$env:SIGLIP_DEVICE="cuda"
```

Always benchmark both on the actual competition machine; do not assume GPU is faster if VRAM/pagefile pressure causes instability.

## Vietnamese query translation

Vietnamese KIS queries use `gpt-5.6-luna` only on a persistent-cache miss. The API request explicitly uses reasoning effort `none` because translation/rewrite is latency-critical, and token usage is logged when the SDK exposes it. English KIS evaluation makes zero translation API calls.

PowerShell:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

Cache:

```text
outputs/kis_cache/translation_cache.json
```

If the API is unavailable, KIS fails open immediately to the original Vietnamese query through multilingual SigLIP2. It deliberately does **not** load a large emergency translation model during a live query.

## Run KIS

Interactive competition profile:

```powershell
python scripts\run_kis.py --profile competition --mode auto
```

One query:

```powershell
python scripts\run_kis.py --profile competition --mode auto --query "A chef slices salmon on a cutting board."
```

Vietnamese:

```powershell
python scripts\run_kis.py --profile competition --mode auto --query "Một đầu bếp đang cắt cá hồi trên thớt."
```

Interactive search modes:

- `--mode fast`: SigLIP2 only; Vietnamese queries stay local/multilingual and **skip the network translation call**. Use this for the fastest first attempt.
- `--mode auto`: routed OCR/ASR/object evidence + PE-Core where configured; Vietnamese translation/rewrite uses persistent cache/API on a miss.
- `--mode dual`: force both SigLIP2 and PE-Core visual branches.
- `--mode pe`: PE-Core-only semantic rescue.

Useful ablation switches:

```powershell
python scripts\run_kis.py --profile competition --objects
python scripts\run_kis.py --profile competition --text-index
python scripts\run_kis.py --profile competition --neighbor
python scripts\run_kis.py --profile competition --pe
python scripts\run_kis.py --profile competition --max-frames-per-video 2
python scripts\run_kis.py --profile competition --expand
```

The browser result view shows:

- rank
- keyframe image
- `video_id`
- keyframe ID
- **original frame ID**
- timestamp
- mapping status
- active fusion modalities
- stage latency

## KIS UI

Start the single Python UI server:

```powershell
python scripts\run_ui.py
```

Open:

```text
http://127.0.0.1:8000/kis
```

Single-click selects a result. **Double-click a thumbnail opens the full/highest-available keyframe immediately** with zoom/pan/previous/next; `Esc` closes it and `S` launches image-to-image similarity from the selected frame. Use `C` to copy the selected `video_id,frame_id`. The UI refuses to pretend a keyframe ID is an original frame ID when mapping is unavailable.

Demo mode (does not load retrieval models):

```powershell
$env:AIC_UI_DEMO="1"
python scripts\run_ui.py
```

## Official-oriented KIS evaluation

No official benchmark/GT is bundled. Pass the real JSON or JSONL path explicitly.

Example frame-level case:

```json
{
  "id": "q001",
  "query_en": "A chef slices salmon on a cutting board.",
  "query_vi": "Một đầu bếp đang cắt cá hồi trên thớt.",
  "gt_video_id": "Lxx_Vxxx",
  "gt_frame_start": 1000,
  "gt_frame_end": 1060
}
```

English-only (zero translation API calls):

```powershell
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition
```

VI vs EN:

```powershell
python scripts\eval_kis.py REAL_GT.json --mode paired --profile competition
```

Ablate per-video diversity:

```powershell
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition --max-frames-per-video 1
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition --max-frames-per-video 2
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition --max-frames-per-video 3
```

The evaluator separates:

- `anchor`: literal/faithful visual retrieval diagnostic
- `fusion`: pre-diversity fused candidate diagnostic
- `final`: actual diversified + mapped competition output

It reports `R@1/5/20/50/100`; deeper `R@500/1000/2000` and MRR are diagnostic only. For frame GT, a hit requires the correct video **and** an accepted original frame.

## Special-case regression

English-only, no translation API:

```powershell
python scripts\check_kis_cases.py
```

Paired VI/EN (persistent cache avoids paying twice for the same VI query):

```powershell
python scripts\check_kis_cases.py --mode paired
```

This regression is for debugging, not a substitute for official hidden/held-out GT.

## Latency benchmark

Preload once, warm up, then measure repeated queries:

```powershell
python scripts\benchmark_kis_latency.py --profile competition --mode auto --repeat 3
```

Use p50/p95 rather than one lucky query. Optional branches must earn their latency with official Recall@K gains.

## Offline text side-index: OCR / ASR / captions

### Real OCR extraction

The KIS text branch requires **actual OCR records**. The FTS builder alone does not read pixels.
Install a PaddlePaddle inference engine suitable for the machine, then:

```powershell
pip install -r requirements-ocr.txt
```

Smoke-test one known video first (cheap and resumable):

```powershell
python scripts\build_kis_ocr.py --video L21_V013 --replace --build-index
python scripts\check_kis_ocr.py "ĐẠO DIỄN HOÀN PHÚC" --top-k 20
```

The OCR builder defaults to Vietnamese-capable PP-OCRv6 medium models, writes one processed record for every keyframe (including empty/no-text frames so resume works correctly), and stores recognized text in `data/ocr/ocr.jsonl`.

After the smoke test succeeds, build/resume the full corpus offline:

```powershell
python scripts\build_kis_ocr.py --build-index
```

Then enable the branch in KIS without enabling unrelated experimental modules:

```powershell
python scripts\run_kis.py --profile competition --ocr
```

### Rebuild text index from existing sources

If OCR/transcript/caption files already exist locally, rebuild only the lightweight FTS side-index:

```powershell
python scripts\build_kis_text_index.py --auto --replace
```

The builder scans these local directories when present:

```text
data/ocr/
data/asr/
data/transcripts/
data/captions/
data/summaries/
```

Text-index schema v5 stores timestamp provenance for real segment-level ASR (`start_sec`/`end_sec`, nearest-frame mapping) and also stores both original evidence and an accent-insensitive normalized form (including Vietnamese `đ`/`Đ`). Exact quoted text from the **original user query** is preferred for OCR search, so translation never turns a literal screen phrase such as `"ĐẠO DIỄN: HOÀN PHÚC"` into an English phrase before lookup.

Query-time OCR/ASR/caption retrieval uses the prebuilt SQLite FTS index; it does **not** run corpus-wide OCR/ASR/captioning per query.

## Optional PE-Core index

The raw PE embeddings were generated offline with **PE-Core-L14-336 (1024-D)**. Do not regenerate them during normal setup. Put the existing files at:

```text
data/pecore/pecore_features.npy
data/pecore/pecore_metadata.jsonl
```

Then validate and align them to the canonical SigLIP2 `(video_id,keyframe_id)` order:

```powershell
python scripts\import_pecore_index.py --replace
```

The importer aborts on duplicate/missing/extra keys and reorders rows only when necessary. Install the official PE query runtime once with `python scripts\install_pecore_runtime.py`. Runtime refuses an unverified/incomplete PE index.

## Object branch

The supplied object index layout supported by KIS is:

```text
data/index_objects/
├─ offsets.npy
├─ class_ids.npy
├─ scores.npy
├─ boxes.npy
└─ classes.json
```

Object evidence is a low-weight rescue rank, not a hard filter. This is intentional: detector labels/counts can be wrong and must not erase a strong semantic candidate.

## Submission

The repository keeps a clean internal result schema with `video_id`, `keyframe_id`, `frame_id`, and timestamp. It does **not** invent a Codabench ZIP/CSV schema that has not been confirmed by the actual 2026 sample submission/rules.

See `docs/SUBMISSION_NOTES.md`.

## TRAKE

TRAKE remains separate and is preserved:

```powershell
python scripts\run_trake.py --mode fast
```

KIS changes are kept task-local where practical; the shared SigLIP exact-search optimization preserves ranking semantics.

## Research / design notes

- `docs/KIS_ARCHITECTURE.md`
- `docs/KIS_RESEARCH_NOTES.md`
- `docs/KIS_DATA_SCHEMA.md`
- `docs/KIS_ABLATION.md`
- `docs/SUBMISSION_NOTES.md`
- `FINAL_BUILD_REPORT.md`

# AIC2026 — Multimodal Video Retrieval Workbench

<p align="center">
  <b>Fast interactive retrieval for Textual KIS · Q&A · TRAKE</b><br/>
  <sub>SigLIP2 · PE-Core · OCR · ASR · Object evidence · Temporal alignment</sub>
</p>

---

## Overview

AIC2026 is a local, competition-oriented multimedia retrieval system built for three video-search tasks:

| Task | Goal | Output |
|---|---|---|
| **Textual KIS** | Find the exact video moment described by text | `video_id, frame_id` |
| **Q&A** | Find the relevant moment and answer a question from evidence | `video_id, frame_id, answer` |
| **TRAKE** | Retrieve one video and align a sequence of semantic events | `video_id, frame_1, ..., frame_n` |

The current development corpus contains **873 videos** and **177,321 keyframes**. Large datasets, keyframes, model weights and generated indexes are intentionally kept local and are not committed to Git.

---

## System pipeline

```mermaid
flowchart LR
    Q[User query] --> R{Fast query routing}

    R -->|visual| S[SigLIP2]
    R -->|semantic rescue| P[PE-Core L14-336]
    R -->|visible text| O[OCR index]
    R -->|spoken content| A[ASR index]
    R -->|objects / counts| D[Object postings]

    S --> F[Candidate fusion]
    P --> F
    O --> F
    A --> F
    D --> F

    F --> M[Canonical keyframe / frame mapping]
    M --> K[KIS ranked frames]
    M --> QA[Q&A evidence localization]
    M --> T[TRAKE temporal alignment]

    K --> UI[Competition UI]
    QA --> UI
    T --> UI
```

### Design principle

The hot path avoids expensive full-corpus reasoning. Models and indexes are loaded once, cheap branches run first, and expensive verification is restricted to small candidate sets when needed.

---

## Retrieval architecture

### Textual KIS

```mermaid
flowchart TD
    Q[KIS query] --> V[SigLIP2 retrieval]
    Q --> G{Route evidence}
    G --> P[PE-Core]
    G --> O[OCR]
    G --> A[ASR]
    G --> B[Objects]

    V --> U[Candidate union]
    P --> U
    O --> U
    A --> U
    B --> U

    U --> F[Conservative rank fusion]
    F --> X[Video diversity + exact frame mapping]
    X --> R[Top-K results]
```

Available search modes:

- **FAST** — SigLIP2 only, minimum latency.
- **AUTO** — routed multimodal evidence.
- **DUAL** — SigLIP2 + PE-Core.
- **PE** — PE-Core semantic rescue.

Captioning is intentionally **off by default**. It is treated as an optional research branch rather than a mandatory online dependency.

### Q&A

Q&A is evidence-first rather than answer-first:

```mermaid
flowchart LR
    E[Event description] --> R[Retrieve candidate videos]
    Q[Question] --> L[Localize answer evidence]
    R --> L
    L --> V[Visual evidence]
    L --> O[OCR evidence]
    L --> A[ASR evidence]
    V --> Z[Grounded answer]
    O --> Z
    A --> Z
```

The UI keeps the event description and question separate, exposes the supporting frames/transcript evidence, and allows manual inspection before submission.

### TRAKE

```mermaid
flowchart TD
    Q[Temporal query] --> D[Event decomposition]
    D --> E1[Event 1 retrieval]
    D --> E2[Event 2 retrieval]
    D --> EN[Event N retrieval]

    E1 --> C[Candidate video aggregation]
    E2 --> C
    EN --> C

    C --> M[Per-video event score matrix]
    M --> T[DANTE monotonic alignment]
    T --> S[Semantic peak alternatives]
    S --> R[Ranked video sequences]
```

Temporal alignment prioritizes **semantic correctness and event order**. It does not force valid events to be artificially close together in time.

---

## Competition UI

Run one local server and switch between the three tasks:

| Page | URL | Main workflow |
|---|---|---|
| KIS | `http://127.0.0.1:8000/kis` | Dense image-first result grid |
| Q&A | `http://127.0.0.1:8000/qa` | Event + question + grounded evidence |
| TRAKE | `http://127.0.0.1:8000/` | Event sequence + semantic peaks |

KIS is optimized for rapid visual verification:

- full keyframe thumbnails without destructive cropping;
- single click to inspect;
- **double click to open the full keyframe**;
- zoom / pan / previous / next;
- neighboring-frame context;
- image-to-image similarity from a selected frame;
- shortlist / pin workflow;
- exact original-frame mapping for submission.

---

## Performance-oriented design

The runtime is structured around interactive latency:

- persistent SigLIP2 / PE-Core encoders;
- persistent search indexes;
- memory-mapped dense feature banks where appropriate;
- cached query embeddings / reusable query state;
- sparse object posting lists instead of scanning all detections;
- persistent OCR / ASR text index;
- routed multimodal branches instead of running everything on every query;
- Top-K selection instead of full-corpus sorting when possible;
- shared KIS / TRAKE retrieval runtime;
- expensive VLM verification restricted to small candidate sets.

Use the included benchmark scripts to measure the actual competition machine rather than assuming one index/backend is always fastest.

---

## Repository layout

```text
AIC2026/
├── configs/                 # runtime/model configuration
├── docs/                    # architecture and research notes
├── scripts/                 # build, benchmark and launch tools
├── src/
│   ├── api/                 # FastAPI backend
│   ├── common/
│   ├── retrieval/           # shared dense retrieval runtime
│   └── tasks/
│       ├── kis/             # KIS routing, fusion, PE, OCR/ASR, objects
│       ├── qa/              # evidence-first Q&A
│       └── trake/           # decomposition + temporal alignment
├── tests/                   # regression / structural tests
├── ui/                      # KIS, Q&A and TRAKE frontend
├── models/                  # local-only model cache placeholder
└── outputs/                 # local generated outputs
```

---

## Local data

Large AIC data is intentionally excluded from Git.

Expected core paths:

```text
data/
├── keyframes/
├── mapping/
│   └── map-keyframes/
├── index_siglip2/
│   ├── features.npy
│   ├── metadata.jsonl
│   └── model_info.json
├── index_objects/
├── ocr/
│   └── ocr.jsonl
├── asr/
│   └── asr.jsonl
└── pecore/
    ├── pecore_features.npy
    └── pecore_metadata.jsonl
```

Prepared runtime indexes are created locally under paths such as:

```text
data/index_kis_text/
data/index_pe_core/
```

PE-Core rows are **never assumed** to have the same ordering as SigLIP2. Import validates and aligns entries by canonical `(video_id, keyframe_id)` before search.

---

## Setup

### 1. Create an environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip
```

Install the PyTorch build appropriate for your machine, then:

```powershell
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

### 2. Prepare local indexes

After placing the existing ASR and PE-Core files under `data/`:

```powershell
python scripts\prepare_competition_runtime.py
```

This step:

1. validates raw ASR and PE-Core files;
2. safely imports/reorders PE-Core against canonical metadata;
3. rebuilds the local OCR + ASR text index;
4. builds sparse object postings;
5. validates the final runtime indexes.

It **does not regenerate** ASR or PE-Core image embeddings.

If the PE-Core query encoder is not installed yet:

```powershell
python scripts\install_pecore_runtime.py
```

### 3. Launch the UI

```powershell
python scripts\run_ui.py
```

Open:

```text
KIS    http://127.0.0.1:8000/kis
Q&A    http://127.0.0.1:8000/qa
TRAKE  http://127.0.0.1:8000/
```

---

## Validation and benchmarks

Run the regression suite:

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

Validate data/index mappings:

```powershell
python scripts\validate_kis_data.py
```

Benchmark dense retrieval:

```powershell
python scripts\benchmark_dense_search.py --features data\index_siglip2\features.npy
python scripts\benchmark_dense_search.py --features data\index_pe_core\features.npy
```

Benchmark end-to-end KIS latency:

```powershell
python scripts\benchmark_kis_latency.py --profile competition --mode fast --repeat 3
python scripts\benchmark_kis_latency.py --profile competition --mode auto --repeat 3
```

Evaluate KIS with real GT when available:

```powershell
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition
```

Primary competition-oriented ranking checkpoints are:

```text
R@1 · R@5 · R@20 · R@50 · R@100
```

---

## Important implementation details

### Keyframe ID is not frame ID

The competition submission uses the **original video frame ID**. The local mapping CSV is therefore treated as authoritative:

```text
n, pts_time, fps, frame_idx
```

- `n` = extracted keyframe number;
- `frame_idx` = original video frame.

The UI avoids silently substituting one for the other.

### Multimodal fusion is conservative

More modalities do not automatically produce a better ranking. Each branch keeps its own provenance and score, and new fusion behavior should be promoted only after GT evaluation.

### Large assets stay local

Do not commit:

- videos;
- keyframes;
- raw model weights;
- large feature arrays;
- generated indexes;
- API keys / `.env` files.

---

## Development philosophy

> **Retrieve fast, inspect fast, submit the correct frame.**

The system is deliberately operator-friendly: strong automatic retrieval narrows the search space, while full-image inspection, temporal context, semantic alternatives and similarity search let the human operator recover difficult cases quickly.


