# AIC2026 — Multimodal Video Retrieval Workstation

> A competition-oriented local workstation for **Textual KIS**, **Q&A / VQA**, and **TRAKE** over the AIC2026 video corpus.
>
> This repository contains the application code. Large datasets, keyframes, model/index files, generated outputs, and secrets are intentionally kept outside normal Git commits.

---

## 1. What this project does

AIC2026 is a multimodal video retrieval system designed around fast operator inspection and precise frame-level submission.

The current system combines:

- **SigLIP2** — primary dense visual retrieval backbone.
- **PE-Core-L14-336** — complementary visual retrieval / rescue backbone.
- **OCR** — visible text retrieval from keyframes.
- **ASR** — speech transcript retrieval with timestamp provenance.
- **Object detections** — low-weight semantic rescue and object-aware ranking.
- **Exact keyframe → original-frame mapping** — required for frame-correct submission.
- **DANTE temporal alignment** — ordered event alignment for TRAKE.
- **Optional OpenAI VLM reasoning** — evidence-grounded Q&A and optional deep TRAKE verification.
- **FastAPI browser UI** — one local server for KIS, Q&A, and TRAKE.

The working corpus used by this project contains **873 videos** and **177,321 keyframes**.

---

## 2. System architecture

```mermaid
flowchart LR
    U[User Query] --> T{Task}

    T -->|Textual KIS| K[KIS Pipeline]
    T -->|Q&A / VQA| Q[Q&A Pipeline]
    T -->|TRAKE| R[TRAKE Pipeline]

    subgraph IDX[Precomputed Local Evidence]
        S[(SigLIP2<br/>Dense Index)]
        P[(PE-Core<br/>Dense Index)]
        O[(OCR<br/>FTS Index)]
        A[(ASR<br/>FTS Index)]
        D[(Object<br/>Postings)]
        M[(Keyframe →<br/>Original Frame Mapping)]
    end

    K --> S
    K --> P
    K --> O
    K --> A
    K --> D
    K --> M

    Q --> K
    Q --> O
    Q --> A
    Q --> V[Optional VLM Answer]

    R --> S
    R --> P
    R --> O
    R --> A
    R --> D
    R --> X[DANTE Temporal Alignment]

    S --> UI[Competition UI]
    P --> UI
    O --> UI
    A --> UI
    D --> UI
    M --> UI
    V --> UI
    X --> UI
```

### Textual KIS

```mermaid
flowchart LR
    Q[Text Query] --> MODE{Mode}

    MODE -->|FAST| S[SigLIP2]
    MODE -->|AUTO| R[Query Routing]
    MODE -->|DUAL| SD[SigLIP2 + PE-Core]
    MODE -->|PE| P[PE-Core]

    R --> S2[SigLIP2]
    R --> P2[PE-Core]
    R --> OCR[OCR when useful]
    R --> ASR[ASR when useful]
    R --> OBJ[Objects when useful]

    S --> F[Rank / Diversity]
    S2 --> F2[Multimodal Fusion]
    P2 --> F2
    OCR --> F2
    ASR --> F2
    OBJ --> F2
    SD --> F2
    P --> F2

    F2 --> F
    F --> MAP[Exact Frame Mapping]
    MAP --> TOP[Top 100 Results]
```

### Q&A / VQA

```mermaid
flowchart LR
    E[Event Description] --> K[Retrieve Candidate Videos]
    Q[Question] --> L[Localize Answer Moment]
    K --> L

    L --> V[Visual Evidence]
    L --> O[OCR Evidence]
    L --> A[ASR Evidence]

    V --> UI[Evidence Workspace]
    O --> UI
    A --> UI

    UI -->|Optional Ask AI| M[Multimodal VLM]
    M --> ANS[Answer + Best Evidence]
```

### TRAKE

```mermaid
flowchart LR
    Q[Multi-event Query] --> DEC[Event Decomposition]
    DEC --> E1[Event 1 Retrieval]
    DEC --> E2[Event 2 Retrieval]
    DEC --> EN[Event N Retrieval]

    E1 --> MM[Multimodal Event Scores]
    E2 --> MM
    EN --> MM

    MM --> VID[Candidate Video Aggregation]
    VID --> DAN[DANTE Ordered Alignment]
    DAN --> PEAK[Semantic Peak Alternatives]
    PEAK --> FAST[FAST Result]
    FAST -->|Optional| DEEP[DEEP VLM Verification]
```

---

# 3. Fresh-machine installation

The instructions below assume a **64-bit Windows 10/11 machine**. Linux works as well, but the command examples use PowerShell.

## 3.1 Recommended hardware

The project can fall back to CPU, but a competition workstation should preferably have:

- NVIDIA GPU with CUDA support.
- 16 GB RAM minimum; 32 GB or more is preferable for dense index caching.
- Enough SSD space for the AIC videos, keyframes, indexes, model cache, and outputs.

GPU is recommended but **not mandatory** for basic KIS operation.

---

## 3.2 Install prerequisites

Install these first:

1. **Git**
2. **Git LFS**
3. **Python 3.11 64-bit**
4. Optional but recommended: current NVIDIA driver if using CUDA

Verify:

```powershell
git --version
git lfs version
python --version
```

Initialize Git LFS once:

```powershell
git lfs install
```

---

## 3.3 Clone the project

Current development branch:

```powershell
cd E:\Projects
git clone --branch feature/trake --single-branch https://github.com/Timtimle/AIC2026.git
cd AIC2026
```

If the repository contains any LFS-tracked runtime indexes:

```powershell
git lfs pull
```

> The Git repository alone may **not** contain the full dataset or all large indexes. See the required data layout below.

---

## 3.4 Create an isolated Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

---

## 3.5 Install PyTorch

For the simplest setup:

```powershell
python -m pip install torch
```

Check whether CUDA is visible:

```powershell
python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is `False` on a machine that should use an NVIDIA GPU, install the PyTorch build appropriate for that machine before continuing.

---

## 3.6 Install project dependencies

Core runtime:

```powershell
python -m pip install -r requirements.txt
```

Web UI:

```powershell
python -m pip install -r requirements-ui.txt
```

Developer/test dependencies are optional:

```powershell
python -m pip install -r requirements-dev.txt
```

OCR dependencies are only required when **generating OCR**, not for using an already-built OCR index:

```powershell
python -m pip install -r requirements-ocr.txt
```

PaddleOCR also requires a compatible PaddlePaddle CPU/GPU inference package. Do not install it unless OCR extraction is needed.

---

# 4. Required local data

## 4.1 Minimum required data for real KIS

A real search requires at least:

```text
data/
├── index_siglip2/
│   ├── features.npy
│   ├── metadata.jsonl
│   └── model_info.json
│
├── mapping/
│   └── map-keyframes/
│       ├── L21_V001.csv
│       ├── L21_V002.csv
│       └── ...
│
└── keyframes/
    ├── L21_V001/
    │   ├── 001.jpg
    │   ├── 002.jpg
    │   └── ...
    └── ...
```

The mapping CSV schema expected by the project is:

```text
n,pts_time,fps,frame_idx
```

Important:

> `keyframe_id` and `frame_idx` are different values. Never submit a keyframe ID as though it were the original video frame ID.

The application maps the selected keyframe back to the original frame before submission/copy operations.

---

## 4.2 Recommended full competition data layout

For the complete multimodal workstation:

```text
data/
├── keyframes/                         # Extracted keyframe images
├── videos/                            # Source videos, used for video context
│
├── mapping/
│   └── map-keyframes/                 # Exact keyframe -> original frame mapping
│
├── index_siglip2/
│   ├── features.npy                   # 177,321 dense visual vectors
│   ├── metadata.jsonl
│   └── model_info.json
│
├── index_objects/
│   ├── offsets.npy
│   ├── class_ids.npy
│   ├── scores.npy
│   ├── boxes.npy
│   ├── classes.json
│   └── postings/                      # Prepared class -> frame postings
│
├── ocr/
│   └── ocr.jsonl                      # Offline OCR records
│
├── asr/
│   └── asr.jsonl                      # Segment-level ASR with timestamps
│
├── pecore/
│   ├── pecore_features.npy            # Raw PE-Core image vectors
│   └── pecore_metadata.jsonl
│
├── index_pe_core/                     # Prepared/aligned PE-Core runtime index
│   ├── features.npy
│   └── model_info.json
│
└── index_kis_text/
    └── kis_text.sqlite3               # Prepared OCR / ASR FTS index
```

### Current known corpus dimensions

```text
Videos:       873
Keyframes:    177,321
PE-Core dim:  1024
PE model:     PE-Core-L14-336
```

---

# 5. OpenAI API configuration

Local KIS FAST mode does not require OpenAI.

OpenAI is used by features such as:

- Vietnamese KIS translation/rewrite on an AUTO cache miss.
- TRAKE event decomposition.
- Optional Q&A VLM answering.
- Optional TRAKE DEEP VLM verification.

Set the API key for the current PowerShell session:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

Optional model controls:

```powershell
$env:AIC_QA_MODEL="gpt-4.1"
$env:TRAKE_OPENAI_MODEL="gpt-5.6-sol"
$env:TRAKE_OPENAI_REASONING="low"
```

Do **not** commit API keys to Git.

---

# 6. One-time runtime preparation

After the raw ASR / PE / object / OCR artifacts have been copied into `data/`, run:

```powershell
python scripts\prepare_competition_runtime.py
```

This performs the safe one-time preparation steps:

1. Validates ASR JSONL structure and timestamps.
2. Validates PE-Core feature and metadata files.
3. Aligns PE-Core rows to canonical SigLIP2 `(video_id, keyframe_id)` order.
4. Rebuilds the OCR/ASR text FTS index.
5. Builds sparse object postings.
6. Runs final KIS data/index validation.

It does **not** regenerate ASR or PE image embeddings.

A successful run ends with:

```text
=== PREPARED RUNTIME PASS ===
Next: python scripts/run_ui.py
```

---

## 6.1 Install PE-Core query runtime

If preparation reports:

```text
PE query encoder: NOT installed
```

run once:

```powershell
python scripts\install_pecore_runtime.py
```

This installs the official `facebookresearch/perception_models` runtime under `third_party/perception_models`.

Then re-run validation:

```powershell
python scripts\validate_kis_data.py
```

---

# 7. Validate the installation

Before starting the real competition UI:

```powershell
python scripts\validate_kis_data.py
```

A healthy full setup should report lines similar to:

```text
[OK] SigLIP2: ...
[OK] Mapping: ...
[OK] Objects: ...
[OK] Object postings: ...
[OK] Text side-index: ... schema=v5 ...
[OK] PE-Core: ... alignment_verified=True

KIS data validation complete.
```

For a code-only test suite:

```powershell
python -m pytest -q
```

---

# 8. Start the workstation UI

```powershell
python scripts\run_ui.py
```

The server defaults to:

```text
http://127.0.0.1:8000/
```

Workspaces:

| Task | URL |
|---|---|
| Textual KIS | `http://127.0.0.1:8000/kis` |
| Q&A / VQA | `http://127.0.0.1:8000/qa` |
| TRAKE | `http://127.0.0.1:8000/` |

The UI is plain HTML/CSS/JavaScript served by FastAPI. **No npm / Node.js build is required.**

On the first start, model loading may take longer because model files can be downloaded/cached and the runtime warms the retrieval encoders.

---

# 9. Demo mode — no dataset required

A completely fresh machine can test the UI before receiving any AIC data:

```powershell
$env:AIC_UI_DEMO="1"
python scripts\run_ui.py
```

Open:

```text
http://127.0.0.1:8000/kis
http://127.0.0.1:8000/qa
http://127.0.0.1:8000/
```

Stop the server with `Ctrl+C`.

Remove demo mode in the same PowerShell session with:

```powershell
Remove-Item Env:AIC_UI_DEMO
```

---

# 10. Textual KIS usage

## UI

Open:

```text
http://127.0.0.1:8000/kis
```

### Search modes

| Mode | Behavior | Best use |
|---|---|---|
| **FAST** | SigLIP2 only | Lowest latency / first attempt |
| **AUTO** | SigLIP2 + PE-Core + routed OCR/ASR/objects | Default competition search |
| **DUAL** | Forces SigLIP2 + PE-Core | Hard semantic visual query |
| **PE** | PE-Core only | Semantic rescue / comparison |

### Operator interactions

- Single click: select result.
- Double click: open the exact full keyframe.
- Mouse wheel / controls: zoom full image.
- `Esc`: close viewer.
- `C`: copy canonical `video_id,frame_id`.
- `P`: pin/unpin candidate.
- `S`: image-to-image similarity search.
- `J/K` or arrow keys: move through results.
- `[` / `]`: change grid density.
- `U`: one result per video.

Result thumbnails use the full keyframe with `contain` behavior rather than destructive cropping.

## CLI

Interactive:

```powershell
python scripts\run_kis.py --profile competition --mode auto
```

One English query:

```powershell
python scripts\run_kis.py --profile competition --mode auto --query "A chef slices salmon on a cutting board."
```

Fast local Vietnamese search without an API translation call:

```powershell
python scripts\run_kis.py --profile competition --mode fast --query "Một đầu bếp đang cắt cá hồi trên thớt."
```

---

# 11. Q&A / VQA usage

Open:

```text
http://127.0.0.1:8000/qa
```

The Q&A workflow is evidence-first:

1. Enter an **event description**.
2. Enter the **question**.
3. Run evidence retrieval.
4. Inspect visual candidates plus OCR/ASR evidence.
5. Double-click candidates for full images.
6. Use **Ask AI** only when VLM reasoning is useful.

The optional AI answer requires:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

Default model:

```text
gpt-4.1
```

Override if needed:

```powershell
$env:AIC_QA_MODEL="gpt-4.1"
```

The prompt is designed to answer from the supplied evidence and return insufficient evidence rather than inventing unsupported details.

---

# 12. TRAKE usage

Open:

```text
http://127.0.0.1:8000/
```

TRAKE decomposes a multi-event query, retrieves evidence for every event, aggregates candidate videos, and selects an ordered frame sequence with DANTE.

### Modes

| Mode | Behavior |
|---|---|
| **FAST** | Multimodal retrieval + temporal alignment; skips final VLM verification |
| **DEEP** | FAST pipeline plus optional VLM verification |

CLI:

```powershell
python scripts\run_trake.py --mode fast
```

TRAKE decomposition currently requires an OpenAI API key:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

The UI exposes multiple temporally diverse **semantic peak alternatives** for each event. A single click selects a peak; double-click opens that exact keyframe for inspection.

The current DANTE gap penalty default is `0.0`, so semantically correct distant events are not punished merely for being far apart in the video.

---

# 13. OCR / ASR text retrieval

OCR and ASR are generated **offline**. Query-time search never OCRs or transcribes the entire corpus.

The prepared text index is:

```text
data/index_kis_text/kis_text.sqlite3
```

It is built from any available sources under:

```text
data/ocr/
data/asr/
data/transcripts/
data/captions/
data/summaries/
```

Rebuild only the lightweight text index:

```powershell
python scripts\build_kis_text_index.py --auto --replace
```

### OCR

If an already-generated OCR corpus exists:

```text
data/ocr/ocr.jsonl
```

no OCR model is required at query time.

To test OCR retrieval:

```powershell
python scripts\check_kis_ocr.py "ĐẠO DIỄN HOÀN PHÚC" --top-k 20
```

To generate OCR from keyframes locally, install the OCR dependencies and a compatible PaddlePaddle inference engine, then use:

```powershell
python scripts\build_kis_ocr.py --build-index
```

For a large corpus, offline GPU batch extraction is preferable to running OCR during competition.

### ASR

Expected primary file:

```text
data/asr/asr.jsonl
```

The current text-index schema stores segment-level `start_sec` / `end_sec` provenance and maps evidence to the nearest canonical keyframe.

---

# 14. PE-Core setup from existing embeddings

Do not regenerate PE image embeddings during normal setup.

Expected raw artifacts:

```text
data/pecore/pecore_features.npy
data/pecore/pecore_metadata.jsonl
```

Import and align them:

```powershell
python scripts\import_pecore_index.py --replace
```

The importer validates `(video_id, keyframe_id)` identity and aborts on missing, extra, or duplicate records instead of silently trusting row order.

Prepared runtime output:

```text
data/index_pe_core/features.npy
data/index_pe_core/model_info.json
```

---

# 15. Object index setup

Expected prepared detector index:

```text
data/index_objects/
├── offsets.npy
├── class_ids.npy
├── scores.npy
├── boxes.npy
└── classes.json
```

Build fast sparse postings once:

```powershell
python scripts\build_object_postings.py --min-score 0.20 --replace
```

Object evidence is intentionally a low-weight rescue signal rather than a destructive hard filter.

---

# 16. Performance tuning

The dense search engine supports multiple storage/search backends.

Default:

```powershell
$env:SIGLIP_SEARCH_BACKEND="auto"
$env:PE_SEARCH_BACKEND="auto"
$env:SIGLIP_DEVICE="auto"
```

Force CUDA text encoding when available:

```powershell
$env:SIGLIP_DEVICE="cuda"
```

If system RAM is limited:

```powershell
$env:SIGLIP_SEARCH_BACKEND="mmap"
$env:PE_SEARCH_BACKEND="mmap"
```

Warmup controls:

```powershell
$env:AIC_WARMUP="1"
$env:AIC_WARM_PE_TEXT="1"
```

Disable PE text warmup on a memory-constrained machine:

```powershell
$env:AIC_WARM_PE_TEXT="0"
```

Benchmark the actual target machine:

```powershell
python scripts\benchmark_dense_search.py --features data\index_siglip2\features.npy
python scripts\benchmark_dense_search.py --features data\index_pe_core\features.npy
python scripts\benchmark_kis_latency.py --profile competition --mode fast --repeat 3
python scripts\benchmark_kis_latency.py --profile competition --mode auto --repeat 3
```

Use p50/p95 measurements rather than judging performance from one query.

---

# 17. KIS evaluation

The repository does not bundle official hidden ground truth.

Run evaluation against a real JSON/JSONL GT file:

```powershell
python scripts\eval_kis.py REAL_GT.json --mode en --profile competition
```

Paired Vietnamese/English evaluation:

```powershell
python scripts\eval_kis.py REAL_GT.json --mode paired --profile competition
```

The evaluator reports the official-oriented retrieval depths:

```text
R@1
R@5
R@20
R@50
R@100
```

For frame-level GT, a hit requires the correct video and an accepted **original frame**, not merely the correct keyframe number.

---

# 18. Useful environment variables

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI-backed translation/decomposition/VLM | unset |
| `AIC_UI_HOST` | UI bind host | `127.0.0.1` |
| `AIC_UI_PORT` | UI port | `8000` |
| `AIC_UI_DEMO` | Run fake-data demo UI | `0` |
| `AIC_KIS_PROFILE` | KIS runtime profile | `competition` |
| `SIGLIP_DEVICE` | SigLIP text encoder device | `auto` |
| `SIGLIP_SEARCH_BACKEND` | SigLIP index backend | `auto` |
| `PE_SEARCH_BACKEND` | PE dense backend | `auto` |
| `AIC_WARMUP` | Warm shared runtime on server startup | `1` |
| `AIC_WARM_PE_TEXT` | Warm PE text encoder | `1` |
| `AIC_QA_MODEL` | Q&A VLM model | `gpt-4.1` |
| `TRAKE_OPENAI_MODEL` | TRAKE decomposer model | `gpt-5.6-sol` |
| `TRAKE_OPENAI_REASONING` | TRAKE decomposition reasoning level | `low` |
| `TRAKE_DANTE_LAMBDA` | DANTE gap penalty | `0.0` |
| `QWEN_QUERY_MODEL` | Optional local query model | `Qwen/Qwen3-0.6B` |
| `ENABLE_QWEN_EXPANSION` | Shared retrieval query expansion switch | `1` |

PowerShell environment variables only persist for the current terminal unless stored permanently.

---

# 19. Project structure

```text
AIC2026/
├── configs/                  # Configuration files
├── data/                     # Local corpus and indexes
├── docs/                     # Architecture / research / submission notes
├── models/                   # Local model artifacts if needed
├── outputs/                  # Runtime results, caches, benchmarks
├── scripts/                  # Build, run, benchmark, validate, evaluation tools
├── src/
│   ├── api/                  # FastAPI server
│   ├── common/
│   ├── retrieval/            # Shared dense retrieval engine
│   └── tasks/
│       ├── kis/              # Textual KIS
│       ├── qa/               # Q&A / VQA
│       └── trake/            # TRAKE temporal retrieval
├── tests/                    # Regression tests
├── third_party/              # Optional external runtime packages
├── ui/                       # HTML/CSS/JS competition UI
├── requirements.txt
├── requirements-ui.txt
├── requirements-ocr.txt
├── requirements-dev.txt
└── README.md
```

---

# 20. Updating the project

Current team development branch:

```text
feature/trake
```

Update an existing checkout:

```powershell
git switch feature/trake
git pull --rebase origin feature/trake
git lfs pull
```

Do not commit:

- API keys or `.env` secrets.
- Raw videos unless explicitly managed outside normal Git.
- Keyframes unless intentionally stored with a suitable large-file workflow.
- Temporary caches, generated outputs, model caches, or local virtual environments.

---

# 21. Troubleshooting

## `SigLIP2 index not found`

Example:

```text
FileNotFoundError: SigLIP2 index not found: ...data/index_siglip2/features.npy
```

The code is installed but the large retrieval index is missing. Copy or pull the required `data/index_siglip2/` artifacts.

---

## Mapping validation fails

Run:

```powershell
python scripts\validate_kis_data.py
```

If it reports missing mapping files/rows, restore:

```text
data/mapping/map-keyframes/
```

Do not use unmapped keyframe IDs for final competition submission.

---

## `CUDA out of memory`

Try:

```powershell
$env:SIGLIP_SEARCH_BACKEND="mmap"
$env:PE_SEARCH_BACKEND="mmap"
$env:AIC_WARM_PE_TEXT="0"
```

Then restart the server.

---

## GPU exists but PyTorch says CUDA is unavailable

Check:

```powershell
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

Install a PyTorch build compatible with the machine's NVIDIA environment.

---

## PE-Core index exists but PE search is unavailable

Install the query runtime:

```powershell
python scripts\install_pecore_runtime.py
```

Then restart the UI.

---

## OCR search returns nothing

Check whether OCR data exists:

```powershell
Get-ChildItem data\ocr
```

Rebuild the text side-index:

```powershell
python scripts\build_kis_text_index.py --auto --replace
```

Then test:

```powershell
python scripts\check_kis_ocr.py "YOUR TEXT" --top-k 20
```

---

## Browser shows old UI after an update

Restart the Python server and hard refresh:

```text
Ctrl+F5
```

---

## Port 8000 is already in use

Use another port:

```powershell
$env:AIC_UI_PORT="8010"
python scripts\run_ui.py
```

Then open:

```text
http://127.0.0.1:8010/kis
```

---

# 22. Clean-machine quick start checklist

For a new teammate, the shortest full setup is:

```powershell
# 1. Clone
git lfs install
cd E:\Projects
git clone --branch feature/trake --single-branch https://github.com/Timtimle/AIC2026.git
cd AIC2026
git lfs pull

# 2. Python environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt

# 3. Copy the large AIC data/index artifacts into ./data/
#    See Section 4 for the exact layout.

# 4. Optional API key for TRAKE / AI Q&A / AUTO Vietnamese translation
$env:OPENAI_API_KEY="YOUR_API_KEY"

# 5. Prepare indexes
python scripts\prepare_competition_runtime.py

# 6. Install PE-Core query runtime if requested
python scripts\install_pecore_runtime.py

# 7. Validate
python scripts\validate_kis_data.py

# 8. Run
python scripts\run_ui.py
```

Then open:

```text
KIS:   http://127.0.0.1:8000/kis
Q&A:   http://127.0.0.1:8000/qa
TRAKE: http://127.0.0.1:8000/
```

---

# 23. Competition notes

- Keep **FAST** available as the lowest-latency KIS fallback.
- Use **AUTO** when OCR, ASR, objects, or PE-Core may improve recall.
- Always inspect the full keyframe before submitting an uncertain candidate.
- Preserve exact keyframe → original-frame mapping.
- Use TRAKE semantic peak alternatives to manually correct individual events without rerunning the entire retrieval pipeline.
- Benchmark on the actual competition workstation before freezing runtime settings.
- Large offline preprocessing such as OCR, ASR, PE image encoding, and object detection should be completed **before** competition whenever possible.

---

## License / data notice

This repository is application code for the AIC2026 project. Dataset videos, derived competition artifacts, third-party model weights, and APIs remain subject to their respective licenses and competition rules.
