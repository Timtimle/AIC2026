```text
AIC2026/
├── configs/                     # Model and path configurations
│   ├── models.yaml
│   └── paths.yaml
│
├── data/                        # Local dataset and generated indexes (ignored)
│   ├── clip_features/
│   ├── index/
│   ├── index_siglip2/
│   ├── index_objects/
│   ├── keyframes/
│   ├── mapping/
│   ├── metadata/
│   ├── objects/
│   └── videos/
│
├── models/                      # Local model weights/cache (ignored)
│
├── outputs/                     # Generated retrieval / TRAKE outputs (ignored)
│
├── src/
│   ├── common/                  # Shared utilities
│   │
│   ├── retrieval/               # Shared video/keyframe retrieval engine
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── config.py
│   │   ├── engine.py
│   │   ├── fusion.py
│   │   ├── objects.py
│   │   ├── outputs.py
│   │   ├── query.py
│   │   └── siglip.py
│   │
│   ├── tasks/
│   │   ├── kis/                 # Textual KIS
│   │   ├── qa/                  # Question Answering
│   │   └── trake/               # Temporal Retrieval and Alignment
│   │       ├── __init__.py
│   │       ├── config.py
│   │       ├── schemas.py
│   │       ├── decomposer.py
│   │       ├── event_retrieval.py
│   │       ├── video_aggregation.py
│   │       ├── score_matrix.py
│   │       ├── dante.py
│   │       └── pipeline.py
│   │
│   └── api/                     # Integration API
│
├── scripts/
│   ├── build_siglip2_index.py   # Build SigLIP2 keyframe index
│   ├── build_object_index.py    # Build compact object side index
│   ├── search.py                # Retrieval entry point
│   └── run_trake.py             # TRAKE entry point
│
├── tests/
│   ├── test_retrieval.py
│   └── test_dante.py
│
├── ui/                          # User interface
├── .gitignore
├── requirements.txt
└── README.md
```

# AIC2026 TRAKE

## Setup

Install dependencies:

```powershell
pip install -r requirements.txt
pip install -r requirements-ui.txt
```

## OpenAI API Key

TRAKE requires an OpenAI API key for:
- GPT query decomposition
- VLM reranking

PowerShell:

```powershell
$env:OPENAI_API_KEY="YOUR_API_KEY"
```

CMD:

```cmd
set OPENAI_API_KEY=YOUR_API_KEY
```

Do **not** commit your API key to GitHub.

## Run TRAKE

```powershell
python scripts/run_trake.py
```

Enter a multi-event query when prompted.

## Run UI

```powershell
python scripts/run_ui.py
```

Open:

```text
http://127.0.0.1:8000
```

## Run UI Demo Mode

Demo mode does not require dataset files or an OpenAI API key.

PowerShell:

```powershell
$env:AIC_UI_DEMO="1"
python scripts/run_ui.py
```

CMD:

```cmd
set AIC_UI_DEMO=1
python scripts\run_ui.py
```

## Notes

- Keep `data/`, `models/`, `outputs/`, large indexes, and API keys local.
- Do not push dataset files or secrets to GitHub.
- TRAKE outputs a ranked video and semantic keyframes for each event in temporal order.

