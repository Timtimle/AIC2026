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
