```text
AIC2026/
├── configs/              # Model and path configurations
│   ├── models.yaml
│   └── paths.yaml
├── data/                 # Local dataset, do not push to GitHub
│   └── .gitkeep
├── models/               # Model weights
│   └── .gitkeep
├── outputs/              # Generated results
│   └── .gitkeep
├── src/                  # Main source code
│   ├── common/           # Shared utilities
│   ├── retrieval/        # Video and keyframe retrieval
│   ├── tasks/
│   │   ├── kis/          # Textual KIS
│   │   ├── qa/           # Question Answering
│   │   └── trake/        # TRAKE
│   └── api/              # Module integration API
├── tests/                # Test code
├── ui/                   # User interface
├── .gitignore            # Ignored files
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

> Do not push large files from `data/`, `models/`, or `outputs/` to GitHub.
