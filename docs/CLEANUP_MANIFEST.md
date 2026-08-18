# Cleanup manifest

The final deliverable is intentionally code-only.

Removed from the supplied repository copy before packaging:

- all generated `outputs/*` content (kept only `outputs/.gitkeep`)
- Python caches: `__pycache__`, `*.pyc`, `.pytest_cache`
- all `*.bak` patch backups
- completed one-off TRAKE installer/patch scripts that only mutated source files
- stale recall CSV artifacts used during earlier diagnostics
- empty placeholder configs `configs/models.yaml` and `configs/paths.yaml`
- duplicate `README_UI.md` after merging the useful UI instructions into the main README

Preserved:

- current TRAKE source and meaningful diagnostic/evaluation scripts
- shared retrieval code
- KIS source, builders, evaluation and latency scripts
- tests
- UI/API source
- requirements and Git/LFS configuration
- benchmark definitions (small regression cases only; no media/data)

Not bundled by design:

- `data/` dataset content
- keyframes/videos
- SigLIP2, object, PE or text-index binary files
- model weights/caches
- translation cache
- API keys or `.env`
- generated evaluation reports/images

No team source was removed merely for being unrelated to KIS.
