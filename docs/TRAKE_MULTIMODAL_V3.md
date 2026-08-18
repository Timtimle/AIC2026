# TRAKE v3 automatic multimodal evidence

The live command stays simple:

```cmd
python scripts\run_trake.py
```

There are no operator-facing `--ocr` / `--objects` switches. Every decomposed event declares its modalities and the pipeline automatically uses whatever offline indexes are actually available.

## Flow

`query -> GPT decomposer -> SigLIP2 event matrix -> sparse OCR/Object/ASR/Caption/PE rescue -> candidate videos -> DANTE -> VLM rerank -> safety/dedupe`

SigLIP2 is always the base. Auxiliary raw scores are never summed directly with cosine scores. They are converted to bounded rank evidence. Missing modalities fail open and never penalize the base semantic score.

### OCR

The decomposer now emits `ocr_text` in the source language/script when literal visible wording is explicitly present. Exact OCR evidence gets a shortlist rescue floor, so a visually weak credits/title frame can still enter DANTE.

### Object

Uses the existing precomputed object index. Presence/count evidence is a soft bonus only. The old multiplicative object rerank remains disabled.

### ASR / Caption

If the shared SQLite side index contains `asr` or `caption`, TRAKE automatically uses it. If those modalities have not been precomputed, nothing fails.

### PE-Core

If a complete PE-Core index exists and the backend is installed, it becomes a low-weight second visual backbone. Otherwise it is skipped.

## Ablation environment switches

These are for experiments, not normal competition use:

```cmd
set TRAKE_USE_OCR=0
set TRAKE_USE_OBJECT=0
set TRAKE_USE_ASR=0
set TRAKE_USE_CAPTION=0
set TRAKE_USE_PE=0
```

Normal competition usage leaves them unset.
