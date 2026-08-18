# KIS ablation / freeze protocol

Do not tune to a few hand-picked videos. Use a held-out or official-GT file with accepted original frame intervals.

## Core commands

Safe current profile:

```powershell
python scripts\eval_kis.py path\to\gt.json --mode en --profile competition
```

Literal-only fastest reference:

```powershell
python scripts\eval_kis.py path\to\gt.json --mode en --profile fast
```

Research stack (missing optional indexes fail open):

```powershell
python scripts\eval_kis.py path\to\gt.json --mode en --profile best
```

Individual branches:

```powershell
python scripts\eval_kis.py path\to\gt.json --mode en --profile competition --objects
python scripts\eval_kis.py path\to\gt.json --mode en --profile competition --text-index
python scripts\eval_kis.py path\to\gt.json --mode en --profile competition --pe
python scripts\eval_kis.py path\to\gt.json --mode en --profile competition --neighbor
```

Query expansion is deliberately opt-in:

```powershell
python scripts\eval_kis.py path\to\gt.json --mode en --profile competition --expand
```

## Diversity ablation

Run exactly the same benchmark at:

```powershell
--max-frames-per-video 1
--max-frames-per-video 2
--max-frames-per-video 3
--max-frames-per-video 0   # unlimited diagnostic
```

Choose the cap by **final exact-frame R@K**, not by how pretty the gallery looks.

## Language ablation

Only after English architecture is frozen:

```powershell
python scripts\eval_kis.py path\to\gt.json --mode paired --profile competition
```

The first Vietnamese run can call the translation API. Later repetitions reuse persistent translation cache.

## Metrics used for promotion

Primary:

- final exact-frame R@1
- final exact-frame R@5
- final exact-frame R@20
- final exact-frame R@50
- final exact-frame R@100
- mean of those five R values
- p95 total latency

Diagnostic:

- exact video rank
- raw frame rank
- unique-video rank
- duplicate pressure
- anchor vs fusion delta
- API-call/cache counts

A wrong but visually near-duplicate video is never counted as officially correct.

## Freeze rule

Promote a research branch into `competition` only when the gain is reproducible on held-out/official GT and survives the latency budget. If a module adds large p95 latency for a tiny or unstable gain, leave it disabled.
