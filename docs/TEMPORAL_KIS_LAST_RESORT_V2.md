# Temporal KIS Last-Resort V2

## Why this exists

AIC2026 KIS still submits one `(video_id, frame_id)`, but several official descriptions span multiple ordered visual states. The ordinary frame-centric path remains the default for normal queries. A high-precision router now adds an ordered-evidence rescue branch only when the text contains strong temporal structure.

## Research basis

The implementation borrows *ideas*, not heavyweight frameworks:

- VISIONE: explicit temporal queries (`first this, then that`).
- HCMC AI Challenge 2025 `event-retrieval-system`: temporal retrieval by chaining sequential query evidence.
- NII-UIT VBS2025: dynamic temporal search combined with LLM/multimodal retrieval.
- MADTempo: aggregate evidence across sequential video segments.
- VideoSearch-R1: retrieve -> verify -> refine/ground; this patch implements a lightweight candidate verification analogue using the existing feature bank instead of the released 3090-class agent model.

## Runtime

For a routed query:

1. conservatively extract dynamic ordered stages;
2. batch-encode all stage texts with the existing SigLIP2 text tower;
3. exact-score stages against the existing 177,321-frame bank;
4. form candidate videos from per-stage top lists + whole-query rescue;
5. verify each candidate with the already-tested DANTE monotonic aligner;
6. expose up to three aligned stage frames per video as an auxiliary RRF branch;
7. preserve normal KIS output and original-frame mapping.

No new model, index, dataset, or API call is required.

## Safety

- FAST mode never runs temporal KIS.
- Ordinary queries that do not pass the >=0.85 router threshold use the existing ranking path unchanged.
- Bare start cues (`starts with`, `bắt đầu`) do not route on their own.
- `next to` and enumeration phrases such as `tay đua cuối cùng` are protected false-positive cases.
- All output still flows through the existing canonical frame mapping and diversity logic.

## Real-machine ablation

Use a JSON file containing `{query, gt_video_id}` cases:

```powershell
python scripts\eval_temporal_kis_ablation.py benchmarks\temporal_cases.json --out outputs\temporal_kis_ablation.json
```

The script keeps one warm pipeline and compares the same query with the temporal branch disabled/enabled. Promote/tune only from real metrics.
