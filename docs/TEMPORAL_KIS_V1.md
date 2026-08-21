# AIC2026 Temporal-KIS V1

## Why this exists

Some official Textual-KIS descriptions span several moments in the same clip even though the required submission remains a single `video_id,frame_id` pair. A frame-only full-query embedding can dilute these clues when no single keyframe contains the whole narrative.

The current test set contains clear examples such as pancake decoration, camera disassembly/cleaning, sand sculpture followed by pink smoke, and a cyclist overtaking then remaining in the lead.

## Research basis

This implementation follows a conservative pattern supported by recent interactive-video-retrieval work:

- VBS systems have long benefited from temporal-context support for KIS.
- NII-UIT at VBS2025 combined multimodal retrieval with dynamic temporal search and won the overall/expert system awards.
- Exquisitor at VBS2026 explicitly revisited temporal queries with a sequence-chain method plus Reciprocal Rank Fusion.
- MADTempo aggregates evidence across sequential events for multi-event video retrieval.
- AIC/TRAKE work on DANTE shows that monotonic dynamic programming is a practical lightweight alignment primitive.

References:
- https://videobrowsershowdown.org/about-vbs/
- https://videobrowsershowdown.org/hall-of-fame/
- https://doi.org/10.1007/978-981-96-2074-6_38
- https://doi.org/10.1007/978-981-95-6963-2_27
- https://arxiv.org/abs/2512.12929
- https://arxiv.org/abs/2512.13169

## Production behavior

`FAST` stays unchanged and never runs Temporal-KIS.

`AUTO` / `DUAL` use a high-precision router. Only queries with explicit ordered transitions are routed. Normal single-scene KIS stays on the existing pipeline.

Temporal route:

1. Detect ordered stages dynamically (`N`, not hard-coded).
2. Batch all stage texts through the existing SigLIP2 encoder/index.
3. Build per-stage top-k evidence.
4. Aggregate evidence by video using rank-based evidence.
5. Add globally strong full-query videos as rescue candidates.
6. Run monotonic DANTE alignment inside candidate videos.
7. Rank videos by stage coverage + raw aligned semantic score.
8. Emit up to three representative frames per video.
9. Fuse this as a high-confidence `temporal_kis` RRF branch with the existing KIS ranking.
10. Preserve normal KIS output and canonical original `frame_id` mapping.

No new model weights or re-indexing are required.

## Router safety

The router deliberately favors false negatives over false positives. A lone phrase such as “the clip begins with” does not activate Temporal-KIS. List order such as “the last cyclist” is not treated as temporal order. Spatial wording such as “next to a car” is also not a temporal cue.

On the supplied 18 KIS test queries, the deterministic Vietnamese dry-run routes only:

- `query-p1-12-kis.txt`
- `query-p1-13-kis.txt`
- `query-p1-14-kis.txt`
- `query-p1-25-kis.txt`

It keeps `query-p1-24-kis.txt` on normal KIS despite “đầu tiên / thứ hai / cuối cùng” describing rider positions rather than time.

## UI

When the branch activates, KIS shows a `TEMP×N` route chip and `TEMP` timing. `+TEMP` also appears in the auxiliary-branch list.

## Validation completed in the patch environment

- 147 first-party tests passed.
- Python compile checks passed.
- `ui/kis.js` Node syntax check passed.
- Synthetic order-regression test proves a correct S1→S2 video can outrank a stronger but temporally reversed full-query candidate after Temporal-KIS fusion.
- Router tests cover normal KIS, inline `then`, explicit dynamic E1..EN, and false-positive `next to` wording.

## What is NOT claimed yet

The uploaded project intentionally excluded the full local AIC data/indexes. Therefore this patch does **not** claim a measured Recall@K gain on the 177,321-frame corpus from this environment.

Run the real-machine ablation before freezing competition defaults:

```powershell
python scripts\eval_temporal_kis_ablation.py <your_kis_benchmark.json> --search-mode auto --top-k 100
```

For a standard existing KIS evaluation, the evaluator also now accepts:

```powershell
python scripts\eval_kis.py <benchmark.json> --no-temporal
python scripts\eval_kis.py <benchmark.json> --temporal
```

Dry-run routing without loading models/data:

```powershell
python scripts\diagnose_temporal_kis.py --dir <folder-containing-query-txt-files>
```

## Rollback / operator escape hatch

- Select `FAST` in the KIS UI to bypass Temporal-KIS immediately.
- Or set `use_temporal_kis=False` in `KISConfig` / evaluator overrides.

The branch fails open: any Temporal-KIS runtime exception is recorded in diagnostics and the established KIS ranking continues without the branch.
