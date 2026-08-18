# KIS data/index schema

The final ZIP is code-only. The following directories live locally under `data/`.

## Required: SigLIP2

```text
data/index_siglip2/
├─ features.npy
├─ metadata.jsonl
└─ model_info.json
```

Uploaded `model_info.json` describes:

- model: `hf-hub:timm/ViT-gopt-16-SigLIP2-384`
- vectors: 177,321
- dimension: 1536
- dtype: float16
- normalized: true

`metadata.jsonl` is row-aligned with `features.npy` and contains at least:

```json
{"row":0,"video_id":"L21_V001","keyframe_id":"001","keyframe_path":"data/keyframes/.../001.jpg"}
```

## Required for official frame output: mapping

```text
data/mapping/map-keyframes/Lxx_Vxxx.csv
```

Schema observed in the supplied files:

```csv
n,pts_time,fps,frame_idx
1,0.0,30.0,0
3,3.03333,30.0,90
```

`keyframe_id` / `n` and original `frame_idx` are different identifiers. The final pipeline uses `FrameMappingResolver` and never assumes they are interchangeable.

Validation of the supplied subset:

- 873 videos represented by the SigLIP metadata
- 177,321 keyframe metadata rows
- 0 missing mapping CSVs for those videos
- 0 missing keyframe IDs inside those mapping CSVs

## Existing object index

```text
data/index_objects/
├─ offsets.npy
├─ class_ids.npy
├─ scores.npy
├─ boxes.npy
├─ classes.json
├─ class_text_features_siglip2.npy
└─ model_info.json
```

Observed alignment:

- 177,321 frames
- 550 detector classes
- 2,448,333 detections
- `len(offsets) = 177322`
- `offsets[-1] = 2448333`
- `class_ids`, `scores`, and `boxes` all contain 2,448,333 rows

The KIS object branch uses these arrays directly. Raw `data/objects/` files are not necessary for normal runtime.

## Optional OCR/ASR/caption text index

Built with:

```powershell
python scripts\build_kis_text_index.py --auto --replace
```

Output:

```text
data/index_kis_text/
├─ kis_text.sqlite3
└─ model_info.json
```

The builder accepts JSON, JSONL, CSV, TSV and simple TXT sources. Preferred fields are:

```text
video_id
keyframe_id             # preferred when available
text
modality                # ocr | asr | caption
timestamp_seconds       # optional direct timestamp
start_sec               # ASR segment start (schema v5)
end_sec                 # ASR segment end (schema v5)
```

ASR/video-level text without a keyframe is attached to the nearest keyframe when a timestamp is available, otherwise a representative middle keyframe is used.

## Optional PE-Core index

The current project already has raw **PE-Core-L14-336 / 1024-D** embeddings at `data/pecore/`. Do **not** regenerate them. Validate and import/alignment-check them with:

```powershell
python scripts\import_pecore_index.py --replace
```

Prepared output:

```text
data/index_pe_core/
├─ features.npy
├─ metadata.jsonl
└─ model_info.json
```

The importer requires an exact one-to-one `(video_id,keyframe_id)` key set and writes canonical SigLIP row order. Raw row order is never assumed.

## Data sanity check

After putting local data/indexes in place:

```powershell
python scripts\validate_kis_data.py
```

This validates SigLIP alignment, exact keyframe→frame mapping coverage, object-array alignment and optional text/PE indexes without loading the heavy text encoder.
