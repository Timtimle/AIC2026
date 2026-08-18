# KIS OCR Fix v2

## Root cause

The previous KIS build had an OCR *retrieval/index interface*, but no actual image OCR extractor. `build_kis_text_index.py` only indexed text files that already existed under `data/ocr`, `data/asr`, `data/captions`, etc. If `data/ocr` was absent, the OCR branch had no visual text evidence to search.

Additional retrieval bugs made exact-text KIS weaker than it should be:

1. OCR lookup could use the translated English anchor instead of the original literal Vietnamese query.
2. Wrapper words such as `frame`, `credit`, `screen`, or `TV` could pollute FTS lookup.
3. OR fallback could replace precise AND matches.
4. Vietnamese accent normalization did not explicitly normalize `đ`/`Đ`.
5. Exact OCR evidence was weighted too weakly to override unrelated visual similarity.

## Fix

- `scripts/build_kis_ocr.py`: real offline PaddleOCR extraction aligned to `index_siglip2/metadata.jsonl`.
- `scripts/check_kis_ocr.py`: OCR-only retrieval smoke test; no SigLIP/API required.
- `src/tasks/kis/text_utils.py`: quoted-literal extraction + accent/`đ` insensitive normalization.
- `src/tasks/kis/text_index.py`: schema v2, exact phrase -> AND -> merged OR/fuzzy fallback, evidence quality fields.
- `src/tasks/kis/routing.py`: English + Vietnamese visible-text intent routing.
- `src/tasks/kis/pipeline.py`: OCR searches the original literal query and separates exact/strong/weak OCR branches.
- exact OCR branch gets enough safe RRF weight to rescue a true literal-text match.
- validation warns when the FTS database is legacy or contains no real OCR rows.

## Fast verification

```powershell
python scripts\build_kis_ocr.py --video L21_V013 --replace --build-index
python scripts\check_kis_ocr.py "ĐẠO DIỄN HOÀN PHÚC" --top-k 20
```

For the supplied AIC metadata, `L21_V013` has a keyframe around the relevant end-credit region; the smoke test is designed to verify whether the OCR engine actually recognizes the phrase on the user's local keyframe data.

## Full offline build

```powershell
python scripts\build_kis_ocr.py --build-index
```

The command is resumable. OCR is an offline preprocessing cost; live KIS only queries SQLite FTS.
