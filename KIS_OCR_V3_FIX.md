# KIS OCR v3 backend fix

The previous v2 builder could hide a PaddleOCR inference failure by recording
all frames as failed and then rebuilding an empty FTS DB.

v3 changes:

- prints Python / PaddleOCR / PaddlePaddle versions
- smoke-tests one real AIC keyframe before bulk processing
- on Windows auto tries:
  1. `paddle_dynamic`
  2. `paddle_static` with MKLDNN disabled
  3. `paddle`
- uses the documented PaddleOCR 3.x `predict()` API
- retries batch failures image-by-image with a plain string path
- prints the first actual exceptions instead of swallowing them
- refuses to rebuild the text DB if zero images were processed
- `--smoke-only` lets you verify one frame before OCRing a whole video

Recommended first command:

```powershell
python scripts\build_kis_ocr.py --video L21_V013 --limit 1 --smoke-only
```

If it passes:

```powershell
python scripts\build_kis_ocr.py --video L21_V013 --replace --build-index
python scripts\check_kis_ocr.py "ĐẠO DIỄN HOÀN PHÚC" --top-k 20
```

If auto mode still fails, the console now prints the exact backend exception
and package versions, which is enough to choose a package/backend-specific fix.
