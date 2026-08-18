#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tasks.kis.metadata import normalize_keyframe_id, normalize_video_id

META_PATH = ROOT / "data" / "index_siglip2" / "metadata.jsonl"
DEFAULT_OUT = ROOT / "data" / "ocr" / "ocr.jsonl"
DEFAULT_ERRORS = ROOT / "data" / "ocr" / "ocr_errors.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run REAL offline OCR over AIC keyframes using PaddleOCR. "
            "v3 adds an inference-backend smoke test and automatic Windows "
            "fallbacks so a broken Paddle backend cannot silently create an empty DB."
        )
    )
    p.add_argument("--metadata", default=str(META_PATH))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--errors", default=str(DEFAULT_ERRORS))
    p.add_argument("--lang", default="vi")
    p.add_argument("--ocr-version", default="PP-OCRv6")
    p.add_argument("--tier", choices=("tiny", "small", "medium"), default="medium")
    p.add_argument("--device", default="auto", help="auto | cpu | gpu:0 | ...")
    p.add_argument(
        "--engine",
        choices=("paddle", "paddle_static", "paddle_dynamic", "onnxruntime", "transformers"),
        help=(
            "Force one PaddleOCR inference engine. If omitted, v3 automatically "
            "smoke-tests safe backends and chooses the first working one."
        ),
    )
    p.add_argument("--rec-batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--min-score", type=float, default=0.35)
    p.add_argument("--video", action="append")
    p.add_argument("--start-row", type=int, default=0)
    p.add_argument("--end-row", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--replace", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--build-index", action="store_true")
    p.add_argument("--progress-every", type=int, default=100)
    p.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run OCR on one resolved keyframe, print recognized text, then exit.",
    )
    p.add_argument(
        "--max-errors-print",
        type=int,
        default=5,
        help="Print the first N per-image OCR exceptions to the console.",
    )
    return p.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_metadata(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for fallback, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            raw["_row_index"] = fallback
            rows.append(raw)
    return rows


def key_of(row: dict[str, Any]) -> tuple[str, str]:
    return (
        normalize_video_id(row.get("video_id")),
        normalize_keyframe_id(row.get("keyframe_id")),
    )


def read_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            try:
                raw = json.loads(line)
            except Exception:
                continue
            vid = normalize_video_id(raw.get("video_id"))
            kid = normalize_keyframe_id(raw.get("keyframe_id"))
            if vid and kid:
                done.add((vid, kid))
    return done


def image_path(row: dict[str, Any]) -> Path | None:
    for field in ("keyframe_path", "image_path", "path"):
        raw = row.get(field)
        if not raw:
            continue
        path = Path(str(raw))
        path = path if path.is_absolute() else ROOT / path
        if path.exists():
            return path.resolve()
    return None


def chunks(values: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    size = max(1, int(size))
    for i in range(0, len(values), size):
        yield values[i : i + size]


def result_payload(result: Any) -> dict[str, Any]:
    """Extract PaddleOCR/PaddleX 3.x Result JSON across minor API variants."""
    candidates: list[Any] = []
    if isinstance(result, dict):
        candidates.append(result)

    for attr in ("json", "res"):
        try:
            value = getattr(result, attr)
            value = value() if callable(value) else value
            candidates.append(value)
        except Exception:
            pass

    try:
        if hasattr(result, "to_dict"):
            candidates.append(result.to_dict())
    except Exception:
        pass

    for value in candidates:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                continue
        if not isinstance(value, dict):
            continue
        if isinstance(value.get("res"), dict):
            return value["res"]
        return value
    return {}


def ocr_text(payload: dict[str, Any], min_score: float) -> tuple[str, list[str], list[float]]:
    texts = payload.get("rec_texts")
    if texts is None:
        texts = payload.get("texts")
    if texts is None:
        texts = []

    scores = payload.get("rec_scores")
    if scores is None:
        scores = payload.get("scores")
    if scores is None:
        scores = []

    try:
        texts = list(texts)
    except Exception:
        texts = []
    try:
        scores = [float(v) for v in list(scores)]
    except Exception:
        scores = []

    kept_texts: list[str] = []
    kept_scores: list[float] = []
    for i, raw in enumerate(texts):
        text = " ".join(str(raw or "").replace("\x00", " ").split())
        if not text:
            continue
        score = scores[i] if i < len(scores) else 1.0
        if score < float(min_score):
            continue
        kept_texts.append(text)
        kept_scores.append(float(score))
    return " ".join(kept_texts), kept_texts, kept_scores


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import paddleocr
        info["paddleocr"] = getattr(paddleocr, "__version__", "unknown")
    except Exception as exc:
        info["paddleocr"] = f"IMPORT_ERROR: {exc}"
    try:
        import paddle
        info["paddle"] = getattr(paddle, "__version__", "unknown")
        info["paddle_cuda_build"] = bool(paddle.is_compiled_with_cuda())
        try:
            info["paddle_gpu_count"] = int(paddle.device.cuda.device_count())
        except Exception:
            info["paddle_gpu_count"] = 0
    except Exception as exc:
        info["paddle"] = f"IMPORT_ERROR: {exc}"
    return info


def create_ocr(
    args: argparse.Namespace,
    *,
    engine: str | None,
    disable_mkldnn: bool = False,
):
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        raise SystemExit(
            "PaddleOCR is not installed. Install the PaddlePaddle inference engine "
            "matching your machine, then run: pip install -r requirements-ocr.txt\n"
            f"Import error: {exc}"
        ) from exc

    kwargs: dict[str, Any] = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "text_recognition_batch_size": max(1, int(args.rec_batch_size)),
    }

    if str(args.device).lower() != "auto":
        kwargs["device"] = args.device
    if engine:
        kwargs["engine"] = engine
    if disable_mkldnn:
        kwargs["enable_mkldnn"] = False

    # PP-OCRv6 medium/small/tiny is multilingual. Once explicit v6 model names
    # are supplied PaddleOCR intentionally ignores lang/ocr_version, so omit
    # those keys to avoid a misleading warning.
    if str(args.ocr_version).upper() == "PP-OCRV6":
        kwargs["text_detection_model_name"] = f"PP-OCRv6_{args.tier}_det"
        kwargs["text_recognition_model_name"] = f"PP-OCRv6_{args.tier}_rec"
    else:
        kwargs["lang"] = args.lang
        kwargs["ocr_version"] = args.ocr_version

    print("[OCR] Initializing PaddleOCR:", json.dumps(kwargs, ensure_ascii=False))
    return PaddleOCR(**kwargs)


def infer_results(ocr: Any, input_value: str | list[str]) -> list[Any]:
    """Use PaddleOCR 3.x documented predict() API and materialize Result objects."""
    result = ocr.predict(input_value)
    return list(result)


def short_exception(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def smoke_choose_backend(
    args: argparse.Namespace,
    sample_path: str,
) -> tuple[Any, str, bool, list[Any]]:
    """
    Validate ONE real AIC keyframe before bulk processing.

    On Windows/PaddleOCR 3.7+ the default static/oneDNN backend can fail at
    inference time for some Paddle builds. Auto mode therefore tries:
      1) paddle_dynamic
      2) paddle_static with MKLDNN disabled
      3) paddle (compat/default)
    A forced --engine disables this fallback so debugging stays explicit.
    """
    if args.engine:
        candidates = [(args.engine, False)]
    elif os.name == "nt":
        candidates = [
            ("paddle_dynamic", False),
            ("paddle_static", True),
            ("paddle", False),
        ]
    else:
        candidates = [
            ("paddle", False),
            ("paddle_dynamic", False),
            ("paddle_static", True),
        ]

    failures: list[tuple[str, bool, str]] = []
    for engine, no_mkldnn in candidates:
        label = engine + ("+no_mkldnn" if no_mkldnn else "")
        print(f"[OCR] Smoke test backend={label} image={sample_path}")
        try:
            ocr = create_ocr(
                args,
                engine=engine,
                disable_mkldnn=no_mkldnn,
            )
            results = infer_results(ocr, sample_path)
            if not results:
                # No detected text is a VALID OCR result. The backend still ran.
                print(f"[OCR] Smoke PASS backend={label}: 0 Result objects")
                return ocr, engine, no_mkldnn, []

            payload = result_payload(results[0])
            text, lines, scores = ocr_text(payload, args.min_score)
            print(
                f"[OCR] Smoke PASS backend={label}: "
                f"results={len(results)} lines={len(lines)} text={text[:240]!r}"
            )
            return ocr, engine, no_mkldnn, results
        except Exception as exc:
            msg = short_exception(exc)
            failures.append((engine, no_mkldnn, msg))
            print(f"[OCR] Smoke FAIL backend={label}: {msg}")
            tb = traceback.format_exc().strip().splitlines()
            for line in tb[-8:]:
                print("      " + line)

    lines = [
        "All PaddleOCR inference backends failed on the FIRST image.",
        "No OCR DB was built, because building an empty DB would hide the real error.",
        "Environment: " + json.dumps(environment_info(), ensure_ascii=False),
        "Backend failures:",
    ]
    for engine, no_mkldnn, msg in failures:
        label = engine + ("+no_mkldnn" if no_mkldnn else "")
        lines.append(f"  - {label}: {msg}")
    raise RuntimeError("\n".join(lines))


def main() -> None:
    args = parse_args()
    print("[OCR] Environment:", json.dumps(environment_info(), ensure_ascii=False))

    meta_path = resolve_path(args.metadata)
    out = resolve_path(args.out)
    errors = resolve_path(args.errors)

    if args.replace:
        out.unlink(missing_ok=True)
        errors.unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors.parent.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(meta_path)
    done = set() if args.no_resume else read_done(out)
    wanted_videos = {
        normalize_video_id(v)
        for v in (args.video or [])
        if normalize_video_id(v)
    }

    pending: list[dict[str, Any]] = []
    missing_images = 0
    start = max(0, int(args.start_row))
    end = len(metadata) if args.end_row is None else min(len(metadata), int(args.end_row))

    for row in metadata[start:end]:
        vid, kid = key_of(row)
        if wanted_videos and vid not in wanted_videos:
            continue
        if not args.no_resume and (vid, kid) in done:
            continue

        path = image_path(row)
        if path is None:
            missing_images += 1
            continue

        item = dict(row)
        item["_resolved_image"] = str(path)
        pending.append(item)
        if args.limit is not None and len(pending) >= max(0, int(args.limit)):
            break

    print(
        f"[OCR] metadata={len(metadata):,} done={len(done):,} "
        f"pending={len(pending):,} missing_images={missing_images:,}"
    )

    if not pending:
        print("[OCR] Nothing to do.")
        if args.build_index and out.exists() and out.stat().st_size > 0:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "build_kis_text_index.py"),
                    "--auto",
                    "--replace",
                ],
                cwd=ROOT,
                check=True,
            )
        return

    # CRITICAL: validate the inference backend before opening/bulk-writing output.
    try:
        ocr, selected_engine, no_mkldnn, smoke_results = smoke_choose_backend(
            args,
            pending[0]["_resolved_image"],
        )
    except Exception as exc:
        print("\n[OCR] FATAL:", exc)
        raise SystemExit(2) from exc

    print(
        f"[OCR] Selected backend={selected_engine} "
        f"disable_mkldnn={no_mkldnn}"
    )

    if args.smoke_only:
        payload = result_payload(smoke_results[0]) if smoke_results else {}
        text, lines, scores = ocr_text(payload, args.min_score)
        print("\n=== OCR SMOKE RESULT ===")
        print("image :", pending[0]["_resolved_image"])
        print("video :", key_of(pending[0])[0])
        print("KF    :", key_of(pending[0])[1])
        print("text  :", text)
        print("lines :", json.dumps(lines, ensure_ascii=False))
        print("scores:", scores)
        return

    started = time.perf_counter()
    processed = 0
    written = 0
    failed = 0
    printed_errors = 0
    first_bulk_error_printed = False

    with out.open("a", encoding="utf-8") as fout, errors.open("a", encoding="utf-8") as ferr:
        for block in chunks(pending, args.chunk_size):
            paths = [item["_resolved_image"] for item in block]
            path_lookup = {
                str(Path(item["_resolved_image"]).resolve()): item
                for item in block
            }
            result_pairs: list[tuple[Any, dict[str, Any] | None]] = []

            try:
                # Official PaddleOCR 3.x API accepts list[str] directly.
                batch_results = infer_results(ocr, paths)
                result_pairs = [(result, None) for result in batch_results]
            except Exception as exc:
                if not first_bulk_error_printed:
                    first_bulk_error_printed = True
                    print(
                        "[OCR] Batch inference failed; retrying image-by-image. "
                        f"First batch error: {short_exception(exc)}"
                    )
                    tb = traceback.format_exc().strip().splitlines()
                    for line in tb[-8:]:
                        print("      " + line)

                # One bad image must not kill the offline build.
                for item in block:
                    try:
                        single_results = infer_results(
                            ocr,
                            item["_resolved_image"],  # STR, not [str]
                        )
                        for result in single_results:
                            result_pairs.append((result, item))
                        # A valid call may produce zero Result objects. Persist an
                        # explicit empty OCR result so resume will not retry forever.
                        if not single_results:
                            result_pairs.append(({}, item))
                    except Exception as sub_exc:
                        vid, kid = key_of(item)
                        err_record = {
                            "video_id": vid,
                            "keyframe_id": kid,
                            "source_path": item["_resolved_image"],
                            "engine": selected_engine,
                            "disable_mkldnn": no_mkldnn,
                            "error_type": type(sub_exc).__name__,
                            "error": str(sub_exc),
                        }
                        ferr.write(
                            json.dumps(err_record, ensure_ascii=False) + "\n"
                        )
                        ferr.flush()
                        failed += 1

                        if printed_errors < max(0, int(args.max_errors_print)):
                            printed_errors += 1
                            print(
                                f"[OCR] ERROR #{printed_errors} "
                                f"{vid}/{kid}: {short_exception(sub_exc)}"
                            )

            fallback_iter = iter(block)
            for result, item_hint in result_pairs:
                payload = result_payload(result)
                raw_input = payload.get("input_path")
                item = item_hint

                if item is None and raw_input:
                    try:
                        item = path_lookup.get(str(Path(str(raw_input)).resolve()))
                    except Exception:
                        item = None

                if item is None:
                    try:
                        item = next(fallback_iter)
                    except StopIteration:
                        break

                vid, kid = key_of(item)
                text, lines, scores = ocr_text(payload, args.min_score)
                processed += 1

                record = {
                    "video_id": vid,
                    "keyframe_id": kid,
                    "modality": "ocr",
                    "text": text,
                    "has_text": bool(text),
                    "ocr_lines": lines,
                    "ocr_scores": scores,
                    "source_path": item["_resolved_image"],
                    "row_index": int(item.get("_row_index", -1)),
                    "ocr_model": f"{args.ocr_version}_{args.tier}",
                    "ocr_lang": args.lang,
                    "ocr_engine": selected_engine,
                    "ocr_disable_mkldnn": no_mkldnn,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                if text:
                    written += 1

                if processed % max(1, int(args.progress_every)) == 0:
                    elapsed = time.perf_counter() - started
                    rate = processed / max(elapsed, 1e-9)
                    remaining = max(0, len(pending) - processed - failed)
                    eta = remaining / max(rate, 1e-9)
                    print(
                        f"[OCR] {processed:,}/{len(pending):,} "
                        f"text_frames={written:,} failed={failed:,} "
                        f"rate={rate:.2f} img/s ETA={eta/60:.1f} min"
                    )

    elapsed = time.perf_counter() - started
    print(
        f"[OCR] Done: processed={processed:,} text_frames={written:,} "
        f"failed={failed:,} elapsed={elapsed/60:.1f} min output={out}"
    )

    # Never silently turn total inference failure into a valid-looking empty DB.
    if processed == 0:
        print(
            "[OCR] FATAL: zero images were successfully processed. "
            f"Inspect {errors}. Text index was NOT rebuilt."
        )
        raise SystemExit(3)

    if args.build_index:
        print("[OCR] Rebuilding KIS FTS side-index...")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_kis_text_index.py"),
                "--auto",
                "--replace",
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
