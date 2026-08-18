#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_CASES = ROOT / "benchmarks" / "kis_special_cases.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Duplicate-aware KIS regression evaluator."
    )
    p.add_argument(
        "cases",
        nargs="?",
        default=str(DEFAULT_CASES),
        help="JSON special-case file",
    )
    p.add_argument(
        "--mode",
        choices=("en", "vi", "paired"),
        default="en",
        help="en=0 translation API calls; vi/paired use persistent translation cache",
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--inspect-k", type=int, default=20)
    p.add_argument("--out-dir", default="outputs/kis_regression")
    p.add_argument("--profile", choices=("fast", "competition", "best"), default="competition")
    p.add_argument("--expand", action="store_true", help="Enable local Qwen query expansion; off by default")
    p.add_argument("--no-expand", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--objects", action="store_true", help="Enable soft object rescue branch")
    p.add_argument("--text-index", action="store_true", help="Enable prebuilt OCR/ASR/caption text index")
    p.add_argument("--no-objects", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-text-index", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--pe", action="store_true")
    p.add_argument("--neighbor", action="store_true")
    p.add_argument("--translation-model")
    return p.parse_args()


def clean(v: Any) -> str:
    return " ".join(str(v or "").strip().split())


def norm_video(v: Any) -> str:
    s = clean(v)
    return s[:-4] if s.lower().endswith(".mp4") else s


def to_int(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except Exception:
        try:
            return int(float(v))
        except Exception:
            return None


def load_cases(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = payload.get("cases", []) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("cases JSON must be a list or {'cases': [...]}")

    out = []
    for i, raw in enumerate(rows, start=1):
        if not isinstance(raw, dict):
            continue

        gt_video = norm_video(raw.get("gt_video_id") or raw.get("video_id"))
        if not gt_video:
            raise ValueError(f"case {i}: missing gt_video_id")

        q_en = clean(raw.get("query_en"))
        q_vi = clean(raw.get("query_vi"))
        if not q_en and not q_vi:
            raise ValueError(f"case {i}: missing query_en/query_vi")

        start = to_int(raw.get("gt_frame_start"))
        end = to_int(raw.get("gt_frame_end"))
        if start is not None and end is None:
            end = start
        if end is not None and start is None:
            start = end
        if start is not None and end is not None and start > end:
            start, end = end, start

        out.append(
            {
                **raw,
                "id": str(raw.get("id", i)),
                "category": clean(raw.get("category")) or "normal",
                "gt_video_id": gt_video,
                "query_en": q_en,
                "query_vi": q_vi,
                "gt_frame_start": start,
                "gt_frame_end": end,
                "expected_ambiguous": bool(raw.get("expected_ambiguous", False)),
            }
        )
    return out


def variants(case: dict[str, Any], mode: str) -> list[tuple[str, str]]:
    out = []
    if mode in ("en", "paired") and case["query_en"]:
        out.append(("en", case["query_en"]))
    if mode in ("vi", "paired") and case["query_vi"]:
        out.append(("vi", case["query_vi"]))
    return out


def raw_video_rank(results: list[dict[str, Any]], gt_video: str) -> int | None:
    target = norm_video(gt_video)
    for rank, row in enumerate(results, start=1):
        if norm_video(row.get("video_id")) == target:
            return rank
    return None


def unique_video_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the highest-ranked frame of each video."""
    seen = set()
    out = []
    for raw_rank, row in enumerate(results, start=1):
        video_id = norm_video(row.get("video_id"))
        if not video_id or video_id in seen:
            continue
        seen.add(video_id)
        item = dict(row)
        item["raw_rank"] = raw_rank
        item["unique_video_rank"] = len(out) + 1
        out.append(item)
    return out


def unique_video_rank(results: list[dict[str, Any]], gt_video: str) -> int | None:
    target = norm_video(gt_video)
    for item in unique_video_rows(results):
        if norm_video(item.get("video_id")) == target:
            return int(item["unique_video_rank"])
    return None


def duplicate_pressure_before_gt(
    results: list[dict[str, Any]],
    gt_video: str,
) -> dict[str, int | None]:
    """
    Measure how much raw-frame duplication inflates the exact GT rank.

    Example:
      raw GT rank=100, unique-video GT rank=20
      => 80 slots were consumed by repeated frames from already-seen videos.
    """
    raw_rank = raw_video_rank(results, gt_video)
    unique_rank = unique_video_rank(results, gt_video)

    if raw_rank is None or unique_rank is None:
        return {
            "raw_gt_rank": raw_rank,
            "unique_gt_rank": unique_rank,
            "duplicate_slots_before_gt": None,
            "duplicate_ratio_before_gt": None,
            "unique_videos_before_gt": None,
        }

    duplicate_slots = max(0, raw_rank - unique_rank)
    ratio = duplicate_slots / max(1, raw_rank - 1)
    return {
        "raw_gt_rank": raw_rank,
        "unique_gt_rank": unique_rank,
        "duplicate_slots_before_gt": duplicate_slots,
        "duplicate_ratio_before_gt": round(ratio, 6),
        "unique_videos_before_gt": max(0, unique_rank - 1),
    }


def explicit_frame_id(row: dict[str, Any]) -> int | None:
    for key in (
        "frame_id",
        "frame_index",
        "original_frame",
        "original_frame_id",
        "frame_idx",
    ):
        value = to_int(row.get(key))
        if value is not None:
            return value
    return None


def frame_hit_rank(
    results: list[dict[str, Any]],
    case: dict[str, Any],
) -> int | None:
    start = case.get("gt_frame_start")
    end = case.get("gt_frame_end")
    if start is None or end is None:
        return None

    target = norm_video(case["gt_video_id"])
    for rank, row in enumerate(results, start=1):
        if norm_video(row.get("video_id")) != target:
            continue
        fid = explicit_frame_id(row)
        if fid is not None and int(start) <= fid <= int(end):
            return rank
    return None


def score_of(row: dict[str, Any]) -> float:
    for key in (
        "score",
        "fusion_score",
        "semantic_score",
        "cosine_score",
    ):
        try:
            value = row.get(key)
            if value is not None:
                return float(value)
        except Exception:
            pass
    return 0.0


def candidate_path(row: dict[str, Any]) -> str | None:
    for key in ("keyframe_path", "image_path", "path"):
        raw = row.get(key)
        if not raw:
            continue
        p = Path(str(raw))
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            try:
                return p.resolve().as_uri()
            except Exception:
                return str(p.resolve())
    return None


def top_unique_candidates(
    results: list[dict[str, Any]],
    k: int,
    gt_video: str,
) -> list[dict[str, Any]]:
    out = []
    target = norm_video(gt_video)
    for row in unique_video_rows(results)[: max(1, k)]:
        out.append(
            {
                "unique_rank": int(row["unique_video_rank"]),
                "raw_rank": int(row["raw_rank"]),
                "video_id": norm_video(row.get("video_id")),
                "keyframe_id": row.get("keyframe_id"),
                "frame_id": explicit_frame_id(row),
                "score": score_of(row),
                "is_gt_video": norm_video(row.get("video_id")) == target,
                "image_uri": candidate_path(row),
            }
        )
    return out


def diagnose(row: dict[str, Any]) -> str:
    if row.get("error"):
        return "ERROR"

    raw_rank = row.get("fusion_raw_video_rank")
    unique_rank = row.get("fusion_unique_video_rank")
    duplicate_ratio = row.get("fusion_duplicate_ratio_before_gt")

    # Do not call this semantic recall failure when frame duplicates clearly
    # consumed much of the raw ranking.
    if raw_rank is None:
        return "EXACT_GT_NOT_IN_POOL"

    if (
        raw_rank > 100
        and unique_rank is not None
        and unique_rank <= 100
    ):
        return "DUPLICATE_PRESSURE"

    if (
        raw_rank > 100
        and duplicate_ratio is not None
        and duplicate_ratio >= 0.50
    ):
        return "DUPLICATE_HEAVY_EXACT_GT_LOW"

    if raw_rank > 100:
        if row.get("expected_ambiguous"):
            return "AMBIGUOUS_EXACT_GT_LOW"
        return "EXACT_GT_LOW_NEEDS_INSPECTION"

    anchor_unique = row.get("anchor_unique_video_rank")
    if (
        anchor_unique is not None
        and unique_rank is not None
        and unique_rank > max(anchor_unique + 5, anchor_unique * 2)
    ):
        return "FUSION_REGRESSION"

    if unique_rank is not None and unique_rank > 20:
        if row.get("expected_ambiguous"):
            return "AMBIGUOUS_OK"
        return "RANKING_WEAK"

    if row.get("has_frame_gt"):
        frame_rank = row.get("fusion_frame_rank")
        if unique_rank is not None and unique_rank <= 20:
            if frame_rank is None or frame_rank > 100:
                return "FRAME_LOCALIZATION"

    if row.get("expected_ambiguous"):
        return "AMBIGUOUS_OK"

    return "PASS"


def paired_translation_diagnosis(rows: list[dict[str, Any]]) -> dict[str, str]:
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["variant"]] = row

    out = {}
    for case_id, pair in by_case.items():
        if "en" not in pair or "vi" not in pair:
            continue
        en = pair["en"]
        vi = pair["vi"]
        if en.get("error") or vi.get("error"):
            out[case_id] = "PAIR_ERROR"
            continue

        er = en.get("fusion_unique_video_rank")
        vr = vi.get("fusion_unique_video_rank")
        er = math.inf if er is None else float(er)
        vr = math.inf if vr is None else float(vr)

        if er <= 20 and vr > max(20, er * 3):
            out[case_id] = "TRANSLATION_REGRESSION"
        elif vr < er:
            out[case_id] = "VI_BETTER"
        elif vr == er:
            out[case_id] = "TIE"
        else:
            out[case_id] = "VI_WORSE"
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = []
    seen = set()
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (list, dict)):
                continue
            if key not in seen:
                seen.add(key)
                fields.append(key)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def html_report(
    rows: list[dict[str, Any]],
    out_path: Path,
    inspect_k: int,
) -> None:
    blocks = []
    for row in rows:
        diagnosis = html.escape(str(row.get("diagnosis", "")))
        case_id = html.escape(str(row.get("case_id", "")))
        category = html.escape(str(row.get("category", "")))
        query = html.escape(str(row.get("query", "")))
        gt = html.escape(str(row.get("gt_video_id", "")))

        cards = []
        for cand in row.get("top_unique_candidates", [])[:inspect_k]:
            gt_class = " gt" if cand.get("is_gt_video") else ""
            image_uri = cand.get("image_uri")
            image = (
                f'<img src="{html.escape(image_uri)}">'
                if image_uri
                else '<div class="missing">NO IMAGE</div>'
            )
            cards.append(
                f"""
                <div class="card{gt_class}">
                  <div class="badge">U#{cand["unique_rank"]} / raw#{cand["raw_rank"]}</div>
                  {image}
                  <div class="meta">
                    <b>{html.escape(str(cand["video_id"]))}</b><br>
                    KF={html.escape(str(cand.get("keyframe_id")))}
                    &nbsp; score={float(cand.get("score", 0.0)):.4f}
                  </div>
                </div>
                """
            )

        blocks.append(
            f"""
            <section>
              <h2>{case_id} · {category} · {diagnosis}</h2>
              <div class="query">{query}</div>
              <div class="summary">
                GT <b>{gt}</b> |
                raw rank <b>{row.get("fusion_raw_video_rank")}</b> |
                unique-video rank <b>{row.get("fusion_unique_video_rank")}</b> |
                duplicate slots <b>{row.get("fusion_duplicate_slots_before_gt")}</b>
              </div>
              <div class="grid">{''.join(cards)}</div>
            </section>
            """
        )

    out_path.write_text(
        f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>KIS Duplicate-Aware Inspection</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#0d0f13;color:#eee;margin:0;padding:18px}}
section{{border-bottom:1px solid #333;padding:0 0 24px;margin-bottom:28px}}
h2{{margin:0 0 8px;font-size:20px}}
.query{{color:#d5d8df;margin-bottom:6px}}
.summary{{color:#9ba3b1;margin-bottom:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}}
.card{{position:relative;border:1px solid #30353f;background:#171a20;border-radius:7px;overflow:hidden}}
.card.gt{{border:3px solid #fff}}
.card img{{width:100%;aspect-ratio:16/9;object-fit:contain;background:#050607;display:block}}
.missing{{aspect-ratio:16/9;display:flex;align-items:center;justify-content:center;background:#090a0d;color:#666}}
.badge{{position:absolute;top:6px;left:6px;background:#000d;padding:4px 7px;border-radius:4px;font-weight:700}}
.meta{{padding:8px;font-size:13px;line-height:1.45}}
</style>
</head>
<body>
<h1>KIS Duplicate-Aware Inspection</h1>
{''.join(blocks)}
</body>
</html>""",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    from src.tasks.kis import KISConfig, KISPipeline
    cases = load_cases(Path(args.cases))
    if not cases:
        raise SystemExit("No cases")

    top_k = max(100, int(args.top_k))
    inspect_k = max(1, int(args.inspect_k))

    cfg_kwargs: dict[str, Any] = {
        "branch_top_k": top_k,
        "candidate_pool": top_k,
        "final_top_k": top_k,
        "max_frames_per_video": None,  # raw ranking first; evaluator handles diversity
        "use_query_expansion": bool(args.expand) and not bool(args.no_expand),
    }
    if args.no_objects:
        cfg_kwargs["use_object_branch"] = False
    if args.no_text_index:
        cfg_kwargs["use_text_index"] = False
    if args.pe:
        cfg_kwargs["use_pe_core"] = True
    if args.neighbor:
        cfg_kwargs["use_neighbor_refine"] = True
    if args.translation_model:
        cfg_kwargs["translation_model"] = args.translation_model

    kis = KISPipeline(KISConfig.for_profile(args.profile, **cfg_kwargs))

    planned = sum(len(variants(c, args.mode)) for c in cases)
    rows: list[dict[str, Any]] = []
    api_calls = 0
    cache_hits = 0
    run_no = 0
    all_started = time.perf_counter()

    print(
        f"[KIS DUP-AWARE] cases={len(cases)} runs={planned} "
        f"mode={args.mode} top_k={top_k}"
    )
    if args.mode == "en":
        print("[KIS DUP-AWARE] translation API calls expected: 0")

    for case in cases:
        for variant, query in variants(case, args.mode):
            run_no += 1
            print(
                f"\n[{run_no}/{planned}] {case['id']} | {case['category']} | "
                f"{variant} | GT={case['gt_video_id']}"
            )

            row: dict[str, Any] = {
                "case_id": case["id"],
                "category": case["category"],
                "variant": variant,
                "query": query,
                "gt_video_id": case["gt_video_id"],
                "expected_ambiguous": case["expected_ambiguous"],
                "has_frame_gt": (
                    case["gt_frame_start"] is not None
                    and case["gt_frame_end"] is not None
                ),
                "gt_frame_start": case["gt_frame_start"],
                "gt_frame_end": case["gt_frame_end"],
                "error": None,
            }

            try:
                payload = kis.search(
                    query,
                    top_k=top_k,
                    result_source="fusion",
                )

                api_calls += int(bool(payload.get("api_translation_used")))
                cache_hits += int(bool(payload.get("translation_cache_hit")))

                anchor = payload["anchor_results"][:top_k]
                fusion = payload["fusion_results"][:top_k]

                a_pressure = duplicate_pressure_before_gt(
                    anchor,
                    case["gt_video_id"],
                )
                f_pressure = duplicate_pressure_before_gt(
                    fusion,
                    case["gt_video_id"],
                )

                row.update(
                    {
                        "anchor_raw_video_rank": a_pressure["raw_gt_rank"],
                        "anchor_unique_video_rank": a_pressure["unique_gt_rank"],
                        "anchor_duplicate_slots_before_gt": a_pressure[
                            "duplicate_slots_before_gt"
                        ],
                        "anchor_duplicate_ratio_before_gt": a_pressure[
                            "duplicate_ratio_before_gt"
                        ],
                        "fusion_raw_video_rank": f_pressure["raw_gt_rank"],
                        "fusion_unique_video_rank": f_pressure["unique_gt_rank"],
                        "fusion_duplicate_slots_before_gt": f_pressure[
                            "duplicate_slots_before_gt"
                        ],
                        "fusion_duplicate_ratio_before_gt": f_pressure[
                            "duplicate_ratio_before_gt"
                        ],
                        "fusion_unique_videos_before_gt": f_pressure[
                            "unique_videos_before_gt"
                        ],
                        "anchor_frame_rank": frame_hit_rank(anchor, case),
                        "fusion_frame_rank": frame_hit_rank(fusion, case),
                        "latency_seconds": round(
                            float(payload["timing_seconds"]["total"]),
                            4,
                        ),
                        "translation_provider": payload.get(
                            "translation_provider"
                        ),
                        "translation_cache_hit": bool(
                            payload.get("translation_cache_hit")
                        ),
                        "api_translation_used": bool(
                            payload.get("api_translation_used")
                        ),
                        "active_auxiliary": ",".join((payload.get("diagnostics") or {}).get("active_auxiliary_branches") or []),
                        "mapped_final": (payload.get("diagnostics") or {}).get("frame_mapping", {}).get("mapped_final"),
                        "top_unique_candidates": top_unique_candidates(
                            fusion,
                            inspect_k,
                            case["gt_video_id"],
                        ),
                    }
                )

                row["diagnosis"] = diagnose(row)

                print(
                    "  fusion exact raw/unique: "
                    f"{row['fusion_raw_video_rank'] or 'MISS'}/"
                    f"{row['fusion_unique_video_rank'] or 'MISS'}"
                )
                print(
                    "  duplicate slots before GT: "
                    f"{row['fusion_duplicate_slots_before_gt']} "
                    f"| ratio={row['fusion_duplicate_ratio_before_gt']}"
                )
                print("  diagnosis:", row["diagnosis"])

            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["diagnosis"] = "ERROR"
                print("  ERROR:", row["error"])

            rows.append(row)

    pair_diag = paired_translation_diagnosis(rows)
    for row in rows:
        row["paired_translation"] = pair_diag.get(row["case_id"])

    diagnosis_counts = defaultdict(int)
    for row in rows:
        diagnosis_counts[row.get("diagnosis", "UNKNOWN")] += 1

    summary = {
        "mode": args.mode,
        "cases": len(cases),
        "runs": len(rows),
        "api_translation_calls_this_run": api_calls,
        "translation_cache_hits_this_run": cache_hits,
        "elapsed_seconds": round(time.perf_counter() - all_started, 3),
        "diagnosis_counts": dict(sorted(diagnosis_counts.items())),
        "paired_translation": pair_diag,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    json_path = out_dir / f"kis_dupaware_{stamp}.json"
    csv_path = out_dir / f"kis_dupaware_{stamp}.csv"
    html_path = out_dir / f"kis_dupaware_{stamp}.html"

    json_path.write_text(
        json.dumps(
            {"summary": summary, "rows": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(csv_path, rows)
    html_report(rows, html_path, inspect_k)

    print("\n=== DUPLICATE-AWARE SUMMARY ===")
    print(
        f"API calls={api_calls} | cache hits={cache_hits} | "
        f"elapsed={summary['elapsed_seconds']:.2f}s"
    )
    print("Diagnosis:", summary["diagnosis_counts"])
    print("\nSaved:", json_path)
    print("Saved:", csv_path)
    print("Inspect:", html_path)


if __name__ == "__main__":
    main()
