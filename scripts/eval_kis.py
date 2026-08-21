#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



OFFICIAL_KS = (1, 5, 20, 50, 100)
DIAGNOSTIC_KS = (500, 1000, 2000)
ALL_KS = OFFICIAL_KS + DIAGNOSTIC_KS
FRAME_KEYS = ("frame_id", "frame_index", "original_frame", "frame_idx")
EVAL_SOURCES = ("anchor", "fusion", "final")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Textual KIS at video level and, when GT frame intervals "
            "are supplied, at official frame-hit level."
        )
    )
    parser.add_argument("input", help="JSON or JSONL benchmark file")
    parser.add_argument(
        "--mode",
        choices=("auto", "vi", "en", "paired"),
        default="auto",
        help=(
            "auto uses query, otherwise query_vi/query_en; paired evaluates both "
            "languages for cases that contain both"
        ),
    )
    parser.add_argument("--out-dir", default="outputs/kis_eval")
    parser.add_argument("--top-k", type=int, default=2000)
    parser.add_argument("--max-frames-per-video", type=int, default=3, help="0 = unlimited; final-output default = 3")
    parser.add_argument("--profile", choices=("fast", "competition", "best"), default="competition")
    parser.add_argument("--search-mode", choices=("fast", "auto", "dual", "pe"), default="auto", help="Visual/multimodal retrieval strategy")
    parser.add_argument("--expand", action="store_true", help="Enable local Qwen query expansion; off by default")
    parser.add_argument("--no-expand", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--objects", action="store_true", help="Enable soft object rescue branch")
    parser.add_argument("--text-index", action="store_true", help="Enable prebuilt OCR/ASR/caption text index")
    parser.add_argument("--no-objects", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-text-index", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pe", action="store_true")
    parser.add_argument("--neighbor", action="store_true")
    parser.add_argument("--temporal", action="store_true", help="Force-enable Temporal-KIS branch")
    parser.add_argument("--no-temporal", action="store_true", help="Force-disable Temporal-KIS branch for ablation")
    parser.add_argument("--no-vi-api", action="store_true")
    parser.add_argument("--translation-model")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def _clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def normalize_video_id(value: Any) -> str:
    text = _clean(value)
    return text[:-4] if text.lower().endswith(".mp4") else text


def _first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def _to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []

    if path.suffix.lower() == ".jsonl":
        raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        if isinstance(payload, list):
            raw_rows = payload
        elif isinstance(payload, dict):
            raw_rows = payload.get("cases", [])
        else:
            raise ValueError("Benchmark JSON must be a list or an object with 'cases'")

    cases: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rows, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Case {index} is not a JSON object")

        video_id = normalize_video_id(
            _first(raw, "gt_video_id", "video_id", "target_video_id")
        )
        if not video_id:
            raise ValueError(f"Case {index} needs gt_video_id/video_id")

        query = _clean(raw.get("query"))
        query_vi = _clean(raw.get("query_vi"))
        query_en = _clean(raw.get("query_en"))
        if not any((query, query_vi, query_en)):
            raise ValueError(f"Case {index} needs query, query_vi, or query_en")

        frame_start = _to_int(
            _first(raw, "gt_frame_start", "frame_start", "start_frame")
        )
        frame_end = _to_int(
            _first(raw, "gt_frame_end", "frame_end", "end_frame")
        )
        if frame_start is not None and frame_end is None:
            frame_end = frame_start
        if frame_end is not None and frame_start is None:
            frame_start = frame_end
        if (
            frame_start is not None
            and frame_end is not None
            and frame_start > frame_end
        ):
            frame_start, frame_end = frame_end, frame_start

        raw_frame_ids = _first(raw, "gt_frame_ids", "frame_ids") or []
        if isinstance(raw_frame_ids, (str, int, float)):
            raw_frame_ids = [raw_frame_ids]
        frame_ids = sorted(
            {
                frame_id
                for frame_id in (_to_int(value) for value in raw_frame_ids)
                if frame_id is not None
            }
        )

        cases.append(
            {
                **raw,
                "case_id": str(raw.get("id", raw.get("case_id", index))),
                "gt_video_id": video_id,
                "query": query,
                "query_vi": query_vi,
                "query_en": query_en,
                "gt_frame_start": frame_start,
                "gt_frame_end": frame_end,
                "gt_frame_ids": frame_ids,
            }
        )
    return cases


def has_frame_gt(case: dict[str, Any]) -> bool:
    return bool(case.get("gt_frame_ids")) or (
        case.get("gt_frame_start") is not None
        and case.get("gt_frame_end") is not None
    )


def select_query_variants(
    case: dict[str, Any],
    mode: str,
) -> list[tuple[str, str]]:
    query = case.get("query", "")
    query_vi = case.get("query_vi", "")
    query_en = case.get("query_en", "")

    if mode == "paired":
        variants = []
        if query_vi:
            variants.append(("vi", query_vi))
        if query_en:
            variants.append(("en", query_en))
        if len(variants) != 2:
            raise ValueError(
                f"Case {case['case_id']} paired mode requires query_vi and query_en"
            )
        return variants
    if mode == "vi":
        if not query_vi:
            raise ValueError(f"Case {case['case_id']} has no query_vi")
        return [("vi", query_vi)]
    if mode == "en":
        if not query_en:
            raise ValueError(f"Case {case['case_id']} has no query_en")
        return [("en", query_en)]

    if query:
        return [("query", query)]
    if query_vi:
        return [("vi", query_vi)]
    return [("en", query_en)]


def result_frame_id(row: dict[str, Any]) -> int | None:
    # Never silently treat keyframe_id as original frame_id. In AIC indexes the
    # two identifiers can have different semantics. Frame-level evaluation is
    # only valid when metadata exposes an explicit original-frame field.
    for key in FRAME_KEYS:
        frame_id = _to_int(row.get(key))
        if frame_id is not None:
            return frame_id
    return None


def frame_matches(case: dict[str, Any], frame_id: int | None) -> bool:
    if frame_id is None:
        return False
    frame_ids = case.get("gt_frame_ids") or []
    if frame_ids and frame_id in frame_ids:
        return True
    start = case.get("gt_frame_start")
    end = case.get("gt_frame_end")
    return start is not None and end is not None and int(start) <= frame_id <= int(end)


def first_video_hit(
    results: Iterable[dict[str, Any]],
    gt_video_id: str,
) -> tuple[int | None, dict[str, Any] | None]:
    target = normalize_video_id(gt_video_id)
    for rank, row in enumerate(results, start=1):
        if normalize_video_id(row.get("video_id")) == target:
            return rank, row
    return None, None


def first_frame_hit(
    results: Iterable[dict[str, Any]],
    case: dict[str, Any],
) -> tuple[int | None, dict[str, Any] | None]:
    target = normalize_video_id(case["gt_video_id"])
    for rank, row in enumerate(results, start=1):
        if normalize_video_id(row.get("video_id")) != target:
            continue
        if frame_matches(case, result_frame_id(row)):
            return rank, row
    return None, None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / float(rank)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _rank_better(left: int | None, right: int | None) -> int:
    """Return -1 if left wins, +1 if right wins, 0 on tie."""
    left_value = math.inf if left is None else left
    right_value = math.inf if right is None else right
    if left_value < right_value:
        return -1
    if right_value < left_value:
        return 1
    return 0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if not row.get("error")]
    summary: dict[str, Any] = {
        "runs": len(rows),
        "successful_runs": len(successful),
        "failed_runs": len(rows) - len(successful),
        "by_variant": {},
    }

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in successful:
        grouped[str(row["variant"])].append(row)

    for variant, variant_rows in sorted(grouped.items()):
        block: dict[str, Any] = {
            "cases": len(variant_rows),
            "mean_latency_seconds": mean(
                float(row["latency_seconds"]) for row in variant_rows
            ),
            "sources": {},
        }
        for source in EVAL_SOURCES:
            source_summary: dict[str, Any] = {}
            video_ranks = [row[f"{source}_video_rank"] for row in variant_rows]
            source_summary["video_MRR"] = mean(
                reciprocal_rank(rank) for rank in video_ranks
            )
            source_summary["video_misses"] = sum(rank is None for rank in video_ranks)
            for k in ALL_KS:
                source_summary[f"video_R@{k}"] = mean(
                    1.0 if rank is not None and rank <= k else 0.0
                    for rank in video_ranks
                )

            frame_rows = [row for row in variant_rows if row["has_frame_gt"]]
            source_summary["frame_cases"] = len(frame_rows)
            if frame_rows:
                frame_ranks = [row[f"{source}_frame_rank"] for row in frame_rows]
                source_summary["frame_MRR"] = mean(
                    reciprocal_rank(rank) for rank in frame_ranks
                )
                source_summary["frame_misses"] = sum(
                    rank is None for rank in frame_ranks
                )
                for k in ALL_KS:
                    source_summary[f"frame_R@{k}"] = mean(
                        1.0 if rank is not None and rank <= k else 0.0
                        for rank in frame_ranks
                    )
                source_summary["official_mean_R"] = mean(
                    source_summary[f"frame_R@{k}"] for k in OFFICIAL_KS
                )
            else:
                source_summary["frame_MRR"] = None
                source_summary["frame_misses"] = None
                source_summary["official_mean_R"] = None

            block["sources"][source] = source_summary
        summary["by_variant"][variant] = block

    # Paired VI-vs-EN comparison using the actual final/diversified output.
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in successful:
        if row["variant"] in {"vi", "en"}:
            paired[row["case_id"]][row["variant"]] = row

    vi_wins = en_wins = ties = 0
    compared = 0
    for pair in paired.values():
        if "vi" not in pair or "en" not in pair:
            continue
        vi_row, en_row = pair["vi"], pair["en"]
        if vi_row["has_frame_gt"] and en_row["has_frame_gt"]:
            vi_rank = vi_row["final_frame_rank"]
            en_rank = en_row["final_frame_rank"]
        else:
            vi_rank = vi_row["final_video_rank"]
            en_rank = en_row["final_video_rank"]
        outcome = _rank_better(vi_rank, en_rank)
        compared += 1
        if outcome < 0:
            vi_wins += 1
        elif outcome > 0:
            en_wins += 1
        else:
            ties += 1

    if compared:
        summary["paired_vi_vs_en_final"] = {
            "cases": compared,
            "vi_wins": vi_wins,
            "en_wins": en_wins,
            "ties": ties,
        }
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: dict[str, Any]) -> None:
    print("\n=== KIS EVAL SUMMARY ===")
    print(
        f"runs={summary['runs']} successful={summary['successful_runs']} "
        f"failed={summary['failed_runs']}"
    )
    for variant, block in summary.get("by_variant", {}).items():
        print(f"\n[{variant}] cases={block['cases']} latency={block['mean_latency_seconds']:.3f}s")
        for source in EVAL_SOURCES:
            metrics = block["sources"][source]
            line = (
                f"  {source:>6} video: R@1={metrics['video_R@1']:.3f} "
                f"R@5={metrics['video_R@5']:.3f} "
                f"R@20={metrics['video_R@20']:.3f} "
                f"R@100={metrics['video_R@100']:.3f} "
                f"MRR={metrics['video_MRR']:.4f}"
            )
            print(line)
            if metrics["frame_cases"]:
                print(
                    f"         frame: R@1={metrics['frame_R@1']:.3f} "
                    f"R@5={metrics['frame_R@5']:.3f} "
                    f"R@20={metrics['frame_R@20']:.3f} "
                    f"R@50={metrics['frame_R@50']:.3f} "
                    f"R@100={metrics['frame_R@100']:.3f} "
                    f"MRR={metrics['frame_MRR']:.4f} "
                    f"meanR={metrics['official_mean_R']:.4f}"
                )

    pair = summary.get("paired_vi_vs_en_final")
    if pair:
        print(
            "\nVI vs EN (final): "
            f"VI wins={pair['vi_wins']} EN wins={pair['en_wins']} "
            f"ties={pair['ties']} / {pair['cases']}"
        )


def main() -> None:
    args = parse_args()
    from src.tasks.kis import KISConfig, KISPipeline
    cases = load_cases(Path(args.input))
    if not cases:
        raise SystemExit("No benchmark cases found")

    top_k = max(max(ALL_KS), int(args.top_k))
    config_kwargs: dict[str, Any] = {
        "branch_top_k": top_k,
        "candidate_pool": top_k,
        "final_top_k": top_k,
        "max_frames_per_video": (
            None if int(args.max_frames_per_video) <= 0 else int(args.max_frames_per_video)
        ),
        "use_query_expansion": bool(args.expand) and not bool(args.no_expand),
        "use_vietnamese_api_translation": not args.no_vi_api,
    }
    if args.objects:
        config_kwargs["use_object_branch"] = True
    if args.text_index:
        config_kwargs["use_text_index"] = True
    if args.no_objects:
        config_kwargs["use_object_branch"] = False
    if args.no_text_index:
        config_kwargs["use_text_index"] = False
    if args.pe:
        config_kwargs["use_pe_core"] = True
    if args.neighbor:
        config_kwargs["use_neighbor_refine"] = True
    if args.temporal:
        config_kwargs["use_temporal_kis"] = True
    if args.no_temporal:
        config_kwargs["use_temporal_kis"] = False
    if args.translation_model:
        config_kwargs["translation_model"] = args.translation_model

    kis = KISPipeline(config=KISConfig.for_profile(args.profile, **config_kwargs))
    rows: list[dict[str, Any]] = []
    benchmark_start = time.perf_counter()

    total_runs = sum(len(select_query_variants(case, args.mode)) for case in cases)
    run_index = 0

    for case in cases:
        for variant, query in select_query_variants(case, args.mode):
            run_index += 1
            print(
                f"[{run_index}/{total_runs}] case={case['case_id']} "
                f"variant={variant} gt={case['gt_video_id']} | {query}"
            )
            base_row: dict[str, Any] = {
                "case_id": case["case_id"],
                "variant": variant,
                "query": query,
                "gt_video_id": case["gt_video_id"],
                "gt_frame_start": case.get("gt_frame_start"),
                "gt_frame_end": case.get("gt_frame_end"),
                "gt_frame_ids": ",".join(map(str, case.get("gt_frame_ids", []))),
                "has_frame_gt": has_frame_gt(case),
            }

            try:
                payload = kis.search(query, top_k=top_k, result_source="fusion", search_mode=args.search_mode)
                usage = payload.get("translation_usage") or {}
                base_row.update(
                    {
                        "input_language": payload.get("input_language"),
                        "anchor_query": payload.get("anchor_query"),
                        "visual_query": payload.get("visual_query"),
                        "translation_provider": payload.get("translation_provider"),
                        "translation_model": payload.get("translation_model"),
                        "translation_error": payload.get("translation_error"),
                        "latency_seconds": payload["timing_seconds"]["total"],
                        "translation_seconds": payload["timing_seconds"].get(
                            "translation_rewrite", 0.0
                        ),
                        "siglip_seconds": payload["timing_seconds"].get("siglip_search", 0.0),
                        "object_seconds": payload["timing_seconds"].get("object", 0.0),
                        "text_index_seconds": payload["timing_seconds"].get("text_index", 0.0),
                        "pe_seconds": payload["timing_seconds"].get("pe_core", 0.0),
                        "neighbor_seconds": payload["timing_seconds"].get("neighbor_refine", 0.0),
                        "api_translation_used": bool(payload.get("api_translation_used")),
                        "translation_cache_hit": bool(payload.get("translation_cache_hit")),
                        "translation_input_tokens": usage.get("input_tokens"),
                        "translation_output_tokens": usage.get("output_tokens"),
                        "translation_reasoning_tokens": usage.get("reasoning_tokens"),
                        "active_auxiliary": ",".join((payload.get("diagnostics") or {}).get("active_auxiliary_branches") or []),
                        "mapped_final": (payload.get("diagnostics") or {}).get("frame_mapping", {}).get("mapped_final"),
                        "error": None,
                    }
                )

                source_results = {
                    "anchor": payload["anchor_results"][:top_k],
                    "fusion": payload["fusion_results"][:top_k],
                    "final": payload["results"][:top_k],
                }
                for source in EVAL_SOURCES:
                    results = source_results[source]
                    video_rank, video_hit = first_video_hit(results, case["gt_video_id"])
                    frame_rank, frame_hit = (None, None)
                    if has_frame_gt(case):
                        frame_rank, frame_hit = first_frame_hit(results, case)

                    base_row[f"{source}_video_rank"] = video_rank
                    base_row[f"{source}_video_keyframe"] = (
                        None if video_hit is None else video_hit.get("keyframe_id")
                    )
                    base_row[f"{source}_video_frame_id"] = (
                        None if video_hit is None else result_frame_id(video_hit)
                    )
                    base_row[f"{source}_frame_rank"] = frame_rank
                    base_row[f"{source}_frame_keyframe"] = (
                        None if frame_hit is None else frame_hit.get("keyframe_id")
                    )
                    base_row[f"{source}_frame_id"] = (
                        None if frame_hit is None else result_frame_id(frame_hit)
                    )
                    for k in ALL_KS:
                        base_row[f"{source}_video_R@{k}"] = int(
                            video_rank is not None and video_rank <= k
                        )
                        base_row[f"{source}_frame_R@{k}"] = (
                            None
                            if not has_frame_gt(case)
                            else int(frame_rank is not None and frame_rank <= k)
                        )

                print(
                    "  video anchor/fusion/final = "
                    f"{base_row['anchor_video_rank'] or 'MISS'}/"
                    f"{base_row['fusion_video_rank'] or 'MISS'}/"
                    f"{base_row['final_video_rank'] or 'MISS'}"
                )
                if has_frame_gt(case):
                    print(
                        "  frame anchor/fusion/final = "
                        f"{base_row['anchor_frame_rank'] or 'MISS'}/"
                        f"{base_row['fusion_frame_rank'] or 'MISS'}/"
                        f"{base_row['final_frame_rank'] or 'MISS'}"
                    )
            except Exception as exc:
                base_row["error"] = f"{type(exc).__name__}: {exc}"
                print("  ERROR:", base_row["error"])
                if args.fail_fast:
                    raise

            rows.append(base_row)

    summary = summarize(rows)
    summary["benchmark_cases"] = len(cases)
    summary["mode"] = args.mode
    summary["top_k"] = top_k
    summary["elapsed_seconds"] = time.perf_counter() - benchmark_start
    summary["official_ks"] = list(OFFICIAL_KS)
    summary["diagnostic_ks"] = list(DIAGNOSTIC_KS)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"kis_eval_{stamp}.json"
    csv_path = out_dir / f"kis_eval_{stamp}.csv"

    json_path.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(csv_path, rows)

    print_summary(summary)
    print("\nSaved:", json_path)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
