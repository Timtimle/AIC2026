#!/usr/bin/env python
"""
AIC2026 / TRAKE Retrieval Ablation Analyzer

Reads JSON files previously produced by eval_retrieval_v3.py under:
    outputs/retrieval_eval/retrieval_eval_*.json

No model/index loading. This is offline analysis only.

Reports:
- Anchor-only / Fusion / Fusion+Object:
    mean GT rank
    median GT rank
    MRR
    Recall@20/50/100/500/1000/1500/2000
- Fusion vs Anchor:
    improved / worsened / same
    mean & median rank delta
- Object vs Fusion:
    improved / worsened / same
    mean & median rank delta
- Per-event table

Run:
    python scripts/analyze_retrieval_ablation.py

Optional:
    python scripts/analyze_retrieval_ablation.py --input outputs/retrieval_eval
    python scripts/analyze_retrieval_ablation.py --latest
    python scripts/analyze_retrieval_ablation.py --no-dedupe
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

DEFAULT_KS = (20, 50, 100, 500, 1000, 1500, 2000)

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
DEFAULT_INPUT_DIR = ROOT / "outputs" / "retrieval_eval"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "retrieval_eval"

STAGES = (
    ("anchor_only", "Anchor"),
    ("fusion", "Fusion"),
    ("fusion_object", "+Object"),
)


def clean(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def safe_int(x: Any) -> int | None:
    if x is None or x == "":
        return None
    try:
        return int(x)
    except Exception:
        return None


def discover_json_files(path: Path, latest: bool) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError(f"Input file must be JSON: {path}")
        return [path]

    if not path.exists():
        raise FileNotFoundError(path)

    files = sorted(
        p for p in path.glob("retrieval_eval_*.json")
        if p.is_file()
    )

    # Avoid recursively consuming analyzer outputs if user renames things.
    files = [
        p for p in files
        if not p.name.startswith("retrieval_ablation_")
    ]

    if not files:
        raise FileNotFoundError(
            f"No retrieval_eval_*.json found in: {path}"
        )

    if latest:
        return [files[-1]]

    return files


def load_events_from_file(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    per_branch_top_k = safe_int(payload.get("per_branch_top_k"))
    if per_branch_top_k is None:
        # v3 defaults to 2000; retain source ks if present.
        source_ks = payload.get("ks") or []
        per_branch_top_k = max(
            [safe_int(k) or 0 for k in source_ks] + [2000]
        )

    rows: list[dict[str, Any]] = []

    for query_result in payload.get("results") or []:
        query_id = clean(query_result.get("query_id"))
        query = clean(query_result.get("query"))
        gt_video = clean(query_result.get("gt_video"))

        for event in query_result.get("events") or []:
            row = {
                "source_file": str(path),
                "query_id": query_id,
                "query": query,
                "gt_video": gt_video,
                "event_id": clean(event.get("event_id")),
                "anchor": clean(event.get("anchor")),
                "top_k": per_branch_top_k,
            }

            for stage_key, _ in STAGES:
                stage = event.get(stage_key) or {}
                row[f"{stage_key}_rank"] = safe_int(stage.get("rank"))
                row[f"{stage_key}_keyframe"] = stage.get("keyframe_id")
                row[f"{stage_key}_score"] = stage.get("score")

            rows.append(row)

    meta = {
        "source_file": str(path),
        "per_branch_top_k": per_branch_top_k,
        "event_count": len(rows),
    }
    return rows, meta


def dedupe_events(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Keep the newest occurrence for the same semantic benchmark event.

    Key intentionally includes query + GT + event_id + anchor.
    Files are processed oldest -> newest, so later rows replace earlier ones.
    """
    seen: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for row in rows:
        key = (
            row["query"],
            row["gt_video"],
            row["event_id"],
            row["anchor"],
        )
        seen[key] = row

    return list(seen.values())


def effective_rank(rank: int | None, top_k: int) -> int:
    """
    For pairwise comparison only:
      MISS is treated as top_k + 1.
    """
    return rank if rank is not None else top_k + 1


def stage_metrics(
    rows: list[dict[str, Any]],
    stage_key: str,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    ranks = [row[f"{stage_key}_rank"] for row in rows]
    found = [r for r in ranks if r is not None]

    metrics: dict[str, Any] = {
        "events": len(rows),
        "found": len(found),
        "misses": len(rows) - len(found),
        "mean_rank": (
            float(statistics.mean(found)) if found else None
        ),
        "median_rank": (
            float(statistics.median(found)) if found else None
        ),
        "mrr": (
            float(sum(1.0 / r for r in found) / len(rows))
            if rows else 0.0
        ),
        "recall": {},
    }

    for k in ks:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        metrics["recall"][str(k)] = {
            "hits": hits,
            "total": len(rows),
            "value": hits / len(rows) if rows else 0.0,
        }

    return metrics


def pairwise_metrics(
    rows: list[dict[str, Any]],
    before_key: str,
    after_key: str,
) -> dict[str, Any]:
    improved = 0
    worsened = 0
    same = 0
    deltas: list[int] = []

    for row in rows:
        top_k = int(row.get("top_k") or 2000)
        before = effective_rank(row[f"{before_key}_rank"], top_k)
        after = effective_rank(row[f"{after_key}_rank"], top_k)

        # Positive delta = after stage improved rank.
        delta = before - after
        deltas.append(delta)

        if delta > 0:
            improved += 1
        elif delta < 0:
            worsened += 1
        else:
            same += 1

    total = len(rows)

    return {
        "events": total,
        "improved": improved,
        "worsened": worsened,
        "same": same,
        "improved_rate": improved / total if total else 0.0,
        "worsened_rate": worsened / total if total else 0.0,
        "mean_rank_gain": (
            float(statistics.mean(deltas)) if deltas else 0.0
        ),
        "median_rank_gain": (
            float(statistics.median(deltas)) if deltas else 0.0
        ),
    }


def fmt_num(x: Any, digits: int = 2) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.{digits}f}"


def fmt_rank(x: int | None, top_k: int) -> str:
    return str(x) if x is not None else f">{top_k}"


def print_stage_summary(
    stage_stats: dict[str, dict[str, Any]],
    ks: tuple[int, ...],
) -> None:
    print("\n" + "=" * 92)
    print("STAGE SUMMARY")
    print("=" * 92)

    print(
        f"{'Stage':<12}"
        f"{'Mean rank':>12}"
        f"{'Median':>12}"
        f"{'MRR':>12}"
        f"{'Miss':>8}"
    )

    for stage_key, label in STAGES:
        m = stage_stats[stage_key]
        print(
            f"{label:<12}"
            f"{fmt_num(m['mean_rank']):>12}"
            f"{fmt_num(m['median_rank']):>12}"
            f"{fmt_num(m['mrr'], 4):>12}"
            f"{m['misses']:>8}"
        )

    print("\nRECALL@K")
    header = f"{'Stage':<12}" + "".join(
        f"R@{k:>5}" for k in ks
    )
    print(header)

    for stage_key, label in STAGES:
        m = stage_stats[stage_key]
        values = "".join(
            f"{m['recall'][str(k)]['value']*100:>6.1f}%"
            for k in ks
        )
        print(f"{label:<12}{values}")


def print_pairwise(
    title: str,
    metrics: dict[str, Any],
) -> None:
    print("\n" + title)
    print("-" * len(title))
    print(
        f"Improved : {metrics['improved']}/{metrics['events']} "
        f"({metrics['improved_rate']*100:.1f}%)"
    )
    print(
        f"Worsened : {metrics['worsened']}/{metrics['events']} "
        f"({metrics['worsened_rate']*100:.1f}%)"
    )
    print(f"Same     : {metrics['same']}/{metrics['events']}")
    print(
        "Mean rank gain   : "
        f"{metrics['mean_rank_gain']:+.2f} "
        "(positive = better)"
    )
    print(
        "Median rank gain : "
        f"{metrics['median_rank_gain']:+.2f}"
    )


def print_per_event(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 92)
    print("PER-EVENT RANKS")
    print("=" * 92)

    print(
        f"{'#':>3} "
        f"{'GT':<10}"
        f"{'Event':<7}"
        f"{'Anchor':>10}"
        f"{'Fusion':>10}"
        f"{'+Object':>10}  "
        f"Text"
    )

    for i, row in enumerate(rows, start=1):
        top_k = int(row.get("top_k") or 2000)
        print(
            f"{i:>3} "
            f"{row['gt_video']:<10}"
            f"{row['event_id']:<7}"
            f"{fmt_rank(row['anchor_only_rank'], top_k):>10}"
            f"{fmt_rank(row['fusion_rank'], top_k):>10}"
            f"{fmt_rank(row['fusion_object_rank'], top_k):>10}  "
            f"{row['anchor']}"
        )


def choose_best_stage(
    stage_stats: dict[str, dict[str, Any]],
) -> str:
    """
    Prefer higher MRR, then lower median rank, then lower mean rank.
    """
    candidates = []

    for stage_key, label in STAGES:
        m = stage_stats[stage_key]
        median = (
            m["median_rank"]
            if m["median_rank"] is not None
            else math.inf
        )
        mean = (
            m["mean_rank"]
            if m["mean_rank"] is not None
            else math.inf
        )
        candidates.append(
            (
                -float(m["mrr"]),
                float(median),
                float(mean),
                label,
            )
        )

    candidates.sort()
    return candidates[0][3]


def print_interpretation(
    stage_stats: dict[str, dict[str, Any]],
    fusion_vs_anchor: dict[str, Any],
    object_vs_fusion: dict[str, Any],
) -> None:
    best = choose_best_stage(stage_stats)

    print("\n" + "=" * 92)
    print("QUICK DIAGNOSIS")
    print("=" * 92)
    print(f"Best aggregate stage by MRR/rank: {best}")

    if fusion_vs_anchor["worsened"] > fusion_vs_anchor["improved"]:
        print(
            "Fusion vs Anchor: Fusion worsens more events than it improves "
            "on this benchmark."
        )
    elif fusion_vs_anchor["improved"] > fusion_vs_anchor["worsened"]:
        print(
            "Fusion vs Anchor: Fusion improves more events than it worsens "
            "on this benchmark."
        )
    else:
        print("Fusion vs Anchor: mixed / tied impact.")

    if object_vs_fusion["worsened"] > object_vs_fusion["improved"]:
        print(
            "Object vs Fusion: Object rerank worsens more events than it "
            "improves on this benchmark."
        )
    elif object_vs_fusion["improved"] > object_vs_fusion["worsened"]:
        print(
            "Object vs Fusion: Object rerank improves more events than it "
            "worsens on this benchmark."
        )
    else:
        print("Object vs Fusion: mixed / tied impact.")


def save_outputs(
    rows: list[dict[str, Any]],
    stage_stats: dict[str, dict[str, Any]],
    fusion_vs_anchor: dict[str, Any],
    object_vs_fusion: dict[str, Any],
    source_files: list[Path],
    deduped: bool,
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"retrieval_ablation_{stamp}.json"
    csv_path = out_dir / f"retrieval_ablation_{stamp}.csv"

    payload = {
        "source_files": [str(p) for p in source_files],
        "deduped": deduped,
        "event_count": len(rows),
        "stage_metrics": stage_stats,
        "comparisons": {
            "fusion_vs_anchor": fusion_vs_anchor,
            "object_vs_fusion": object_vs_fusion,
        },
        "events": rows,
    }

    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fields = [
        "source_file",
        "query_id",
        "query",
        "gt_video",
        "event_id",
        "anchor",
        "top_k",
        "anchor_only_rank",
        "anchor_only_keyframe",
        "anchor_only_score",
        "fusion_rank",
        "fusion_keyframe",
        "fusion_score",
        "fusion_object_rank",
        "fusion_object_keyframe",
        "fusion_object_score",
        "fusion_vs_anchor_gain",
        "object_vs_fusion_gain",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            top_k = int(row.get("top_k") or 2000)
            a = effective_rank(row["anchor_only_rank"], top_k)
            fu = effective_rank(row["fusion_rank"], top_k)
            ob = effective_rank(row["fusion_object_rank"], top_k)

            writer.writerow(
                {
                    **{k: row.get(k) for k in fields if k in row},
                    "fusion_vs_anchor_gain": a - fu,
                    "object_vs_fusion_gain": fu - ob,
                }
            )

    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="retrieval_eval JSON file or directory",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Analyze only newest retrieval_eval_*.json",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Count repeated identical query/event runs separately",
    )
    parser.add_argument(
        "--ks",
        default="20,50,100,500,1000,1500,2000",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    args = parser.parse_args()

    ks = tuple(
        sorted(
            {
                int(v.strip())
                for v in args.ks.split(",")
                if v.strip()
            }
        )
    )

    files = discover_json_files(args.input, args.latest)

    all_rows: list[dict[str, Any]] = []
    metas = []

    for path in files:
        rows, meta = load_events_from_file(path)
        all_rows.extend(rows)
        metas.append(meta)

    raw_count = len(all_rows)

    if not args.no_dedupe:
        all_rows = dedupe_events(all_rows)

    if not all_rows:
        raise RuntimeError("No event rows found in selected JSON files")

    # Stable display order.
    all_rows.sort(
        key=lambda r: (
            r["gt_video"],
            r["query"],
            r["event_id"],
            r["anchor"],
        )
    )

    stage_stats = {
        stage_key: stage_metrics(all_rows, stage_key, ks)
        for stage_key, _ in STAGES
    }

    fusion_vs_anchor = pairwise_metrics(
        all_rows,
        "anchor_only",
        "fusion",
    )
    object_vs_fusion = pairwise_metrics(
        all_rows,
        "fusion",
        "fusion_object",
    )

    print("AIC2026 / TRAKE RETRIEVAL ABLATION")
    print("Input files :", len(files))
    print("Raw events  :", raw_count)
    print("Used events :", len(all_rows))
    print("Dedupe      :", "OFF" if args.no_dedupe else "ON")

    for path in files:
        print("  -", path)

    print_stage_summary(stage_stats, ks)
    print_pairwise(
        "FUSION vs ANCHOR",
        fusion_vs_anchor,
    )
    print_pairwise(
        "OBJECT vs FUSION",
        object_vs_fusion,
    )
    print_per_event(all_rows)
    print_interpretation(
        stage_stats,
        fusion_vs_anchor,
        object_vs_fusion,
    )

    json_path, csv_path = save_outputs(
        all_rows,
        stage_stats,
        fusion_vs_anchor,
        object_vs_fusion,
        files,
        deduped=not args.no_dedupe,
        out_dir=args.output_dir,
    )

    print("\nSaved:")
    print(" ", json_path)
    print(" ", csv_path)


if __name__ == "__main__":
    main()
