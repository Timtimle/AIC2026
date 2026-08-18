#!/usr/bin/env python
"""
AIC2026 / TRAKE Retrieval Evaluator v3

Uses ONLY the current public/runtime API that RetrievalEngine.search() already
exposes.

Measured stages per TRAKE event:
    Anchor-only     -> payload["results_by_branch"][anchor_branch_name]
    Fusion          -> payload["semantic_results"]
    Fusion + Object -> payload["results"]

Important:
    RetrievalEngine.search() normally searches each branch with
    engine.config.branch_top_k. For evaluation we temporarily set that value to
    --top-k (default 2000), so Recall@1000/1500/2000 is a REAL per-branch
    Top-2000 measurement.

No diverse result metric.
No video aggregation.
No DANTE.
No new reranker/model.

Run:
    python scripts/eval_retrieval_v3.py

Batch:
    python scripts/eval_retrieval_v3.py --input recall_test.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

DEFAULT_KS = (20, 50, 100, 500, 1000, 1500, 2000)
DEFAULT_TOP_K = 2000

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "outputs" / "retrieval_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from src.retrieval.engine import RetrievalEngine
from src.tasks.trake.decomposer import TrakeDecomposer


# ============================================================================
# Helpers
# ============================================================================

def clean(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def normalize_video_id(x: Any) -> str:
    s = clean(x)
    if s.lower().endswith(".mp4"):
        s = s[:-4]
    return s


def to_plain(x: Any) -> Any:
    if is_dataclass(x):
        return {k: to_plain(v) for k, v in asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    if hasattr(x, "model_dump"):
        try:
            return to_plain(x.model_dump())
        except Exception:
            pass
    if hasattr(x, "dict"):
        try:
            return to_plain(x.dict())
        except Exception:
            pass
    if hasattr(x, "__dict__") and not isinstance(x, (str, bytes)):
        try:
            return {
                str(k): to_plain(v)
                for k, v in vars(x).items()
                if not str(k).startswith("_")
            }
        except Exception:
            pass
    return x


def parse_ks(raw: str) -> tuple[int, ...]:
    ks = tuple(sorted({int(v.strip()) for v in raw.split(",") if v.strip()}))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("--ks must contain positive integers")
    return ks


# ============================================================================
# Index alignment
# ============================================================================

def _find_attr(owner: Any, names: tuple[str, ...]) -> tuple[Any | None, str | None]:
    for name in names:
        if hasattr(owner, name):
            value = getattr(owner, name)
            if value is not None:
                return value, name
    return None, None


def resolve_features_metadata(engine: RetrievalEngine) -> tuple[Any, list[dict[str, Any]], str]:
    """
    Find the loaded SigLIP feature matrix and its metadata on the current
    backend/runtime. This does NOT reload the index.
    """
    owners = [
        ("engine.siglip", engine.siglip),
        ("engine", engine),
    ]

    try:
        import src.retrieval.siglip as siglip_module
        owners.append(("src.retrieval.siglip", siglip_module))
    except Exception:
        pass

    feature_names = (
        "features",
        "image_features",
        "index_features",
        "embeddings",
        "feature_matrix",
    )
    metadata_names = (
        "metadata",
        "metadatas",
        "index_metadata",
        "records",
        "items",
    )

    for owner_label, owner in owners:
        features, feature_name = _find_attr(owner, feature_names)
        metadata, metadata_name = _find_attr(owner, metadata_names)

        if features is not None and metadata is not None:
            return (
                features,
                list(metadata),
                f"{owner_label}.{feature_name} <-> {owner_label}.{metadata_name}",
            )

    # Useful diagnostic if names differ in a future refactor.
    siglip_attrs = sorted(
        name for name in vars(engine.siglip).keys()
        if not name.startswith("_")
    )
    raise RuntimeError(
        "Could not locate loaded SigLIP features + metadata for required "
        "alignment check.\n"
        f"Public instance attrs on engine.siglip: {siglip_attrs}"
    )


def validate_index_alignment(engine: RetrievalEngine) -> dict[str, Any]:
    features, metadata, source = resolve_features_metadata(engine)

    shape = getattr(features, "shape", None)
    if shape is None or len(shape) < 1:
        raise RuntimeError(f"Feature object has no valid shape: {shape}")

    n_features = int(shape[0])
    n_metadata = len(metadata)

    if n_features != n_metadata:
        raise RuntimeError(
            f"INDEX MISALIGNMENT: len(features)={n_features} "
            f"!= len(metadata)={n_metadata}"
        )

    missing_video = []
    missing_keyframe = []
    bad_rows = []

    for i, row in enumerate(metadata):
        if not isinstance(row, dict):
            bad_rows.append(i)
            continue
        if not clean(row.get("video_id")):
            missing_video.append(i)
        if not clean(row.get("keyframe_id")):
            missing_keyframe.append(i)

    if bad_rows:
        raise RuntimeError(
            f"Metadata has non-dict rows. First bad indices: {bad_rows[:10]}"
        )

    if missing_video:
        raise RuntimeError(
            f"Metadata missing video_id in {len(missing_video)} rows. "
            f"First: {missing_video[:10]}"
        )

    if missing_keyframe:
        raise RuntimeError(
            f"Metadata missing keyframe_id in {len(missing_keyframe)} rows. "
            f"First: {missing_keyframe[:10]}"
        )

    probes = []
    for i in sorted(set((0, n_metadata // 2, n_metadata - 1))):
        if 0 <= i < n_metadata:
            probes.append(
                {
                    "index": i,
                    "video_id": metadata[i]["video_id"],
                    "keyframe_id": metadata[i]["keyframe_id"],
                }
            )

    return {
        "status": "PASS",
        "source": source,
        "features": n_features,
        "metadata": n_metadata,
        "probes": probes,
    }


# ============================================================================
# TRAKE decomposition
# ============================================================================

def normalize_events(raw: Any) -> tuple[Any, list[dict[str, Any]]]:
    plain = to_plain(raw)

    if isinstance(plain, dict):
        raw_events = (
            plain.get("events")
            or plain.get("event_list")
            or plain.get("steps")
            or plain.get("items")
        )
    elif isinstance(plain, list):
        raw_events = plain
        plain = {"events": raw_events}
    else:
        raw_events = None

    if not isinstance(raw_events, list) or not raw_events:
        raise RuntimeError(f"Could not find TRAKE events in: {plain!r}")

    events = []

    for i, raw_event in enumerate(raw_events, start=1):
        event = to_plain(raw_event)
        if isinstance(event, str):
            event = {"anchor": event}
        if not isinstance(event, dict):
            continue

        event_id = clean(
            event.get("id")
            or event.get("event_id")
            or f"E{i}"
        )

        anchor = clean(
            event.get("anchor")
            or event.get("text")
            or event.get("description")
            or event.get("event_text")
            or event.get("query")
            or event.get("retrieval_text")
        )

        if not anchor:
            continue

        events.append(
            {
                "id": event_id or f"E{i}",
                "anchor": anchor,
                "raw": event,
            }
        )

    if not events:
        raise RuntimeError("Decomposition produced no textual events")

    return plain, events


# ============================================================================
# Evaluation-depth override
# ============================================================================

@contextmanager
def evaluation_depth(
    engine: RetrievalEngine,
    branch_top_k: int,
) -> Iterator[None]:
    """
    Temporarily override only branch depth.

    engine.search(query, top_k=...) already controls final_top_k for this call,
    while self.config.branch_top_k controls how many candidates each query branch
    actually retrieves.
    """
    old_branch_top_k = engine.config.branch_top_k
    try:
        engine.config.branch_top_k = int(branch_top_k)
        yield
    finally:
        engine.config.branch_top_k = old_branch_top_k


# ============================================================================
# Stage extraction
# ============================================================================

def find_anchor_branch_name(payload: dict[str, Any]) -> str:
    branches = payload.get("branches") or []

    for branch in branches:
        if str(branch.get("kind", "")).lower() == "anchor":
            name = clean(branch.get("name"))
            if name:
                return name

    # Current branch builder usually puts anchor first.
    if branches:
        name = clean(branches[0].get("name"))
        if name:
            return name

    raise RuntimeError(
        "Could not identify anchor branch from payload['branches']"
    )


def best_gt(
    ranked: list[dict[str, Any]],
    gt_video: str,
    *,
    stage: str,
) -> dict[str, Any]:
    gt_video = normalize_video_id(gt_video)

    for rank, row in enumerate(ranked, start=1):  # 1-indexed
        if normalize_video_id(row.get("video_id")) != gt_video:
            continue

        if stage == "anchor":
            score = row.get("cosine_score", row.get("score"))
        elif stage == "fusion":
            score = row.get(
                "fusion_score",
                row.get("semantic_score", row.get("score")),
            )
        else:
            score = row.get(
                "final_score",
                row.get("fusion_score", row.get("score")),
            )

        return {
            "rank": rank,
            "keyframe_id": row.get("keyframe_id"),
            "score": score,
            "index": row.get("index"),
        }

    return {
        "rank": None,
        "keyframe_id": None,
        "score": None,
        "index": None,
    }


def recall_flags(rank: int | None, ks: tuple[int, ...]) -> dict[str, bool]:
    return {
        str(k): bool(rank is not None and rank <= k)
        for k in ks
    }


def evaluate_event(
    engine: RetrievalEngine,
    event: dict[str, Any],
    gt_video: str,
    *,
    top_k: int,
    ks: tuple[int, ...],
) -> dict[str, Any]:

    # One official search call, but at real per-branch Top-K=2000.
    with evaluation_depth(engine, top_k):
        payload = engine.search(
            query_original=event["anchor"],
            top_k=top_k,
        )

    anchor_name = find_anchor_branch_name(payload)

    results_by_branch = payload.get("results_by_branch") or {}
    anchor_results = list(results_by_branch.get(anchor_name, []))

    # PRE-object raw semantic fusion.
    fusion_results = list(payload.get("semantic_results") or [])

    # POST-object raw results, still NOT diverse.
    object_results = list(payload.get("results") or [])

    if not anchor_results:
        raise RuntimeError(
            f"Anchor branch '{anchor_name}' has no results. "
            f"Available branch keys: {list(results_by_branch.keys())}"
        )

    anchor_gt = best_gt(anchor_results, gt_video, stage="anchor")
    fusion_gt = best_gt(fusion_results, gt_video, stage="fusion")
    object_gt = best_gt(object_results, gt_video, stage="object")

    return {
        "event_id": event["id"],
        "anchor": event["anchor"],
        "anchor_branch_name": anchor_name,
        "stage_sizes": {
            "anchor": len(anchor_results),
            "fusion": len(fusion_results),
            "fusion_object": len(object_results),
        },
        "anchor_only": {
            **anchor_gt,
            "recall": recall_flags(anchor_gt["rank"], ks),
        },
        "fusion": {
            **fusion_gt,
            "recall": recall_flags(fusion_gt["rank"], ks),
        },
        "fusion_object": {
            **object_gt,
            "recall": recall_flags(object_gt["rank"], ks),
        },
        "query_build": {
            "query_english": payload.get("query_english"),
            "query_translation": payload.get("query_translation"),
            "translation_backend": payload.get("translation_backend"),
            "branches": payload.get("branches"),
            "object_constraints": payload.get("object_constraints"),
            "object_query_plan": payload.get("object_query_plan"),
        },
        "timing_seconds": payload.get("timing_seconds"),
        "runtime_config": payload.get("config"),
    }


# ============================================================================
# Query-level metrics / reporting
# ============================================================================

def query_stage_metrics(
    events: list[dict[str, Any]],
    stage: str,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    total = len(events)
    coverage = {}
    all_event = {}

    for k in ks:
        hits = sum(
            1
            for event in events
            if event[stage]["recall"][str(k)]
        )
        coverage[str(k)] = {
            "hits": hits,
            "total": total,
            "text": f"{hits}/{total}",
        }
        all_event[str(k)] = hits == total

    return {
        "event_coverage": coverage,
        "all_event_recall": all_event,
    }


def rank_text(rank: int | None, max_k: int) -> str:
    return str(rank) if rank is not None else f">{max_k}"


def print_event(
    event: dict[str, Any],
    ks: tuple[int, ...],
) -> None:
    max_k = max(ks)

    a = event["anchor_only"]
    f = event["fusion"]
    o = event["fusion_object"]

    print(f"\n{event['event_id']}: {event['anchor']}")
    print(
        "  Stage ranks : "
        f"Anchor={rank_text(a['rank'], max_k)} | "
        f"Fusion={rank_text(f['rank'], max_k)} | "
        f"+Object={rank_text(o['rank'], max_k)}"
    )
    print(
        "  Fusion GT   : "
        f"keyframe={f['keyframe_id']} | score={f['score']}"
    )
    print("  RAW Fusion Recall:")
    for k in ks:
        status = "PASS" if f["recall"][str(k)] else "FAIL"
        print(f"    R@{k:<4} {status}")


def print_stage_table(
    events: list[dict[str, Any]],
    max_k: int,
) -> None:
    print("\nEVENT STAGE COMPARISON")
    print(
        f"{'Event':<8}"
        f"{'Anchor rank':>14}"
        f"{'Fusion rank':>14}"
        f"{'+Object rank':>16}"
    )

    for e in events:
        print(
            f"{e['event_id']:<8}"
            f"{rank_text(e['anchor_only']['rank'], max_k):>14}"
            f"{rank_text(e['fusion']['rank'], max_k):>14}"
            f"{rank_text(e['fusion_object']['rank'], max_k):>16}"
        )


# ============================================================================
# Input / output
# ============================================================================

def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            raw = list(csv.DictReader(f))
    elif suffix == ".jsonl":
        raw = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        raw = obj.get("queries", obj) if isinstance(obj, dict) else obj
    else:
        raise ValueError("Input must be .csv, .jsonl, or .json")

    rows = []

    for i, row in enumerate(raw, start=1):
        query = clean(row.get("query"))
        gt_video = normalize_video_id(
            row.get("gt_video")
            or row.get("video_id")
            or row.get("gt")
        )

        if not query or not gt_video:
            raise ValueError(
                f"Row {i} requires non-empty query and gt_video"
            )

        rows.append(
            {
                "query_id": clean(row.get("query_id") or row.get("id") or i),
                "query": query,
                "gt_video": gt_video,
            }
        )

    return rows


def save_outputs(
    results: list[dict[str, Any]],
    alignment: dict[str, Any],
    ks: tuple[int, ...],
    top_k: int,
) -> tuple[Path, Path]:

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"retrieval_eval_{stamp}.json"
    csv_path = OUT_DIR / f"retrieval_eval_{stamp}.csv"

    json_path.write_text(
        json.dumps(
            {
                "metric": "TRAKE retrieval stage diagnostics",
                "primary_stage": "fusion",
                "per_branch_top_k": top_k,
                "ks": list(ks),
                "index_alignment": alignment,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    fields = [
        "query_id",
        "query",
        "gt_video",
        "event_id",
        "event_anchor",
        "anchor_rank",
        "anchor_keyframe",
        "anchor_score",
        "fusion_rank",
        "fusion_keyframe",
        "fusion_score",
        "object_rank",
        "object_keyframe",
        "object_score",
    ] + [f"fusion_R@{k}" for k in ks]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for query_result in results:
            for event in query_result["events"]:
                row = {
                    "query_id": query_result["query_id"],
                    "query": query_result["query"],
                    "gt_video": query_result["gt_video"],
                    "event_id": event["event_id"],
                    "event_anchor": event["anchor"],
                    "anchor_rank": event["anchor_only"]["rank"],
                    "anchor_keyframe": event["anchor_only"]["keyframe_id"],
                    "anchor_score": event["anchor_only"]["score"],
                    "fusion_rank": event["fusion"]["rank"],
                    "fusion_keyframe": event["fusion"]["keyframe_id"],
                    "fusion_score": event["fusion"]["score"],
                    "object_rank": event["fusion_object"]["rank"],
                    "object_keyframe": event["fusion_object"]["keyframe_id"],
                    "object_score": event["fusion_object"]["score"],
                }

                for k in ks:
                    row[f"fusion_R@{k}"] = int(
                        event["fusion"]["recall"][str(k)]
                    )

                writer.writerow(row)

    return json_path, csv_path


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--query")
    group.add_argument("--input", type=Path)

    parser.add_argument("--gt-video")
    parser.add_argument(
        "--ks",
        default="20,50,100,500,1000,1500,2000",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Actual per-branch retrieval depth",
    )

    args = parser.parse_args()

    ks = parse_ks(args.ks)
    top_k = max(int(args.top_k), max(ks))

    print("AIC2026 / TRAKE RETRIEVAL EVALUATOR v3")
    print("Runtime API       : RetrievalEngine.search")
    print("Per-branch Top-K  :", top_k)
    print("Primary metric    : semantic_results (Fusion, pre-object)")
    print("Anchor stage      : results_by_branch[anchor]")
    print("+Object stage     : results (raw, non-diverse)")
    print("Diverse result    : EXCLUDED")
    print("Video aggregation : OFF")
    print("DANTE             : OFF")
    print("Recall K          :", ", ".join(map(str, ks)))

    # Load runtime once for all batch rows.
    engine = RetrievalEngine()
    decomposer = TrakeDecomposer(engine)

    alignment = validate_index_alignment(engine)

    print("\nINDEX ALIGNMENT")
    print("Source        :", alignment["source"])
    print("len(features) :", alignment["features"])
    print("len(metadata) :", alignment["metadata"])
    print("status        :", alignment["status"])

    if args.input:
        rows = load_rows(args.input)

    elif args.query:
        if not args.gt_video:
            parser.error("--gt-video is required with --query")

        rows = [
            {
                "query_id": "1",
                "query": args.query,
                "gt_video": args.gt_video,
            }
        ]

    else:
        rows = [
            {
                "query_id": "1",
                "query": input("\nTRAKE query: ").strip(),
                "gt_video": input("Ground-truth video_id: ").strip(),
            }
        ]

    all_results = []

    for qi, item in enumerate(rows, start=1):
        print("\n" + "=" * 92)
        print(f"[{qi}/{len(rows)}]")
        print("Query:", item["query"])
        print("GT   :", item["gt_video"])
        print("=" * 92)

        decomposition_raw = decomposer.decompose(item["query"])
        decomposition, events = normalize_events(decomposition_raw)

        print("\nDecomposition:")
        for event in events:
            print(f"  {event['id']}: {event['anchor']}")

        event_results = []

        for event in events:
            result = evaluate_event(
                engine,
                event,
                item["gt_video"],
                top_k=top_k,
                ks=ks,
            )
            event_results.append(result)
            print_event(result, ks)

        stage_metrics = {
            "anchor_only": query_stage_metrics(
                event_results,
                "anchor_only",
                ks,
            ),
            "fusion": query_stage_metrics(
                event_results,
                "fusion",
                ks,
            ),
            "fusion_object": query_stage_metrics(
                event_results,
                "fusion_object",
                ks,
            ),
        }

        print_stage_table(event_results, max(ks))

        print("\nRAW FUSION QUERY METRICS")
        fusion_metrics = stage_metrics["fusion"]

        for k in (100, 500, 1000, 2000):
            if k not in ks:
                continue

            coverage = fusion_metrics["event_coverage"][str(k)]["text"]
            all_ok = fusion_metrics["all_event_recall"][str(k)]

            print(f"event_coverage@{k:<4} = {coverage}")
            print(
                f"all_event_recall@{k:<4} = "
                f"{'PASS' if all_ok else 'FAIL'}"
            )

        all_results.append(
            {
                "query_id": item["query_id"],
                "query": item["query"],
                "gt_video": item["gt_video"],
                "decomposition": decomposition,
                "events": event_results,
                "stage_metrics": stage_metrics,
            }
        )

    json_path, csv_path = save_outputs(
        all_results,
        alignment,
        ks,
        top_k,
    )

    print("\nSaved:")
    print(" ", json_path)
    print(" ", csv_path)


if __name__ == "__main__":
    main()
