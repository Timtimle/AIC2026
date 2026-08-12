#!/usr/bin/env python
"""
Install lightweight Global SigLIP rescue into TRAKE.

Adds:
- src/tasks/trake/global_rescue.py
- config:
    use_global_siglip_rescue = True
    global_siglip_rescue_k = 30
    global_siglip_rescue_coverage_ratio = 1.0
- pipeline hook between event candidate aggregation and DANTE.

The branch:
- uses the already-loaded SigLIP2 encoder/index
- encodes the full English query
- takes Top-30 unique videos by best frame
- unions only missing videos into the normal event candidate pool
- lets DANTE + VLM validate them
- does NOT call Qwen/full RetrievalEngine.search/object rerank

Run:
    python scripts/install_trake_global_siglip_rescue.py --dry-run
    python scripts/install_trake_global_siglip_rescue.py

Restore:
    python scripts/install_trake_global_siglip_rescue.py --restore
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAKE = ROOT / "src" / "tasks" / "trake"
CONFIG = TRAKE / "config.py"
PIPELINE = TRAKE / "pipeline.py"
MODULE = TRAKE / "global_rescue.py"

CONFIG_BAK = CONFIG.with_suffix(CONFIG.suffix + ".pre_global_rescue.bak")
PIPELINE_BAK = PIPELINE.with_suffix(PIPELINE.suffix + ".pre_global_rescue.bak")
MODULE_BAK = MODULE.with_suffix(MODULE.suffix + ".pre_global_rescue.bak")

MARKER = "TRAKE_GLOBAL_SIGLIP_RESCUE_V1"

MODULE_CODE = 'from __future__ import annotations\n\nimport time\nfrom typing import Any\n\nimport numpy as np\n\n\ndef _video_id(row: dict[str, Any]) -> str:\n    value = (\n        row.get("video_id")\n        or row.get("video")\n        or row.get("video_name")\n        or row.get("source_video")\n        or ""\n    )\n    text = str(value).strip()\n    if text.lower().endswith(".mp4"):\n        text = text[:-4]\n    return text\n\n\ndef _score_full_query(retrieval: Any, query: str) -> np.ndarray:\n    siglip = retrieval.siglip\n    features = siglip.features\n\n    q = np.asarray(siglip.encode_texts([query]), dtype=np.float32)\n    if q.ndim == 2:\n        if q.shape[0] != 1:\n            raise RuntimeError(f"Expected one text vector, got shape={q.shape}")\n        q = q[0]\n    elif q.ndim != 1:\n        raise RuntimeError(f"Unexpected text vector shape={q.shape}")\n\n    n = int(features.shape[0])\n    scores = np.empty(n, dtype=np.float32)\n    chunk_size = int(getattr(retrieval.config, "chunk_size", 8192) or 8192)\n\n    for start in range(0, n, chunk_size):\n        end = min(start + chunk_size, n)\n        block = np.asarray(features[start:end], dtype=np.float32)\n        scores[start:end] = block @ q\n\n    return scores\n\n\ndef _top_unique_videos(\n    retrieval: Any,\n    scores: np.ndarray,\n    top_k: int,\n) -> list[dict[str, Any]]:\n    metadata = retrieval.siglip.metadata\n    order = np.argsort(scores)[::-1]\n\n    seen: set[str] = set()\n    output: list[dict[str, Any]] = []\n\n    for frame_rank0, raw_index in enumerate(order):\n        index = int(raw_index)\n        row = metadata[index]\n        video_id = _video_id(row)\n        if not video_id or video_id in seen:\n            continue\n\n        seen.add(video_id)\n        output.append(\n            {\n                "video_id": video_id,\n                "global_rescue_rank": len(output) + 1,\n                "global_rescue_score": float(scores[index]),\n                "global_rescue_best_frame_rank": frame_rank0 + 1,\n                "global_rescue_best_index": index,\n                "global_rescue_best_keyframe_id": str(\n                    row.get("keyframe_id")\n                    or row.get("keyframe")\n                    or row.get("frame_id")\n                    or ""\n                ),\n            }\n        )\n\n        if len(output) >= top_k:\n            break\n\n    return output\n\n\ndef merge_global_siglip_rescue(\n    *,\n    retrieval: Any,\n    query: str,\n    candidates: list[dict[str, Any]],\n    n_events: int,\n    rescue_k: int = 30,\n    rescue_coverage_ratio: float = 1.0,\n) -> tuple[list[dict[str, Any]], dict[str, Any]]:\n    """\n    Add a lightweight full-query SigLIP rescue branch.\n\n    Existing event candidates are never removed or reordered.\n\n    New rescue-only candidates receive an *effective* shortlist coverage prior\n    so they are allowed to compete in the existing coverage-first DANTE final\n    sort. DANTE still performs ordered event alignment before any candidate can\n    reach the final Top-K.\n    """\n    started = time.perf_counter()\n\n    rescue_k = max(1, int(rescue_k))\n    n_events = max(1, int(n_events))\n    rescue_coverage_ratio = max(\n        0.0,\n        min(1.0, float(rescue_coverage_ratio)),\n    )\n\n    scores = _score_full_query(retrieval, query)\n    global_rows = _top_unique_videos(\n        retrieval,\n        scores,\n        rescue_k,\n    )\n\n    merged = [dict(row) for row in candidates]\n    by_video = {\n        str(row.get("video_id")): row\n        for row in merged\n    }\n\n    added = 0\n    overlap = 0\n\n    synthetic_coverage = max(\n        1,\n        min(\n            n_events,\n            int(round(rescue_coverage_ratio * n_events)),\n        ),\n    )\n\n    for global_row in global_rows:\n        video_id = global_row["video_id"]\n        current = by_video.get(video_id)\n\n        if current is not None:\n            overlap += 1\n            current.update(global_row)\n            current["candidate_source"] = "event+global_siglip"\n            current["global_rescue_only"] = False\n            continue\n\n        # Rescue-only candidate.  We preserve explicit provenance so benchmark\n        # output can distinguish it from true event-aggregation coverage.\n        candidate = {\n            "video_id": video_id,\n            "aggregate_score": 0.0,\n            "coverage": synthetic_coverage,\n            "coverage_ratio": rescue_coverage_ratio,\n            "event_rrf": [0.0] * n_events,\n            "event_best_rank": [None] * n_events,\n            "event_best_frame": [None] * n_events,\n            "candidate_source": "global_siglip_rescue",\n            "global_rescue_only": True,\n            **global_row,\n        }\n        merged.append(candidate)\n        by_video[video_id] = candidate\n        added += 1\n\n    elapsed = time.perf_counter() - started\n\n    return merged, {\n        "enabled": True,\n        "query": query,\n        "rescue_k": rescue_k,\n        "rescue_coverage_ratio": rescue_coverage_ratio,\n        "event_candidate_count": len(candidates),\n        "merged_candidate_count": len(merged),\n        "added_candidates": added,\n        "overlap_candidates": overlap,\n        "elapsed_seconds": elapsed,\n        "top_global_videos": global_rows,\n    }\n'


def check_text(text: str, path: Path) -> None:
    compile(text, str(path), "exec")


def check_file(path: Path) -> None:
    check_text(path.read_text(encoding="utf-8"), path)


def patch_config(source: str) -> str:
    if "use_global_siglip_rescue" in source:
        return source

    anchors = [
        "    vlm_refine_frame_radius: int = 4",
        "    vlm_refine_top: int = 5",
        "    final_video_k: int = 20",
    ]
    anchor = next((a for a in anchors if source.count(a) == 1), None)
    if anchor is None:
        raise RuntimeError(
            "Could not uniquely find a TrakeConfig insertion anchor"
        )

    addition = (
        anchor
        + "\n"
        + "    use_global_siglip_rescue: bool = True\n"
        + "    global_siglip_rescue_k: int = 30\n"
        + "    global_siglip_rescue_coverage_ratio: float = 1.0"
    )
    return source.replace(anchor, addition, 1)


def patch_pipeline(source: str) -> str:
    if MARKER in source:
        return source

    old = """        candidates = aggregate_candidate_videos(
            event_rankings,
            self.config.candidate_video_k,
        )
        timing["event_shortlist_and_video_aggregation"] = time.perf_counter() - start

        start = time.perf_counter()
        aligned_results: list[dict[str, Any]] = []
"""

    new = """        candidates = aggregate_candidate_videos(
            event_rankings,
            self.config.candidate_video_k,
        )
        timing["event_shortlist_and_video_aggregation"] = time.perf_counter() - start

        # TRAKE_GLOBAL_SIGLIP_RESCUE_V1
        __global_rescue_meta = {
            "enabled": False,
            "added_candidates": 0,
            "elapsed_seconds": 0.0,
        }
        start = time.perf_counter()
        if getattr(self.config, "use_global_siglip_rescue", False):
            from .global_rescue import merge_global_siglip_rescue

            __decomp_dict = decomposition.to_dict()
            __rescue_query = str(
                __decomp_dict.get("query_english")
                or query
            )
            candidates, __global_rescue_meta = merge_global_siglip_rescue(
                retrieval=self.retrieval,
                query=__rescue_query,
                candidates=candidates,
                n_events=len(decomposition.events),
                rescue_k=getattr(
                    self.config,
                    "global_siglip_rescue_k",
                    30,
                ),
                rescue_coverage_ratio=getattr(
                    self.config,
                    "global_siglip_rescue_coverage_ratio",
                    1.0,
                ),
            )
        timing["global_siglip_rescue"] = time.perf_counter() - start

        start = time.perf_counter()
        aligned_results: list[dict[str, Any]] = []
"""

    if source.count(old) != 1:
        raise RuntimeError(
            "Could not uniquely find candidate->DANTE pipeline block. "
            f"Found {source.count(old)} exact matches."
        )

    source = source.replace(old, new, 1)

    # Surface rescue settings in payload config.
    cfg_anchor = (
        '                "use_object_shortlist": '
        'self.config.use_object_shortlist,\n'
    )
    if source.count(cfg_anchor) == 1:
        cfg_add = (
            cfg_anchor
            + '                "use_global_siglip_rescue": '
            'getattr(self.config, "use_global_siglip_rescue", False),\n'
            + '                "global_siglip_rescue_k": '
            'getattr(self.config, "global_siglip_rescue_k", 30),\n'
        )
        source = source.replace(cfg_anchor, cfg_add, 1)

    # Surface diagnostic metadata beside candidates/results.
    payload_anchor = (
        '            "candidate_videos": candidates,\n'
        '            "results": __vlm_results,\n'
    )
    if source.count(payload_anchor) == 1:
        payload_add = (
            '            "candidate_videos": candidates,\n'
            '            "global_siglip_rescue": __global_rescue_meta,\n'
            '            "results": __vlm_results,\n'
        )
        source = source.replace(payload_anchor, payload_add, 1)

    return source


def restore() -> None:
    restored = 0

    if CONFIG_BAK.exists():
        shutil.copy2(CONFIG_BAK, CONFIG)
        check_file(CONFIG)
        print("Restored:", CONFIG)
        restored += 1

    if PIPELINE_BAK.exists():
        shutil.copy2(PIPELINE_BAK, PIPELINE)
        check_file(PIPELINE)
        print("Restored:", PIPELINE)
        restored += 1

    if MODULE_BAK.exists():
        shutil.copy2(MODULE_BAK, MODULE)
        check_file(MODULE)
        print("Restored:", MODULE)
        restored += 1
    elif MODULE.exists():
        MODULE.unlink()
        print("Removed :", MODULE)
        restored += 1

    if not restored:
        raise SystemExit("No global-rescue backup/install found.")

    print("RESTORE PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()

    if args.restore:
        restore()
        return

    print("TRAKE lightweight Global SigLIP rescue installer")

    for path in (CONFIG, PIPELINE):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    config_source = CONFIG.read_text(encoding="utf-8")
    pipeline_source = PIPELINE.read_text(encoding="utf-8")

    try:
        new_config = patch_config(config_source)
        print("Config patch ....... PASS")

        new_pipeline = patch_pipeline(pipeline_source)
        print("Pipeline hook ...... PASS")

        check_text(new_config, CONFIG)
        check_text(new_pipeline, PIPELINE)
        check_text(MODULE_CODE, MODULE)
        print("Syntax checks ...... PASS")

    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    if args.dry_run:
        print("\nDRY RUN PASS - no files changed")
        return

    if not CONFIG_BAK.exists():
        shutil.copy2(CONFIG, CONFIG_BAK)
    if not PIPELINE_BAK.exists():
        shutil.copy2(PIPELINE, PIPELINE_BAK)
    if MODULE.exists() and not MODULE_BAK.exists():
        shutil.copy2(MODULE, MODULE_BAK)

    old_config = CONFIG.read_bytes()
    old_pipeline = PIPELINE.read_bytes()
    old_module = MODULE.read_bytes() if MODULE.exists() else None

    try:
        CONFIG.write_text(new_config, encoding="utf-8")
        PIPELINE.write_text(new_pipeline, encoding="utf-8")
        MODULE.write_text(MODULE_CODE, encoding="utf-8")

        check_file(CONFIG)
        check_file(PIPELINE)
        check_file(MODULE)

    except Exception:
        CONFIG.write_bytes(old_config)
        PIPELINE.write_bytes(old_pipeline)
        if old_module is None:
            if MODULE.exists():
                MODULE.unlink()
        else:
            MODULE.write_bytes(old_module)
        raise

    print("\nINSTALLED: PASS")
    print("  Global SigLIP rescue : ON")
    print("  Rescue unique videos : Top-30")
    print("  Full retrieval/Qwen  : OFF")
    print("  Object rerank        : unchanged")
    print("  DANTE/VLM            : unchanged")
    print("\nNext:")
    print(r"  python scripts\eval_trake_vlm_benchmark24.py")


if __name__ == "__main__":
    main()
