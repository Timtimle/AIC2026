#!/usr/bin/env python
"""
AIC2026 / TRAKE VLM Reranker

Offline post-DANTE reranker for the CURRENT TRAKE result JSON.

Flow
----
Existing TRAKE:
    decomposition
      -> event retrieval
      -> candidate aggregation
      -> DANTE Top-N

This script:
    DANTE Top-N
      -> build one contact sheet per candidate (E1..En aligned keyframes)
      -> listwise VLM rerank
      -> optional high-detail refinement on Top-M
      -> save a new JSON

It DOES NOT modify retrieval, aggregation, DANTE, or existing source files.

Default backend
---------------
OpenAI Responses API with a vision-capable model.
Default model: gpt-5.6-sol
Override:
    $env:TRAKE_VLM_MODEL="gpt-5.6-sol"

The Responses API accepts multiple input images; the script sends one contact
sheet per candidate.

Usage
-----
1) Run TRAKE normally:
       python scripts/run_trake.py

2) Then:
       python scripts/rerank_trake_vlm.py

Explicit input:
       python scripts/rerank_trake_vlm.py --input outputs/.../result.json

Dry run (build/validate images only, no API call):
       python scripts/rerank_trake_vlm.py --dry-run

Options:
       --top-k 20
       --refine-top 5
       --model gpt-5.6-sol
       --no-refine
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = os.getenv("TRAKE_VLM_MODEL", "gpt-5.6-sol")
DEFAULT_TOP_K = int(os.getenv("TRAKE_VLM_TOP_K", "20"))
DEFAULT_REFINE_TOP = int(os.getenv("TRAKE_VLM_REFINE_TOP", "5"))

OUTPUT_DIR = ROOT / "outputs" / "vlm_rerank"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_CANDIDATES = (
    ROOT / "data" / "index_siglip2" / "metadata.jsonl",
    ROOT / "data" / "index_siglip2" / "metadata.json",
)


# =============================================================================
# General helpers
# =============================================================================

def clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def normalize_video_id(value: Any) -> str:
    text = clean(value)
    if text.lower().endswith(".mp4"):
        text = text[:-4]
    return text


def natural_key(value: Any) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", str(value))
    out: list[Any] = []
    for part in parts:
        if part.isdigit():
            out.append(int(part))
        else:
            out.append(part.lower())
    return tuple(out)


def json_object_from_text(text: str) -> dict[str, Any]:
    text = text.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    raise RuntimeError(
        "VLM returned text that could not be parsed as JSON.\n"
        f"Raw output:\n{text}"
    )


# =============================================================================
# TRAKE result discovery
# =============================================================================

def looks_like_trake_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False

    results = payload.get("results")
    decomposition = payload.get("decomposition")

    if not isinstance(results, list) or not results:
        return False

    if not isinstance(decomposition, dict):
        return False

    events = decomposition.get("events")
    if not isinstance(events, list) or not events:
        return False

    sample = results[0]
    return isinstance(sample, dict) and isinstance(sample.get("sequence"), list)


def discover_latest_trake_json() -> Path:
    outputs = ROOT / "outputs"
    if not outputs.exists():
        raise FileNotFoundError(outputs)

    candidates: list[Path] = []

    for path in outputs.rglob("*.json"):
        # Skip our diagnostics and our own outputs.
        lower_parts = {part.lower() for part in path.parts}
        if "retrieval_eval" in lower_parts or "vlm_rerank" in lower_parts:
            continue

        try:
            # Fast-ish size guard; actual parse is still required.
            if path.stat().st_size > 100_000_000:
                continue

            payload = json.loads(path.read_text(encoding="utf-8"))
            if looks_like_trake_payload(payload):
                candidates.append(path)
        except Exception:
            continue

    if not candidates:
        raise FileNotFoundError(
            "Could not find a TRAKE result JSON under outputs/. "
            "Run scripts/run_trake.py first, or pass --input explicitly."
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


# =============================================================================
# Metadata / keyframe path resolver
# =============================================================================

@dataclass
class FrameRef:
    video_id: str
    keyframe_id: str
    index: int | None
    path: Path
    semantic_score: float | None


class MetadataResolver:
    def __init__(self) -> None:
        self.by_index: dict[int, dict[str, Any]] = {}
        self.by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        self.loaded_from: Path | None = None

    def _add_row(self, row: dict[str, Any], fallback_index: int | None = None) -> None:
        raw_index = row.get("index", fallback_index)
        try:
            index = int(raw_index) if raw_index is not None else None
        except Exception:
            index = None

        video_id = normalize_video_id(row.get("video_id"))
        keyframe_id = clean(row.get("keyframe_id"))

        if index is not None:
            self.by_index[index] = row

        if video_id and keyframe_id:
            self.by_pair[(video_id, keyframe_id)] = row

    def load(self) -> None:
        for path in METADATA_CANDIDATES:
            if not path.exists():
                continue

            if path.suffix.lower() == ".jsonl":
                with path.open("r", encoding="utf-8") as f:
                    for fallback_index, line in enumerate(f):
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if isinstance(row, dict):
                            self._add_row(row, fallback_index)
            else:
                payload = json.loads(path.read_text(encoding="utf-8"))
                rows = payload if isinstance(payload, list) else payload.get("metadata", [])
                for fallback_index, row in enumerate(rows):
                    if isinstance(row, dict):
                        self._add_row(row, fallback_index)

            self.loaded_from = path
            return

    def metadata_row(
        self,
        video_id: str,
        keyframe_id: str,
        index: int | None,
    ) -> dict[str, Any] | None:
        if index is not None:
            row = self.by_index.get(index)
            if row is not None:
                return row
        return self.by_pair.get((normalize_video_id(video_id), clean(keyframe_id)))

    def resolve_path(
        self,
        frame: dict[str, Any],
        video_id: str,
    ) -> Path:
        # 1) Direct path already stored by DANTE.
        for key in ("keyframe_path", "path", "image_path"):
            raw = frame.get(key)
            if raw:
                candidate = Path(str(raw))
                if not candidate.is_absolute():
                    candidate = ROOT / candidate
                if candidate.exists():
                    return candidate.resolve()

        keyframe_id = clean(frame.get("keyframe_id"))
        index_raw = frame.get("index")
        try:
            index = int(index_raw) if index_raw is not None else None
        except Exception:
            index = None

        # 2) Metadata index/pair lookup.
        row = self.metadata_row(video_id, keyframe_id, index)
        if row:
            for key in ("keyframe_path", "path", "image_path"):
                raw = row.get(key)
                if raw:
                    candidate = Path(str(raw))
                    if not candidate.is_absolute():
                        candidate = ROOT / candidate
                    if candidate.exists():
                        return candidate.resolve()

        # 3) Last-resort filesystem lookup by video/keyframe id.
        data_root = ROOT / "data"
        if data_root.exists() and video_id and keyframe_id:
            names = {
                keyframe_id,
                keyframe_id.zfill(3),
                keyframe_id.zfill(4),
                keyframe_id.zfill(5),
                keyframe_id.zfill(6),
            }
            extensions = (".jpg", ".jpeg", ".png", ".webp")

            # Restrict the glob by video directory to avoid scanning every file.
            video_dirs = [
                p for p in data_root.rglob(video_id)
                if p.is_dir()
            ]
            for directory in video_dirs:
                for name in names:
                    for ext in extensions:
                        candidate = directory / f"{name}{ext}"
                        if candidate.exists():
                            return candidate.resolve()

        raise FileNotFoundError(
            f"Cannot resolve keyframe image: video={video_id}, "
            f"keyframe={keyframe_id}, index={index}"
        )


# =============================================================================
# Contact sheet construction
# =============================================================================

def load_pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        raise RuntimeError(
            "Pillow is required. Install with: python -m pip install pillow"
        ) from exc
    return Image, ImageDraw, ImageFont


def fit_image(image, target_w: int, target_h: int):
    Image, _, _ = load_pillow()
    image = image.convert("RGB")
    image.thumbnail((target_w, target_h))

    canvas = Image.new("RGB", (target_w, target_h), "black")
    x = (target_w - image.width) // 2
    y = (target_h - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def build_contact_sheet(
    candidate_id: str,
    result: dict[str, Any],
    events: list[dict[str, Any]],
    resolver: MetadataResolver,
    output_path: Path,
) -> list[FrameRef]:
    Image, ImageDraw, ImageFont = load_pillow()

    video_id = normalize_video_id(result.get("video_id"))
    sequence = result.get("sequence") or []

    if len(sequence) != len(events):
        raise RuntimeError(
            f"{candidate_id}/{video_id}: sequence length {len(sequence)} "
            f"!= event count {len(events)}"
        )

    cell_w = 320
    cell_h = 240
    header_h = 72
    footer_h = 42
    gap = 8

    width = gap + len(events) * (cell_w + gap)
    height = header_h + cell_h + footer_h

    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    dante = float(result.get("dante_score_mean", 0.0))
    candidate_rank = result.get("candidate_rank")

    draw.text(
        (10, 8),
        f"{candidate_id} | {video_id} | DANTE={dante:.4f} | candidate=#{candidate_rank}",
        fill="black",
        font=font,
    )
    draw.text(
        (10, 38),
        "Frames are ordered left-to-right as E1 -> E2 -> ...",
        fill="black",
        font=small,
    )

    refs: list[FrameRef] = []

    for i, (event, frame) in enumerate(zip(events, sequence)):
        frame_path = resolver.resolve_path(frame, video_id)

        with Image.open(frame_path) as im:
            fitted = fit_image(im, cell_w, cell_h)

        x = gap + i * (cell_w + gap)
        y = header_h
        sheet.paste(fitted, (x, y))

        keyframe_id = clean(frame.get("keyframe_id"))
        semantic_score = frame.get("semantic_score")
        try:
            semantic_score = float(semantic_score)
        except Exception:
            semantic_score = None

        label = f"{clean(event.get('id') or f'E{i+1}')} | KF {keyframe_id}"
        if semantic_score is not None:
            label += f" | S={semantic_score:.3f}"

        draw.rectangle(
            (x, header_h + cell_h, x + cell_w, height),
            fill="white",
        )
        draw.text(
            (x + 4, header_h + cell_h + 6),
            label,
            fill="black",
            font=small,
        )

        index_raw = frame.get("index")
        try:
            index = int(index_raw) if index_raw is not None else None
        except Exception:
            index = None

        refs.append(
            FrameRef(
                video_id=video_id,
                keyframe_id=keyframe_id,
                index=index,
                path=frame_path,
                semantic_score=semantic_score,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=88)
    return refs


# =============================================================================
# OpenAI VLM
# =============================================================================

def image_to_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_rerank_prompt(
    query: str,
    events: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    phase: str,
) -> str:
    event_lines = []
    for i, event in enumerate(events, start=1):
        event_id = clean(event.get("id") or f"E{i}")
        anchor = clean(
            event.get("anchor")
            or event.get("text")
            or event.get("description")
        )
        event_lines.append(f"{event_id}: {anchor}")

    candidate_lines = []
    for row in candidate_rows:
        result = row["result"]
        candidate_lines.append(
            f"{row['candidate_id']}: video={result.get('video_id')}, "
            f"DANTE_rank={row['dante_rank']}, "
            f"DANTE_score={float(result.get('dante_score_mean', 0.0)):.6f}"
        )

    phase_instruction = (
        "This is the coarse Top-N comparison. Compare all candidates carefully."
        if phase == "coarse"
        else
        "This is the final high-detail comparison among the strongest candidates. "
        "Be strict about action/object correctness, actor/entity consistency, "
        "and whether ALL events are visually supported."
    )

    return f"""
You are the final visual reranker for a TRAKE ordered multi-event video search.

Original query:
{query}

Ordered events:
{chr(10).join(event_lines)}

Candidates:
{chr(10).join(candidate_lines)}

Each candidate image is a contact sheet. Its panels are already in event order:
left panel = E1, next panel = E2, etc.

Task:
- Judge ONLY what is visibly supported by the candidate contact sheet.
- Score whether each panel matches its corresponding event.
- Prefer candidates that match ALL events, not one spectacular event.
- Preserve explicitly requested objects/actions/attributes.
- Check actor/entity/scene consistency when the query implies the same person/object.
- The temporal order is already enforced by DANTE; do not reward a candidate merely
  because its frames are ordered.
- DANTE rank/score is only a weak prior and must NOT override clear visual evidence.
- Generic accidental matches should score lower than specific matches.
- Do not invent details that are not visible.

{phase_instruction}

Return JSON ONLY in this exact shape:
{{
  "ranking": [
    {{
      "candidate_id": "C01",
      "score": 0.0,
      "event_scores": [0.0, 0.0, 0.0],
      "reason": "short visual reason"
    }}
  ]
}}

Requirements:
- Include every supplied candidate exactly once.
- score and event_scores are 0..100, higher is better.
- Sort ranking from best to worst.
- Keep each reason under 30 words.
""".strip()


def call_vlm_listwise(
    client,
    model: str,
    query: str,
    events: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    detail: str,
    phase: str,
) -> dict[str, Any]:
    prompt = build_rerank_prompt(query, events, rows, phase)

    content: list[dict[str, Any]] = [
        {"type": "input_text", "text": prompt}
    ]

    for row in rows:
        content.append(
            {
                "type": "input_text",
                "text": (
                    f"Candidate {row['candidate_id']} "
                    f"({row['result'].get('video_id')}):"
                ),
            }
        )
        content.append(
            {
                "type": "input_image",
                "image_url": image_to_data_url(row["sheet_path"]),
                "detail": detail,
            }
        )

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": content,
            }
        ],
    )

    text = getattr(response, "output_text", None)
    if not text:
        # Compatible fallback for SDK variants.
        parts = []
        for item in getattr(response, "output", []) or []:
            for piece in getattr(item, "content", []) or []:
                value = getattr(piece, "text", None)
                if value:
                    parts.append(value)
        text = "\n".join(parts).strip()

    if not text:
        raise RuntimeError("OpenAI Responses API returned no output text")

    parsed = json_object_from_text(text)
    ranking = parsed.get("ranking")

    if not isinstance(ranking, list):
        raise RuntimeError(
            f"VLM JSON has no ranking list. Parsed: {parsed}"
        )

    expected_ids = {row["candidate_id"] for row in rows}
    returned_ids = {
        clean(item.get("candidate_id"))
        for item in ranking
        if isinstance(item, dict)
    }

    if returned_ids != expected_ids:
        raise RuntimeError(
            "VLM ranking IDs do not match supplied candidates. "
            f"expected={sorted(expected_ids)}, returned={sorted(returned_ids)}"
        )

    return parsed


# =============================================================================
# Reranking logic
# =============================================================================

def normalize_vlm_ranking(
    parsed: dict[str, Any],
) -> list[dict[str, Any]]:
    output = []

    for order, item in enumerate(parsed.get("ranking") or [], start=1):
        if not isinstance(item, dict):
            continue

        candidate_id = clean(item.get("candidate_id"))

        try:
            score = float(item.get("score", 0.0))
        except Exception:
            score = 0.0

        score = max(0.0, min(100.0, score))

        event_scores = []
        for value in item.get("event_scores") or []:
            try:
                numeric = float(value)
            except Exception:
                numeric = 0.0
            event_scores.append(max(0.0, min(100.0, numeric)))

        output.append(
            {
                "candidate_id": candidate_id,
                "vlm_rank": order,
                "vlm_score": score,
                "event_scores": event_scores,
                "reason": clean(item.get("reason")),
            }
        )

    return output


def run_rerank(
    payload: dict[str, Any],
    source_path: Path,
    *,
    model: str,
    top_k: int,
    refine_top: int,
    use_refine: bool,
    dry_run: bool,
) -> dict[str, Any]:
    query = clean(
        payload.get("query")
        or (payload.get("decomposition") or {}).get("query_original")
        or (payload.get("decomposition") or {}).get("query_english")
    )

    decomposition = payload.get("decomposition") or {}
    events = decomposition.get("events") or []
    results = payload.get("results") or []

    if not query:
        raise RuntimeError("TRAKE payload has no query text")
    if not events:
        raise RuntimeError("TRAKE payload has no decomposition events")
    if not results:
        raise RuntimeError("TRAKE payload has no DANTE results")

    top_k = min(max(1, int(top_k)), len(results))
    refine_top = min(max(1, int(refine_top)), top_k)

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"{source_path.stem}_{run_stamp}"
    sheet_dir = run_dir / "sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)

    resolver = MetadataResolver()
    resolver.load()

    rows: list[dict[str, Any]] = []

    print("\nBuilding candidate contact sheets...")
    for dante_rank, result in enumerate(results[:top_k], start=1):
        candidate_id = f"C{dante_rank:02d}"
        video_id = normalize_video_id(result.get("video_id"))
        sheet_path = sheet_dir / f"{candidate_id}_{video_id}.jpg"

        refs = build_contact_sheet(
            candidate_id,
            result,
            events,
            resolver,
            sheet_path,
        )

        rows.append(
            {
                "candidate_id": candidate_id,
                "dante_rank": dante_rank,
                "result": result,
                "sheet_path": sheet_path,
                "frames": refs,
            }
        )
        print(f"  {candidate_id}: {video_id} -> {sheet_path.name}")

    if dry_run:
        return {
            "dry_run": True,
            "source_path": str(source_path),
            "run_dir": str(run_dir),
            "sheet_count": len(rows),
            "metadata_source": (
                str(resolver.loaded_from)
                if resolver.loaded_from is not None
                else None
            ),
        }

    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK missing. Install with: python -m pip install -U openai"
        ) from exc

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. The existing TRAKE decomposer may use "
            "a different credential path, but this reranker needs OPENAI_API_KEY."
        )

    client = OpenAI()

    print(f"\nVLM coarse rerank: Top-{top_k} | model={model}")
    coarse_raw = call_vlm_listwise(
        client,
        model,
        query,
        events,
        rows,
        detail="low",
        phase="coarse",
    )
    coarse = normalize_vlm_ranking(coarse_raw)

    coarse_by_id = {row["candidate_id"]: row for row in coarse}

    # Sort actual candidate rows by coarse VLM output.
    coarse_rows = sorted(
        rows,
        key=lambda row: coarse_by_id[row["candidate_id"]]["vlm_rank"],
    )

    refined: list[dict[str, Any]] | None = None

    if use_refine and refine_top > 1:
        refine_rows = coarse_rows[:refine_top]

        print(
            f"VLM high-detail refinement: Top-{refine_top} | model={model}"
        )
        refine_raw = call_vlm_listwise(
            client,
            model,
            query,
            events,
            refine_rows,
            detail="high",
            phase="refine",
        )
        refined = normalize_vlm_ranking(refine_raw)
        refined_by_id = {row["candidate_id"]: row for row in refined}

        final_top = sorted(
            refine_rows,
            key=lambda row: refined_by_id[row["candidate_id"]]["vlm_rank"],
        )
        final_rows = final_top + coarse_rows[refine_top:]
    else:
        refined_by_id = {}
        final_rows = coarse_rows

    # Create enriched final results.
    final_results = []

    for final_rank, row in enumerate(final_rows, start=1):
        candidate_id = row["candidate_id"]
        base = dict(row["result"])
        coarse_info = coarse_by_id[candidate_id]
        refine_info = refined_by_id.get(candidate_id)

        chosen = refine_info or coarse_info

        base.update(
            {
                "dante_rank_before_vlm": row["dante_rank"],
                "vlm_rank": final_rank,
                "vlm_candidate_id": candidate_id,
                "vlm_score": chosen["vlm_score"],
                "vlm_event_scores": chosen["event_scores"],
                "vlm_reason": chosen["reason"],
                "vlm_phase": "refine" if refine_info else "coarse",
                "vlm_coarse_rank": coarse_info["vlm_rank"],
                "vlm_coarse_score": coarse_info["vlm_score"],
                "vlm_contact_sheet": str(row["sheet_path"]),
            }
        )

        if refine_info:
            base["vlm_refine_score"] = refine_info["vlm_score"]

        final_results.append(base)

    output_payload = dict(payload)
    output_payload["results_before_vlm"] = results
    output_payload["results"] = final_results
    output_payload["vlm_rerank"] = {
        "enabled": True,
        "model": model,
        "top_k": top_k,
        "refine_top": refine_top if use_refine else 0,
        "source_path": str(source_path),
        "metadata_source": (
            str(resolver.loaded_from)
            if resolver.loaded_from is not None
            else None
        ),
        "coarse_ranking": coarse,
        "refined_ranking": refined,
    }

    out_path = run_dir / f"{source_path.stem}_vlm_reranked.json"
    out_path.write_text(
        json.dumps(output_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    output_payload["vlm_output_path"] = str(out_path)
    return output_payload


def print_result(payload: dict[str, Any]) -> None:
    if payload.get("dry_run"):
        print("\nDRY RUN PASS")
        print("Sheets :", payload["sheet_count"])
        print("Folder :", payload["run_dir"])
        print("Metadata:", payload.get("metadata_source"))
        return

    print("\n=== VLM RERANKED TOP VIDEOS ===")
    for rank, result in enumerate(payload.get("results") or [], start=1):
        before = result.get("dante_rank_before_vlm")
        video_id = result.get("video_id")
        vlm_score = result.get("vlm_score")
        dante = result.get("dante_score_mean")
        phase = result.get("vlm_phase")

        print(
            f"{rank:02d}. {video_id} | "
            f"VLM={float(vlm_score):.1f} | "
            f"DANTE={float(dante):.4f} | "
            f"before=#{before} | {phase}"
        )
        if result.get("vlm_reason"):
            print("    ", result["vlm_reason"])

    print("\nSaved:", payload.get("vlm_output_path"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--refine-top", type=int, default=DEFAULT_REFINE_TOP)
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_path = args.input
    if source_path is None:
        source_path = discover_latest_trake_json()
    elif not source_path.is_absolute():
        source_path = ROOT / source_path

    source_path = source_path.resolve()

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    payload = json.loads(source_path.read_text(encoding="utf-8"))
    if not looks_like_trake_payload(payload):
        raise RuntimeError(
            f"Not a recognized TRAKE result JSON: {source_path}"
        )

    print("AIC2026 / TRAKE VLM RERANKER")
    print("Input      :", source_path)
    print("Model      :", args.model)
    print("DANTE Top-K:", args.top_k)
    print("Refine Top :", 0 if args.no_refine else args.refine_top)
    print("Dry run    :", args.dry_run)

    started = time.perf_counter()

    result = run_rerank(
        payload,
        source_path,
        model=args.model,
        top_k=args.top_k,
        refine_top=args.refine_top,
        use_refine=not args.no_refine,
        dry_run=args.dry_run,
    )

    print_result(result)
    print(f"Elapsed: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
