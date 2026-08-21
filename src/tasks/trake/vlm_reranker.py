from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "outputs" / "vlm_rerank_runtime"
META_PATH = ROOT / "data" / "index_siglip2" / "metadata.jsonl"

VLM_RERANKER_VERSION = "gpt56-structured-v3"


def _clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {k: _plain(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _plain(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes)):
        try:
            return {
                str(k): _plain(v)
                for k, v in vars(value).items()
                if not str(k).startswith("_")
            }
        except Exception:
            pass
    return value


def _video_id(value: Any) -> str:
    text = _clean(value)
    return text[:-4] if text.lower().endswith(".mp4") else text


def _extract_events(decomposition: Any) -> list[dict[str, str]]:
    raw = _plain(decomposition)
    if isinstance(raw, dict):
        events = raw.get("events") or raw.get("event_list") or raw.get("steps") or []
    elif isinstance(raw, list):
        events = raw
    else:
        events = []

    out: list[dict[str, str]] = []
    for i, event in enumerate(events, start=1):
        event = _plain(event)
        if isinstance(event, str):
            event = {"anchor": event}
        if not isinstance(event, dict):
            continue

        event_id = _clean(event.get("id") or event.get("event_id") or f"E{i}")
        anchor = _clean(
            event.get("anchor")
            or event.get("text")
            or event.get("description")
            or event.get("event_text")
            or event.get("query")
            or event.get("retrieval_text")
        )
        if anchor:
            out.append({"id": event_id or f"E{i}", "anchor": anchor})

    if not out:
        raise RuntimeError("VLM reranker: decomposition has no usable events")
    return out


class _MetadataResolver:
    def __init__(self, metadata: list[dict[str, Any]] | None = None) -> None:
        self.by_index: dict[int, dict[str, Any]] = {}
        self.by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        self._video_cache: dict[str, list[tuple[int, dict[str, Any]]]] = {}

        if metadata is None:
            if not META_PATH.exists():
                raise FileNotFoundError(f"SigLIP metadata not found: {META_PATH}")
            rows: list[dict[str, Any]] = []
            with META_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
        else:
            # The live TRAKE pipeline already owns the canonical 177k metadata
            # rows through the shared SigLIP runtime. Reusing them avoids
            # reparsing metadata.jsonl for every DEEP/VLM query.
            rows = metadata

        by_video: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for fallback_index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            raw_index = row.get("index", fallback_index)
            try:
                index = int(raw_index)
            except Exception:
                index = fallback_index
            self.by_index[index] = row
            vid = _video_id(row.get("video_id"))
            kid = _clean(row.get("keyframe_id"))
            if vid and kid:
                self.by_pair[(vid, kid)] = row
                by_video.setdefault(vid, []).append((index, row))

        for vid, video_rows in by_video.items():
            video_rows.sort(key=lambda item: item[0])
            self._video_cache[vid] = video_rows

    def nearby(
        self,
        frame: dict[str, Any],
        video_id: str,
        count: int = 3,
        radius: int = 4,
    ) -> list[tuple[str, Path]]:
        """Return nearby frames around a DANTE-aligned local video position."""
        vid = _video_id(video_id)
        count = max(1, int(count))
        radius = max(1, int(radius))

        rows = self._video_cache.get(vid, [])
        if not rows:
            return [(
                _clean(frame.get("keyframe_id")),
                self.resolve(frame, vid),
            )]

        raw_position = frame.get("local_position", frame.get("position"))
        try:
            center = int(raw_position)
        except Exception:
            center = None

        if center is None or center < 0 or center >= len(rows):
            return [(
                _clean(frame.get("keyframe_id")),
                self.resolve(frame, vid),
            )]

        if count == 1:
            offsets = [0]
        else:
            offsets = [
                round(-radius + (2 * radius * i) / (count - 1))
                for i in range(count)
            ]

        positions: list[int] = []
        for offset in offsets:
            position = max(0, min(len(rows) - 1, center + int(offset)))
            if position not in positions:
                positions.append(position)
        if center not in positions:
            positions.append(center)
        positions.sort()

        if len(positions) > count:
            ranked = sorted(positions, key=lambda p: (abs(p - center), p))[:count]
            positions = sorted(ranked)

        output: list[tuple[str, Path]] = []
        for position in positions:
            global_index, row = rows[position]
            temp = {
                "index": global_index,
                "keyframe_id": row.get("keyframe_id"),
                "keyframe_path": row.get("keyframe_path"),
                "path": row.get("path"),
                "image_path": row.get("image_path"),
            }
            output.append((_clean(row.get("keyframe_id")), self.resolve(temp, vid)))
        return output

    def resolve(self, frame: dict[str, Any], video_id: str) -> Path:
        for key in ("keyframe_path", "path", "image_path"):
            raw = frame.get(key)
            if raw:
                path = Path(str(raw))
                if not path.is_absolute():
                    path = ROOT / path
                if path.exists():
                    return path.resolve()

        raw_index = frame.get("index")
        try:
            index = int(raw_index) if raw_index is not None else None
        except Exception:
            index = None

        keyframe_id = _clean(frame.get("keyframe_id"))
        row = self.by_index.get(index) if index is not None else None
        if row is None:
            row = self.by_pair.get((_video_id(video_id), keyframe_id))

        if row:
            for key in ("keyframe_path", "path", "image_path"):
                raw = row.get(key)
                if raw:
                    path = Path(str(raw))
                    if not path.is_absolute():
                        path = ROOT / path
                    if path.exists():
                        return path.resolve()

        raise FileNotFoundError(
            f"VLM reranker cannot resolve image: "
            f"video={video_id}, keyframe={keyframe_id}, index={index}"
        )


def _pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        raise RuntimeError(
            "VLM reranker needs Pillow: python -m pip install pillow"
        ) from exc
    return Image, ImageDraw, ImageFont


def _fit(image, width: int, height: int):
    Image, _, _ = _pillow()
    image = image.convert("RGB")
    image.thumbnail((width, height))
    canvas = Image.new("RGB", (width, height), "black")
    canvas.paste(
        image,
        ((width - image.width) // 2, (height - image.height) // 2),
    )
    return canvas


def _make_sheet(
    candidate_id: str,
    result: dict[str, Any],
    events: list[dict[str, str]],
    resolver: _MetadataResolver,
    path: Path,
) -> None:
    Image, ImageDraw, ImageFont = _pillow()

    sequence = result.get("sequence") or []
    if len(sequence) != len(events):
        raise RuntimeError(
            f"{candidate_id}: DANTE sequence length {len(sequence)} "
            f"!= event count {len(events)}"
        )

    cell_w, cell_h = 320, 240
    header_h, footer_h, gap = 68, 36, 8
    width = gap + len(events) * (cell_w + gap)
    height = header_h + cell_h + footer_h

    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
        small = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    vid = _video_id(result.get("video_id"))
    dante = float(result.get("dante_score_mean", result.get("dante_score", 0.0)) or 0.0)
    draw.text(
        (10, 8),
        f"{candidate_id} | {vid} | DANTE={dante:.4f}",
        fill="black",
        font=font,
    )
    draw.text(
        (10, 36),
        "Ordered evidence: E1 -> E2 -> ...",
        fill="black",
        font=small,
    )

    for i, (event, frame) in enumerate(zip(events, sequence)):
        image_path = resolver.resolve(frame, vid)
        with Image.open(image_path) as image:
            fitted = _fit(image, cell_w, cell_h)

        x = gap + i * (cell_w + gap)
        y = header_h
        sheet.paste(fitted, (x, y))

        kid = _clean(frame.get("keyframe_id"))
        label = f"{event['id']} | KF {kid}"
        draw.text(
            (x + 4, header_h + cell_h + 7),
            label,
            fill="black",
            font=small,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88)



def _make_refine_sheet(
    candidate_id: str,
    result: dict[str, Any],
    events: list[dict[str, str]],
    resolver: _MetadataResolver,
    path: Path,
    frames_per_event: int,
    radius: int,
) -> None:
    """High-detail refine sheet: multiple nearby frames for each event."""
    Image, ImageDraw, ImageFont = _pillow()

    sequence = result.get("sequence") or []
    if len(sequence) != len(events):
        raise RuntimeError(
            f"{candidate_id}: DANTE sequence length {len(sequence)} "
            f"!= event count {len(events)}"
        )

    frames_per_event = max(1, int(frames_per_event))
    radius = max(1, int(radius))

    cell_w, cell_h = 280, 190
    left_w = 150
    header_h = 62
    footer_h = 30
    gap = 7

    width = left_w + gap + frames_per_event * (cell_w + gap)
    height = header_h + len(events) * (cell_h + footer_h + gap) + gap

    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 17)
        small = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    vid = _video_id(result.get("video_id"))
    dante = float(
        result.get(
            "dante_score_mean",
            result.get("dante_score", 0.0),
        )
        or 0.0
    )

    draw.text(
        (10, 8),
        f"{candidate_id} | {vid} | DANTE={dante:.4f}",
        fill="black",
        font=font,
    )
    draw.text(
        (10, 35),
        f"REFINE: {frames_per_event} nearby frames/event; radius={radius}",
        fill="black",
        font=small,
    )

    y = header_h

    for event, aligned_frame in zip(events, sequence):
        event_id = event["id"]
        draw.text((8, y + 8), event_id, fill="black", font=font)
        draw.text(
            (8, y + 34),
            "before / aligned / after",
            fill="black",
            font=small,
        )

        nearby = resolver.nearby(
            aligned_frame,
            vid,
            count=frames_per_event,
            radius=radius,
        )

        for j, (keyframe_id, image_path) in enumerate(
            nearby[:frames_per_event]
        ):
            with Image.open(image_path) as image:
                fitted = _fit(image, cell_w, cell_h)

            x = left_w + gap + j * (cell_w + gap)
            sheet.paste(fitted, (x, y))

            aligned_keyframe = _clean(aligned_frame.get("keyframe_id"))
            marker = " *ALIGNED*" if keyframe_id == aligned_keyframe else ""
            draw.text(
                (x + 4, y + cell_h + 5),
                f"{event_id} | KF {keyframe_id}{marker}",
                fill="black",
                font=small,
            )

        y += cell_h + footer_h + gap

    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except Exception:
        pass

    match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        try:
            value = json.loads(match.group(1))
            if isinstance(value, dict):
                return value
        except Exception:
            pass

    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            value = json.loads(text[start:end + 1])
            if isinstance(value, dict):
                return value
        except Exception:
            pass

    raise RuntimeError(f"VLM returned invalid JSON:\n{text}")


def _prompt(
    query: str,
    events: list[dict[str, str]],
    rows: list[dict[str, Any]],
    phase: str,
) -> str:
    event_lines = "\n".join(
        f"{event['id']}: {event['anchor']}" for event in events
    )
    candidate_lines = "\n".join(
        f"{row['candidate_id']}: video={row['result'].get('video_id')}, "
        f"DANTE_rank={row['dante_rank']}, "
        f"DANTE_score="
        f"{float(row['result'].get('dante_score_mean', row['result'].get('dante_score', 0.0)) or 0.0):.6f}"
        for row in rows
    )

    phase_text = (
        "Compare all candidates carefully."
        if phase == "coarse"
        else
        "This is the final high-detail comparison. Be strict about action/object "
        "correctness, attributes, actor/entity consistency, and support for ALL events."
    )

    return f"""
You are the final visual reranker for an ordered multi-event video retrieval system.

Original query:
{query}

Ordered events:
{event_lines}

Candidates:
{candidate_lines}

Each candidate image is a contact sheet whose panels are already ordered:
left = E1, then E2, and so on.

Judge only visible evidence.
- Score each panel against its corresponding event.
- Prefer a candidate matching ALL events over one matching only one event strongly.
- Preserve explicit objects, actions and attributes.
- Check actor/entity/scene consistency when relevant.
- Temporal order is already handled by DANTE, so do not reward order by itself.
- DANTE rank/score is only a weak prior.
- Penalize generic accidental matches.
- Do not invent details not visible.

{phase_text}

Return JSON ONLY:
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

Rules:
- Include every supplied candidate exactly once.
- Before returning, verify that every supplied candidate ID appears exactly once.
- Never omit, duplicate, rename, or invent candidate IDs.
- Scores are 0..100.
- Sort best to worst.
- Keep each reason under 30 words.
""".strip()



def _fallback_ranking(
    rows: list[dict[str, Any]],
    *,
    reason: str,
) -> list[dict[str, Any]]:
    """
    Deterministic fallback in original DANTE/input order.

    This guarantees that downstream code always receives every supplied
    candidate exactly once, even if the VLM response is missing IDs,
    duplicates IDs, contains unknown IDs, or is not valid JSON.
    """
    normalized: list[dict[str, Any]] = []
    for order, row in enumerate(rows, start=1):
        normalized.append(
            {
                "candidate_id": row["candidate_id"],
                "rank": order,
                "score": 0.0,
                "event_scores": [],
                "reason": reason,
            }
        )
    return normalized



def _call(
    client,
    model: str,
    query: str,
    events: list[dict[str, str]],
    rows: list[dict[str, Any]],
    detail: str,
    phase: str,
    reasoning_effort: str = "low",
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {"type": "input_text", "text": _prompt(query, events, rows, phase)}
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
                "image_url": _data_url(row["sheet_path"]),
                "detail": detail,
            }
        )

    expected_ids = [row["candidate_id"] for row in rows]
    ranking_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "ranking": {
                "type": "array",
                "minItems": len(rows),
                "maxItems": len(rows),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidate_id": {"type": "string", "enum": expected_ids},
                        "score": {"type": "number", "minimum": 0, "maximum": 100},
                        "event_scores": {
                            "type": "array",
                            "minItems": len(events),
                            "maxItems": len(events),
                            "items": {"type": "number", "minimum": 0, "maximum": 100},
                        },
                        "reason": {"type": "string", "maxLength": 240},
                    },
                    "required": ["candidate_id", "score", "event_scores", "reason"],
                },
            },
        },
        "required": ["ranking"],
    }

    # API/network/model failures must not kill the whole TRAKE query.
    try:
        response = client.responses.create(
            model=model,
            reasoning={"effort": reasoning_effort},
            input=[{"role": "user", "content": content}],
            text={
                "format": {
                    "type": "json_schema",
                    "name": f"trake_{phase}_ranking",
                    "strict": True,
                    "schema": ranking_schema,
                },
                "verbosity": "low",
            },
            store=False,
        )
    except Exception as exc:
        print(
            f"[VLM] WARNING: {phase} API call failed: {exc}; "
            f"fallback to DANTE/input order"
        )
        return _fallback_ranking(
            rows,
            reason=f"{phase} VLM call failed; fallback to DANTE/input order",
        )

    text = getattr(response, "output_text", "") or ""
    if not text:
        parts: list[str] = []
        for item in getattr(response, "output", []) or []:
            for piece in getattr(item, "content", []) or []:
                value = getattr(piece, "text", None)
                if value:
                    parts.append(value)
        text = "\n".join(parts)

    # Invalid JSON / missing ranking should degrade gracefully.
    try:
        parsed = _parse_json(text)
        ranking = parsed.get("ranking")
        if not isinstance(ranking, list):
            raise RuntimeError("VLM output has no ranking list")
    except Exception as exc:
        print(
            f"[VLM] WARNING: {phase} response parse failed: {exc}; "
            f"fallback to DANTE/input order"
        )
        return _fallback_ranking(
            rows,
            reason=f"{phase} VLM response invalid; fallback to DANTE/input order",
        )

    expected_order = [row["candidate_id"] for row in rows]
    expected = set(expected_order)

    # Normalize only valid, known, unique IDs returned by the model.
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    unknown_ids: list[str] = []
    duplicate_ids: list[str] = []

    for item in ranking:
        if not isinstance(item, dict):
            continue

        cid = _clean(item.get("candidate_id"))
        if cid not in expected:
            if cid:
                unknown_ids.append(cid)
            continue
        if cid in seen:
            duplicate_ids.append(cid)
            continue

        seen.add(cid)

        try:
            score = float(item.get("score", 0.0))
        except Exception:
            score = 0.0

        event_scores: list[float] = []
        for value in item.get("event_scores") or []:
            try:
                event_scores.append(float(value))
            except Exception:
                event_scores.append(0.0)

        normalized.append(
            {
                "candidate_id": cid,
                "rank": len(normalized) + 1,
                "score": max(0.0, min(100.0, score)),
                "event_scores": [
                    max(0.0, min(100.0, value))
                    for value in event_scores
                ],
                "reason": _clean(item.get("reason")),
            }
        )

    # Append any omitted IDs in original DANTE/input order.
    missing = [cid for cid in expected_order if cid not in seen]

    if missing or duplicate_ids or unknown_ids:
        print(
            f"[VLM] WARNING: {phase} candidate list repaired "
            f"| missing={missing or 'none'} "
            f"| duplicate={duplicate_ids or 'none'} "
            f"| unknown={unknown_ids or 'none'}"
        )

    for cid in missing:
        normalized.append(
            {
                "candidate_id": cid,
                "rank": len(normalized) + 1,
                "score": 0.0,
                "event_scores": [],
                "reason": (
                    f"{phase} VLM omitted candidate; "
                    f"fallback to DANTE/input order"
                ),
            }
        )

    # If the model returned no usable candidate at all, use a clean fallback.
    if not normalized:
        return _fallback_ranking(
            rows,
            reason=f"{phase} VLM returned no usable candidates; fallback to DANTE/input order",
        )

    # Re-number after repair so downstream sort keys are always contiguous.
    for order, item in enumerate(normalized, start=1):
        item["rank"] = order

    return normalized


def rerank_dante_results(
    *,
    query: str,
    decomposition: Any,
    results: list[dict[str, Any]],
    config: Any,
    metadata: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Rerank the first config.vlm_top_k DANTE results and preserve the remaining tail.
    Returns (new_results, metadata).
    """
    if not results:
        return results, {"enabled": True, "skipped": "no_results"}

    started = time.perf_counter()

    model = str(getattr(config, "vlm_model", "gpt-5.6-sol"))
    coarse_reasoning = str(getattr(config, "vlm_reasoning_coarse", "low") or "low").strip().lower()
    refine_reasoning = str(getattr(config, "vlm_reasoning_refine", "medium") or "medium").strip().lower()
    top_k = max(1, int(getattr(config, "vlm_top_k", 20)))
    refine_top = max(1, int(getattr(config, "vlm_refine_top", 5)))
    refine_frames_per_event = max(
        1,
        int(getattr(config, "vlm_refine_frames_per_event", 3)),
    )
    refine_frame_radius = max(
        1,
        int(getattr(config, "vlm_refine_frame_radius", 4)),
    )
    refine_dante_top = max(
        0,
        int(getattr(config, "vlm_refine_dante_top", 5)),
    )
    refine_pool_max = max(
        refine_top,
        int(getattr(config, "vlm_refine_pool_max", 8)),
    )
    top_k = min(top_k, len(results))
    refine_top = min(refine_top, top_k)

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "TRAKE VLM reranker is ON but OPENAI_API_KEY is not set"
        )

    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK missing: python -m pip install -U openai"
        ) from exc

    events = _extract_events(decomposition)
    resolver = _MetadataResolver(metadata=metadata)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = OUT_DIR / stamp
    sheet_dir = run_dir / "sheets"

    rows: list[dict[str, Any]] = []
    for rank, result in enumerate(results[:top_k], start=1):
        cid = f"C{rank:02d}"
        vid = _video_id(result.get("video_id"))
        sheet_path = sheet_dir / f"{cid}_{vid}.jpg"
        _make_sheet(cid, result, events, resolver, sheet_path)
        rows.append(
            {
                "candidate_id": cid,
                "dante_rank": rank,
                "result": result,
                "sheet_path": sheet_path,
            }
        )

    client = OpenAI()

    print(
        f"\n[VLM] coarse rerank Top-{top_k} "
        f"| refine Top-{refine_top} | model={model} "
        f"| reasoning={coarse_reasoning}/{refine_reasoning} "
        f"| reranker={VLM_RERANKER_VERSION}"
    )
    try:
        coarse = _call(
            client, model, query, events, rows, detail="low", phase="coarse",
            reasoning_effort=coarse_reasoning,
        )
    except Exception as exc:
        print(
            f"[VLM] WARNING: coarse rerank failed unexpectedly: {exc}; "
            f"fallback to DANTE/input order"
        )
        coarse = _fallback_ranking(
            rows,
            reason="coarse VLM unexpected failure; fallback to DANTE/input order",
        )

    coarse_by_id = {item["candidate_id"]: item for item in coarse}
    coarse_rows = sorted(
        rows,
        key=lambda row: coarse_by_id[row["candidate_id"]]["rank"],
    )

    refined_by_id: dict[str, dict[str, Any]] = {}
    if refine_top > 1:
        # TRAKE_VLM_MULTIFRAME_REFINE_V1
        refine_rows: list[dict[str, Any]] = []

        print(
            f"[VLM] multi-frame refine evidence: "
            f"{refine_frames_per_event} frame(s)/event, "
            f"radius={refine_frame_radius}"
        )

        # TRAKE_VLM_REFINE_UNION_V1
        __dante_top_video_ids = {
            _video_id(item.get("video_id"))
            for item in results[:refine_dante_top]
        }

        __refine_pool: list[dict[str, Any]] = []
        __seen_refine_videos: set[str] = set()

        def __add_refine_row(row: dict[str, Any]) -> None:
            if len(__refine_pool) >= refine_pool_max:
                return
            vid = _video_id(row["result"].get("video_id"))
            if not vid or vid in __seen_refine_videos:
                return
            __seen_refine_videos.add(vid)
            __refine_pool.append(row)

        for __row in coarse_rows[:refine_top]:
            __add_refine_row(__row)

        for __row in coarse_rows:
            if len(__refine_pool) >= refine_pool_max:
                break
            __vid = _video_id(__row["result"].get("video_id"))
            if __vid in __dante_top_video_ids:
                __add_refine_row(__row)

        print(
            f"[VLM] refine union pool: {len(__refine_pool)} candidate(s) "
            f"| coarse_top={refine_top} "
            f"| dante_top={refine_dante_top} "
            f"| cap={refine_pool_max}"
        )

        for coarse_row in __refine_pool:
            refine_row = dict(coarse_row)
            cid = refine_row["candidate_id"]
            vid = _video_id(refine_row["result"].get("video_id"))
            refine_sheet = sheet_dir / f"{cid}_{vid}_refine.jpg"

            try:
                _make_refine_sheet(
                    cid,
                    refine_row["result"],
                    events,
                    resolver,
                    refine_sheet,
                    refine_frames_per_event,
                    refine_frame_radius,
                )
                refine_row["sheet_path"] = refine_sheet
            except Exception as exc:
                print(
                    f"[VLM] WARNING: multi-frame sheet failed for "
                    f"{cid}/{vid}: {exc}; using coarse sheet"
                )

            refine_rows.append(refine_row)

        try:
            refined = _call(
                client,
                model,
                query,
                events,
                refine_rows,
                detail="high",
                phase="refine",
                reasoning_effort=refine_reasoning,
            )
        except Exception as exc:
            print(
                f"[VLM] WARNING: refine rerank failed unexpectedly: {exc}; "
                f"fallback to refine input order"
            )
            refined = _fallback_ranking(
                refine_rows,
                reason="refine VLM unexpected failure; fallback to input order",
            )

        refined_by_id = {item["candidate_id"]: item for item in refined}
        final_top = sorted(
            refine_rows,
            key=lambda row: refined_by_id[row["candidate_id"]]["rank"],
        )

        # Keep every candidate exactly once. Refine-union may contain a
        # DANTE-protected candidate that originally sat below coarse Top-N.
        __refined_ids = {
            row["candidate_id"]
            for row in final_top
        }
        final_rows = final_top + [
            row
            for row in coarse_rows
            if row["candidate_id"] not in __refined_ids
        ]
    else:
        final_rows = coarse_rows

    reranked: list[dict[str, Any]] = []
    for final_rank, row in enumerate(final_rows, start=1):
        cid = row["candidate_id"]
        base = dict(row["result"])
        coarse_info = coarse_by_id[cid]
        chosen = refined_by_id.get(cid) or coarse_info

        base.update(
            {
                "dante_rank_before_vlm": row["dante_rank"],
                "vlm_rank": final_rank,
                "vlm_score": chosen["score"],
                "vlm_event_scores": chosen["event_scores"],
                "vlm_reason": chosen["reason"],
                "vlm_phase": "refine" if cid in refined_by_id else "coarse",
                "vlm_coarse_rank": coarse_info["rank"],
                "vlm_coarse_score": coarse_info["score"],
            }
        )
        reranked.append(base)

    # Preserve candidates outside VLM Top-K in original DANTE order.
    tail = [dict(item) for item in results[top_k:]]
    for offset, item in enumerate(tail, start=top_k + 1):
        item.setdefault("dante_rank_before_vlm", offset)
        item.setdefault("vlm_rank", offset)
        item.setdefault("vlm_phase", "not_reranked")

    elapsed = time.perf_counter() - started

    print("[VLM] final Top-5:")
    for rank, item in enumerate(reranked[:5], start=1):
        print(
            f"  {rank:02d}. {item.get('video_id')} "
            f"| VLM={float(item.get('vlm_score', 0.0)):.1f} "
            f"| before=#{item.get('dante_rank_before_vlm')}"
        )

    return reranked + tail, {
        "enabled": True,
        "model": model,
        "reasoning_coarse": coarse_reasoning,
        "reasoning_refine": refine_reasoning,
        "reranker_version": VLM_RERANKER_VERSION,
        "top_k": top_k,
        "refine_top": refine_top,
        "refine_frames_per_event": refine_frames_per_event,
        "refine_frame_radius": refine_frame_radius,
        "refine_dante_top": refine_dante_top,
        "refine_pool_max": refine_pool_max,
        "elapsed_seconds": elapsed,
        "debug_dir": str(run_dir),
    }
