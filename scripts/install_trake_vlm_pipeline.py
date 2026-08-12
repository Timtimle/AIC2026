#!/usr/bin/env python
"""
Install VLM reranking directly into the AIC2026 TRAKE pipeline.

Run from repo root:
    python scripts/install_trake_vlm_pipeline.py

Dry run / inspect:
    python scripts/install_trake_vlm_pipeline.py --dry-run

Restore:
    python scripts/install_trake_vlm_pipeline.py --restore

Safety:
- backs up config.py and pipeline.py
- installs src/tasks/trake/vlm_reranker.py
- syntax-checks all touched Python files
- only patches a TRAKE return payload if it can uniquely identify
  BOTH "decomposition" and "results"
- rolls back automatically on failure
"""

from __future__ import annotations

import argparse
import ast
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRAKE = ROOT / "src" / "tasks" / "trake"
CONFIG = TRAKE / "config.py"
PIPELINE = TRAKE / "pipeline.py"
VLM = TRAKE / "vlm_reranker.py"

CONFIG_BAK = CONFIG.with_suffix(CONFIG.suffix + ".pre_vlm.bak")
PIPELINE_BAK = PIPELINE.with_suffix(PIPELINE.suffix + ".pre_vlm.bak")
VLM_BAK = VLM.with_suffix(VLM.suffix + ".pre_vlm.bak")

CONFIG_MARKER = "TRAKE_VLM_CONFIG"
PIPELINE_MARKER = "TRAKE_VLM_PIPELINE"

VLM_MODULE = 'from __future__ import annotations\n\nimport base64\nimport json\nimport mimetypes\nimport os\nimport re\nimport time\nfrom dataclasses import asdict, is_dataclass\nfrom datetime import datetime\nfrom pathlib import Path\nfrom typing import Any\n\nROOT = Path(__file__).resolve().parents[3]\nOUT_DIR = ROOT / "outputs" / "vlm_rerank_runtime"\nMETA_PATH = ROOT / "data" / "index_siglip2" / "metadata.jsonl"\n\n\ndef _clean(value: Any) -> str:\n    return " ".join(str(value or "").strip().split())\n\n\ndef _plain(value: Any) -> Any:\n    if is_dataclass(value):\n        return {k: _plain(v) for k, v in asdict(value).items()}\n    if isinstance(value, dict):\n        return {str(k): _plain(v) for k, v in value.items()}\n    if isinstance(value, (list, tuple)):\n        return [_plain(v) for v in value]\n    if hasattr(value, "model_dump"):\n        try:\n            return _plain(value.model_dump())\n        except Exception:\n            pass\n    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes)):\n        try:\n            return {\n                str(k): _plain(v)\n                for k, v in vars(value).items()\n                if not str(k).startswith("_")\n            }\n        except Exception:\n            pass\n    return value\n\n\ndef _video_id(value: Any) -> str:\n    text = _clean(value)\n    return text[:-4] if text.lower().endswith(".mp4") else text\n\n\ndef _extract_events(decomposition: Any) -> list[dict[str, str]]:\n    raw = _plain(decomposition)\n    if isinstance(raw, dict):\n        events = raw.get("events") or raw.get("event_list") or raw.get("steps") or []\n    elif isinstance(raw, list):\n        events = raw\n    else:\n        events = []\n\n    out: list[dict[str, str]] = []\n    for i, event in enumerate(events, start=1):\n        event = _plain(event)\n        if isinstance(event, str):\n            event = {"anchor": event}\n        if not isinstance(event, dict):\n            continue\n\n        event_id = _clean(event.get("id") or event.get("event_id") or f"E{i}")\n        anchor = _clean(\n            event.get("anchor")\n            or event.get("text")\n            or event.get("description")\n            or event.get("event_text")\n            or event.get("query")\n            or event.get("retrieval_text")\n        )\n        if anchor:\n            out.append({"id": event_id or f"E{i}", "anchor": anchor})\n\n    if not out:\n        raise RuntimeError("VLM reranker: decomposition has no usable events")\n    return out\n\n\nclass _MetadataResolver:\n    def __init__(self) -> None:\n        self.by_index: dict[int, dict[str, Any]] = {}\n        self.by_pair: dict[tuple[str, str], dict[str, Any]] = {}\n\n        if not META_PATH.exists():\n            raise FileNotFoundError(f"SigLIP metadata not found: {META_PATH}")\n\n        with META_PATH.open("r", encoding="utf-8") as f:\n            for fallback_index, line in enumerate(f):\n                line = line.strip()\n                if not line:\n                    continue\n                row = json.loads(line)\n                if not isinstance(row, dict):\n                    continue\n\n                raw_index = row.get("index", fallback_index)\n                try:\n                    index = int(raw_index)\n                except Exception:\n                    index = fallback_index\n\n                self.by_index[index] = row\n\n                vid = _video_id(row.get("video_id"))\n                kid = _clean(row.get("keyframe_id"))\n                if vid and kid:\n                    self.by_pair[(vid, kid)] = row\n\n    def resolve(self, frame: dict[str, Any], video_id: str) -> Path:\n        for key in ("keyframe_path", "path", "image_path"):\n            raw = frame.get(key)\n            if raw:\n                path = Path(str(raw))\n                if not path.is_absolute():\n                    path = ROOT / path\n                if path.exists():\n                    return path.resolve()\n\n        raw_index = frame.get("index")\n        try:\n            index = int(raw_index) if raw_index is not None else None\n        except Exception:\n            index = None\n\n        keyframe_id = _clean(frame.get("keyframe_id"))\n        row = self.by_index.get(index) if index is not None else None\n        if row is None:\n            row = self.by_pair.get((_video_id(video_id), keyframe_id))\n\n        if row:\n            for key in ("keyframe_path", "path", "image_path"):\n                raw = row.get(key)\n                if raw:\n                    path = Path(str(raw))\n                    if not path.is_absolute():\n                        path = ROOT / path\n                    if path.exists():\n                        return path.resolve()\n\n        raise FileNotFoundError(\n            f"VLM reranker cannot resolve image: "\n            f"video={video_id}, keyframe={keyframe_id}, index={index}"\n        )\n\n\ndef _pillow():\n    try:\n        from PIL import Image, ImageDraw, ImageFont\n    except Exception as exc:\n        raise RuntimeError(\n            "VLM reranker needs Pillow: python -m pip install pillow"\n        ) from exc\n    return Image, ImageDraw, ImageFont\n\n\ndef _fit(image, width: int, height: int):\n    Image, _, _ = _pillow()\n    image = image.convert("RGB")\n    image.thumbnail((width, height))\n    canvas = Image.new("RGB", (width, height), "black")\n    canvas.paste(\n        image,\n        ((width - image.width) // 2, (height - image.height) // 2),\n    )\n    return canvas\n\n\ndef _make_sheet(\n    candidate_id: str,\n    result: dict[str, Any],\n    events: list[dict[str, str]],\n    resolver: _MetadataResolver,\n    path: Path,\n) -> None:\n    Image, ImageDraw, ImageFont = _pillow()\n\n    sequence = result.get("sequence") or []\n    if len(sequence) != len(events):\n        raise RuntimeError(\n            f"{candidate_id}: DANTE sequence length {len(sequence)} "\n            f"!= event count {len(events)}"\n        )\n\n    cell_w, cell_h = 320, 240\n    header_h, footer_h, gap = 68, 36, 8\n    width = gap + len(events) * (cell_w + gap)\n    height = header_h + cell_h + footer_h\n\n    sheet = Image.new("RGB", (width, height), "white")\n    draw = ImageDraw.Draw(sheet)\n    try:\n        font = ImageFont.truetype("arial.ttf", 17)\n        small = ImageFont.truetype("arial.ttf", 13)\n    except Exception:\n        font = ImageFont.load_default()\n        small = ImageFont.load_default()\n\n    vid = _video_id(result.get("video_id"))\n    dante = float(result.get("dante_score_mean", result.get("dante_score", 0.0)) or 0.0)\n    draw.text(\n        (10, 8),\n        f"{candidate_id} | {vid} | DANTE={dante:.4f}",\n        fill="black",\n        font=font,\n    )\n    draw.text(\n        (10, 36),\n        "Ordered evidence: E1 -> E2 -> ...",\n        fill="black",\n        font=small,\n    )\n\n    for i, (event, frame) in enumerate(zip(events, sequence)):\n        image_path = resolver.resolve(frame, vid)\n        with Image.open(image_path) as image:\n            fitted = _fit(image, cell_w, cell_h)\n\n        x = gap + i * (cell_w + gap)\n        y = header_h\n        sheet.paste(fitted, (x, y))\n\n        kid = _clean(frame.get("keyframe_id"))\n        label = f"{event[\'id\']} | KF {kid}"\n        draw.text(\n            (x + 4, header_h + cell_h + 7),\n            label,\n            fill="black",\n            font=small,\n        )\n\n    path.parent.mkdir(parents=True, exist_ok=True)\n    sheet.save(path, quality=88)\n\n\ndef _data_url(path: Path) -> str:\n    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"\n    encoded = base64.b64encode(path.read_bytes()).decode("ascii")\n    return f"data:{mime};base64,{encoded}"\n\n\ndef _parse_json(text: str) -> dict[str, Any]:\n    text = text.strip()\n    try:\n        value = json.loads(text)\n        if isinstance(value, dict):\n            return value\n    except Exception:\n        pass\n\n    match = re.search(\n        r"```(?:json)?\\s*(\\{.*?\\})\\s*```",\n        text,\n        flags=re.IGNORECASE | re.DOTALL,\n    )\n    if match:\n        try:\n            value = json.loads(match.group(1))\n            if isinstance(value, dict):\n                return value\n        except Exception:\n            pass\n\n    start, end = text.find("{"), text.rfind("}")\n    if 0 <= start < end:\n        value = json.loads(text[start:end + 1])\n        if isinstance(value, dict):\n            return value\n\n    raise RuntimeError(f"VLM returned invalid JSON:\\n{text}")\n\n\ndef _prompt(\n    query: str,\n    events: list[dict[str, str]],\n    rows: list[dict[str, Any]],\n    phase: str,\n) -> str:\n    event_lines = "\\n".join(\n        f"{event[\'id\']}: {event[\'anchor\']}" for event in events\n    )\n    candidate_lines = "\\n".join(\n        f"{row[\'candidate_id\']}: video={row[\'result\'].get(\'video_id\')}, "\n        f"DANTE_rank={row[\'dante_rank\']}, "\n        f"DANTE_score="\n        f"{float(row[\'result\'].get(\'dante_score_mean\', row[\'result\'].get(\'dante_score\', 0.0)) or 0.0):.6f}"\n        for row in rows\n    )\n\n    phase_text = (\n        "Compare all candidates carefully."\n        if phase == "coarse"\n        else\n        "This is the final high-detail comparison. Be strict about action/object "\n        "correctness, attributes, actor/entity consistency, and support for ALL events."\n    )\n\n    return f"""\nYou are the final visual reranker for an ordered multi-event video retrieval system.\n\nOriginal query:\n{query}\n\nOrdered events:\n{event_lines}\n\nCandidates:\n{candidate_lines}\n\nEach candidate image is a contact sheet whose panels are already ordered:\nleft = E1, then E2, and so on.\n\nJudge only visible evidence.\n- Score each panel against its corresponding event.\n- Prefer a candidate matching ALL events over one matching only one event strongly.\n- Preserve explicit objects, actions and attributes.\n- Check actor/entity/scene consistency when relevant.\n- Temporal order is already handled by DANTE, so do not reward order by itself.\n- DANTE rank/score is only a weak prior.\n- Penalize generic accidental matches.\n- Do not invent details not visible.\n\n{phase_text}\n\nReturn JSON ONLY:\n{{\n  "ranking": [\n    {{\n      "candidate_id": "C01",\n      "score": 0.0,\n      "event_scores": [0.0, 0.0, 0.0],\n      "reason": "short visual reason"\n    }}\n  ]\n}}\n\nRules:\n- Include every supplied candidate exactly once.\n- Scores are 0..100.\n- Sort best to worst.\n- Keep each reason under 30 words.\n""".strip()\n\n\ndef _call(\n    client,\n    model: str,\n    query: str,\n    events: list[dict[str, str]],\n    rows: list[dict[str, Any]],\n    detail: str,\n    phase: str,\n) -> list[dict[str, Any]]:\n    content: list[dict[str, Any]] = [\n        {"type": "input_text", "text": _prompt(query, events, rows, phase)}\n    ]\n\n    for row in rows:\n        content.append(\n            {\n                "type": "input_text",\n                "text": (\n                    f"Candidate {row[\'candidate_id\']} "\n                    f"({row[\'result\'].get(\'video_id\')}):"\n                ),\n            }\n        )\n        content.append(\n            {\n                "type": "input_image",\n                "image_url": _data_url(row["sheet_path"]),\n                "detail": detail,\n            }\n        )\n\n    response = client.responses.create(\n        model=model,\n        input=[{"role": "user", "content": content}],\n    )\n    text = getattr(response, "output_text", "") or ""\n    if not text:\n        parts: list[str] = []\n        for item in getattr(response, "output", []) or []:\n            for piece in getattr(item, "content", []) or []:\n                value = getattr(piece, "text", None)\n                if value:\n                    parts.append(value)\n        text = "\\n".join(parts)\n\n    parsed = _parse_json(text)\n    ranking = parsed.get("ranking")\n    if not isinstance(ranking, list):\n        raise RuntimeError("VLM output has no ranking list")\n\n    expected = {row["candidate_id"] for row in rows}\n    got = {\n        _clean(item.get("candidate_id"))\n        for item in ranking\n        if isinstance(item, dict)\n    }\n    if expected != got:\n        raise RuntimeError(\n            f"VLM candidate mismatch: expected={sorted(expected)}, got={sorted(got)}"\n        )\n\n    normalized: list[dict[str, Any]] = []\n    for order, item in enumerate(ranking, start=1):\n        cid = _clean(item.get("candidate_id"))\n        try:\n            score = float(item.get("score", 0.0))\n        except Exception:\n            score = 0.0\n\n        event_scores: list[float] = []\n        for value in item.get("event_scores") or []:\n            try:\n                event_scores.append(float(value))\n            except Exception:\n                event_scores.append(0.0)\n\n        normalized.append(\n            {\n                "candidate_id": cid,\n                "rank": order,\n                "score": max(0.0, min(100.0, score)),\n                "event_scores": [\n                    max(0.0, min(100.0, value))\n                    for value in event_scores\n                ],\n                "reason": _clean(item.get("reason")),\n            }\n        )\n    return normalized\n\n\ndef rerank_dante_results(\n    *,\n    query: str,\n    decomposition: Any,\n    results: list[dict[str, Any]],\n    config: Any,\n) -> tuple[list[dict[str, Any]], dict[str, Any]]:\n    """\n    Rerank the first config.vlm_top_k DANTE results and preserve the remaining tail.\n    Returns (new_results, metadata).\n    """\n    if not results:\n        return results, {"enabled": True, "skipped": "no_results"}\n\n    started = time.perf_counter()\n\n    model = str(getattr(config, "vlm_model", "gpt-4.1"))\n    top_k = max(1, int(getattr(config, "vlm_top_k", 20)))\n    refine_top = max(1, int(getattr(config, "vlm_refine_top", 5)))\n    top_k = min(top_k, len(results))\n    refine_top = min(refine_top, top_k)\n\n    if not os.getenv("OPENAI_API_KEY"):\n        raise RuntimeError(\n            "TRAKE VLM reranker is ON but OPENAI_API_KEY is not set"\n        )\n\n    try:\n        from openai import OpenAI\n    except Exception as exc:\n        raise RuntimeError(\n            "OpenAI SDK missing: python -m pip install -U openai"\n        ) from exc\n\n    events = _extract_events(decomposition)\n    resolver = _MetadataResolver()\n\n    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")\n    run_dir = OUT_DIR / stamp\n    sheet_dir = run_dir / "sheets"\n\n    rows: list[dict[str, Any]] = []\n    for rank, result in enumerate(results[:top_k], start=1):\n        cid = f"C{rank:02d}"\n        vid = _video_id(result.get("video_id"))\n        sheet_path = sheet_dir / f"{cid}_{vid}.jpg"\n        _make_sheet(cid, result, events, resolver, sheet_path)\n        rows.append(\n            {\n                "candidate_id": cid,\n                "dante_rank": rank,\n                "result": result,\n                "sheet_path": sheet_path,\n            }\n        )\n\n    client = OpenAI()\n\n    print(\n        f"\\n[VLM] coarse rerank Top-{top_k} "\n        f"| refine Top-{refine_top} | model={model}"\n    )\n    coarse = _call(\n        client, model, query, events, rows, detail="low", phase="coarse"\n    )\n    coarse_by_id = {item["candidate_id"]: item for item in coarse}\n    coarse_rows = sorted(\n        rows,\n        key=lambda row: coarse_by_id[row["candidate_id"]]["rank"],\n    )\n\n    refined_by_id: dict[str, dict[str, Any]] = {}\n    if refine_top > 1:\n        refine_rows = coarse_rows[:refine_top]\n        refined = _call(\n            client,\n            model,\n            query,\n            events,\n            refine_rows,\n            detail="high",\n            phase="refine",\n        )\n        refined_by_id = {item["candidate_id"]: item for item in refined}\n        final_top = sorted(\n            refine_rows,\n            key=lambda row: refined_by_id[row["candidate_id"]]["rank"],\n        )\n        final_rows = final_top + coarse_rows[refine_top:]\n    else:\n        final_rows = coarse_rows\n\n    reranked: list[dict[str, Any]] = []\n    for final_rank, row in enumerate(final_rows, start=1):\n        cid = row["candidate_id"]\n        base = dict(row["result"])\n        coarse_info = coarse_by_id[cid]\n        chosen = refined_by_id.get(cid) or coarse_info\n\n        base.update(\n            {\n                "dante_rank_before_vlm": row["dante_rank"],\n                "vlm_rank": final_rank,\n                "vlm_score": chosen["score"],\n                "vlm_event_scores": chosen["event_scores"],\n                "vlm_reason": chosen["reason"],\n                "vlm_phase": "refine" if cid in refined_by_id else "coarse",\n                "vlm_coarse_rank": coarse_info["rank"],\n                "vlm_coarse_score": coarse_info["score"],\n            }\n        )\n        reranked.append(base)\n\n    # Preserve candidates outside VLM Top-K in original DANTE order.\n    tail = [dict(item) for item in results[top_k:]]\n    for offset, item in enumerate(tail, start=top_k + 1):\n        item.setdefault("dante_rank_before_vlm", offset)\n        item.setdefault("vlm_rank", offset)\n        item.setdefault("vlm_phase", "not_reranked")\n\n    elapsed = time.perf_counter() - started\n\n    print("[VLM] final Top-5:")\n    for rank, item in enumerate(reranked[:5], start=1):\n        print(\n            f"  {rank:02d}. {item.get(\'video_id\')} "\n            f"| VLM={float(item.get(\'vlm_score\', 0.0)):.1f} "\n            f"| before=#{item.get(\'dante_rank_before_vlm\')}"\n        )\n\n    return reranked + tail, {\n        "enabled": True,\n        "model": model,\n        "top_k": top_k,\n        "refine_top": refine_top,\n        "elapsed_seconds": elapsed,\n        "debug_dir": str(run_dir),\n    }\n'


def check(path: Path) -> None:
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def backup(path: Path, backup: Path) -> None:
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)


def restore() -> None:
    if CONFIG_BAK.exists():
        shutil.copy2(CONFIG_BAK, CONFIG)
        check(CONFIG)
        print("Restored:", CONFIG)
    if PIPELINE_BAK.exists():
        shutil.copy2(PIPELINE_BAK, PIPELINE)
        check(PIPELINE)
        print("Restored:", PIPELINE)

    if VLM_BAK.exists():
        shutil.copy2(VLM_BAK, VLM)
        check(VLM)
        print("Restored:", VLM)
    elif VLM.exists():
        VLM.unlink()
        print("Removed :", VLM)

    print("RESTORE PASS")


def patch_config(source: str) -> str:
    if CONFIG_MARKER in source:
        return source

    tree = ast.parse(source)
    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TrakeConfig"
    ]
    if len(classes) != 1:
        raise RuntimeError(
            f"Expected exactly one TrakeConfig class, found {len(classes)}"
        )

    cls = classes[0]
    insert_after = cls.lineno

    if cls.body:
        first = cls.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            insert_after = first.end_lineno or first.lineno

    lines = source.splitlines()
    block = [
        "",
        f"    # {CONFIG_MARKER}",
        "    use_vlm_reranker: bool = True",
        '    vlm_model: str = "gpt-4.1"',
        "    vlm_top_k: int = 20",
        "    vlm_refine_top: int = 5",
    ]
    lines[insert_after:insert_after] = block
    return "\n".join(lines) + ("\n" if source.endswith("\n") else "")


def dict_keys(node: ast.Dict) -> set[str]:
    out: set[str] = set()
    for key in node.keys:
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            out.add(key.value)
    return out


def dict_value(node: ast.Dict, key_name: str) -> ast.AST | None:
    for key, value in zip(node.keys, node.values):
        if (
            isinstance(key, ast.Constant)
            and key.value == key_name
        ):
            return value
    return None


def find_pipeline_target(tree: ast.AST, source: str) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        args = [arg.arg for arg in fn.args.args if arg.arg not in ("self", "cls")]
        query_name = next(
            (
                name for name in args
                if name in (
                    "query",
                    "query_original",
                    "text",
                    "prompt",
                    "description",
                )
            ),
            args[0] if args else None,
        )
        if not query_name:
            continue

        assignments: dict[str, ast.Dict] = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments[target.id] = node.value

        for node in ast.walk(fn):
            if not isinstance(node, ast.Return):
                continue

            payload_dict = None
            payload_name = None

            if isinstance(node.value, ast.Dict):
                payload_dict = node.value
            elif isinstance(node.value, ast.Name):
                payload_name = node.value.id
                payload_dict = assignments.get(payload_name)

            if payload_dict is None:
                continue

            keys = dict_keys(payload_dict)
            if not {"decomposition", "results"}.issubset(keys):
                continue

            result_node = dict_value(payload_dict, "results")
            decomp_node = dict_value(payload_dict, "decomposition")
            if result_node is None or decomp_node is None:
                continue

            result_expr = ast.get_source_segment(source, result_node)
            decomp_expr = ast.get_source_segment(source, decomp_node)
            if not result_expr or not decomp_expr:
                continue

            candidates.append(
                {
                    "fn": fn,
                    "return": node,
                    "payload_dict": payload_dict,
                    "payload_name": payload_name,
                    "query_name": query_name,
                    "result_node": result_node,
                    "result_expr": result_expr,
                    "decomp_expr": decomp_expr,
                }
            )

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely identify TRAKE final payload in pipeline.py. "
            f"Found {len(candidates)} candidate return payload(s)."
        )

    return candidates[0]


def replace_span(
    source: str,
    node: ast.AST,
    replacement: str,
) -> str:
    lines = source.splitlines(keepends=True)
    starts = []
    total = 0
    for line in lines:
        starts.append(total)
        total += len(line)

    start = starts[node.lineno - 1] + node.col_offset
    end = starts[(node.end_lineno or node.lineno) - 1] + (node.end_col_offset or 0)
    return source[:start] + replacement + source[end:]


def patch_pipeline(source: str) -> str:
    if PIPELINE_MARKER in source:
        return source

    tree = ast.parse(source)
    target = find_pipeline_target(tree, source)

    ret = target["return"]
    fn = target["fn"]
    payload_name = target["payload_name"]
    query_name = target["query_name"]
    result_expr = target["result_expr"]
    decomp_expr = target["decomp_expr"]

    lines = source.splitlines()
    ret_line_index = ret.lineno - 1
    ret_line = lines[ret_line_index]
    indent = ret_line[: len(ret_line) - len(ret_line.lstrip())]

    config_expr = "self.config" if "self" in [a.arg for a in fn.args.args] else "config"

    if payload_name:
        block = [
            f"{indent}# {PIPELINE_MARKER}",
            f"{indent}if getattr({config_expr}, 'use_vlm_reranker', False):",
            f"{indent}    from .vlm_reranker import rerank_dante_results",
            f"{indent}    __vlm_results, __vlm_meta = rerank_dante_results(",
            f"{indent}        query={query_name},",
            f"{indent}        decomposition={decomp_expr},",
            f"{indent}        results={result_expr},",
            f"{indent}        config={config_expr},",
            f"{indent}    )",
            f"{indent}    {payload_name}['results_before_vlm'] = list({result_expr})",
            f"{indent}    {payload_name}['results'] = __vlm_results",
            f"{indent}    {payload_name}['vlm_rerank'] = __vlm_meta",
            "",
        ]
        lines[ret_line_index:ret_line_index] = block
        return "\n".join(lines) + ("\n" if source.endswith("\n") else "")

    # Direct return {...}: inject locals then replace only the "results" value.
    block = [
        f"{indent}# {PIPELINE_MARKER}",
        f"{indent}__vlm_results = {result_expr}",
        f"{indent}if getattr({config_expr}, 'use_vlm_reranker', False):",
        f"{indent}    from .vlm_reranker import rerank_dante_results",
        f"{indent}    __vlm_results, __vlm_meta = rerank_dante_results(",
        f"{indent}        query={query_name},",
        f"{indent}        decomposition={decomp_expr},",
        f"{indent}        results={result_expr},",
        f"{indent}        config={config_expr},",
        f"{indent}    )",
        "",
    ]

    # First replace the AST span in original source.
    replaced = replace_span(source, target["result_node"], "__vlm_results")
    # Reparse to get current return line after span replacement (line count unchanged).
    new_lines = replaced.splitlines()
    new_lines[ret_line_index:ret_line_index] = block
    return "\n".join(new_lines) + ("\n" if source.endswith("\n") else "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    if args.restore:
        restore()
        return

    for path in (CONFIG, PIPELINE):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    config_source = CONFIG.read_text(encoding="utf-8")
    pipeline_source = PIPELINE.read_text(encoding="utf-8")

    try:
        new_config = patch_config(config_source)
        new_pipeline = patch_pipeline(pipeline_source)

        # Validate generated text before touching repo.
        compile(new_config, str(CONFIG), "exec")
        compile(new_pipeline, str(PIPELINE), "exec")
        compile(VLM_MODULE, str(VLM), "exec")

        print("TRAKE VLM pipeline installer")
        print("Config   :", CONFIG)
        print("Pipeline :", PIPELINE)
        print("Module   :", VLM)
        print("Config patch  : PASS")
        print("Pipeline hook : PASS")
        print("VLM module    : PASS")

        if args.dry_run:
            print("DRY RUN PASS - no file changed")
            return

        backup(CONFIG, CONFIG_BAK)
        backup(PIPELINE, PIPELINE_BAK)
        if VLM.exists():
            backup(VLM, VLM_BAK)

        old_config = CONFIG.read_bytes()
        old_pipeline = PIPELINE.read_bytes()
        old_vlm = VLM.read_bytes() if VLM.exists() else None

        try:
            CONFIG.write_text(new_config, encoding="utf-8")
            PIPELINE.write_text(new_pipeline, encoding="utf-8")
            VLM.write_text(VLM_MODULE, encoding="utf-8")

            check(CONFIG)
            check(PIPELINE)
            check(VLM)
        except Exception:
            CONFIG.write_bytes(old_config)
            PIPELINE.write_bytes(old_pipeline)
            if old_vlm is None:
                if VLM.exists():
                    VLM.unlink()
            else:
                VLM.write_bytes(old_vlm)
            raise

        print("\nINSTALLED: PASS")
        print("  use_vlm_reranker = True")
        print("  vlm_model         = gpt-4.1")
        print("  vlm_top_k         = 20")
        print("  vlm_refine_top    = 5")
        print("\nBackups:")
        print(" ", CONFIG_BAK)
        print(" ", PIPELINE_BAK)
        print("\nNow run:")
        print("  python scripts\\run_trake.py")

    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")


if __name__ == "__main__":
    main()
