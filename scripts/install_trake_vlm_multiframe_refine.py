#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAKE = ROOT / "src" / "tasks" / "trake"
CONFIG = TRAKE / "config.py"
VLM = TRAKE / "vlm_reranker.py"

CONFIG_BAK = CONFIG.with_suffix(CONFIG.suffix + ".pre_multiframe.bak")
VLM_BAK = VLM.with_suffix(VLM.suffix + ".pre_multiframe.bak")

MARKER = "TRAKE_VLM_MULTIFRAME_REFINE_V1"

NEARBY_METHOD = '    def nearby(\n        self,\n        frame: dict[str, Any],\n        video_id: str,\n        count: int = 3,\n        radius: int = 4,\n    ) -> list[tuple[str, Path]]:\n        """Return nearby frames around a DANTE-aligned local video position."""\n        vid = _video_id(video_id)\n        count = max(1, int(count))\n        radius = max(1, int(radius))\n\n        rows = self._video_cache.get(vid)\n        if rows is None:\n            rows = [\n                (index, row)\n                for index, row in self.by_index.items()\n                if _video_id(row.get("video_id")) == vid\n            ]\n            rows.sort(key=lambda item: item[0])\n            self._video_cache[vid] = rows\n\n        if not rows:\n            return [\n                (\n                    _clean(frame.get("keyframe_id")),\n                    self.resolve(frame, vid),\n                )\n            ]\n\n        raw_position = frame.get(\n            "local_position",\n            frame.get("position"),\n        )\n        try:\n            center = int(raw_position)\n        except Exception:\n            center = None\n\n        if center is None or center < 0 or center >= len(rows):\n            return [\n                (\n                    _clean(frame.get("keyframe_id")),\n                    self.resolve(frame, vid),\n                )\n            ]\n\n        if count == 1:\n            offsets = [0]\n        else:\n            offsets = [\n                round(-radius + (2 * radius * i) / (count - 1))\n                for i in range(count)\n            ]\n\n        positions: list[int] = []\n        for offset in offsets:\n            position = max(0, min(len(rows) - 1, center + int(offset)))\n            if position not in positions:\n                positions.append(position)\n\n        if center not in positions:\n            positions.append(center)\n\n        positions.sort()\n\n        if len(positions) > count:\n            ranked = sorted(\n                positions,\n                key=lambda p: (abs(p - center), p),\n            )[:count]\n            positions = sorted(ranked)\n\n        output: list[tuple[str, Path]] = []\n        for position in positions:\n            global_index, row = rows[position]\n            temp = {\n                "index": global_index,\n                "keyframe_id": row.get("keyframe_id"),\n                "keyframe_path": row.get("keyframe_path"),\n                "path": row.get("path"),\n                "image_path": row.get("image_path"),\n            }\n            output.append(\n                (\n                    _clean(row.get("keyframe_id")),\n                    self.resolve(temp, vid),\n                )\n            )\n\n        return output\n\n'
REFINE_FUNCTION = '\n\ndef _make_refine_sheet(\n    candidate_id: str,\n    result: dict[str, Any],\n    events: list[dict[str, str]],\n    resolver: _MetadataResolver,\n    path: Path,\n    frames_per_event: int,\n    radius: int,\n) -> None:\n    """High-detail refine sheet: multiple nearby frames for each event."""\n    Image, ImageDraw, ImageFont = _pillow()\n\n    sequence = result.get("sequence") or []\n    if len(sequence) != len(events):\n        raise RuntimeError(\n            f"{candidate_id}: DANTE sequence length {len(sequence)} "\n            f"!= event count {len(events)}"\n        )\n\n    frames_per_event = max(1, int(frames_per_event))\n    radius = max(1, int(radius))\n\n    cell_w, cell_h = 280, 190\n    left_w = 150\n    header_h = 62\n    footer_h = 30\n    gap = 7\n\n    width = left_w + gap + frames_per_event * (cell_w + gap)\n    height = header_h + len(events) * (cell_h + footer_h + gap) + gap\n\n    sheet = Image.new("RGB", (width, height), "white")\n    draw = ImageDraw.Draw(sheet)\n\n    try:\n        font = ImageFont.truetype("arial.ttf", 17)\n        small = ImageFont.truetype("arial.ttf", 13)\n    except Exception:\n        font = ImageFont.load_default()\n        small = ImageFont.load_default()\n\n    vid = _video_id(result.get("video_id"))\n    dante = float(\n        result.get(\n            "dante_score_mean",\n            result.get("dante_score", 0.0),\n        )\n        or 0.0\n    )\n\n    draw.text(\n        (10, 8),\n        f"{candidate_id} | {vid} | DANTE={dante:.4f}",\n        fill="black",\n        font=font,\n    )\n    draw.text(\n        (10, 35),\n        f"REFINE: {frames_per_event} nearby frames/event; radius={radius}",\n        fill="black",\n        font=small,\n    )\n\n    y = header_h\n\n    for event, aligned_frame in zip(events, sequence):\n        event_id = event["id"]\n        draw.text((8, y + 8), event_id, fill="black", font=font)\n        draw.text(\n            (8, y + 34),\n            "before / aligned / after",\n            fill="black",\n            font=small,\n        )\n\n        nearby = resolver.nearby(\n            aligned_frame,\n            vid,\n            count=frames_per_event,\n            radius=radius,\n        )\n\n        for j, (keyframe_id, image_path) in enumerate(\n            nearby[:frames_per_event]\n        ):\n            with Image.open(image_path) as image:\n                fitted = _fit(image, cell_w, cell_h)\n\n            x = left_w + gap + j * (cell_w + gap)\n            sheet.paste(fitted, (x, y))\n\n            aligned_keyframe = _clean(aligned_frame.get("keyframe_id"))\n            marker = " *ALIGNED*" if keyframe_id == aligned_keyframe else ""\n            draw.text(\n                (x + 4, y + cell_h + 5),\n                f"{event_id} | KF {keyframe_id}{marker}",\n                fill="black",\n                font=small,\n            )\n\n        y += cell_h + footer_h + gap\n\n    path.parent.mkdir(parents=True, exist_ok=True)\n    sheet.save(path, quality=90)\n\n'


def check_text(text: str, path: Path) -> None:
    compile(text, str(path), "exec")


def check_file(path: Path) -> None:
    check_text(path.read_text(encoding="utf-8"), path)


def patch_config(source: str) -> str:
    if "vlm_refine_frames_per_event" in source:
        return source

    anchor = "    vlm_refine_top: int = 5"
    if source.count(anchor) != 1:
        raise RuntimeError(
            f"Expected exactly 1 `{anchor}` in config.py, found {source.count(anchor)}"
        )

    replacement = (
        anchor
        + "\n    vlm_refine_frames_per_event: int = 3"
        + "\n    vlm_refine_frame_radius: int = 4"
    )
    return source.replace(anchor, replacement, 1)


def patch_resolver(source: str) -> str:
    if "def nearby(" in source:
        return source

    init_anchor = "        self.by_pair: dict[tuple[str, str], dict[str, Any]] = {}\n"
    if source.count(init_anchor) != 1:
        raise RuntimeError("Could not uniquely find MetadataResolver cache fields")

    source = source.replace(
        init_anchor,
        init_anchor
        + "        self._video_cache: dict[str, list[tuple[int, dict[str, Any]]]] = {}\n",
        1,
    )

    resolve_anchor = "    def resolve(self, frame: dict[str, Any], video_id: str) -> Path:\n"
    if source.count(resolve_anchor) != 1:
        raise RuntimeError(
            f"Could not uniquely find MetadataResolver.resolve(); found {source.count(resolve_anchor)}"
        )

    return source.replace(
        resolve_anchor,
        NEARBY_METHOD + resolve_anchor,
        1,
    )


def patch_refine_sheet(source: str) -> str:
    if "def _make_refine_sheet(" in source:
        return source

    anchor = "\ndef _data_url(path: Path) -> str:\n"
    if source.count(anchor) != 1:
        raise RuntimeError(
            f"Could not uniquely find _data_url() insertion point; found {source.count(anchor)}"
        )

    return source.replace(anchor, REFINE_FUNCTION + anchor, 1)


def patch_runtime(source: str) -> str:
    if MARKER in source:
        return source

    old_config = """    refine_top = max(1, int(getattr(config, "vlm_refine_top", 5)))
    top_k = min(top_k, len(results))
    refine_top = min(refine_top, top_k)
"""
    new_config = """    refine_top = max(1, int(getattr(config, "vlm_refine_top", 5)))
    refine_frames_per_event = max(
        1,
        int(getattr(config, "vlm_refine_frames_per_event", 3)),
    )
    refine_frame_radius = max(
        1,
        int(getattr(config, "vlm_refine_frame_radius", 4)),
    )
    top_k = min(top_k, len(results))
    refine_top = min(refine_top, top_k)
"""
    if source.count(old_config) != 1:
        raise RuntimeError("Could not find VLM runtime config block")
    source = source.replace(old_config, new_config, 1)

    old_refine = """    refined_by_id: dict[str, dict[str, Any]] = {}
    if refine_top > 1:
        refine_rows = coarse_rows[:refine_top]
        refined = _call(
            client,
            model,
            query,
            events,
            refine_rows,
            detail="high",
            phase="refine",
        )
"""
    new_refine = """    refined_by_id: dict[str, dict[str, Any]] = {}
    if refine_top > 1:
        # TRAKE_VLM_MULTIFRAME_REFINE_V1
        refine_rows: list[dict[str, Any]] = []

        print(
            f"[VLM] multi-frame refine evidence: "
            f"{refine_frames_per_event} frame(s)/event, "
            f"radius={refine_frame_radius}"
        )

        for coarse_row in coarse_rows[:refine_top]:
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

        refined = _call(
            client,
            model,
            query,
            events,
            refine_rows,
            detail="high",
            phase="refine",
        )
"""
    if source.count(old_refine) != 1:
        raise RuntimeError("Could not find VLM refine branch")
    source = source.replace(old_refine, new_refine, 1)

    old_meta = """        "refine_top": refine_top,
        "elapsed_seconds": elapsed,
"""
    new_meta = """        "refine_top": refine_top,
        "refine_frames_per_event": refine_frames_per_event,
        "refine_frame_radius": refine_frame_radius,
        "elapsed_seconds": elapsed,
"""
    if source.count(old_meta) != 1:
        raise RuntimeError("Could not find VLM metadata return block")
    source = source.replace(old_meta, new_meta, 1)

    return source


def restore() -> None:
    restored = 0

    if CONFIG_BAK.exists():
        shutil.copy2(CONFIG_BAK, CONFIG)
        check_file(CONFIG)
        print("Restored:", CONFIG)
        restored += 1

    if VLM_BAK.exists():
        shutil.copy2(VLM_BAK, VLM)
        check_file(VLM)
        print("Restored:", VLM)
        restored += 1

    if not restored:
        raise SystemExit("No multi-frame backups found.")

    print("RESTORE PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()

    if args.restore:
        restore()
        return

    print("TRAKE VLM multi-frame refine installer")

    for path in (CONFIG, VLM):
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    config_source = CONFIG.read_text(encoding="utf-8")
    vlm_source = VLM.read_text(encoding="utf-8")

    try:
        new_config = patch_config(config_source)
        print("Config fields ......... PASS")

        new_vlm = patch_resolver(vlm_source)
        print("Neighbor resolver ..... PASS")

        new_vlm = patch_refine_sheet(new_vlm)
        print("Refine sheet builder .. PASS")

        new_vlm = patch_runtime(new_vlm)
        print("Runtime hook .......... PASS")

        check_text(new_config, CONFIG)
        check_text(new_vlm, VLM)
        print("Syntax checks ......... PASS")

    except Exception as exc:
        raise SystemExit(f"SAFE ABORT: {exc}")

    if args.dry_run:
        print("\nDRY RUN PASS - no file changed")
        return

    if not CONFIG_BAK.exists():
        shutil.copy2(CONFIG, CONFIG_BAK)
    if not VLM_BAK.exists():
        shutil.copy2(VLM, VLM_BAK)

    old_config = CONFIG.read_bytes()
    old_vlm = VLM.read_bytes()

    try:
        CONFIG.write_text(new_config, encoding="utf-8")
        VLM.write_text(new_vlm, encoding="utf-8")
        check_file(CONFIG)
        check_file(VLM)
    except Exception:
        CONFIG.write_bytes(old_config)
        VLM.write_bytes(old_vlm)
        raise

    print("\nINSTALLED: PASS")
    print("  coarse Top-20 : 1 frame/event")
    print("  refine Top-5  : 3 frames/event")
    print("  refine radius : 4 local keyframes")
    print("\nNow test:")
    print(r"  python scripts\eval_trake_vlm_batch.py")


if __name__ == "__main__":
    main()
