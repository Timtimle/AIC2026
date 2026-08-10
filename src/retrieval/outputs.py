from __future__ import annotations

import json
from math import ceil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .config import RetrievalConfig


def create_contact_sheet(
    results: list[dict[str, Any]],
    output_name: str,
    config: RetrievalConfig,
) -> Path:
    if not results:
        raise ValueError("results must not be empty")

    rows = ceil(len(results) / config.sheet_columns)
    canvas = Image.new(
        "RGB",
        (
            config.sheet_columns * config.thumb_width,
            rows * (config.thumb_height + config.label_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for rank, result in enumerate(results, start=1):
        pos = rank - 1
        col = pos % config.sheet_columns
        row = pos // config.sheet_columns
        x = col * config.thumb_width
        y = row * (config.thumb_height + config.label_height)
        image_path = config.project_root / result["keyframe_path"]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                thumb = ImageOps.contain(
                    image,
                    (config.thumb_width - 10, config.thumb_height - 10),
                )
                px = x + (config.thumb_width - thumb.width) // 2
                py = y + (config.thumb_height - thumb.height) // 2
                canvas.paste(thumb, (px, py))
        except Exception as exc:
            draw.text((x + 5, y + 5), f"Image error: {exc}", fill="black")

        draw.text(
            (x + 5, y + config.thumb_height + 4),
            f"{rank}. {result['video_id']}/{result['keyframe_id']}",
            fill="black",
        )
        draw.text(
            (x + 5, y + config.thumb_height + 24),
            f"F={result.get('final_score', result['fusion_score']):.5f} "
            f"S={result.get('semantic_score', result['fusion_score']):.5f} "
            f"O={result.get('object_score', 0.0):+.2f}",
            fill="black",
        )

    output_path = config.output_dir / output_name
    canvas.save(output_path, quality=95)
    return output_path


def save_result_payload(payload: dict[str, Any], output_name: str, config: RetrievalConfig) -> Path:
    output_path = config.output_dir / output_name
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path
