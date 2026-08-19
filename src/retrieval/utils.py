"""Cac ham tien ich dung chung cho toan bo pipeline."""

import os
import json


def video_id_from_path(video_path: str) -> str:
    """Lay video_id tu duong dan file (ten file khong co phan mo rong)."""
    return os.path.splitext(os.path.basename(video_path))[0]


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_timestamp(seconds: float) -> str:
    """Doi giay -> mm:ss de hien thi cho de doc."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"
