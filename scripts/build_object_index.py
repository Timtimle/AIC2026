import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

SCRIPT_VERSION = "object-index-v1-2026-08-10"
print(f"[build_object_index] VERSION: {SCRIPT_VERSION}")
print(f"[build_object_index] FILE: {Path(__file__).resolve()}")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OBJECT_ROOT = DATA / "objects" / "objects"
SIGLIP_METADATA = DATA / "index_siglip2" / "metadata.jsonl"
OUTPUT_DIR = DATA / "index_objects"

# Keep recall high. The query-time reranker is soft, so low-confidence detections
# are allowed into the side index, but the very noisy tail is removed.
MIN_SCORE = 0.12

# Per-class NMS only. We deliberately do NOT collapse different semantic labels
# here (e.g. Car / Vehicle / Land vehicle). Cross-class deduplication is done at
# query time only for the object category that the query actually asks about.
NMS_IOU = 0.75
MAX_INSTANCES_PER_CLASS = 32


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU for boxes stored as [ymin, xmin, ymax, xmax]."""
    y1 = np.maximum(box[0], boxes[:, 0])
    x1 = np.maximum(box[1], boxes[:, 1])
    y2 = np.minimum(box[2], boxes[:, 2])
    x2 = np.minimum(box[3], boxes[:, 3])

    h = np.maximum(0.0, y2 - y1)
    w = np.maximum(0.0, x2 - x1)
    inter = h * w

    area_a = max(0.0, float(box[2] - box[0])) * max(
        0.0, float(box[3] - box[1])
    )
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(detections: list[tuple[float, list[float]]]) -> list[tuple[float, list[float]]]:
    if not detections:
        return []

    scores = np.asarray([d[0] for d in detections], dtype=np.float32)
    boxes = np.asarray([d[1] for d in detections], dtype=np.float32)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []

    while order.size > 0 and len(keep) < MAX_INSTANCES_PER_CLASS:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        overlaps = iou_one_to_many(boxes[current], boxes[rest])
        order = rest[overlaps < NMS_IOU]

    return [(float(scores[i]), boxes[i].tolist()) for i in keep]


def resolve_frame_identity(row: dict) -> tuple[str, str]:
    video_id = str(row.get("video_id") or "").strip()
    keyframe_id = str(row.get("keyframe_id") or "").strip()

    path_value = str(row.get("keyframe_path") or "").strip()
    if path_value:
        path = Path(path_value)
        if not keyframe_id:
            keyframe_id = path.stem
        if not video_id:
            video_id = path.parent.name

    if not video_id or not keyframe_id:
        raise ValueError(f"Cannot resolve video/keyframe identity from metadata row: {row}")

    return video_id, keyframe_id


def parse_object_json(path: Path) -> list[tuple[str, str, float, list[float]]]:
    data = json.loads(path.read_text(encoding="utf-8"))

    mids = data.get("detection_class_names", [])
    entities = data.get("detection_class_entities", [])
    scores = data.get("detection_scores", [])
    boxes = data.get("detection_boxes", [])

    n = min(len(mids), len(entities), len(scores), len(boxes))
    output: list[tuple[str, str, float, list[float]]] = []

    for i in range(n):
        try:
            score = float(scores[i])
            box = [float(v) for v in boxes[i]]
        except (TypeError, ValueError):
            continue

        if score < MIN_SCORE or len(box) != 4:
            continue

        mid = str(mids[i]).strip()
        entity = str(entities[i]).strip()
        if not mid or not entity:
            continue

        # Clamp malformed tiny numeric spillover without changing normal boxes.
        box = [min(1.0, max(0.0, x)) for x in box]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue

        output.append((mid, entity, score, box))

    return output


def main() -> None:
    if not OBJECT_ROOT.exists():
        raise FileNotFoundError(f"Object folder not found: {OBJECT_ROOT}")
    if not SIGLIP_METADATA.exists():
        raise FileNotFoundError(f"SigLIP metadata not found: {SIGLIP_METADATA}")

    with SIGLIP_METADATA.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    print(f"Frames to index: {len(rows):,}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    class_key_to_id: dict[tuple[str, str], int] = {}
    classes: list[dict] = []

    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    all_class_ids: list[int] = []
    all_scores: list[float] = []
    all_boxes: list[list[float]] = []

    missing = 0
    malformed = 0
    raw_kept = 0
    final_kept = 0
    start_time = time.perf_counter()

    for frame_index, row in enumerate(rows):
        try:
            video_id, keyframe_id = resolve_frame_identity(row)
        except ValueError:
            malformed += 1
            offsets[frame_index + 1] = len(all_class_ids)
            continue

        object_path = OBJECT_ROOT / video_id / f"{keyframe_id}.json"
        if not object_path.exists():
            # A few datasets use zero-padded frame ids inconsistently. Try the
            # numeric form before declaring the side information missing.
            try:
                alt = OBJECT_ROOT / video_id / f"{int(keyframe_id):03d}.json"
            except ValueError:
                alt = object_path
            object_path = alt

        if not object_path.exists():
            missing += 1
            offsets[frame_index + 1] = len(all_class_ids)
            continue

        try:
            parsed = parse_object_json(object_path)
        except Exception as exc:
            malformed += 1
            if malformed <= 10:
                print(f"WARNING: failed to parse {object_path}: {exc}")
            offsets[frame_index + 1] = len(all_class_ids)
            continue

        raw_kept += len(parsed)

        grouped: dict[tuple[str, str], list[tuple[float, list[float]]]] = defaultdict(list)
        for mid, entity, score, box in parsed:
            grouped[(mid, entity)].append((score, box))

        frame_detections: list[tuple[int, float, list[float]]] = []
        for class_key, detections in grouped.items():
            if class_key not in class_key_to_id:
                class_id = len(classes)
                class_key_to_id[class_key] = class_id
                classes.append(
                    {
                        "class_id": class_id,
                        "mid": class_key[0],
                        "entity": class_key[1],
                    }
                )
            class_id = class_key_to_id[class_key]

            for score, box in nms(detections):
                frame_detections.append((class_id, score, box))

        # Deterministic score order makes debugging easier.
        frame_detections.sort(key=lambda x: x[1], reverse=True)
        for class_id, score, box in frame_detections:
            all_class_ids.append(class_id)
            all_scores.append(score)
            all_boxes.append(box)

        final_kept += len(frame_detections)
        offsets[frame_index + 1] = len(all_class_ids)

        if (frame_index + 1) % 10000 == 0 or frame_index + 1 == len(rows):
            elapsed = time.perf_counter() - start_time
            rate = (frame_index + 1) / max(elapsed, 1e-9)
            print(
                f"{frame_index + 1:>7,}/{len(rows):,} frames | "
                f"detections={len(all_class_ids):,} | missing={missing:,} | "
                f"{rate:,.0f} frames/s"
            )

    class_dtype = np.uint16 if len(classes) <= np.iinfo(np.uint16).max else np.uint32
    class_ids_array = np.asarray(all_class_ids, dtype=class_dtype)
    scores_array = np.asarray(all_scores, dtype=np.float16)
    boxes_array = np.asarray(all_boxes, dtype=np.float16).reshape(-1, 4)

    np.save(OUTPUT_DIR / "offsets.npy", offsets)
    np.save(OUTPUT_DIR / "class_ids.npy", class_ids_array)
    np.save(OUTPUT_DIR / "scores.npy", scores_array)
    np.save(OUTPUT_DIR / "boxes.npy", boxes_array)

    (OUTPUT_DIR / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    info = {
        "version": SCRIPT_VERSION,
        "aligned_to": str(SIGLIP_METADATA.relative_to(ROOT)),
        "object_root": str(OBJECT_ROOT.relative_to(ROOT)),
        "num_frames": len(rows),
        "num_classes": len(classes),
        "num_detections": int(len(class_ids_array)),
        "min_score": MIN_SCORE,
        "per_class_nms_iou": NMS_IOU,
        "max_instances_per_class": MAX_INSTANCES_PER_CLASS,
        "missing_object_files": missing,
        "malformed_rows_or_files": malformed,
        "detections_after_score_filter_before_nms": raw_kept,
        "detections_after_nms": final_kept,
        "storage": {
            "offsets": "offsets.npy",
            "class_ids": "class_ids.npy",
            "scores": "scores.npy",
            "boxes": "boxes.npy",
            "classes": "classes.json",
        },
    }
    (OUTPUT_DIR / "model_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - start_time
    print("\n=== OBJECT INDEX COMPLETE ===")
    print("Output       :", OUTPUT_DIR)
    print("Frames       :", f"{len(rows):,}")
    print("Classes      :", f"{len(classes):,}")
    print("Detections   :", f"{len(class_ids_array):,}")
    print("Missing files:", f"{missing:,}")
    print("Malformed    :", f"{malformed:,}")
    print("Elapsed      :", f"{elapsed:.1f}s")


if __name__ == "__main__":
    main()
