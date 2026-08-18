import json
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CLIP_ROOT = DATA / "clip_features"
KEYFRAME_ROOT = DATA / "keyframes"
INDEX_ROOT = DATA / "index"

INDEX_ROOT.mkdir(parents=True, exist_ok=True)

clip_files = sorted(CLIP_ROOT.rglob("*.npy"))

keyframe_dirs = {
    folder.name: folder
    for folder in KEYFRAME_ROOT.rglob("L*_V*")
    if folder.is_dir()
}

if not clip_files:
    raise SystemExit("No CLIP feature files found")

# Lượt 1: tính tổng số vector và số chiều
total_vectors = 0
feature_dim = None

for clip_path in clip_files:
    features = np.load(clip_path, mmap_mode="r")

    if features.ndim != 2:
        raise ValueError(f"Invalid shape: {clip_path} -> {features.shape}")

    if feature_dim is None:
        feature_dim = features.shape[1]
    elif features.shape[1] != feature_dim:
        raise ValueError(f"Feature dimension mismatch: {clip_path}")

    total_vectors += features.shape[0]

print("CLIP files:", len(clip_files))
print("Total vectors:", total_vectors)
print("Feature dimension:", feature_dim)

# Tạo file NPY dạng memory map để không tốn quá nhiều RAM
output_features = np.lib.format.open_memmap(
    INDEX_ROOT / "features.npy",
    mode="w+",
    dtype=np.float32,
    shape=(total_vectors, feature_dim),
)

metadata_path = INDEX_ROOT / "metadata.jsonl"

current_row = 0

with metadata_path.open("w", encoding="utf-8") as metadata_file:
    for file_index, clip_path in enumerate(clip_files, start=1):
        video_id = clip_path.stem
        keyframe_dir = keyframe_dirs.get(video_id)

        if keyframe_dir is None:
            raise FileNotFoundError(f"Missing keyframe folder: {video_id}")

        images = sorted(
            [
                path
                for path in keyframe_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ],
            key=lambda path: int(path.stem),
        )

        features = np.asarray(np.load(clip_path), dtype=np.float32)

        if len(images) != features.shape[0]:
            raise ValueError(
                f"{video_id}: images={len(images)}, "
                f"features={features.shape[0]}"
            )

        # Chuẩn hóa vector để sau này dùng cosine similarity
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-12)

        end_row = current_row + features.shape[0]
        output_features[current_row:end_row] = features

        for local_index, image_path in enumerate(images):
            record = {
                "row": current_row + local_index,
                "video_id": video_id,
                "keyframe_id": image_path.stem,
                "keyframe_path": str(image_path.relative_to(ROOT)),
            }

            metadata_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

        current_row = end_row

        if file_index % 100 == 0:
            print(f"Processed {file_index}/{len(clip_files)}")

output_features.flush()

print("\n=== FINISHED ===")
print("Saved:", INDEX_ROOT / "features.npy")
print("Saved:", metadata_path)
print("Indexed vectors:", current_row)