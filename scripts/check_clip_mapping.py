import csv
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

clip_dir = DATA / "clip_features"
mapping_dir = DATA / "mapping"
keyframes_dir = DATA / "keyframes"

npy_files = sorted(clip_dir.rglob("*.npy"))
csv_files = sorted(mapping_dir.rglob("*.csv"))

print(f"CLIP files: {len(npy_files)}")
print(f"Mapping files: {len(csv_files)}")

print("\nFirst CLIP files:")
for path in npy_files[:5]:
    print(" -", path.relative_to(DATA))

print("\nFirst mapping files:")
for path in csv_files[:5]:
    print(" -", path.relative_to(DATA))

if not npy_files:
    raise SystemExit("No .npy files found")

if not csv_files:
    raise SystemExit("No mapping CSV files found")

# Kiểm tra một video mẫu
clip_path = npy_files[0]
video_id = clip_path.stem

possible_mapping = list(mapping_dir.rglob(f"{video_id}.csv"))
possible_keyframes = [
    path for path in keyframes_dir.rglob(video_id)
    if path.is_dir()
]

features = np.load(clip_path, mmap_mode="r")

print("\n=== SAMPLE ===")
print("Video ID:", video_id)
print("CLIP path:", clip_path.relative_to(DATA))
print("CLIP shape:", features.shape)
print("CLIP dtype:", features.dtype)

if possible_mapping:
    mapping_path = possible_mapping[0]

    with mapping_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

    print("Mapping path:", mapping_path.relative_to(DATA))
    print("Mapping rows:", len(rows))
    print("First 5 mapping rows:")

    for row in rows[:5]:
        print(" ", row)
else:
    print("Mapping not found for:", video_id)

if possible_keyframes:
    keyframe_folder = possible_keyframes[0]
    images = sorted(
        list(keyframe_folder.glob("*.jpg"))
        + list(keyframe_folder.glob("*.jpeg"))
        + list(keyframe_folder.glob("*.png"))
    )

    print("Keyframe folder:", keyframe_folder.relative_to(DATA))
    print("Keyframe images:", len(images))
    print("First images:", [image.name for image in images[:5]])

    print("\n=== COUNT CHECK ===")
    print("Feature vectors:", features.shape[0])
    print("Keyframe images:", len(images))

    if features.shape[0] == len(images):
        print("CLIP and keyframes: MATCH")
    else:
        print("CLIP and keyframes: NOT MATCH")
else:
    print("Keyframe folder not found for:", video_id)