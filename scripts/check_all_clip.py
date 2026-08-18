import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

clip_files = sorted((DATA / "clip_features").rglob("*.npy"))
keyframes_root = DATA / "keyframes"

keyframe_dirs = {
    folder.name: folder
    for folder in keyframes_root.rglob("L*_V*")
    if folder.is_dir()
}

errors = []

for index, clip_path in enumerate(clip_files, start=1):
    video_id = clip_path.stem
    keyframe_dir = keyframe_dirs.get(video_id)

    if keyframe_dir is None:
        errors.append(f"{video_id}: keyframe folder not found")
        continue

    feature_count = np.load(clip_path, mmap_mode="r").shape[0]
    image_count = sum(
        1 for path in keyframe_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if feature_count != image_count:
        errors.append(
            f"{video_id}: features={feature_count}, images={image_count}"
        )

    if index % 100 == 0:
        print(f"Checked {index}/{len(clip_files)}")

print("\n=== RESULT ===")
print("CLIP files:", len(clip_files))
print("Errors:", len(errors))

for error in errors[:30]:
    print(error)

if not errors:
    print("ALL CLIP FEATURES MATCH KEYFRAMES")