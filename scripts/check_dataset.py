import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

videos_dir = DATA / "videos"
keyframes_dir = DATA / "keyframes"

videos = list(videos_dir.rglob("*.mp4"))
video_ids = {video.stem for video in videos}

keyframe_folders = [
    folder
    for folder in keyframes_dir.rglob("L*_V*")
    if folder.is_dir()
]

keyframe_ids = {folder.name for folder in keyframe_folders}

print(f"Videos: {len(videos)}")
print(f"Keyframe folders: {len(keyframe_folders)}")
print(f"Videos without keyframes: {len(video_ids - keyframe_ids)}")
print(f"Keyframes without videos: {len(keyframe_ids - video_ids)}")

for video_id in sorted(video_ids - keyframe_ids)[:20]:
    print("Missing keyframes:", video_id)

for video_id in sorted(keyframe_ids - video_ids)[:20]:
    print("Missing video:", video_id)