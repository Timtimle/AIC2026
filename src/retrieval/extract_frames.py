"""
Trich xuat keyframe tu video de dua vao pipeline tim kiem.

Cach hoat dong:
- Lay mau deu theo SAMPLE_FPS (mac dinh 1 frame/giay).
- Neu USE_SCENE_DETECTION = True, chen them cac frame tai thoi diem co
  thay doi canh lon (scene change) de khong bo lo su kien ngan / dot ngot.
- frame_id luu lai LA SO THU TU FRAME GOC trong video (khop voi dinh dang
  can nop bai: video_id, frame_id), khong phai so thu tu frame da lay mau.

Dau vao:  cac file video trong config.VIDEO_DIR
Dau ra:   anh keyframe trong config.KEYFRAME_DIR/<video_id>/<frame_id>.jpg
          + metadata tai config.METADATA_PATH

Chay:
    python extract_frames.py
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

import config
from utils import video_id_from_path, save_json


def extract_frames_from_video(video_path: str):
    video_id = video_id_from_path(video_path)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    sample_every = max(1, int(round(fps / config.SAMPLE_FPS)))
    out_dir = os.path.join(config.KEYFRAME_DIR, video_id)
    os.makedirs(out_dir, exist_ok=True)

    records = []
    prev_gray = None
    frame_idx = 0

    pbar = tqdm(total=total_frames, desc=video_id, leave=False)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        take_frame = (frame_idx % sample_every == 0)

        if config.USE_SCENE_DETECTION:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                if diff > config.SCENE_DIFF_THRESHOLD:
                    take_frame = True
            prev_gray = gray

        if take_frame:
            frame_path = os.path.join(out_dir, f"{frame_idx}.jpg")
            cv2.imwrite(frame_path, frame)
            records.append({
                "video_id": video_id,
                "frame_id": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 2),
                "path": frame_path,
            })

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    return records


def main():
    os.makedirs(config.KEYFRAME_DIR, exist_ok=True)

    if not os.path.isdir(config.VIDEO_DIR):
        print(f"Khong tim thay thu muc video: {config.VIDEO_DIR}")
        print("Tao thu muc nay va bo video .mp4 vao roi chay lai.")
        return

    videos = [
        os.path.join(config.VIDEO_DIR, f)
        for f in sorted(os.listdir(config.VIDEO_DIR))
        if f.lower().endswith((".mp4", ".avi", ".mkv", ".mov"))
    ]

    if not videos:
        print(f"Khong tim thay video nao trong {config.VIDEO_DIR}")
        return

    all_records = []
    for video_path in tqdm(videos, desc="Tong tien do"):
        all_records.extend(extract_frames_from_video(video_path))

    save_json(all_records, config.METADATA_PATH)
    print(f"Da trich xuat {len(all_records)} keyframe tu {len(videos)} video.")
    print(f"Metadata luu tai: {config.METADATA_PATH}")


if __name__ == "__main__":
    main()
