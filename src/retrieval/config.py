"""
Cau hinh chung cho he thong Text-to-Video-Frame Retrieval (Textual KIS).
Chinh cac duong dan va ten model tai day.
"""

import os

# torch chi thuc su can cho build_index.py / search_engine.py (tinh embedding).
# Import kieu nay de extract_frames.py (chi dung OpenCV) khong bi bat cai torch.
try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

# ==== Duong dan du lieu ====
VIDEO_DIR = "data/videos"                      # thu muc chua video goc (.mp4, .mov, .avi, .mkv)
KEYFRAME_DIR = "data/keyframes"                # thu muc luu keyframe da trich xuat
METADATA_PATH = "data/frames_metadata.json"    # metadata: video_id, frame_id, timestamp, path

INDEX_DIR = "data/index"
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "clip_index.faiss")
INDEX_MAPPING_PATH = os.path.join(INDEX_DIR, "index_mapping.json")

# ==== Trich xuat keyframe ====
SAMPLE_FPS = 1.0             # so frame lay mau moi giay video (uniform sampling)
USE_SCENE_DETECTION = True   # bat them phat hien scene-change de khong bo sot khoanh khac quan trong
SCENE_DIFF_THRESHOLD = 30.0  # nguong khac biet trung binh pixel giua 2 frame de coi la scene moi (0-255)

# ==== Model CLIP (anh) ====
CLIP_MODEL_NAME = "ViT-L-14"
CLIP_PRETRAINED = "openai"

# ==== Model text da ngon ngu (ho tro tieng Viet), khop khong gian embedding voi CLIP ViT-L/14 ====
# Neu doi CLIP_MODEL_NAME/CLIP_PRETRAINED thi phai doi MCLIP_MODEL_NAME tuong ung
# (xem README de biet cac cap model tuong thich).
MCLIP_MODEL_NAME = "M-CLIP/XLM-Roberta-Large-Vit-L-14"

# ==== Tim kiem ====
TOP_K_DEFAULT = 20

DEVICE = "cuda" if (_HAS_TORCH and torch.cuda.is_available()) else "cpu"
