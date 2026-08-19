"""
Tinh embedding CLIP cho toan bo keyframe va xay FAISS index de tim kiem nhanh.

Dau vao:  metadata tu extract_frames.py (config.METADATA_PATH)
Dau ra:   FAISS index (config.FAISS_INDEX_PATH)
          mapping tu vi tri trong index -> (video_id, frame_id, ...) (config.INDEX_MAPPING_PATH)

Chay sau khi da co metadata:
    python build_index.py
"""

import os
import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

import config
from utils import load_json, save_json

try:
    import faiss
except ImportError as e:
    raise ImportError(
        "Chua cai faiss. Chay: pip install faiss-cpu"
    ) from e


def load_clip_model():
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL_NAME, pretrained=config.CLIP_PRETRAINED
    )
    model.eval().to(config.DEVICE)
    return model, preprocess


@torch.no_grad()
def embed_images(records, model, preprocess, batch_size=64):
    embed_dim = model.visual.output_dim
    embeddings = np.zeros((len(records), embed_dim), dtype="float32")

    for i in tqdm(range(0, len(records), batch_size), desc="Embedding keyframes"):
        batch = records[i:i + batch_size]
        imgs = torch.stack([
            preprocess(Image.open(r["path"]).convert("RGB")) for r in batch
        ]).to(config.DEVICE)

        feats = model.encode_image(imgs)
        feats = feats / feats.norm(dim=-1, keepdim=True)  # chuan hoa de dung cosine similarity
        embeddings[i:i + len(batch)] = feats.cpu().numpy()

    return embeddings


def main():
    if not os.path.exists(config.METADATA_PATH):
        print(f"Khong thay {config.METADATA_PATH}. Chay extract_frames.py truoc.")
        return

    records = load_json(config.METADATA_PATH)
    if not records:
        print("Metadata rong. Chay extract_frames.py truoc.")
        return

    print(f"Nap CLIP model {config.CLIP_MODEL_NAME} ({config.CLIP_PRETRAINED})...")
    model, preprocess = load_clip_model()

    embeddings = embed_images(records, model, preprocess)

    os.makedirs(config.INDEX_DIR, exist_ok=True)

    # Inner product tren vector da chuan hoa = cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, config.FAISS_INDEX_PATH)

    mapping = [
        {
            "video_id": r["video_id"],
            "frame_id": r["frame_id"],
            "timestamp_sec": r["timestamp_sec"],
            "path": r["path"],
        }
        for r in records
    ]
    save_json(mapping, config.INDEX_MAPPING_PATH)

    print(f"Da danh index {len(records)} keyframe.")
    print(f"FAISS index: {config.FAISS_INDEX_PATH}")
    print(f"Mapping:     {config.INDEX_MAPPING_PATH}")


if __name__ == "__main__":
    main()
