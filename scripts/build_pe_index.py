#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META_PATH = ROOT / "data" / "index_siglip2" / "metadata.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline Perception Encoder (PE-Core) keyframe index builder."
    )
    p.add_argument("--model", default="PE-Core-L14-336")
    p.add_argument("--out", default="data/index_pe_core")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int)
    return p.parse_args()


def load_metadata() -> list[dict[str, Any]]:
    rows = []
    with META_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    if not META_PATH.exists():
        raise SystemExit(f"Missing metadata: {META_PATH}")

    try:
        import torch
        from PIL import Image
        import core.vision_encoder.pe as pe
        from core.vision_encoder import transforms as pe_transforms
    except Exception as exc:
        raise SystemExit(
            "Perception Models is not installed. Install Meta's official "
            "facebookresearch/perception_models repository first.\n"
            f"Import error: {exc}"
        )

    metadata = load_metadata()
    start = max(0, int(args.start))
    stop = len(metadata) if args.limit is None else min(len(metadata), start + max(0, int(args.limit)))
    if start >= stop:
        raise SystemExit("Empty build range")

    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PE] loading {args.model} on {device} ...")
    model = pe.CLIP.from_config(args.model, pretrained=True)
    model = model.to(device).eval()
    transform = pe_transforms.get_image_transform(model.image_size)

    # Probe dimensionality with the first valid image before allocating memmap.
    first_path = ROOT / str(metadata[start]["keyframe_path"])
    if not first_path.exists():
        raise SystemExit(f"First keyframe missing: {first_path}")
    with Image.open(first_path) as image:
        sample = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probe = model.encode_image(sample)
        if isinstance(probe, (tuple, list)):
            probe = probe[0]
        probe = probe.float()
        probe = probe / probe.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    dim = int(probe.shape[-1])
    del sample, probe

    np_dtype = np.float16 if args.dtype == "float16" else np.float32
    features_path = out / "features.npy"
    features = np.lib.format.open_memmap(
        features_path,
        mode="w+",
        dtype=np_dtype,
        shape=(len(metadata), dim),
    )
    if start > 0:
        features[:start] = 0
    if stop < len(metadata):
        features[stop:] = 0

    batch_size = max(1, int(args.batch_size))
    done = 0
    missing = 0
    started = time.perf_counter()
    for lo in range(start, stop, batch_size):
        hi = min(stop, lo + batch_size)
        tensors = []
        valid_positions = []
        for idx in range(lo, hi):
            path = ROOT / str(metadata[idx].get("keyframe_path", ""))
            if not path.exists():
                missing += 1
                continue
            try:
                with Image.open(path) as image:
                    tensors.append(transform(image.convert("RGB")))
                valid_positions.append(idx)
            except Exception as exc:
                missing += 1
                print(f"[PE] skip {path}: {exc}")
        if tensors:
            image_batch = torch.stack(tensors).to(device)
            with torch.inference_mode():
                emb = model.encode_image(image_batch)
                if isinstance(emb, (tuple, list)):
                    emb = emb[0]
                emb = emb.float()
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            arr = emb.detach().cpu().numpy().astype(np_dtype, copy=False)
            for pos, idx in enumerate(valid_positions):
                features[idx] = arr[pos]
            done += len(valid_positions)
        if (lo - start) % max(batch_size, batch_size * 20) == 0:
            elapsed = time.perf_counter() - started
            rate = done / max(elapsed, 1e-6)
            print(f"[PE] {hi-start}/{stop-start} | encoded={done} | {rate:.2f} img/s")

    features.flush()
    # Reuse the exact SigLIP metadata ordering. Keeping a local copy makes the
    # alignment explicit and allows PECoreBackend to validate row count.
    (out / "metadata.jsonl").write_bytes(META_PATH.read_bytes())
    info = {
        "model_name": args.model,
        "total_vectors": len(metadata),
        "built_range": [start, stop],
        "feature_dimension": dim,
        "dtype": args.dtype,
        "normalized": True,
        "encoded_vectors": done,
        "missing_or_failed_images": missing,
        "complete": bool(start == 0 and stop == len(metadata) and done == len(metadata)),
        "aligned_to": "data/index_siglip2/metadata.jsonl",
        "builder": "scripts/build_pe_index.py",
    }
    (out / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Built: {features_path}")
    print(json.dumps(info, indent=2))
    if not info["complete"]:
        print("[PE] NOTE: this is a partial/debug index and runtime will refuse it. Build the full corpus before enabling --pe.")


if __name__ == "__main__":
    main()
