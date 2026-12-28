"""Input validation and preprocessing - identical to ml/train_v3.py.

The model was trained on grayscale breast ultrasound frames (BUSI). Uploads are rejected when
they cannot be decoded, are too small, or are clearly colour photographs, because the model
has never seen such inputs and its output would be meaningless.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MIN_SIDE = 64
# Mean absolute deviation of RGB channels from their per-pixel mean. BUSI frames are 0-1.1;
# ordinary colour photographs are typically above 15.
MAX_CHROMA = 8.0


def load_ultrasound(path: Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            im.load()
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "The image could not be decoded") from exc
    if min(rgb.size) < MIN_SIDE:
        raise HTTPException(422, f"The image is too small (minimum {MIN_SIDE} px per side)")
    arr = np.asarray(rgb, dtype=np.int16)
    chroma = float(np.abs(arr - arr.mean(axis=2, keepdims=True)).mean())
    if chroma > MAX_CHROMA:
        raise HTTPException(422, "This looks like a colour photograph, not a grayscale breast ultrasound image. "
                                 "The model only accepts B-mode ultrasound frames.")
    return rgb.convert("L").convert("RGB")


CACHE_SIZE = 256  # at 224 px, training and evaluation resized to 256 px first


def model_frame(image: Image.Image, size: int) -> Image.Image:
    """Same steps as ml/train_v3.py frame()."""
    if size == 224:
        image = image.resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)
    return image.resize((size, size), Image.BILINEAR)


def to_tensor(frame: Image.Image) -> torch.Tensor:
    arr = np.asarray(frame, dtype=np.float32) / 255.0
    arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())[None]