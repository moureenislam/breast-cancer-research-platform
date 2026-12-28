"""Grad-CAM / Grad-CAM++ heatmaps (same algorithm as ml/gradcam.py) and the overlay image."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch import nn


GRID = 224  # heatmaps of all models are combined on this grid


class GradCAM:
    """The hook lives only for the duration of one call, so the shared model is never left modified.
    Callers must serialise calls on the same model (see inference.py)."""

    def __init__(self, model: nn.Module, target_layer: str, channels_last: bool = False):
        self.model = model
        self.layer = dict(model.named_modules())[target_layer]
        self.channels_last = channels_last  # Swin keeps its channels in the last dimension

    def __call__(self, forward, method: str = "gradcam") -> tuple[np.ndarray, torch.Tensor]:
        """forward() runs the model and returns logits (1 x classes) -> heatmap for the top class, logits."""
        kept = []
        handle = self.layer.register_forward_hook(lambda _m, _i, output: kept.append(output))
        try:
            with torch.enable_grad():
                logits = forward()
                grads = torch.autograd.grad(logits[0, int(logits[0].argmax())], kept[0])[0]
        finally:
            handle.remove()
        acts, grads = kept[0].detach()[0], grads[0]
        if self.channels_last:
            acts, grads = acts.permute(2, 0, 1), grads.permute(2, 0, 1)
        if method == "gradcam++":
            g2, g3 = grads ** 2, grads ** 3
            denom = 2 * g2 + (acts * g3).sum(dim=(1, 2), keepdim=True)
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            weights = (alpha * F.relu(grads)).sum(dim=(1, 2))
        else:
            weights = grads.mean(dim=(1, 2))
        cam = F.relu((weights[:, None, None] * acts).sum(0))
        cam = F.interpolate(cam[None, None], size=(GRID, GRID), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.numpy(), logits.detach()

def _jet(v: np.ndarray) -> np.ndarray:
    """Matplotlib-style 'jet' colormap without a matplotlib dependency; v in [0,1] -> RGB in [0,1]."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay_image(image: Image.Image, cam: np.ndarray, alpha: float = 0.45, max_side: int = 768) -> Image.Image:
    """Blend the heatmap onto the original frame at (up to) its original resolution."""
    scale = min(1.0, max_side / max(image.size))
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    gray = np.asarray(image.convert("L").resize(size, Image.BILINEAR), dtype=np.float32) / 255.0
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.BILINEAR), dtype=np.float32) / 255.0
    blended = (1 - alpha) * np.repeat(gray[..., None], 3, axis=2) + alpha * _jet(heat)
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))


def outline_image(image: Image.Image, area: np.ndarray, max_side: int = 768, colour: tuple = (255, 214, 0)) -> Image.Image:
    """The original frame with a line around an area, so the tissue stays visible."""
    scale = min(1.0, max_side / max(image.size))
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    out = np.asarray(image.convert("RGB").resize(size, Image.BILINEAR)).copy()
    mask = Image.fromarray((area * 255).astype(np.uint8)).resize(size, Image.BILINEAR).point(lambda v: 255 if v > 127 else 0)
    edge = (np.asarray(mask.filter(ImageFilter.MaxFilter(5))) > 0) & (np.asarray(mask) == 0)
    out[edge] = colour
    return Image.fromarray(out)
