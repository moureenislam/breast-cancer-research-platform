"""Grad-CAM and Grad-CAM++ for the fine-tuned classifiers.

Both methods weight the feature maps of the last convolutional block by the gradient of
the chosen class score, then upsample the result to the input size:
  Grad-CAM   (Selvaraju et al., 2017): weights = spatial mean of the gradients.
  Grad-CAM++ (Chattopadhay et al., 2018): pixel-wise weighted gradients (2nd/3rd-order terms),
             which tends to cover multiple or larger regions more completely.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: str):
        self.model = model.eval()
        self.layer = dict(model.named_modules())[target_layer]
        self._activations = None
        self._gradients = None
        self.layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output):
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self._gradients = grad

    def __call__(self, x: torch.Tensor, class_index: int | None = None, method: str = "gradcam"):
        """Return (heatmap HxW in [0,1], probabilities, class_index) for a single image batch of size 1."""
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].detach()
            if class_index is None:
                class_index = int(probs.argmax())
            logits[0, class_index].backward()
        acts = self._activations.detach()[0]   # C x h x w
        grads = self._gradients.detach()[0]    # C x h x w
        if method == "gradcam":
            weights = grads.mean(dim=(1, 2))
        elif method == "gradcam++":
            g2, g3 = grads ** 2, grads ** 3
            denom = 2 * g2 + (acts * g3).sum(dim=(1, 2), keepdim=True)
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            weights = (alpha * F.relu(grads)).sum(dim=(1, 2))
        else:
            raise ValueError(method)
        cam = F.relu((weights[:, None, None] * acts).sum(0))
        cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.numpy(), probs.numpy(), class_index


def overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0,1] heatmap (jet colormap) onto a grayscale uint8 image; returns HxWx3 uint8."""
    import matplotlib

    colored = matplotlib.colormaps["jet"](cam)[..., :3]
    base = np.repeat(gray[..., None] / 255.0, 3, axis=2)
    return (np.clip((1 - alpha) * base + alpha * colored, 0, 1) * 255).astype(np.uint8)
