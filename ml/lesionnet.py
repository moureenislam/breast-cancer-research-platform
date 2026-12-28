"""LesionEvidenceNet - this project's own model.

An ImageNet-pretrained ConvNeXt-Tiny backbone feeds two parts that are trained together:
  1. a decoder that draws the lesion outline (taught with the expert masks of the training images);
  2. a classifier that scores separate pieces of evidence and ADDS them up:
         class score = bias + whole image + lesion found + lesion inside + tissue ring around the lesion
Because the class score is exactly this sum, every contribution can be reported as it was used. It is not
an explanation computed afterwards. It shows what the model used, not that the model is medically right.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

EVIDENCE = ["whole_image", "lesion_found", "lesion_inside", "surrounding_ring"]
STAGES = {"1": 96, "3": 192, "5": 384, "7": 768}  # index in convnext.features -> channels (strides 4, 8, 16, 32)


def block(channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(8, channels), nn.GELU())


class LesionEvidenceNet(nn.Module):
    def __init__(self, classes: int = 3, pretrained: bool = True, width: int = 128, embed: int = 256):
        super().__init__()
        self.backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.lateral = nn.ModuleDict({k: nn.Conv2d(c, width, 1) for k, c in STAGES.items()})
        self.smooth = nn.ModuleDict({k: block(width) for k in ("1", "3", "5")})
        self.mask_head = nn.Conv2d(width, 1, 1)
        self.embed = nn.Sequential(nn.Conv2d(384 + 768, embed, 1), nn.GroupNorm(8, embed), nn.GELU())
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(embed), nn.Dropout(0.3), nn.Linear(embed, classes, bias=False))
                                    for k in ("whole_image", "lesion_inside", "surrounding_ring")})
        self.found = nn.Linear(1, classes, bias=False)
        self.bias = nn.Parameter(torch.zeros(classes))

    def forward_all(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        maps = {}
        h = x
        for name, layer in self.backbone.named_children():
            h = layer(h)
            if name in STAGES:
                maps[name] = h
        p = self.lateral["7"](maps["7"])
        for k in ("5", "3", "1"):
            p = self.smooth[k](F.interpolate(p, size=maps[k].shape[-2:], mode="bilinear", align_corners=False) + self.lateral[k](maps[k]))
        mask_logits = self.mask_head(p)

        size = maps["5"].shape[-2:]
        e = self.embed(torch.cat([maps["5"], F.interpolate(maps["7"], size=size, mode="bilinear", align_corners=False)], 1))
        # The classifier reads the outline but may not bend it: the outline is learned from the expert masks only.
        m = torch.sigmoid(mask_logits.float()).detach()
        inside = F.adaptive_avg_pool2d(m, size)
        ring = (F.max_pool2d(inside, 5, stride=1, padding=2) - inside).clamp(min=0)
        found = m.flatten(1).topk(max(1, m[0].numel() // 200), dim=1).values.mean(1, keepdim=True)

        def pool(w):
            return (e * w).sum((2, 3)) / (w.sum((2, 3)) + 1e-3)

        vectors = {"whole_image": e.mean((2, 3)), "lesion_inside": pool(inside), "surrounding_ring": pool(ring)}
        parts = {"whole_image": self.heads["whole_image"](vectors["whole_image"]), "lesion_found": self.found(found)}
        for k in ("lesion_inside", "surrounding_ring"):  # no lesion found -> no lesion evidence
            parts[k] = found * self.heads[k](vectors[k])
        evidence = torch.stack([parts[k] for k in EVIDENCE], 1)  # batch x evidence x classes
        return {"logits": evidence.sum(1) + self.bias, "evidence": evidence, "mask_logits": mask_logits, "found": found,
                "embedding": torch.cat([vectors["whole_image"], found * vectors["lesion_inside"]], 1)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)["logits"]


def mask_loss(mask_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pixel cross-entropy on every image, plus Dice overlap on images that contain a lesion."""
    logits = F.interpolate(mask_logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p, has = torch.sigmoid(logits).flatten(1), target.flatten(1).sum(1) > 0
    if not has.any():
        return bce
    t = target.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
    return bce + dice[has].mean()
