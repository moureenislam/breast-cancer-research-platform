"""Shared model, preprocessing, and data-loading code for training, evaluation, and the web backend."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "outputs" / "data" / "manifest.csv"
CLASSES = ["normal", "benign", "malignant"]
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Grad-CAM target: the last convolutional block of each backbone.
TARGET_LAYERS = {
    "efficientnet_b0": "features.8",
    "resnet50": "layer4",
    "densenet121": "features.denseblock4",
}


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, len(CLASSES)))
    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(CLASSES)))
    elif arch == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, len(CLASSES)))
    elif arch == "swin_t":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        model.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.head.in_features, len(CLASSES)))
    elif arch == "convnext_tiny":  # the own model's backbone alone; only used as the ablation baseline
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[2].in_features, len(CLASSES)))
    elif arch == "lesionnet":
        from lesionnet import LesionEvidenceNet

        model = LesionEvidenceNet(len(CLASSES), pretrained)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model


# Early, generic feature layers stay frozen at their ImageNet weights (standard transfer
# learning); only the later, task-specific blocks and the new classifier head are trained.
FROZEN_PREFIXES = {
    "efficientnet_b0": ("features.0.", "features.1.", "features.2.", "features.3."),
    "resnet50": ("conv1.", "bn1.", "layer1.", "layer2."),
    "densenet121": ("features.conv0.", "features.norm0.", "features.denseblock1.", "features.transition1.", "features.denseblock2.", "features.transition2."),
}


def freeze_early_layers(model: nn.Module, arch: str) -> tuple[int, int]:
    trainable = total = 0
    for name, param in model.named_parameters():
        param.requires_grad = not name.startswith(FROZEN_PREFIXES[arch])
        total += param.numel()
        trainable += param.numel() if param.requires_grad else 0
    return trainable, total


def load_image(path: str | Path) -> Image.Image:
    """Ultrasound frames are grayscale; replicate to 3 channels for ImageNet backbones."""
    with Image.open(path) as im:
        return im.convert("L").convert("RGB")


eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def read_manifest(split: str | None = None) -> list[dict]:
    with MANIFEST.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] != "excluded"]
    return [r for r in rows if split is None or r["split"] == split]


def load_mask(row: dict, size: tuple[int, int]) -> np.ndarray:
    """Union of all expert lesion masks for an image, resized to (width, height)."""
    mask = np.zeros((size[1], size[0]), dtype=bool)
    for rel in filter(None, row["masks"].split(";")):
        with Image.open(ROOT / rel) as m:
            mask |= np.asarray(m.convert("L").resize(size, Image.NEAREST)) > 127
    return mask


class BUSIDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], transform, cache_size: int = 256):
        self.rows = rows
        self.transform = transform
        # Pre-load images once at a modest size: the dataset is small and this keeps CPU training fast.
        self.images = [load_image(ROOT / r["image"]).resize((cache_size, cache_size), Image.BILINEAR) for r in rows]
        self.labels = [CLASSES.index(r["label"]) for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        return self.transform(self.images[i]), self.labels[i]
