"""Loads the verified classifiers and the reference library named in config/model_contract.json (fail closed)."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass

import numpy as np
import torch
from fastapi import HTTPException
from torch import nn
from torchvision import models

from app.ml.contract import contract_file, get_contract, readiness
from app.ml.lesionnet import LesionEvidenceNet


def build_architecture(arch: str, num_classes: int) -> nn.Module:
    """Same heads as ml/common.py build_model (weights come from the checkpoint, not ImageNet)."""
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    elif arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    elif arch == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, num_classes))
    elif arch == "swin_t":
        model = models.swin_t(weights=None)
        model.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.head.in_features, num_classes))
    elif arch == "lesionnet":
        model = LesionEvidenceNet(num_classes, pretrained=False)
    else:
        raise ValueError(f"Unsupported architecture in contract: {arch}")
    return model


@dataclass
class MemberModel:
    network: nn.Module
    architecture: str
    name: str
    target_layer: str
    xai_method: str
    weight: float       # share of the vote
    temperature: float  # calibration: logits are divided by this

    @property
    def head(self) -> nn.Module | None:
        """The layer whose input is the image feature vector (our own model returns its features itself)."""
        return None if self.architecture == "lesionnet" else getattr(self.network, {"resnet50": "fc", "swin_t": "head"}.get(self.architecture, "classifier"))


@dataclass
class ReferenceLibrary:
    items: list[dict]
    embeddings: np.ndarray            # unit-length rows, same order as items
    used_in_development: dict[str, str]  # SHA-256 of every training/validation image -> split


@dataclass
class LoadedModel:
    members: list[MemberModel]
    references: ReferenceLibrary
    classes: list[str]
    name: str
    version: str
    input_size: int
    decision_limit: float
    familiarity_threshold: float
    highlight_level: float
    blur_radius: int


_lock = threading.Lock()
_cached: tuple[tuple, LoadedModel] | None = None


def load_model() -> LoadedModel:
    global _cached
    contract = get_contract()
    ready, blockers = readiness(contract)
    if not ready:
        raise HTTPException(503, {"message": "AI inference is not available: the model contract is not satisfied", "blockers": blockers})
    info, refs, settings = contract["model"], contract["references"], contract["inference"]
    key = (*(m["checkpoint"]["sha256"] for m in info["members"]), refs["index_sha256"], refs["embeddings_sha256"])
    with _lock:
        if _cached and _cached[0] == key:
            return _cached[1]
        classes = list(info["classes"])
        members = []
        for m in info["members"]:
            network = build_architecture(m["architecture"], len(classes))
            network.load_state_dict(torch.load(contract_file(m["checkpoint"]["path"]), map_location="cpu", weights_only=True))
            network.eval()
            members.append(MemberModel(network, m["architecture"], m["name"], m["target_layer"], m["xai_method"], float(m["weight"]), float(m["temperature"])))
        folder = contract_file(refs["path"])
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        embeddings = np.load(folder / "embeddings.npy", allow_pickle=False).astype(np.float32)
        loaded = LoadedModel(
            members=members, references=ReferenceLibrary(index["items"], embeddings, index["used_in_development"]),
            classes=classes, name=info["name"], version=info["version"],
            input_size=int(contract["input"]["size"]), decision_limit=float(settings["decision_limit"]), familiarity_threshold=float(settings["familiarity_threshold"]),
            highlight_level=float(settings["highlight_level"]), blur_radius=int(settings["blur_radius_px"]),
        )
        _cached = (key, loaded)
        return loaded