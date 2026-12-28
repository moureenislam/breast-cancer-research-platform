"""Runs one analysis: all models in parallel -> weighted vote -> result rule -> heatmaps -> similar reference images.

The arithmetic is the one ml/decide_v3.py and ml/evaluate_v3.py measured; tests/test_ml_pipeline.py checks that both agree.
"""
from __future__ import annotations

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from app.ml.explainability import GRID, GradCAM, outline_image, overlay_image
from app.ml.explanation_text import explain, warnings_for
from app.ml.lesionnet import EVIDENCE
from app.ml.model import LoadedModel, MemberModel, load_model
from app.ml.preprocessing import load_ultrasound, model_frame, to_tensor
from app.ml.rule import decide

WORKERS = 5
MIN_LESION_AREA = 0.002  # smaller outlines count as "no lesion drawn", as in ml/xai_v3.py outline_quality()
# Hooks are placed on the shared models, so one analysis runs at a time.
_inference_lock = threading.Lock()
# Share the processor between the models; with the default (all cores each) running them in parallel is slower
# than running them one after another.
torch.set_num_threads(max(1, torch.get_num_threads() // WORKERS))
_pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="model", initializer=torch.set_num_threads, initargs=(torch.get_num_threads(),))


@dataclass
class AnalysisResult:
    predicted_class: str
    outcome: str
    probabilities: dict[str, float]
    model_name: str
    model_version: str
    processing_ms: int
    details: dict
    explanation_key: str = ""
    files: list[str] = field(default_factory=list)


@dataclass
class MemberOutput:
    cam: np.ndarray
    probs: np.ndarray
    features: np.ndarray
    evidence: np.ndarray | None = None   # own model only: evidence x classes, plus the bias in the last row
    outline: np.ndarray | None = None    # own model only: chance of "lesion" for every point of the grid


def _chances(member: MemberModel, logits: torch.Tensor) -> np.ndarray:
    return torch.softmax(logits[0].double() / member.temperature, 0).numpy()


def _run_member(member: MemberModel, x: torch.Tensor) -> MemberOutput:
    """Heatmap for the model's own class, calibrated chances and unit-length image features."""
    captured, full = [], {}
    if member.head is not None:
        handle = member.head.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0].detach()[0]))
        forward = lambda: member.network(x)  # noqa: E731
    else:
        handle = None

        def forward():
            full.update(member.network.forward_all(x))
            return full["logits"]
    try:
        cam, logits = GradCAM(member.network, member.target_layer, member.architecture == "swin_t")(forward, member.xai_method)
    finally:
        if handle:
            handle.remove()
    features = (captured[0] if captured else full["embedding"].detach()[0]).numpy()
    out = MemberOutput(cam, _chances(member, logits), features / np.linalg.norm(features))
    if full:
        out.evidence = torch.cat([full["evidence"].detach()[0], member.network.bias.detach()[None]]).numpy()
        mask = F.interpolate(full["mask_logits"].detach(), size=(GRID, GRID), mode="bilinear", align_corners=False)
        out.outline = torch.sigmoid(mask)[0, 0].numpy()
    return out


def _probabilities(member: MemberModel, x: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return _chances(member, member.network(x))


def _position(weight: np.ndarray) -> str:
    yy, xx = np.indices(weight.shape)
    total = weight.sum() or 1.0
    row = ("upper", "middle", "lower")[min(2, int((weight * yy).sum() / total / weight.shape[0] * 3))]
    col = ("left", "centre", "right")[min(2, int((weight * xx).sum() / total / weight.shape[1] * 3))]
    return "centre" if (row, col) == ("middle", "centre") else f"{row} {col}"


def _measure_lesion(outline: np.ndarray, image: Image.Image) -> dict | None:
    """Size of the outline our own model drew, in pixels of the uploaded image. None if it drew no lesion."""
    area = outline >= 0.5
    if area.mean() <= MIN_LESION_AREA:
        return None
    rows, cols = np.flatnonzero(area.any(1)), np.flatnonzero(area.any(0))
    width = (cols[-1] - cols[0] + 1) / GRID * image.width
    height = (rows[-1] - rows[0] + 1) / GRID * image.height
    return {"area_fraction": round(float(area.mean()), 4), "width_px": round(width), "height_px": round(height),
            "width_to_height": round(width / height, 2), "position": _position(area.astype(float)),
            "certainty": round(float(outline[area].mean()), 3)}


def _similar(loaded: LoadedModel, embedding: np.ndarray, development_split: str | None) -> tuple[dict, float]:
    library = loaded.references
    similarity = library.embeddings @ embedding
    if development_split:  # do not offer the uploaded picture itself as its own reference
        similarity = np.where(similarity > 0.999, -1.0, similarity)
    order = np.argsort(-similarity)

    def entry(i) -> dict:
        return {"id": library.items[i]["id"], "label": library.items[i]["label"], "outlined": library.items[i]["outlined"], "similarity": round(float(similarity[i]), 3)}

    return {"nearest": [entry(i) for i in order[:5]],
            "per_class": {c: [entry(i) for i in order if library.items[i]["label"] == c][:2] for c in loaded.classes}}, float(similarity[order[0]])


def run_analysis(study_path: Path, explanation_dir: Path) -> AnalysisResult:
    """File keys in the result are relative to explanation_dir's parent."""
    loaded = load_model()
    image = load_ultrasound(study_path)
    small = model_frame(image, loaded.input_size)
    x = to_tensor(small)
    weights = np.array([m.weight for m in loaded.members])
    with _inference_lock:
        started = time.perf_counter()
        outputs = list(_pool.map(lambda m: _run_member(m, x), loaded.members))
        probs = np.stack([o.probs for o in outputs])
        decision = decide(probs, weights, loaded.classes, loaded.decision_limit)
        agreeing = [i for i, p in enumerate(probs) if int(p.argmax()) == decision.index]
        cam = np.average([outputs[i].cam for i in agreeing], axis=0, weights=weights[agreeing])
        cam = cam / cam.max() if cam.max() > 0 else cam
        area = cam >= loaded.highlight_level

        # Does the highlighted area matter? Blur only that area and ask the models again.
        soft = small.filter(ImageFilter.GaussianBlur(loaded.blur_radius))
        mask = Image.fromarray((area * 255).astype(np.uint8)).resize(small.size, Image.NEAREST)
        blurred = to_tensor(Image.composite(soft, small, mask))
        after = weights @ np.stack(list(_pool.map(lambda m: _probabilities(m, blurred), loaded.members)))
        processing_ms = round((time.perf_counter() - started) * 1000)

    development_split = loaded.references.used_in_development.get(hashlib.sha256(study_path.read_bytes()).hexdigest())
    references, nearest = _similar(loaded, np.concatenate([o.features for o in outputs]) / np.sqrt(len(outputs)), development_split)
    as_dict = lambda p: {name: round(float(v), 6) for name, v in zip(loaded.classes, p)}  # noqa: E731
    predicted, chance = loaded.classes[decision.index], float(decision.mean[decision.index])
    run, folder = uuid4().hex, explanation_dir.name
    own = next((o for o in outputs if o.outline is not None), None)
    lesion = _measure_lesion(own.outline, image) if own else None
    details = {
        "schema": 2,
        "votes_for_result": decision.votes, "models_total": len(loaded.members), "majority": decision.share > 0.5,
        "vote_weight": round(decision.share, 4), "decision_limit": loaded.decision_limit,
        "models": [{"architecture": m.architecture, "name": m.name, "predicted_class": loaded.classes[int(o.probs.argmax())], "probabilities": as_dict(o.probs),
                    "weight": round(m.weight, 4), "xai_method": m.xai_method, "explanation_key": f"{folder}/{run}_{m.architecture}.png"} for m, o in zip(loaded.members, outputs)],
        "outline_key": f"{folder}/{run}_outline.png",
        "highlight": {"position": _position(np.where(area, cam, 0)), "area_fraction": round(float(area.mean()), 4)},
        "blur_check": {"before": round(chance, 6), "after": round(float(after[decision.index]), 6)},
        "references": references,
        "familiarity": {"similarity": round(nearest, 3), "unfamiliar": nearest < loaded.familiarity_threshold and development_split is None},
        "development_split": development_split,
        "lesion": lesion,
    }
    if own:
        details["evidence"] = {name: as_dict(values) for name, values in zip([*EVIDENCE, "starting_point"], own.evidence)}
        details["lesion_key"] = f"{folder}/{run}_lesion.png"
    details["warnings"] = warnings_for(predicted, decision.outcome, chance, details)
    details["explanation"] = explain(predicted, decision.outcome, as_dict(decision.mean), details)

    pictures = {f"{folder}/{run}.png": overlay_image(image, cam), details["outline_key"]: outline_image(image, area)}
    pictures.update({d["explanation_key"]: overlay_image(image, o.cam) for d, o in zip(details["models"], outputs)})
    if own:
        pictures[details["lesion_key"]] = outline_image(image, own.outline >= 0.5, colour=(0, 220, 255))
    explanation_dir.mkdir(parents=True, exist_ok=True)
    try:
        for key, picture in pictures.items():
            picture.save(explanation_dir.parent / key, format="PNG")
    except Exception:
        for key in pictures:
            (explanation_dir.parent / key).unlink(missing_ok=True)
        raise
    return AnalysisResult(predicted_class=predicted, outcome=decision.outcome, probabilities=as_dict(decision.mean), model_name=loaded.name,
                          model_version=loaded.version, processing_ms=processing_ms, details=details, explanation_key=f"{folder}/{run}.png", files=list(pictures))
