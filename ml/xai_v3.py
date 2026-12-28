"""Heatmaps, image features and lesion outlines of the five version 3 models (batched, any device).

`python xai_v3.py` uses the cross-validation models on the pictures they did not train on to
  - choose Grad-CAM or Grad-CAM++ for each model (highest pointing game, then heat inside the lesion),
  - set the 'unfamiliar image' limit (2nd percentile of the similarity to the nearest training image),
  - measure how well LesionEvidenceNet draws the lesion.
Writes outputs/v3/explain_settings.json. No test image is used.
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, ROOT, build_model, load_mask
from train_v3 import ARCHS_V3, DEV, FOLDS, OUT, development_rows, fold_ids, load, normalise
from xai_eval import METHODS, localisation, summarise

GRID = 224  # every heatmap is compared and combined on this grid, whatever the model's input size
TARGETS = {"efficientnet_b0": "features.8", "resnet50": "layer4", "densenet121": "features.denseblock4",
           "swin_t": "features.7", "lesionnet": "embed", "convnext_tiny": "features.7"}
QUANTILE = 0.02


def head_of(arch: str, net: torch.nn.Module) -> torch.nn.Module:
    return getattr(net, {"resnet50": "fc", "swin_t": "head"}.get(arch, "classifier"))


class Explained:
    """One trained model: logits, heatmaps for its own class, unit-length image features and (own model) the outline."""

    def __init__(self, arch: str, weights, device=DEV):
        self.arch, self.device = arch, device
        self.net = build_model(arch, pretrained=False)
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval().to(device)
        self.saved = {}
        dict(self.net.named_modules())[TARGETS[arch]].register_forward_hook(self._keep)
        if arch != "lesionnet":
            head_of(arch, self.net).register_forward_pre_hook(lambda _m, i: self.saved.__setitem__("features", i[0].detach()))

    def _keep(self, _module, _inputs, output):
        self.saved["acts"] = output

    def run(self, x: torch.Tensor, methods: tuple[str, ...] = ()) -> dict:
        """x: batch x 1 x H x W in [0, 1]."""
        x = normalise(x.to(self.device))
        with torch.set_grad_enabled(bool(methods)):
            full = self.net.forward_all(x) if self.arch == "lesionnet" else {"logits": self.net(x)}
            logits = full["logits"]
            out = {"logits": logits.detach().float().cpu().numpy()}
            features = full["embedding"] if self.arch == "lesionnet" else self.saved["features"].flatten(1)
            out["features"] = F.normalize(features.detach().float(), dim=1).cpu().numpy()
            if self.arch == "lesionnet":
                out["evidence"] = full["evidence"].detach().float().cpu().numpy()
                out["found"] = full["found"].detach().float().cpu().numpy()[:, 0]
                out["mask"] = torch.sigmoid(F.interpolate(full["mask_logits"].detach().float(), size=(GRID, GRID), mode="bilinear", align_corners=False))[:, 0].cpu().numpy()
            if methods:
                acts = self.saved["acts"]
                grads = torch.autograd.grad(logits.gather(1, logits.argmax(1, keepdim=True)).sum(), acts)[0]
                if self.arch == "swin_t":  # channels are last in Swin
                    acts, grads = acts.permute(0, 3, 1, 2), grads.permute(0, 3, 1, 2)
                out["cams"] = {m: heatmap(acts.detach(), grads, m) for m in methods}
        return out

    def run_all(self, x: torch.Tensor, methods: tuple[str, ...] = (), batch: int = 32) -> dict:
        parts = [self.run(b, methods) for b in x.split(batch)]
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "cams"}
        if methods:
            out["cams"] = {m: np.concatenate([p["cams"][m] for p in parts]) for m in methods}
        return out


def heatmap(acts: torch.Tensor, grads: torch.Tensor, method: str) -> np.ndarray:
    if method == "gradcam++":
        g2, g3 = grads ** 2, grads ** 3
        denom = 2 * g2 + (acts * g3).sum((2, 3), keepdim=True)
        w = (g2 / torch.where(denom != 0, denom, torch.ones_like(denom)) * F.relu(grads)).sum((2, 3), keepdim=True)
    else:
        w = grads.mean((2, 3), keepdim=True)
    cam = F.interpolate(F.relu((w * acts).sum(1, keepdim=True)).float(), size=(GRID, GRID), mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin((1, 2), keepdim=True)
    top = cam.amax((1, 2), keepdim=True)
    return torch.where(top > 0, cam / top.clamp(min=1e-12), cam).cpu().numpy()


def dice(pred: np.ndarray, mask: np.ndarray) -> float:
    return float(2 * (pred & mask).sum() / max(1, pred.sum() + mask.sum()))


def outline_quality(masks: np.ndarray, truth: np.ndarray) -> dict:
    """masks: predicted probabilities; truth: expert outlines (empty for normal images)."""
    has, drawn = truth.any((1, 2)), masks >= 0.5
    d = np.array([dice(a, b) for a, b in zip(drawn[has], truth[has])])
    return {"lesion_images": int(has.sum()), "mean_dice": float(d.mean()), "median_dice": float(np.median(d)),
            "lesions_missed_dice_below_0.1": int((d < 0.1).sum()),
            "normal_images": int((~has).sum()), "normal_images_with_a_false_outline": int((drawn[~has].mean((1, 2)) > 0.002).sum())}


def main() -> None:
    size = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))["size"]
    rows = development_rows()
    folds = fold_ids(rows)
    x, _, y = load(rows, size)
    masks = np.stack([load_mask(r, (GRID, GRID)) for r in rows])
    chosen, emb, outlines = {}, {}, np.zeros((len(rows), GRID, GRID), np.float32)
    for arch in ARCHS_V3:
        loc = {m: [] for m in METHODS}
        emb[arch] = []
        for k in range(FOLDS):
            model = Explained(arch, OUT / "cv" / f"{arch}_{size}_fold{k}.pt")
            held = np.flatnonzero(folds == k)
            out = model.run_all(x[torch.from_numpy(held).to(DEV)], tuple(METHODS))
            for m in METHODS:
                loc[m] += [localisation(c, masks[i]) for c, i in zip(out["cams"][m], held) if masks[i].any()]
            if arch == "lesionnet":
                outlines[held] = out["mask"]
            emb[arch].append((out["features"], model.run_all(x[torch.from_numpy(np.flatnonzero(folds != k)).to(DEV)])["features"]))
        scores = {m: summarise(v) for m, v in loc.items()}
        best = max(METHODS, key=lambda m: (scores[m]["pointing_game"], scores[m]["energy_inside"]))
        chosen[arch] = {"split": "out-of-fold development images", "rule": "highest pointing game, then energy inside the lesion", "scores": scores, "selected_method": best}
        print(arch, best, {m: round(s["pointing_game"], 3) for m, s in scores.items()}, flush=True)
    nearest = np.concatenate([(sum(emb[a][k][0] @ emb[a][k][1].T for a in ARCHS_V3) / len(ARCHS_V3)).max(1) for k in range(FOLDS)])
    result = {"heatmap_methods": chosen, "familiarity_threshold": float(np.quantile(nearest, QUANTILE)),
              "familiarity_rule": "2nd percentile of the similarity to the nearest training image, out-of-fold", "outline_out_of_fold": outline_quality(outlines, masks)}
    (OUT / "explain_settings.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "heatmap_methods"}, indent=1))


if __name__ == "__main__":
    main()
