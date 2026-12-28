"""Version 3 training on the graphics card: five models, one recipe, grouped 5-fold cross-validation.

Everything that has to be chosen (image size, vote weights, calibration, limits) is chosen from the
out-of-fold predictions on the development images (train + val of the fixed split, minus lookalikes of test
images). Test pictures are read only to remove those lookalikes; they are never trained on or scored here. The number of epochs is fixed, so no fold picks its own best epoch.

  python train_v3.py cv    --arch swin_t --size 224      -> outputs/v3/cv/<arch>_<size>.npz + one checkpoint per fold
  python train_v3.py final --arch swin_t --size 224      -> outputs/v3/models/<arch>.pt, trained on all development images
  python train_v3.py bench --arch swin_t --size 224      -> seconds per epoch
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from check_leakage import related
from common import CLASSES, MEAN, ROOT, STD, build_model, load_image, load_mask, read_manifest
from lesionnet import mask_loss
from train import set_seed

OUT = ROOT / "outputs" / "v3"
ARCHS_V3 = ["efficientnet_b0", "resnet50", "densenet121", "swin_t", "lesionnet"]
FOLDS, SEED = 5, 42
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BACKBONE_LR = {"efficientnet_b0": 3e-4, "resnet50": 1e-4, "densenet121": 1e-4, "swin_t": 5e-5, "lesionnet": 5e-5, "convnext_tiny": 5e-5}
HEAD_PREFIXES = ("classifier", "fc", "head.", "lateral", "smooth", "mask_head", "embed", "heads", "found", "bias")


def development_rows() -> list[dict]:
    """Train + val of the fixed split, without pictures that seem to show the same lesion as a test image."""
    rows = read_manifest("train") + read_manifest("val")
    leaked = related(read_manifest("test"), rows).any(0)
    return [r for r, bad in zip(rows, leaked) if not bad]


def fold_ids(rows: list[dict]) -> np.ndarray:
    """Same folds for every model. Duplicate pictures always stay together in one fold."""
    y = [CLASSES.index(r["label"]) for r in rows]
    link = related(rows, rows) | np.array([[bool(a["dup_group"]) and a["dup_group"] == b["dup_group"] for b in rows] for a in rows])
    groups = connected_components(link, directed=False)[1]
    ids = np.empty(len(rows), int)
    for k, (_, held) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y, groups)):
        ids[held] = k
    return ids


def frame(row: dict, size: int) -> Image.Image:
    img = load_image(ROOT / row["image"])
    if size == 224:  # identical to the path used by versions 1 and 2
        img = img.resize((256, 256), Image.BILINEAR)
    return img.resize((size, size), Image.BILINEAR)


def load(rows: list[dict], size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = np.stack([np.asarray(frame(r, size).convert("L")) for r in rows])
    m = np.stack([load_mask(r, (size, size)) for r in rows])
    y = [CLASSES.index(r["label"]) for r in rows]
    return (torch.from_numpy(x).float().div(255)[:, None].to(DEV), torch.from_numpy(m).float()[:, None].to(DEV), torch.tensor(y, device=DEV))


def normalise(x: torch.Tensor) -> torch.Tensor:
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x.expand(-1, 3, -1, -1) - mean) / std


def augment(x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Small random turn, zoom, shift, mirror, brightness/contrast/gamma and speckle; the outline moves with the image."""
    n = len(x)

    def u(lo, hi):
        return torch.empty(n, device=x.device).uniform_(lo, hi)

    a, s, r = u(-15, 15) * math.pi / 180, u(0.8, 1.1), u(0.9, 1.1)
    flip = torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([flip * s * r * a.cos(), -s * a.sin(), u(-0.1, 0.1)], 1),
                         torch.stack([flip * s * a.sin(), s / r * a.cos(), u(-0.1, 0.1)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    m = (F.grid_sample(m, grid, padding_mode="reflection", align_corners=False) > 0.5).float()
    v = [k.view(-1, 1, 1, 1) for k in (u(0.8, 1.2), u(-0.1, 0.1), u(0.8, 1.25), u(0, 0.08))]
    x = ((x.clamp(1e-4, 1) ** v[2] - 0.5) * v[0] + 0.5 + v[1]) * (1 + v[3] * torch.randn_like(x))
    return x.clamp(0, 1), m


@torch.inference_mode()
def predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Logits from one plain pass, exactly what the web app does."""
    model.eval()
    return torch.cat([model(normalise(b)).float() for b in x.split(64)])


def fit(arch: str, x, m, y, epochs: int, seed: int, batch: int = 16) -> nn.Module:
    set_seed(seed)
    model = build_model(arch).to(DEV)
    head = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES)]
    body = [p for n, p in model.named_parameters() if not n.startswith(HEAD_PREFIXES)]
    lr = BACKBONE_LR[arch]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": 5e-4}], weight_decay=0.02)
    steps = epochs * (len(x) // batch)
    warm = max(1, steps // 15)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm))))
    counts = torch.bincount(y, minlength=len(CLASSES)).float()
    criterion = nn.CrossEntropyLoss(weight=counts.sum() / (len(CLASSES) * counts), label_smoothing=0.05)
    ema = copy.deepcopy(model).eval()
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x), device=DEV)[:len(x) // batch * batch].split(batch):
            xb, mb = augment(x[idx], m[idx])
            with torch.autocast(DEV.type, dtype=torch.bfloat16):
                if arch == "lesionnet":
                    out = model.forward_all(normalise(xb))
                    loss = criterion(out["logits"].float(), y[idx]) + mask_loss(out["mask_logits"], mb)
                else:
                    loss = criterion(model(normalise(xb)).float(), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():  # running average of the weights: steadier than the last step
                for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.lerp_(p, 0.01) if e.is_floating_point() else e.copy_(p)
    return ema


def save(model: nn.Module, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cv", "final", "bench"])
    parser.add_argument("--arch", required=True, choices=[*ARCHS_V3, "convnext_tiny"])
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    rows = development_rows()
    x, m, y = load(rows, args.size)
    tag = f"{args.arch}_{args.size}"
    started = time.perf_counter()

    if args.mode == "bench":
        fit(args.arch, x, m, y, 1, SEED)
        t = time.perf_counter()
        fit(args.arch, x, m, y, 2, SEED)
        print(f"{tag}: {(time.perf_counter() - t) / 2:.1f} s/epoch, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        return

    if args.mode == "final":
        model = fit(args.arch, x, m, y, args.epochs, SEED)
        save(model, OUT / "models" / f"{args.arch}.pt")
        info = {"arch": args.arch, "size": args.size, "epochs": args.epochs, "images": len(rows), "seed": SEED,
                "minutes": round((time.perf_counter() - started) / 60, 1)}
        (OUT / "models" / f"{args.arch}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(info, flush=True)
        return

    folds, logits = fold_ids(rows), torch.zeros(len(rows), len(CLASSES))
    for k in range(FOLDS):
        train, held = (torch.from_numpy(np.flatnonzero(c)).to(DEV) for c in (folds != k, folds == k))
        model = fit(args.arch, x[train], m[train], y[train], args.epochs, SEED + k)
        logits[held.cpu()] = predict(model, x[held]).cpu()
        save(model, OUT / "cv" / f"{tag}_fold{k}.pt")
        pred = logits[held.cpu()].argmax(1).numpy()
        truth = y[held].cpu().numpy()
        print(f"[{tag}] fold {k}: accuracy {(pred == truth).mean():.3f}  F1 {f1_score(truth, pred, average='macro'):.3f}  "
              f"({(time.perf_counter() - started) / 60:.1f} min)", flush=True)
    np.savez(OUT / "cv" / f"{tag}.npz", logits=logits.numpy(), y=y.cpu().numpy(), folds=folds, images=[r["image"] for r in rows])
    pred, truth = logits.argmax(1).numpy(), y.cpu().numpy()
    print(f"[{tag}] ALL FOLDS: accuracy {(pred == truth).mean():.3f}  F1 {f1_score(truth, pred, average='macro'):.3f}  "
          f"malignant found {(pred[truth == 2] == 2).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
