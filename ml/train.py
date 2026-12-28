"""Step 2 - fine-tune an ImageNet-pretrained backbone on the BUSI training split.

Model selection uses the validation split only (macro F1). The test split is never
touched here; it is used once, by evaluate.py, after the final model is chosen.

Usage:  python train.py --arch efficientnet_b0 [--epochs 25] [--benchmark]
Writes: outputs/models/<arch>.pt           best weights (by validation macro F1)
        outputs/models/<arch>_history.json per-epoch loss/accuracy/F1 and timings
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from common import CLASSES, ROOT, BUSIDataset, build_model, eval_transform, freeze_early_layers, read_manifest, train_transform

OUT = ROOT / "outputs" / "models"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds += logits.argmax(1).tolist()
            targets += y.tolist()
    n = len(targets)
    return {
        "loss": total_loss / n,
        "accuracy": float(np.mean(np.array(preds) == np.array(targets))),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=["efficientnet_b0", "resnet50", "densenet121"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark", action="store_true", help="time a few batches and exit")
    args = parser.parse_args()

    set_seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    train_ds = BUSIDataset(read_manifest("train"), train_transform)
    val_ds = BUSIDataset(read_manifest("val"), eval_transform)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=32)

    # Class-weighted loss counters the imbalance (benign images outnumber normal ~3:1).
    counts = np.bincount(train_ds.labels, minlength=len(CLASSES))
    weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    model = build_model(args.arch)
    trainable, total = freeze_early_layers(model, args.arch)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    if args.benchmark:
        model.train()
        start = time.perf_counter()
        for k, (x, y) in enumerate(train_loader):
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if k == 4:
                break
        per_batch = (time.perf_counter() - start) / 5
        print(f"{args.arch}: {per_batch:.2f}s/batch, ~{per_batch * len(train_loader) / 60:.1f} min/epoch (train only)")
        return

    history = {"arch": args.arch, "args": vars(args), "class_weights": weights.tolist(),
               "trainable_parameters": trainable, "total_parameters": total,
               "train_images": len(train_ds), "val_images": len(val_ds), "epochs": []}
    best_f1, best_epoch, stale = -1.0, 0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion)
        scheduler.step()
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "seconds": round(time.perf_counter() - t0, 1)}
        history["epochs"].append(row)
        improved = val_metrics["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, stale = val_metrics["macro_f1"], epoch, 0
            torch.save(model.state_dict(), OUT / f"{args.arch}.pt")
        else:
            stale += 1
        print(f"[{args.arch}] epoch {epoch:2d}  train loss {train_metrics['loss']:.3f} acc {train_metrics['accuracy']:.3f}  "
              f"val loss {val_metrics['loss']:.3f} acc {val_metrics['accuracy']:.3f} F1 {val_metrics['macro_f1']:.3f}"
              f"{'  *best' if improved else ''}  ({row['seconds']}s)", flush=True)
        if stale >= args.patience:
            print(f"[{args.arch}] early stop: no validation improvement for {args.patience} epochs", flush=True)
            break
    history.update(best_epoch=best_epoch, best_val_macro_f1=best_f1, total_minutes=round((time.perf_counter() - started) / 60, 1))
    (OUT / f"{args.arch}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[{args.arch}] done: best val macro F1 {best_f1:.3f} at epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
