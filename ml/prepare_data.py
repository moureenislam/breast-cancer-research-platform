"""Step 1 - inspect the BUSI dataset, find duplicates, and create a fixed split.

Reads   ml/data/raw/Dataset_BUSI_with_GT/{benign,malignant,normal}/*.png
Writes  ml/outputs/data/manifest.csv       one row per image (split, class, mask files, stats)
        ml/outputs/data/dataset_summary.json counts, image-size stats, duplicate groups

Duplicate handling: exact duplicates (same pixels) and near duplicates (difference
hash within a small Hamming distance) are grouped, and every group is assigned to
a single split so the same picture can never appear in both training and test data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "Dataset_BUSI_with_GT"
OUT = ROOT / "outputs" / "data"
CLASSES = ["normal", "benign", "malignant"]
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
NEAR_DUP_BITS = 4  # Hamming distance on a 64-bit difference hash


def dhash(img: Image.Image, size: int = 8) -> int:
    small = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def find(parent: dict, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for label in CLASSES:
        folder = RAW / label
        for path in sorted(folder.glob("*.png")):
            if "_mask" in path.stem:
                continue
            masks = sorted(p for p in folder.glob("*_mask*.png") if re.fullmatch(re.escape(path.stem) + r"_mask(_\d+)?", p.stem))
            with Image.open(path) as im:
                im.load()
                arr = np.asarray(im.convert("RGB"), dtype=np.int16)
                chroma = float(np.abs(arr - arr.mean(axis=2, keepdims=True)).mean())
                pixel_md5 = hashlib.md5(np.asarray(im.convert("L")).tobytes()).hexdigest()
                records.append({
                    "image": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "label": label,
                    "masks": ";".join(str(m.relative_to(ROOT)).replace("\\", "/") for m in masks),
                    "width": im.width,
                    "height": im.height,
                    "mode": im.mode,
                    "chroma": round(chroma, 3),
                    "md5": pixel_md5,
                    "dhash": dhash(im),
                })

    # Group exact and near duplicates with union-find.
    parent = {i: i for i in range(len(records))}
    by_md5 = defaultdict(list)
    for i, r in enumerate(records):
        by_md5[r["md5"]].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            parent[find(parent, j)] = find(parent, idx[0])
    near_pairs = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if bin(records[i]["dhash"] ^ records[j]["dhash"]).count("1") <= NEAR_DUP_BITS:
                near_pairs.append((i, j))
                parent[find(parent, j)] = find(parent, i)
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(parent, i)].append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    cross_label = [g for g in dup_groups if len({records[i]["label"] for i in g}) > 1]

    # The same picture filed under two different classes has no trustworthy label:
    # exclude every image in such a group from training and evaluation.
    split_of = {i: "excluded" for g in cross_label for i in g}

    # Group-aware stratified split: shuffle groups per label, fill splits by quota.
    rng = random.Random(SEED)
    for label in CLASSES:
        label_groups = [g for g in groups.values() if g not in cross_label and records[g[0]]["label"] == label]
        rng.shuffle(label_groups)
        total = sum(len(g) for g in label_groups)
        targets = {s: f * total for s, f in SPLIT_FRACTIONS.items()}
        filled = {s: 0 for s in SPLIT_FRACTIONS}
        for g in label_groups:
            split = max(SPLIT_FRACTIONS, key=lambda s: targets[s] - filled[s])
            filled[split] += len(g)
            for i in g:
                split_of[i] = split

    for i, r in enumerate(records):
        r["split"] = split_of[i]
        r["dup_group"] = find(parent, i) if len(groups[find(parent, i)]) > 1 else ""

    fields = ["image", "label", "split", "masks", "width", "height", "mode", "chroma", "md5", "dup_group"]
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    widths = np.array([r["width"] for r in records])
    heights = np.array([r["height"] for r in records])
    chroma = np.array([r["chroma"] for r in records])
    summary = {
        "source": "Kaggle: aryashah2k/breast-ultrasound-images-dataset (Dataset_BUSI_with_GT)",
        "images": len(records),
        "mask_files": sum(len(r["masks"].split(";")) for r in records if r["masks"]),
        "images_with_multiple_masks": sum(1 for r in records if r["masks"].count(";") >= 1),
        "class_counts": dict(Counter(r["label"] for r in records)),
        "split_counts": {s: dict(Counter(r["label"] for r in records if r["split"] == s)) for s in [*SPLIT_FRACTIONS, "excluded"]},
        "usable_images": sum(1 for r in records if r["split"] != "excluded"),
        "image_size": {
            "width_min": int(widths.min()), "width_median": float(np.median(widths)), "width_max": int(widths.max()),
            "height_min": int(heights.min()), "height_median": float(np.median(heights)), "height_max": int(heights.max()),
        },
        "modes": dict(Counter(r["mode"] for r in records)),
        "chroma": {"median": float(np.median(chroma)), "p99": float(np.percentile(chroma, 99)), "max": float(chroma.max())},
        "exact_duplicate_sets": sum(1 for idx in by_md5.values() if len(idx) > 1),
        "near_duplicate_pairs": len(near_pairs),
        "duplicate_groups": len(dup_groups),
        "images_in_duplicate_groups": sum(len(g) for g in dup_groups),
        "cross_label_duplicate_groups": [[f'{records[i]["label"]}/{Path(records[i]["image"]).name}' for i in g] for g in cross_label],
        "split_seed": SEED,
        "near_duplicate_threshold_bits": NEAR_DUP_BITS,
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
