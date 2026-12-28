"""Look for lookalike pictures that ended up on both sides of the fixed split (test vs development).

prepare_data.py grouped duplicates with a 64-bit hash. This is a second, independent check: correlation of the
64 px pictures, also after mirroring. It changes nothing; it writes outputs/v3/leakage_check.json and a contact
sheet (outputs/v3/leakage_pairs.png) so that people can look at the pairs.
"""
from __future__ import annotations

import json
import re

import numpy as np
from PIL import Image, ImageDraw

from common import ROOT, load_image, read_manifest

OUT = ROOT / "outputs" / "v3"
LEVELS = (0.99, 0.97, 0.95, 0.92, 0.90)


def vectors(rows: list[dict], mirror: bool = False) -> np.ndarray:
    a = np.stack([np.asarray(load_image(ROOT / r["image"]).convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32) for r in rows])
    a = (a[:, :, ::-1] if mirror else a).reshape(len(rows), -1)
    a = a - a.mean(1, keepdims=True)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def related(a: list[dict], b: list[dict]) -> np.ndarray:
    """True where two pictures probably show the same lesion: nearly identical, or clearly alike, same class and close file numbers
    (neighbouring BUSI numbers are often views of one patient). Set too wide on purpose: a false match only costs a training image."""
    d = vectors(b)
    sim = np.maximum(vectors(a) @ d.T, vectors(a, mirror=True) @ d.T)
    number = lambda rows: np.array([int(re.search(r"\((\d+)\)", r["image"]).group(1)) for r in rows])
    label = lambda rows: np.array([r["label"] for r in rows])
    close = (np.abs(number(a)[:, None] - number(b)[None]) <= 10) & (label(a)[:, None] == label(b)[None])
    return (sim >= 0.95) | (close & (sim >= 0.85))


def main() -> None:
    test, dev = read_manifest("test"), read_manifest("train") + read_manifest("val")
    d = vectors(dev)
    sim = np.maximum(vectors(test) @ d.T, vectors(test, mirror=True) @ d.T)
    best, near = sim.max(1), sim.argmax(1)
    order = np.argsort(-best)
    name = lambda r: r["image"].rsplit("/", 1)[-1]
    result = {"test_images": len(test), "test_images_with_lookalike": {str(t): int((best >= t).sum()) for t in LEVELS},
              "removed_from_v3_training": sorted(name(dev[j]) for j in np.flatnonzero(related(test, dev).any(0))),
              "median_best": float(np.median(best)),
              "pairs": [{"test": name(test[i]), "development": name(dev[near[i]]), "correlation": round(float(best[i]), 3)} for i in order[:40]]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leakage_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    sheet = Image.new("RGB", (6 * 330, 4 * 190), "white")
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(order[:24]):
        x0, y0 = k % 6 * 330, k // 6 * 190
        for j, r in enumerate((test[i], dev[near[i]])):
            sheet.paste(load_image(ROOT / r["image"]).resize((160, 160)), (x0 + j * 162, y0 + 16))
        draw.text((x0, y0 + 2), f"{name(test[i])} | {name(dev[near[i]])} | {best[i]:.3f}", fill="black")
    sheet.save(OUT / "leakage_pairs.png")
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}))


if __name__ == "__main__":
    main()
