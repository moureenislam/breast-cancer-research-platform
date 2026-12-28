"""Step 4 - evaluate the explanations (Grad-CAM and Grad-CAM++) of the selected model.

Localisation (test images that contain a lesion, i.e. benign + malignant, vs expert masks):
  pointing game  - is the heatmap's peak inside the lesion (8 px tolerance at 224 px)?
  energy inside  - share of total heatmap mass that falls inside the lesion
  IoU@0.5        - overlap between heatmap >= 0.5 and the lesion mask
  baseline       - a fixed centred Gaussian "explanation" that ignores the image; an
                   explanation is only informative if it beats this.
Faithfulness (all test images): blank the 20% most important pixels according to the
heatmap and measure the drop in the predicted-class probability, compared with blanking
20% of pixels at random. A faithful explanation causes the larger drop.

Writes outputs/xai/: xai_metrics.json, xai_table.tex, figures/*.png
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F

import plotstyle
from common import CLASSES, IMAGE_SIZE, ROOT, TARGET_LAYERS, build_model, eval_transform, load_image, load_mask, read_manifest
from gradcam import GradCAM, overlay
from plotstyle import INK, INK_2, MODEL_LABELS, SERIES, plt

OUT = ROOT / "outputs" / "xai"
FIG = OUT / "figures"
METHODS = ["gradcam", "gradcam++"]
METHOD_LABELS = {"gradcam": "Grad-CAM", "gradcam++": "Grad-CAM++", "center": "Centre baseline"}
TOLERANCE_PX = 8
DELETE_FRACTION = 0.20
SEED = 42


def binary_dilation(mask: np.ndarray, radius: int) -> np.ndarray:
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    return F.max_pool2d(t, kernel_size=2 * radius + 1, stride=1, padding=radius)[0, 0].numpy() > 0


def center_prior(size: int = IMAGE_SIZE, sigma: float = 0.25) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1) - 0.5
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return g / g.max()


def localisation(cam: np.ndarray, mask: np.ndarray) -> dict:
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    tolerant = binary_dilation(mask, TOLERANCE_PX)
    binar = cam >= 0.5
    union = (binar | mask).sum()
    return {
        "pointing_hit": bool(tolerant[peak]),
        "energy_inside": float((cam * mask).sum() / cam.sum()) if cam.sum() > 0 else 0.0,
        "iou": float((binar & mask).sum() / union) if union else 0.0,
    }


def deletion_drop(model, x: torch.Tensor, cam: np.ndarray, cls: int, rng) -> tuple[float, float]:
    with torch.inference_mode():
        base = torch.softmax(model(x), 1)[0, cls].item()
        k = int(DELETE_FRACTION * cam.size)
        top = np.zeros(cam.size, dtype=bool); top[np.argsort(cam.ravel())[-k:]] = True
        xt = x.clone(); xt[0, :, torch.from_numpy(top.reshape(cam.shape))] = 0.0  # 0 = dataset mean after normalisation
        drop_cam = base - torch.softmax(model(xt), 1)[0, cls].item()
        drops = []
        for _ in range(3):
            rnd = np.zeros(cam.size, dtype=bool); rnd[rng.choice(cam.size, k, replace=False)] = True
            xr = x.clone(); xr[0, :, torch.from_numpy(rnd.reshape(cam.shape))] = 0.0
            drops.append(base - torch.softmax(model(xr), 1)[0, cls].item())
    return drop_cam, float(np.mean(drops))


def summarise(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "pointing_game": float(np.mean([r["pointing_hit"] for r in rows])),
        "energy_inside": float(np.mean([r["energy_inside"] for r in rows])),
        "iou": float(np.mean([r["iou"] for r in rows])),
    }


def main() -> None:
    plotstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    selected = json.loads((ROOT / "outputs" / "eval" / "metrics.json").read_text(encoding="utf-8"))["selected_model"]
    model = build_model(selected, pretrained=False)
    model.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"{selected}.pt", map_location="cpu"))
    model.eval()
    cammer = GradCAM(model, TARGET_LAYERS[selected])
    prior = center_prior()
    rng = np.random.default_rng(SEED)

    per_image, loc = [], {m: [] for m in [*METHODS, "center"]}
    loc_correct = {m: [] for m in METHODS}
    faith = {m: {"cam": [], "random": []} for m in METHODS}
    for row in read_manifest("test"):
        img = load_image(ROOT / row["image"])
        x = eval_transform(img)[None]
        true = CLASSES.index(row["label"])
        mask = load_mask(row, (IMAGE_SIZE, IMAGE_SIZE))
        rec = {"image": row["image"], "true": row["label"]}
        for m in METHODS:
            cam, probs, pred = cammer(x, method=m)
            rec["pred"], rec["confidence"] = CLASSES[pred], float(probs[pred])
            rec[m] = cam
            d_cam, d_rnd = deletion_drop(model, x, cam, pred, rng)
            faith[m]["cam"].append(d_cam); faith[m]["random"].append(d_rnd)
            if mask.any():
                score = localisation(cam, mask)
                loc[m].append(score)
                if pred == true:
                    loc_correct[m].append(score)
        if mask.any():
            loc["center"].append(localisation(prior, mask))
            rec["lesion_fraction"] = float(mask.mean())
        rec["mask"] = mask
        per_image.append(rec)

    results = {
        "model": selected,
        "target_layer": TARGET_LAYERS[selected],
        "tolerance_px": TOLERANCE_PX,
        "delete_fraction": DELETE_FRACTION,
        "mean_lesion_area_fraction": float(np.mean([r["lesion_fraction"] for r in per_image if "lesion_fraction" in r])),
        "localisation_all_lesion_images": {m: summarise(v) for m, v in loc.items()},
        "localisation_correctly_classified": {m: summarise(v) for m, v in loc_correct.items()},
        "faithfulness_deletion": {m: {"mean_drop_top20_cam": float(np.mean(v["cam"])), "mean_drop_random20": float(np.mean(v["random"])),
                                      "images_where_cam_drop_exceeds_random": float(np.mean(np.array(v["cam"]) > np.array(v["random"]))),
                                      "n": len(v["cam"])} for m, v in faith.items()},
    }
    (OUT / "xai_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # LaTeX table
    la = results["localisation_all_lesion_images"]
    rows = "\n".join(f"{METHOD_LABELS[m]} & {la[m]['pointing_game']:.3f} & {la[m]['energy_inside']:.3f} & {la[m]['iou']:.3f} & "
                     + (f"{results['faithfulness_deletion'][m]['mean_drop_top20_cam']:.3f} & {results['faithfulness_deletion'][m]['mean_drop_random20']:.3f}" if m in METHODS else "-- & --")
                     + " \\\\" for m in [*METHODS, "center"])
    (OUT / "xai_table.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n\\caption{Quantitative evaluation of the explanations of " + MODEL_LABELS[selected] +
        f" on the test set. Localisation uses the {la['gradcam']['n']} test images with an expert lesion mask; deletion uses all test images "
        f"(probability drop after blanking the 20\\% most important pixels vs 20\\% random pixels).}}\n\\label{{tab:xai}}\n"
        "\\begin{tabular}{lccccc}\n\\hline\nMethod & Pointing game & Energy in lesion & IoU@0.5 & Drop (top 20\\%) & Drop (random 20\\%) \\\\\n\\hline\n"
        + rows + "\n\\hline\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")

    plot_localisation(results, FIG / "xai_localisation.png")
    plot_examples(per_image, selected, FIG / "xai_examples.png")
    print(json.dumps({k: v for k, v in results.items() if k != "model"}, indent=2))


def plot_localisation(results: dict, path) -> None:
    la = results["localisation_all_lesion_images"]
    measures = [("pointing_game", "Pointing game"), ("energy_inside", "Energy in lesion"), ("iou", "IoU@0.5")]
    methods = [*METHODS, "center"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        xs = np.arange(len(measures)) + (i - 1) * w
        ax.bar(xs, [la[m][k] for k, _ in measures], width=w - 0.03, color=SERIES[i], label=METHOD_LABELS[m])
    ax.set_xticks(range(len(measures)), [l for _, l in measures])
    ax.set_ylim(0, 1); ax.set_ylabel("Score (higher = closer to lesion)"); ax.grid(axis="x", visible=False)
    ax.set_title("Do the heatmaps point at the expert-marked lesion?", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.savefig(path); plt.close(fig)


def plot_examples(per_image: list[dict], selected: str, path) -> None:
    lesion = [r for r in per_image if r["mask"].any()]
    pick = []
    for want_true, correct in (("malignant", True), ("malignant", True), ("benign", True), ("malignant", False), ("benign", False)):
        for r in lesion:
            if r in pick:
                continue
            if r["true"] == want_true and (r["pred"] == r["true"]) == correct:
                pick.append(r); break
    normal = [r for r in per_image if r["true"] == "normal" and r["pred"] == "normal"]
    if normal:
        pick.append(normal[0])
    fig, axes = plt.subplots(len(pick), 3, figsize=(7.2, 2.5 * len(pick)), squeeze=False)
    for i, r in enumerate(pick):
        gray = np.asarray(Image.open(ROOT / r["image"]).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))
        axes[i, 0].imshow(gray, cmap="gray")
        if r["mask"].any():
            axes[i, 0].contour(r["mask"], levels=[0.5], colors=[SERIES[2]], linewidths=1.5)
        verdict = "correct" if r["pred"] == r["true"] else "WRONG"
        axes[i, 0].set_title(f"True: {r['true']}\nPredicted: {r['pred']} ({r['confidence']:.0%}, {verdict})", loc="left", fontsize=8)
        for j, m in enumerate(METHODS, start=1):
            axes[i, j].imshow(overlay(gray, r[m]))
            if r["mask"].any():
                axes[i, j].contour(r["mask"], levels=[0.5], colors="white", linewidths=1)
            axes[i, j].set_title(METHOD_LABELS[m], loc="left", fontsize=8)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"{MODEL_LABELS[selected]} explanations on test images (outline = expert lesion mask)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main()
