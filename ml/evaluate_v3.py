"""Score the final version 3 system on the 114 test images, after every setting has been fixed.

Fixed beforehand from out-of-fold development predictions: image size, calibration, vote weights, the result rule and
its limit (decision.json), the heatmap method of each model and the 'unfamiliar' limit (explain_settings.json).
The same 114 images were already scored in versions 1 and 2, so this test set is not untouched; the cross-validation
results are the second, larger source of evidence.

Writes outputs/v3/evaluation.json, test_predictions.csv, tables.tex, figures/*.png and reference/.
"""
from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.stats import binomtest

import plotstyle
from common import CLASSES, ROOT, load_mask, read_manifest
from duplicates import groups
from decide_v3 import STATUSES, combine, describe, scores, status
from ensemble import BLUR_RADIUS, HIGHLIGHT, build_references, evaluate_references, sha256, unrelated_images
import ensemble
from evaluate import metrics, plot_confusion
from plotstyle import INK_2, plt
from sklearn.metrics import roc_auc_score
from train_v3 import ARCHS_V3, DEV, OUT, development_rows, frame, load
from xai_eval import SEED, center_prior, localisation, summarise
from xai_v3 import GRID, Explained, outline_quality

FIG = OUT / "figures"
NAMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "densenet121": "DenseNet121", "swin_t": "Swin-T", "lesionnet": "LesionEvidenceNet (ours)"}
MAL = CLASSES.index("malignant")


def vote_metrics(y: np.ndarray, c: dict) -> dict:
    """Class-based metrics follow the weighted vote; ranking (AUC) follows the weighted average chance."""
    r = metrics(y, np.eye(len(CLASSES))[c["pred"]])
    r["macro_roc_auc_ovr"] = float(roc_auc_score(y, c["mean"], multi_class="ovr", average="macro"))
    for k, name in enumerate(CLASSES):
        r["per_class"][name]["roc_auc_ovr"] = float(roc_auc_score(y == k, c["mean"][:, k]))
    r["ece"] = metrics(y, c["mean"])["ece"]
    return r


def bootstrap(y: np.ndarray, c: dict, group: np.ndarray, repeats: int = 2000) -> dict:
    """95% intervals. Whole duplicate groups are drawn, because copies of one picture are not independent."""
    rng, members = np.random.default_rng(SEED), [np.flatnonzero(group == g) for g in np.unique(group)]
    draws = []
    while len(draws) < repeats:
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[i])) == len(CLASSES):
            draws.append(scores(y[i], c["pred"][i], c["mean"][i]))
    return {{"macro_auc": "macro_roc_auc_ovr"}.get(k, k): [float(np.percentile([d[k] for d in draws], q)) for q in (2.5, 97.5)] for k in draws[0]}


def one_per_lesion(y: np.ndarray, c: dict, group: np.ndarray) -> dict:
    """The same scores when copies of one picture count as one picture."""
    size = np.bincount(group)[group]
    weight = 1 / size
    right = c["pred"] == y
    return {"lesions": int(len(np.unique(group))), "accuracy": float((right * weight).sum() / weight.sum()),
            "malignant_sensitivity": float(((c["pred"] == MAL) * weight)[y == MAL].sum() / weight[y == MAL].sum())}


def tensor(frames: list[Image.Image]) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(f.convert("L")) for f in frames])).float().div(255)[:, None].to(DEV)


def combined_heatmaps(outs: list[dict], methods: list[str], c: dict, w: np.ndarray) -> np.ndarray:
    cams = np.stack([o["cams"][m] for o, m in zip(outs, methods)], 1)  # images x models x grid x grid
    use = (c["votes"] == c["pred"][:, None]) * w
    cam = (cams * use[:, :, None, None]).sum(1) / use.sum(1)[:, None, None]
    top = cam.max((1, 2), keepdims=True)
    return np.where(top > 0, cam / np.where(top > 0, top, 1), cam)


def blur_test(models, frames, cams, c, t, w, size) -> dict:
    """Blur the highlighted area; control = the same shape moved to three random places."""
    rng = np.random.default_rng(SEED)
    area = cams >= HIGHLIGHT
    soft = [f.filter(ImageFilter.GaussianBlur(BLUR_RADIUS * size / 224)) for f in frames]

    def chance(masks):
        x = tensor([Image.composite(s, f, Image.fromarray((a * 255).astype(np.uint8)).resize(f.size, Image.NEAREST)) for s, f, a in zip(soft, frames, masks)])
        z = np.stack([m.run_all(x)["logits"] for m in models], 1)
        return combine(z, t, w)["mean"][np.arange(len(frames)), c["pred"]]

    drops = c["chance"] - chance(area)
    controls = np.mean([c["chance"] - chance([np.roll(a, tuple(rng.integers(40, GRID - 40, 2)), (0, 1)) for a in area]) for _ in range(3)], axis=0)
    diff = drops - controls
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return {"n": len(drops), "highlight_level": HIGHLIGHT, "blur_radius_px": round(BLUR_RADIUS * size / 224), "mean_drop_highlighted": float(drops.mean()),
            "mean_drop_same_shape_elsewhere": float(controls.mean()), "difference_ci95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)],
            "images_where_highlighted_matters_more": float((diff > 0).mean())}


def previous_version(y: np.ndarray, pred: np.ndarray) -> dict:
    """The version 2 vote on the same images, with an exact McNemar test of the difference."""
    members = [ensemble.Member(a) for a in ensemble.ARCHS]
    x = torch.stack([ensemble.eval_transform(ensemble.frame(r)) for r in read_manifest("test")])
    probs, _ = ensemble.run_split(members, x)
    old = np.array([ensemble.vote(p)[0] for p in probs])
    better, worse = int(((pred == y) & (old != y)).sum()), int(((pred != y) & (old == y)).sum())
    r = metrics(y, np.eye(3)[old])
    return {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "malignant_sensitivity": r["malignant_vs_rest"]["sensitivity"],
            "fixed_by_v3": better, "broken_by_v3": worse, "mcnemar_exact_p": float(binomtest(better, better + worse).pvalue) if better + worse else 1.0}


def plot_models(single: dict, vote: dict) -> None:
    measures = [("accuracy", "Accuracy"), ("macro_f1", "F1"), ("macro_roc_auc_ovr", "ROC-AUC")]
    colours = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#3a3a3a"]
    entries = [(NAMES[a], single[a]) for a in ARCHS_V3] + [("Weighted vote", vote)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, ((label, r), colour) in enumerate(zip(entries, colours)):
        bars = ax.bar(np.arange(len(measures)) + (i - 2.5) * 0.14, [r[k] for k, _ in measures], width=0.125, color=colour, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
    ax.set_xticks(range(len(measures)), [l for _, l in measures])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Test-set score"); ax.grid(axis="x", visible=False)
    ax.set_title("Each model and the weighted vote on the 114 test images", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.savefig(FIG / "models_v3.png"); plt.close(fig)


def plot_rule(cv: dict, test: dict) -> None:
    """Where malignant and other images end up under the result rule."""
    labels = {"malignant": "Malignant", "possible_malignant": "Possible malignant", "inconclusive": "Inconclusive", "clear": "Benign / normal"}
    colours = {"malignant": "#d03b3b", "possible_malignant": "#eda100", "inconclusive": "#4a3aa7", "clear": "#2a78d6"}
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    rows = [("Test: other images", test["other_images"]), ("Test: malignant images", test["malignant_images"]),
            ("Cross-validation: other images", cv["other_images"]), ("Cross-validation: malignant images", cv["malignant_images"])]
    for i, (_, counts) in enumerate(rows):
        total, left = sum(counts.values()), 0.0
        for s in STATUSES:
            share = counts[s] / total
            ax.barh(i, share, left=left, height=0.55, color=colours[s], edgecolor="white", linewidth=2, label=labels[s] if i == 0 else None)
            if share > 0.05:
                ax.text(left + share / 2, i, str(counts[s]), ha="center", va="center", fontsize=8, color="black" if s == "possible_malignant" else "white")
            left += share
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(0, 1); ax.grid(False)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("What the user sees (numbers = images)", loc="left"); ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.14), fontsize=8)
    fig.savefig(FIG / "result_rule.png"); plt.close(fig)


def plot_examples(rows, frames, outs, cams, c, y, stat) -> None:
    own = outs[ARCHS_V3.index("lesionnet")]
    pick = [np.flatnonzero((y == MAL) & (stat == "malignant"))[:1], np.flatnonzero((y == 1) & (stat == "clear"))[:1],
            np.flatnonzero((y == MAL) & (stat == "possible_malignant"))[:1], np.flatnonzero((y != MAL) & (stat != "clear"))[:1]]
    pick = [int(p[0]) for p in pick if len(p)]
    fig, axes = plt.subplots(len(pick), 3, figsize=(7.2, 2.5 * len(pick)), squeeze=False)
    shown = {"malignant": "malignant", "possible_malignant": "possible malignant", "inconclusive": "inconclusive"}
    for ax_row, i in zip(axes, pick):
        gray = np.asarray(frames[i].convert("L").resize((GRID, GRID)))
        truth = load_mask(rows[i], (GRID, GRID))
        for ax, title in zip(ax_row, (f"True: {CLASSES[y[i]]}\nShown: {shown.get(stat[i], CLASSES[c['pred'][i]])}", "Heatmap of the vote", "Outline by our model (blue)")):
            ax.imshow(gray, cmap="gray"); ax.set_title(title, loc="left", fontsize=8); ax.axis("off")
        if truth.any():
            ax_row[0].contour(truth, levels=[0.5], colors="#ffd600", linewidths=1.4)
        ax_row[1].imshow(cams[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        if (own["mask"][i] >= 0.5).any():
            ax_row[2].contour(own["mask"][i], levels=[0.5], colors="#00dcff", linewidths=1.4)
    fig.suptitle("Test examples (yellow = expert outline)", x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(FIG / "examples_v3.png"); plt.close(fig)


def latex(result: dict) -> str:
    def line(name, w, r, cv):
        return (f"{name} & {w} & {cv['accuracy']:.3f} & {cv['macro_f1']:.3f} & {r['accuracy']:.3f} & {r['macro_precision']:.3f} & {r['macro_recall']:.3f} & {r['macro_f1']:.3f} & "
                f"{r['macro_roc_auc_ovr']:.3f} & {r['malignant_vs_rest']['sensitivity']:.3f} \\\\")
    cv, t = result["cross_validation"], result["test"]
    body = "\n".join(line(NAMES[a], f"{result['weights'][a]:.2f}", result["single"][a], cv["models"][a]) for a in ARCHS_V3)
    pc = "\n".join(f"{n.title()} & {v['precision']:.3f} & {v['recall_sensitivity']:.3f} & {v['specificity']:.3f} & {v['f1']:.3f} & {v['roc_auc_ovr']:.3f} & {v['support']} \\\\" for n, v in t["per_class"].items())
    return ("% generated by evaluate_v3.py\n\\begin{tabular}{lccccccccc}\n\\hline\n & & \\multicolumn{2}{c}{Cross-validation} & \\multicolumn{6}{c}{Test set} \\\\\nModel & Weight & Acc. & F1 & Acc. & Prec. & Recall & F1 & AUC & Mal. sens. \\\\\n\\hline\n"
            + body + "\n\\hline\n" + line("Weighted vote", "1.00", t, cv["vote"]) + "\n\\hline\n\\end{tabular}\n\n"
            "\\begin{tabular}{lcccccc}\n\\hline\nClass & Precision & Recall & Specificity & F1 & ROC-AUC & Images \\\\\n\\hline\n" + pc + "\n\\hline\n\\end{tabular}\n")


def main() -> None:
    plotstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    decision = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    explain = json.loads((OUT / "explain_settings.json").read_text(encoding="utf-8"))
    size, limit, alarm = decision["size"], decision["limit"], decision["alarm"]
    t, w = (np.array([decision[k][a] for a in ARCHS_V3]) for k in ("temperature", "weight"))
    methods = [explain["heatmap_methods"][a]["selected_method"] for a in ARCHS_V3]
    models = [Explained(a, OUT / "models" / f"{a}.pt") for a in ARCHS_V3]

    dev, test = development_rows(), read_manifest("test")
    x_dev, _, _ = load(dev, size)
    x, _, yt = load(test, size)
    y, frames = yt.cpu().numpy(), [frame(r, size) for r in test]
    truth = np.stack([load_mask(r, (GRID, GRID)) for r in test])
    embed = lambda batch: np.concatenate([m.run_all(batch)["features"] for m in models], 1) / np.sqrt(len(models))

    outs = [m.run_all(x, (k,)) for m, k in zip(models, methods)]
    z = np.stack([o["logits"] for o in outs], 1)
    c = combine(z, t, w)
    vote, stat, correct = vote_metrics(y, c), status(c, limit, alarm), c["pred"] == y
    cams = combined_heatmaps(outs, methods, c, w)
    emb = np.concatenate([o["features"] for o in outs], 1) / np.sqrt(len(models))

    ensemble.REF = OUT / "reference"
    items, ref_emb = build_references(dev, embed(x_dev))
    labels = np.array([CLASSES.index(i["label"]) for i in items])
    odd = unrelated_images()
    odd_near = (embed(tensor([f.resize((size, size), Image.BILINEAR) for f in odd.values()])) @ ref_emb.T).max(1)
    threshold, near = explain["familiarity_threshold"], (emb @ ref_emb.T).max(1)

    group = groups([r["image"] for r in test])
    lesion, agree = truth.any((1, 2)), (c["votes"] == c["pred"][:, None]).sum(1)
    chosen = next(o for o in decision["status_options"] if o["limit"] == limit and o["alarm"] == alarm)
    result = {
        "members": ARCHS_V3, "size": size, "limit": limit, "alarm": alarm, "development_images": len(dev), "weights": decision["weight"], "temperature": decision["temperature"],
        "cross_validation": {"n": decision["scored_images"], "ablation": decision["ablation"], "models": {a: decision["models"][f"{a}_{size}"] for a in ARCHS_V3}, "vote": decision["combinations"][f"all five {size}"],
                             "combinations": decision["combinations"], "result_rule": chosen, "outline": explain["outline_out_of_fold"]},
        "single": {a: metrics(y, c["p"][:, j]) for j, a in enumerate(ARCHS_V3)},
        "test": vote, "test_ci95": bootstrap(y, c, group), "test_one_per_lesion": one_per_lesion(y, c, group), "result_rule": describe(y, c, limit, alarm),
        "agreement": {str(k): {"n": int((agree == k).sum()), "correct": int(correct[agree == k].sum()), "accuracy": float(correct[agree == k].mean())} for k in sorted(set(agree.tolist()))},
        "previous_version": previous_version(y, c["pred"]),
        "heatmap_methods": explain["heatmap_methods"],
        "heatmaps": {"localisation_test_lesion_images": {"ensemble": summarise([localisation(a, b) for a, b in zip(cams[lesion], truth[lesion])]),
                                                          "center": summarise([localisation(center_prior(), b) for b in truth[lesion]])},
                     "blur_test": blur_test(models, frames, cams, c, t, w, size)},
        "outline": outline_quality(outs[ARCHS_V3.index("lesionnet")]["mask"], truth),
        "references": {"images": len(items), "class_counts": {n: int((labels == k).sum()) for k, n in enumerate(CLASSES)}, "test": evaluate_references(labels, ref_emb, y, emb)},
        "familiarity": {"threshold": threshold, "rule": explain["familiarity_rule"], "test_images_flagged": int((near < threshold).sum()), "test_images": len(y),
                        "unrelated_images": {k: {"similarity": float(s), "flagged": bool(s < threshold)} for k, s in zip(odd, odd_near)}},
        "published_duplicates": json.loads((OUT / "published_duplicates.json").read_text(encoding="utf-8")),
        "leakage_check": {k: v for k, v in json.loads((OUT / "leakage_check.json").read_text(encoding="utf-8")).items() if k != "pairs"},
    }
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "tables.tex").write_text(latex(result), encoding="utf-8")
    np.save(OUT / "reference" / "embeddings.npy", ref_emb.astype(np.float16))
    used = {sha256(ROOT / r["image"]): "train" for r in dev}
    (OUT / "reference" / "index.json").write_text(json.dumps({"items": items, "used_in_development": used}), encoding="utf-8")
    with (OUT / "test_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["image", "true", "voted", "shown", "chance", *ARCHS_V3, *(f"chance_{n}" for n in CLASSES)])
        for i, r in enumerate(test):
            out.writerow([r["image"], r["label"], CLASSES[c["pred"][i]], stat[i], f"{c['chance'][i]:.4f}", *(CLASSES[v] for v in c["votes"][i]), *(f"{v:.4f}" for v in c["mean"][i])])
    plot_confusion(vote["confusion_matrix"], "Confusion matrix - weighted vote (test set)", FIG / "confusion_matrix_v3.png")
    plot_models(result["single"], vote)
    plot_rule(chosen, result["result_rule"])
    plot_examples(test, frames, outs, cams, c, y, stat)

    print(f"{'model':18s} acc   F1    AUC   mal.sens")
    for a in ARCHS_V3:
        r = result["single"][a]
        print(f"{a:18s} {r['accuracy']:.3f} {r['macro_f1']:.3f} {r['macro_roc_auc_ovr']:.3f} {r['malignant_vs_rest']['sensitivity']:.3f}")
    print(f"{'WEIGHTED VOTE':18s} {vote['accuracy']:.3f} {vote['macro_f1']:.3f} {vote['macro_roc_auc_ovr']:.3f} {vote['malignant_vs_rest']['sensitivity']:.3f}")
    print(json.dumps({k: result[k] for k in ("test_ci95", "test_one_per_lesion", "result_rule", "agreement", "previous_version", "heatmaps", "outline", "references", "familiarity")}, indent=1))


if __name__ == "__main__":
    main()
