"""Step 5 - the three models working together (majority vote), as the web app runs them.

Rules, fixed before the test split is scored and never tuned on it:
  class       - the class predicted by at least 2 of the 3 models. If all three disagree, the class with
                the highest mean probability is reported and the result is flagged as inconclusive.
  chance      - mean of the three models' probabilities.
  heatmap     - mean of the heatmaps of the models that voted for the reported class. The method for each
                model (Grad-CAM or Grad-CAM++) is chosen on the VALIDATION split.
  references  - training images only, one per duplicate group. Similarity = cosine similarity of the
                models' own image features.
  unfamiliar  - an upload is flagged when it is less similar to its nearest reference than 98% of the
                VALIDATION images are.

Writes outputs/ensemble/: ensemble_metrics.json, ensemble_tables.tex, figures/*.png, and the reference
library (reference/), which export_model.py publishes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score, roc_auc_score

import plotstyle
from common import CLASSES, IMAGE_SIZE, MEAN, ROOT, STD, TARGET_LAYERS, build_model, eval_transform, load_image, load_mask, read_manifest
from evaluate import ARCHS, BOOTSTRAP, metrics, plot_confusion
from gradcam import GradCAM
from plotstyle import MODEL_LABELS, SERIES, plt
from xai_eval import METHODS, SEED, center_prior, localisation, summarise

OUT = ROOT / "outputs" / "ensemble"
FIG = OUT / "figures"
REF = OUT / "reference"
MAL = CLASSES.index("malignant")
HIGHLIGHT = 0.5       # heatmap level that counts as "highlighted"
BLUR_RADIUS = 16      # px at 224 px; removes the detail of an area but keeps its brightness
FAMILIARITY_QUANTILE = 0.02
REF_MAX_SIDE = 480


def vote(probs: np.ndarray) -> tuple[int, int]:
    """probs: models x classes -> (class index, number of models that voted for it)."""
    votes = np.bincount(probs.argmax(1), minlength=probs.shape[1])
    if votes.max() >= 2:
        return int(votes.argmax()), int(votes.max())
    return int(probs.mean(0).argmax()), 1


class Member:
    """One trained model with its heatmap hook and a hook that records its image features."""

    def __init__(self, arch: str):
        self.arch = arch
        self.net = build_model(arch, pretrained=False)
        self.net.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"{arch}.pt", map_location="cpu"))
        self.net.eval()
        self.cammer = GradCAM(self.net, TARGET_LAYERS[arch])
        self.features = None
        head = self.net.fc if arch == "resnet50" else self.net.classifier
        head.register_forward_pre_hook(self._save)

    def _save(self, _module, inputs):
        self.features = inputs[0].detach()

    def predict(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        with torch.inference_mode():
            p = torch.softmax(self.net(x), 1).numpy()
        f = self.features.numpy()
        return p, f / np.linalg.norm(f, axis=1, keepdims=True)


def frame(row: dict) -> Image.Image:
    """The 224 px input image, resized exactly as in training and in the web app (256 px first)."""
    return load_image(ROOT / row["image"]).resize((256, 256), Image.BILINEAR).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)


def run_split(members: list[Member], x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """-> probabilities (images x models x classes), embeddings (images x features, unit length)."""
    out = [[m.predict(b) for b in x.split(32)] for m in members]
    probs = np.stack([np.concatenate([p for p, _ in o]) for o in out], axis=1)
    emb = np.concatenate([np.concatenate([f for _, f in o]) for o in out], axis=1) / np.sqrt(len(members))
    return probs, emb


def vote_metrics(y: np.ndarray, probs: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """Metrics where the class comes from the vote and the ranking (AUC) from the mean probability."""
    voted = [vote(p) for p in probs]
    pred, votes = np.array([v[0] for v in voted]), np.array([v[1] for v in voted])
    mean = probs.mean(1)
    result = metrics(y, np.eye(len(CLASSES))[pred])  # every class-based metric follows the vote
    result["macro_roc_auc_ovr"] = float(roc_auc_score(y, mean, multi_class="ovr", average="macro"))
    for k, name in enumerate(CLASSES):
        result["per_class"][name]["roc_auc_ovr"] = float(roc_auc_score(y == k, mean[:, k]))
    conf = mean[np.arange(len(y)), pred]
    edges, ece = np.linspace(0, 1, 11), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    result["ece"] = float(ece)
    return result, pred, votes


def bootstrap(y: np.ndarray, pred: np.ndarray, mean: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    stats = {"accuracy": [], "macro_f1": [], "macro_roc_auc_ovr": [], "malignant_sensitivity": []}
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < len(CLASSES):
            continue
        stats["accuracy"].append((pred[i] == y[i]).mean())
        stats["macro_f1"].append(f1_score(y[i], pred[i], average="macro"))
        stats["macro_roc_auc_ovr"].append(roc_auc_score(y[i], mean[i], multi_class="ovr", average="macro"))
        stats["malignant_sensitivity"].append((pred[i][y[i] == MAL] == MAL).mean())
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def share(mask: np.ndarray, correct: np.ndarray) -> dict:
    return {"n": int(mask.sum()), "correct": int(correct[mask].sum()), "accuracy": float(correct[mask].mean()) if mask.any() else None}


def choose_methods(members: list[Member], rows: list[dict], x: torch.Tensor) -> dict:
    chosen = {}
    for m in members:
        scores = {k: [] for k in METHODS}
        for i, row in enumerate(rows):
            mask = load_mask(row, (IMAGE_SIZE, IMAGE_SIZE))
            if mask.any():
                for k in METHODS:
                    scores[k].append(localisation(m.cammer(x[i:i + 1], method=k)[0], mask))
        summary = {k: summarise(v) for k, v in scores.items()}
        best = max(METHODS, key=lambda k: (summary[k]["pointing_game"], summary[k]["energy_inside"]))
        chosen[m.arch] = {"split": "val", "rule": "highest pointing game, then energy inside the lesion", "scores": summary, "selected_method": best}
        print(f"heatmap method for {m.arch}: {best}", flush=True)
    return chosen


def blurred(img: Image.Image, area: np.ndarray) -> torch.Tensor:
    soft = img.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    return eval_transform(Image.composite(soft, img, Image.fromarray((area * 255).astype(np.uint8))))[None]


def evaluate_heatmaps(members, methods, rows, x, frames, probs) -> dict:
    rng = np.random.default_rng(SEED)
    prior = center_prior()
    loc, centre, drops, controls = [], [], [], []
    for i, row in enumerate(rows):
        cls, _ = vote(probs[i])
        cams = [m.cammer(x[i:i + 1], method=methods[m.arch]["selected_method"])[0] for j, m in enumerate(members) if probs[i, j].argmax() == cls]
        cam = np.mean(cams, axis=0)
        cam = cam / cam.max() if cam.max() > 0 else cam
        mask = load_mask(row, (IMAGE_SIZE, IMAGE_SIZE))
        if mask.any():
            loc.append(localisation(cam, mask)); centre.append(localisation(prior, mask))
        area = cam >= HIGHLIGHT
        base = probs[i].mean(0)[cls]

        def drop(a):
            b = blurred(frames[i], a)
            return base - np.mean([m.predict(b)[0][0, cls] for m in members])

        drops.append(drop(area))
        # Control: the same shape and size, moved to three random places (wrapping around the border).
        controls.append(np.mean([drop(np.roll(area, tuple(rng.integers(40, IMAGE_SIZE - 40, 2)), (0, 1))) for _ in range(3)]))
    drops, controls = np.array(drops), np.array(controls)
    diff = drops - controls
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOTSTRAP)]
    return {
        "localisation_test_lesion_images": {"ensemble": summarise(loc), "center": summarise(centre)},
        "blur_test": {"n": len(drops), "highlight_level": HIGHLIGHT, "blur_radius_px": BLUR_RADIUS,
                      "mean_drop_highlighted": float(drops.mean()), "mean_drop_same_shape_elsewhere": float(controls.mean()),
                      "difference_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      "images_where_highlighted_matters_more": float((diff > 0).mean())},
    }


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_references(rows: list[dict], emb: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """One image per duplicate group from the training split, with the expert lesion outline drawn on it."""
    if REF.exists():
        shutil.rmtree(REF)
    (REF / "images").mkdir(parents=True)
    seen, items, keep = set(), [], []
    for i, row in enumerate(rows):
        if row["dup_group"]:
            if row["dup_group"] in seen:
                continue
            seen.add(row["dup_group"])
        img = load_image(ROOT / row["image"])
        s = min(1.0, REF_MAX_SIDE / max(img.size))
        size = (round(img.width * s), round(img.height * s))
        arr = np.asarray(img.resize(size, Image.BILINEAR)).copy()
        mask = load_mask(row, size)
        if mask.any():
            m = Image.fromarray((mask * 255).astype(np.uint8))
            arr[(np.asarray(m.filter(ImageFilter.MaxFilter(3))) > 0) & (np.asarray(m.filter(ImageFilter.MinFilter(3))) == 0)] = (255, 214, 0)
        items.append({"id": len(items), "label": row["label"], "source": row["image"].rsplit("/", 1)[-1], "outlined": bool(mask.any())})
        Image.fromarray(arr).save(REF / "images" / f"{items[-1]['id']}.jpg", quality=88)
        keep.append(i)
    return items, emb[keep]


def evaluate_references(ref_labels: np.ndarray, ref_emb: np.ndarray, y: np.ndarray, emb: np.ndarray) -> dict:
    top = np.argsort(-(emb @ ref_emb.T), axis=1)[:, :5]
    match = ref_labels[top] == y[:, None]
    return {"n": len(y), "nearest_has_same_class": float(match[:, 0].mean()), "top5_same_class_share": float(match.mean()),
            "chance_level_top5": float(np.mean([(ref_labels == k).mean() for k in y]))}


def unrelated_images() -> dict[str, Image.Image]:
    """Grayscale images that are not ultrasound, to see whether the 'unfamiliar image' flag reacts."""
    from sklearn.datasets import load_sample_images

    rng = np.random.default_rng(SEED)
    out = {f"photo {i + 1}": Image.fromarray(a) for i, a in enumerate(load_sample_images().images)}
    out["random noise"] = Image.fromarray(rng.integers(0, 255, (300, 400), dtype=np.uint8))
    out["plain grey"] = Image.new("L", (400, 300), 110)
    page = np.full((400, 300), 245, np.uint8); page[40:360:14, 30:270] = 40
    out["text-like page"] = Image.fromarray(page)
    return {k: v.convert("L").convert("RGB").resize((256, 256), Image.BILINEAR).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR) for k, v in out.items()}


def latency(members: list[Member], x: torch.Tensor, methods: dict, runs: int = 20) -> dict:
    def one(m):
        return m.cammer(x, method=methods[m.arch]["selected_method"])

    result = {}
    # The web app divides the processor between the three models; the comparison lets each model use all of it in turn.
    all_threads = torch.get_num_threads()
    shared = max(1, all_threads // len(members))
    with ThreadPoolExecutor(len(members), initializer=torch.set_num_threads, initargs=(shared,)) as pool:
        for name, fn in (("parallel", lambda: list(pool.map(one, members))), ("one_after_another", lambda: [one(m) for m in members])):
            torch.set_num_threads(shared if name == "parallel" else all_threads)
            fn()
            t = []
            for _ in range(runs):
                s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
            result[f"{name}_ms_mean"] = float(np.mean(t))
    return result


def plot_all_models(single: dict, ens: dict) -> None:
    measures = [("accuracy", "Accuracy"), ("macro_precision", "Precision"), ("macro_recall", "Recall"), ("macro_f1", "F1"), ("macro_roc_auc_ovr", "ROC-AUC")]
    entries = [(MODEL_LABELS[a], single[a]["test"], SERIES[i]) for i, a in enumerate(ARCHS)] + [("Majority vote", ens, "#3a3a3a")]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, (label, res, colour) in enumerate(entries):
        xs = np.arange(len(measures)) + (i - 1.5) * 0.2
        bars = ax.bar(xs, [res[k] for k, _ in measures], width=0.18, color=colour, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
    ax.set_xticks(range(len(measures)), [l for _, l in measures])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Test-set score"); ax.grid(axis="x", visible=False)
    ax.set_title("Each model and the majority vote on the 114 test images", loc="left")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.savefig(FIG / "ensemble_comparison.png"); plt.close(fig)


def latex(single: dict, r: dict) -> str:
    def line(name, t):
        return (f"{name} & {t['accuracy']:.3f} & {t['macro_precision']:.3f} & {t['macro_recall']:.3f} & {t['macro_f1']:.3f} & "
                f"{t['macro_specificity']:.3f} & {t['macro_roc_auc_ovr']:.3f} & {t['malignant_vs_rest']['sensitivity']:.3f} \\\\")
    t = r["test"]
    rows = "\n".join([line(MODEL_LABELS[a], single[a]["test"]) for a in ARCHS] + ["\\hline", line("Majority vote (2 of 3)", t)])
    pc = "\n".join(f"{c.title()} & {v['precision']:.3f} & {v['recall_sensitivity']:.3f} & {v['specificity']:.3f} & {v['f1']:.3f} & {v['roc_auc_ovr']:.3f} & {v['support']} \\\\"
                   for c, v in t["per_class"].items())
    ci = r["test_ci95"]
    return ("\\begin{table}[htbp]\n\\centering\n\\caption{The three models and their majority vote on the test set (" + str(t["n"]) + " images).}\n\\label{tab:ensemble}\n"
            "\\begin{tabular}{lccccccc}\n\\hline\nModel & Accuracy & Precision & Recall & F1 & Specificity & ROC-AUC & Malignant sens. \\\\\n\\hline\n" + rows +
            "\n\\hline\n\\end{tabular}\n\\end{table}\n\n"
            "\\begin{table}[htbp]\n\\centering\n\\caption{Per-class test results of the majority vote. "
            f"Accuracy {t['accuracy']:.3f} (95\\% CI {ci['accuracy'][0]:.3f}--{ci['accuracy'][1]:.3f}), macro F1 {t['macro_f1']:.3f} (95\\% CI {ci['macro_f1'][0]:.3f}--{ci['macro_f1'][1]:.3f})."
            "}\n\\label{tab:ensemble-per-class}\n\\begin{tabular}{lcccccc}\n\\hline\nClass & Precision & Recall & Specificity & F1 & ROC-AUC & Images \\\\\n\\hline\n" + pc +
            "\n\\hline\n\\end{tabular}\n\\end{table}\n")


def main() -> None:
    plotstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    single = json.loads((ROOT / "outputs" / "eval" / "metrics.json").read_text(encoding="utf-8"))["results"]
    members = [Member(a) for a in ARCHS]
    rows = {s: read_manifest(s) for s in ("train", "val", "test")}
    frames = {s: [frame(r) for r in rs] for s, rs in rows.items()}
    x = {s: torch.stack([eval_transform(f) for f in fs]) for s, fs in frames.items()}
    y = {s: np.array([CLASSES.index(r["label"]) for r in rs]) for s, rs in rows.items()}

    # Decisions: training and validation data only.
    _, train_emb = run_split(members, x["train"])
    val_probs, val_emb = run_split(members, x["val"])
    methods = choose_methods(members, rows["val"], x["val"])
    items, ref_emb = build_references(rows["train"], train_emb)
    ref_labels = np.array([CLASSES.index(i["label"]) for i in items])
    nearest_val = (val_emb @ ref_emb.T).max(1)
    threshold = float(np.quantile(nearest_val, FAMILIARITY_QUANTILE))

    # Measurement: the test split.
    probs, emb = run_split(members, x["test"])
    for j, a in enumerate(ARCHS):  # these must be the models evaluate.py measured
        assert abs((probs[:, j].argmax(1) == y["test"]).mean() - single[a]["test"]["accuracy"]) < 1e-9, f"{a} does not reproduce metrics.json"
    test, pred, votes = vote_metrics(y["test"], probs)
    mean, correct = probs.mean(1), pred == y["test"]
    conf = mean[np.arange(len(pred)), pred]
    minority = (pred != MAL) & (probs.argmax(2) == MAL).any(1)
    missed = (y["test"] == MAL) & (pred != MAL)
    odd = torch.stack([eval_transform(f) for f in unrelated_images().values()])
    odd_near = (run_split(members, odd)[1] @ ref_emb.T).max(1)

    result = {
        "rule": "class predicted by at least 2 of 3 models; if all disagree, the highest mean probability, flagged as inconclusive",
        "members": ARCHS, "classes": CLASSES,
        "validation": vote_metrics(y["val"], val_probs)[0],
        "test": test, "test_ci95": bootstrap(y["test"], pred, mean),
        "agreement": {"all_three": share(votes == 3, correct), "two_of_three": share(votes == 2, correct), "no_majority": share(votes == 1, correct)},
        "low_confidence": {"threshold": 0.6, "flagged": share(conf < 0.6, correct), "not_flagged": share(conf >= 0.6, correct)},
        "minority_malignant_warning": {"meaning": "result is not malignant but one model says malignant", "shown": int(minority.sum()),
                                       "missed_malignant": int(missed.sum()), "missed_malignant_with_warning": int((missed & minority).sum())},
        "heatmap_methods": methods,
        "heatmaps": evaluate_heatmaps(members, methods, rows["test"], x["test"], frames["test"], probs),
        "references": {"images": len(items), "class_counts": {c: int((ref_labels == k).sum()) for k, c in enumerate(CLASSES)},
                       "source_split": "train", "test": evaluate_references(ref_labels, ref_emb, y["test"], emb)},
        "familiarity": {"threshold": threshold, "rule": "2nd percentile of validation nearest-reference similarity",
                        "test_images_flagged": int(((emb @ ref_emb.T).max(1) < threshold).sum()), "test_images": len(pred),
                        "unrelated_images": {k: {"similarity": float(s), "flagged": bool(s < threshold)} for k, s in zip(unrelated_images(), odd_near)}},
        "latency_cpu": latency(members, x["test"][:1], methods),
    }
    (OUT / "ensemble_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "ensemble_tables.tex").write_text(latex(single, result), encoding="utf-8")
    np.save(REF / "embeddings.npy", ref_emb.astype(np.float16))
    used = {sha256(ROOT / r["image"]): s for s in ("train", "val") for r in rows[s]}
    (REF / "index.json").write_text(json.dumps({"items": items, "used_in_development": used}), encoding="utf-8")
    plot_confusion(test["confusion_matrix"], "Confusion matrix - majority vote (test set)", FIG / "confusion_matrix_ensemble.png")
    plot_all_models(single, test)
    print(json.dumps({k: v for k, v in result.items() if k not in ("validation", "heatmap_methods")}, indent=1))


if __name__ == "__main__":
    main()
