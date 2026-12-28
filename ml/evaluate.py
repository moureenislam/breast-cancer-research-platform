"""Step 3 - evaluate the trained models and select the final one.

Selection rule (fixed before looking at the test set): highest validation macro F1.
The test split is then scored once for every model, so the comparison is transparent,
but the choice of model never depends on test results.

Writes outputs/eval/: metrics.json, model_comparison.csv, tables.tex, and figures/*.png
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, auc, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve

import plotstyle
from common import CLASSES, ROOT, BUSIDataset, build_model, eval_transform, read_manifest
from plotstyle import BLUE_RAMP, INK, INK_2, MODEL_COLORS, MODEL_LABELS, SERIES, plt

ARCHS = ["efficientnet_b0", "resnet50", "densenet121"]
MODELS = ROOT / "outputs" / "models"
OUT = ROOT / "outputs" / "eval"
FIG = OUT / "figures"
BOOTSTRAP = 2000
SEED = 42


def predict(model, ds) -> np.ndarray:
    loader = torch.utils.data.DataLoader(ds, batch_size=32)
    probs = []
    with torch.inference_mode():
        for x, _ in loader:
            probs.append(torch.softmax(model(x), 1).numpy())
    return np.concatenate(probs)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(1)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    per_class = {}
    for k, name in enumerate(CLASSES):
        tn = cm.sum() - cm[k].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        per_class[name] = {
            "precision": float(prec[k]), "recall_sensitivity": float(rec[k]),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "f1": float(f1[k]), "support": int(sup[k]),
            "roc_auc_ovr": float(roc_auc_score(y == k, p[:, k])),
        }
    # Clinically, the key binary question is "malignant or not".
    mal = CLASSES.index("malignant")
    tp = cm[mal, mal]; fn = cm[mal].sum() - tp; fp = cm[:, mal].sum() - tp; tn = cm.sum() - tp - fn - fp
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "macro_roc_auc_ovr": float(roc_auc_score(y, p, multi_class="ovr", average="macro")),
        "macro_specificity": float(np.mean([per_class[c]["specificity"] for c in CLASSES])),
        "malignant_vs_rest": {"sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
                               "ppv": float(tp / (tp + fp)) if tp + fp else 0.0, "npv": float(tn / (tn + fn)) if tn + fn else 0.0},
        "ece": expected_calibration_error(y, p),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def expected_calibration_error(y, p, bins: int = 10) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def bootstrap_ci(y, p) -> dict:
    rng = np.random.default_rng(SEED)
    stats = {"accuracy": [], "macro_f1": [], "macro_roc_auc_ovr": [], "malignant_sensitivity": []}
    mal = CLASSES.index("malignant")
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < len(CLASSES):
            continue
        pred = pb.argmax(1)
        stats["accuracy"].append(accuracy_score(yb, pred))
        stats["macro_f1"].append(f1_score(yb, pred, average="macro"))
        stats["macro_roc_auc_ovr"].append(roc_auc_score(yb, pb, multi_class="ovr", average="macro"))
        stats["malignant_sensitivity"].append(((pred == mal) & (yb == mal)).sum() / (yb == mal).sum())
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def latency(model, ds, runs: int = 30) -> dict:
    x = ds[0][0][None]
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        t = []
        for _ in range(runs):
            s = time.perf_counter(); model(x); t.append((time.perf_counter() - s) * 1000)
    return {"predict_ms_mean": float(np.mean(t)), "predict_ms_p95": float(np.percentile(t, 95))}


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    cm = np.asarray(cm)
    rowpct = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    ax.grid(False)
    ax.imshow(rowpct, cmap=BLUE_RAMP, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{rowpct[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if rowpct[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)), [c.title() for c in CLASSES])
    ax.set_yticks(range(len(CLASSES)), [c.title() for c in CLASSES])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path); plt.close(fig)


def plot_roc(y, p, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for k, name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y == k, p[:, k])
        ax.plot(fpr, tpr, color=SERIES[k], label=f"{name.title()} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="#c2c2c2", linewidth=1)
    ax.text(0.62, 0.55, "chance", color=INK_2, fontsize=8, rotation=38)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (1 - specificity)"); ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title, loc="left"); ax.legend(loc="lower right")
    fig.savefig(path); plt.close(fig)


def plot_training_curves(histories: dict, path: Path) -> None:
    keys = [("loss", "Loss"), ("accuracy", "Accuracy"), ("macro_f1", "Macro F1")]
    archs = [a for a in ARCHS if a in histories]
    fig, axes = plt.subplots(len(archs), 3, figsize=(9, 2.4 * len(archs)), sharex="row", squeeze=False)
    for r, arch in enumerate(archs):
        h = histories[arch]
        ep = [e["epoch"] for e in h["epochs"]]
        for c, (key, label) in enumerate(keys):
            ax = axes[r, c]
            for split, color in (("train", SERIES[0]), ("val", SERIES[1])):
                vals = [e[split][key] for e in h["epochs"]]
                ax.plot(ep, vals, color=color)
                ax.annotate("train" if split == "train" else "validation", (ep[-1], vals[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=7.5, color=INK_2)
            ax.axvline(h["best_epoch"], color="#c2c2c2", linewidth=1)
            ax.set_title(f"{MODEL_LABELS[arch]} - {label}", loc="left", fontsize=9)
            ax.set_xlim(1, max(ep) + max(ep) * 0.25)
            if r == len(archs) - 1:
                ax.set_xlabel("Epoch")
    fig.suptitle("Training and validation curves (vertical line = selected epoch)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_comparison(results: dict, path: Path) -> None:
    measures = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("macro_roc_auc_ovr", "Macro ROC-AUC"), ("balanced_accuracy", "Balanced acc.")]
    archs = [a for a in ARCHS if a in results]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    width = 0.8 / len(archs)
    for i, arch in enumerate(archs):
        xs = np.arange(len(measures)) + (i - (len(archs) - 1) / 2) * width
        vals = [results[arch]["test"][m] for m, _ in measures]
        ax.bar(xs, vals, width=width - 0.03, color=MODEL_COLORS[arch], label=MODEL_LABELS[arch])
    ax.set_xticks(range(len(measures)), [m for _, m in measures])
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("Test-set score"); ax.grid(axis="x", visible=False)
    ax.set_title("Model comparison on the held-out test set", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.savefig(path); plt.close(fig)


def plot_calibration(y, p, title: str, path: Path) -> None:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, 11)
    xs, accs, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 3:
            xs.append(conf[m].mean()); accs.append((pred[m] == y[m]).mean()); ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.plot([0, 1], [0, 1], color="#c2c2c2", linewidth=1)
    ax.text(0.1, 0.16, "perfect calibration", color=INK_2, fontsize=8, rotation=42)
    ax.plot(xs, accs, color=SERIES[0], marker="o", markersize=6)
    for x_, a_, n_ in zip(xs, accs, ns):
        ax.annotate(f"n={n_}", (x_, a_), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=INK_2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Predicted confidence"); ax.set_ylabel("Observed accuracy")
    ax.set_title(title, loc="left")
    fig.savefig(path); plt.close(fig)


def latex_tables(results: dict, final: str) -> str:
    L = MODEL_LABELS
    rows = []
    for arch in ARCHS:
        if arch not in results:
            continue
        v, t = results[arch]["val"], results[arch]["test"]
        mark = " (selected)" if arch == final else ""
        rows.append(f"{L[arch]}{mark} & {v['macro_f1']:.3f} & {t['accuracy']:.3f} & {t['macro_precision']:.3f} & {t['macro_recall']:.3f} & "
                    f"{t['macro_f1']:.3f} & {t['macro_specificity']:.3f} & {t['macro_roc_auc_ovr']:.3f} \\\\")
    comp = ("\\begin{table}[htbp]\n\\centering\n\\caption{Model comparison. Selection used validation macro F1 only; test metrics are macro averages over the three classes.}\n"
            "\\label{tab:model-comparison}\n\\begin{tabular}{lccccccc}\n\\hline\n"
            "Model & Val. F1 & Test acc. & Precision & Recall & F1 & Specificity & ROC-AUC \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    t = results[final]["test"]
    pc = "\n".join(f"{c.title()} & {t['per_class'][c]['precision']:.3f} & {t['per_class'][c]['recall_sensitivity']:.3f} & {t['per_class'][c]['specificity']:.3f} & "
                   f"{t['per_class'][c]['f1']:.3f} & {t['per_class'][c]['roc_auc_ovr']:.3f} & {t['per_class'][c]['support']} \\\\" for c in CLASSES)
    ci = results[final]["test_ci95"]
    per = ("\\begin{table}[htbp]\n\\centering\n\\caption{Per-class test results of the selected model (" + L[final] + f"). Test accuracy {t['accuracy']:.3f} "
           f"(95\\% CI {ci['accuracy'][0]:.3f}--{ci['accuracy'][1]:.3f}), macro F1 {t['macro_f1']:.3f} (95\\% CI {ci['macro_f1'][0]:.3f}--{ci['macro_f1'][1]:.3f}).}}\n"
           "\\label{tab:per-class}\n\\begin{tabular}{lcccccc}\n\\hline\nClass & Precision & Recall (sensitivity) & Specificity & F1 & ROC-AUC & Test images \\\\\n\\hline\n"
           + pc + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    return comp + "\n" + per


def main() -> None:
    plotstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    val_ds = BUSIDataset(read_manifest("val"), eval_transform)
    test_ds = BUSIDataset(read_manifest("test"), eval_transform)
    yv, yt = np.array(val_ds.labels), np.array(test_ds.labels)
    results, histories, test_probs = {}, {}, {}
    for arch in ARCHS:
        weights = MODELS / f"{arch}.pt"
        if not weights.exists():
            print(f"skip {arch}: no trained weights")
            continue
        histories[arch] = json.loads((MODELS / f"{arch}_history.json").read_text(encoding="utf-8"))
        model = build_model(arch, pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        model.eval()
        pv, pt = predict(model, val_ds), predict(model, test_ds)
        test_probs[arch] = pt
        results[arch] = {"val": metrics(yv, pv), "test": metrics(yt, pt), "test_ci95": bootstrap_ci(yt, pt), "latency": latency(model, test_ds),
                         "best_epoch": histories[arch]["best_epoch"], "training_minutes": histories[arch]["total_minutes"],
                         "trainable_parameters": histories[arch]["trainable_parameters"], "total_parameters": histories[arch]["total_parameters"]}
        print(f"{arch}: val F1 {results[arch]['val']['macro_f1']:.3f} | test acc {results[arch]['test']['accuracy']:.3f} F1 {results[arch]['test']['macro_f1']:.3f} AUC {results[arch]['test']['macro_roc_auc_ovr']:.3f}")

    final = max(results, key=lambda a: results[a]["val"]["macro_f1"])
    summary = {"selection_rule": "highest validation macro F1", "selected_model": final, "classes": CLASSES,
               "val_images": int(len(yv)), "test_images": int(len(yt)), "bootstrap_resamples": BOOTSTRAP, "results": results}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.save(OUT / f"test_probs_{final}.npy", test_probs[final])

    with (OUT / "model_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "selected", "val_macro_f1", "test_accuracy", "test_balanced_accuracy", "test_macro_precision", "test_macro_recall",
                    "test_macro_f1", "test_macro_specificity", "test_macro_auc", "malignant_sensitivity", "malignant_specificity", "ece", "predict_ms_mean", "train_minutes"])
        for a, r in results.items():
            t = r["test"]
            w.writerow([a, a == final, f"{r['val']['macro_f1']:.4f}", f"{t['accuracy']:.4f}", f"{t['balanced_accuracy']:.4f}", f"{t['macro_precision']:.4f}",
                        f"{t['macro_recall']:.4f}", f"{t['macro_f1']:.4f}", f"{t['macro_specificity']:.4f}", f"{t['macro_roc_auc_ovr']:.4f}",
                        f"{t['malignant_vs_rest']['sensitivity']:.4f}", f"{t['malignant_vs_rest']['specificity']:.4f}", f"{t['ece']:.4f}",
                        f"{r['latency']['predict_ms_mean']:.1f}", r["training_minutes"]])
    (OUT / "tables.tex").write_text(latex_tables(results, final), encoding="utf-8")

    plot_confusion(results[final]["test"]["confusion_matrix"], f"Confusion matrix - {MODEL_LABELS[final]} (test set)", FIG / "confusion_matrix.png")
    for a in results:
        plot_confusion(results[a]["test"]["confusion_matrix"], f"{MODEL_LABELS[a]} (test set)", FIG / f"confusion_matrix_{a}.png")
    plot_roc(yt, test_probs[final], f"ROC curves - {MODEL_LABELS[final]} (test set)", FIG / "roc_curves.png")
    plot_training_curves(histories, FIG / "training_curves.png")
    plot_comparison(results, FIG / "model_comparison.png")
    plot_calibration(yt, test_probs[final], f"Calibration - {MODEL_LABELS[final]}", FIG / "calibration.png")
    print(f"selected: {final}")


if __name__ == "__main__":
    main()
