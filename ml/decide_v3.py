"""Choose image size, calibration, vote weights and the four-status rule from out-of-fold predictions only.

Every number printed for the combination is cross-fitted: the temperature and weights used on a fold come from
the other four folds. The final settings use all folds and go to outputs/v3/decision.json. No test image is used.
Pictures with a published duplicate in another fold are left out of the scoring (duplicates.py).

  weight    log-odds of the model's out-of-fold balanced accuracy, scaled to sum to 1 (better model = more weight)
  class     the class with the largest total weight of votes
  chance    weighted mean of the calibrated probabilities
"""
from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from common import CLASSES, ROOT
from duplicates import crossing
from train_v3 import ARCHS_V3, FOLDS, OUT

MAL = CLASSES.index("malignant")
LIMIT, ALARM = 0.7, "any"  # the agreed display rule
STATUSES = ["malignant", "possible_malignant", "inconclusive", "clear"]


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def temperature(z: np.ndarray, y: np.ndarray) -> float:
    nll = lambda t: -np.log(softmax(z / np.exp(t))[np.arange(len(y)), y] + 1e-12).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-2, 2), method="bounded").x))


def settings(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z: images x models x classes -> temperature and weight of each model."""
    t = np.array([temperature(z[:, j], y) for j in range(z.shape[1])])
    acc = np.clip([balanced_accuracy_score(y, z[:, j].argmax(1)) for j in range(z.shape[1])], 0.4, 0.99)
    w = np.log(acc / (1 - acc))
    w = np.clip(w, 0.05, None)
    return t, w / w.sum()


def combine(z: np.ndarray, t: np.ndarray, w: np.ndarray) -> dict:
    p = softmax(z / t[None, :, None])
    votes = p.argmax(2)
    share = np.stack([((votes == k) * w).sum(1) for k in range(len(CLASSES))], 1)
    mean = (p * w[None, :, None]).sum(1)
    pred = (share + 1e-6 * mean).argmax(1)
    i = np.arange(len(p))
    return {"p": p, "votes": votes, "share": share[i, pred], "mean": mean, "pred": pred, "chance": mean[i, pred],
            "malignant_votes": (votes == MAL).sum(1), "malignant_share": share[:, MAL]}


def status(c: dict, limit: float, alarm: str = "any") -> np.ndarray:
    """The agreed display rule. alarm = what makes a non-malignant result 'possible malignant'."""
    raised = {"any": c["malignant_votes"] >= 1, "two": c["malignant_votes"] >= 2,
              "two_or_strong": (c["malignant_votes"] >= 2) | (c["p"][:, :, MAL].max(1) >= limit),
              "one_or_mean20": (c["malignant_votes"] >= 1) & (c["mean"][:, MAL] >= 0.2) | (c["malignant_votes"] >= 2)}[alarm]
    out = np.full(len(c["pred"]), "clear", dtype=object)
    out[(c["chance"] < limit) | (c["share"] <= 0.5)] = "inconclusive"
    out[raised] = "possible_malignant"
    out[(c["pred"] == MAL) & (c["chance"] >= limit)] = "malignant"
    return out


def describe(y: np.ndarray, c: dict, limit: float, alarm: str) -> dict:
    s = status(c, limit, alarm)
    mal, decided = y == MAL, np.isin(s, ["malignant", "clear"])
    shown_right = ((s == "malignant") & mal) | ((s == "clear") & (c["pred"] == y))
    return {"limit": limit, "alarm": alarm, "decided_share": float(decided.mean()), "accuracy_when_decided": float(shown_right[decided].mean()),
            "malignant_images": {k: int(((s == k) & mal).sum()) for k in STATUSES},
            "other_images": {k: int(((s == k) & ~mal).sum()) for k in STATUSES}}


def scores(y: np.ndarray, pred: np.ndarray, p: np.ndarray) -> dict:
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
            "macro_auc": float(roc_auc_score(y, p, multi_class="ovr")), "malignant_sensitivity": float((pred[y == MAL] == MAL).mean())}


def crossfit(z: np.ndarray, y: np.ndarray, folds: np.ndarray) -> dict:
    parts, order = [], []
    for k in range(FOLDS):
        parts.append(combine(z[folds == k], *settings(z[folds != k], y[folds != k])))
        order.append(np.flatnonzero(folds == k))
    back = np.argsort(np.concatenate(order))
    return {key: np.concatenate([p[key] for p in parts])[back] for key in parts[0]}


def extra_models(z: np.ndarray, y: np.ndarray, folds: np.ndarray, size: int) -> dict:
    """Two ablations: the own model against its backbone alone, and equal against weighted votes."""
    out, file = {}, OUT / "cv" / f"convnext_tiny_{size}.npz"
    if file.is_file():
        f = np.load(file)
        ok = ~crossing(f["images"], f["folds"])
        a, b = f["logits"][ok].argmax(1), z[:, ARCHS_V3.index("lesionnet")].argmax(1)
        better, worse = int(((b == y) & (a != y)).sum()), int(((b != y) & (a == y)).sum())
        out["backbone_alone"] = {**scores(y, a, softmax(f["logits"][ok])), "own_model_fixes": better, "own_model_breaks": worse,
                                 "mcnemar_exact_p": float(binomtest(better, better + worse).pvalue) if better + worse else 1.0}
    equal = [combine(z[folds == k], settings(z[folds != k], y[folds != k])[0], np.full(z.shape[1], 1 / z.shape[1])) for k in range(FOLDS)]
    back = np.argsort(np.concatenate([np.flatnonzero(folds == k) for k in range(FOLDS)]))
    out["equal_weights"] = scores(y, *(np.concatenate([c[key] for c in equal])[back] for key in ("pred", "mean")))
    return out


def main() -> None:
    result, by_size = {"models": {}, "combinations": {}}, {}
    for size in (224, 320):
        files = [np.load(OUT / "cv" / f"{a}_{size}.npz", allow_pickle=False) for a in ARCHS_V3]
        y, folds = files[0]["y"], files[0]["folds"]
        assert all((f["images"] == files[0]["images"]).all() and (f["folds"] == folds).all() for f in files)
        z = np.stack([f["logits"] for f in files], 1)
        ok = ~crossing(files[0]["images"], folds)
        y, folds, z = y[ok], folds[ok], z[ok]
        by_size[size] = z
        for j, a in enumerate(ARCHS_V3):
            result["models"][f"{a}_{size}"] = r = scores(y, z[:, j].argmax(1), softmax(z[:, j]))
            print(f"{a:16s} {size}  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
    for size, z in by_size.items():
        for name, use in (("three older models", [0, 1, 2]), ("older + swin", [0, 1, 2, 3]), ("all five", [0, 1, 2, 3, 4])):
            c = crossfit(z[:, use], y, folds)
            result["combinations"][f"{name} {size}"] = r = scores(y, c["pred"], c["mean"])
            print(f"{name:20s} {size}  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))
    best = max(by_size, key=lambda s: result["combinations"][f"all five {s}"]["macro_f1"])
    z = by_size[best]
    c = crossfit(z, y, folds)
    t, w = settings(z, y)
    result.update(size=best, limit=LIMIT, alarm=ALARM, scored_images=len(y), temperature=dict(zip(ARCHS_V3, t.tolist())), weight=dict(zip(ARCHS_V3, w.tolist())),
                  status_options=[describe(y, c, limit, alarm) for alarm in ("any", "one_or_mean20", "two_or_strong", "two") for limit in (0.6, 0.7, 0.8)])
    result["ablation"] = extra_models(z, y, folds, best)
    print("ablation", json.dumps(result["ablation"]))
    print("size", best, "temperature", np.round(t, 2), "weights", np.round(w, 3))
    for o in result["status_options"]:
        print(f"{o['alarm']:14s} {o['limit']}  decided {o['decided_share']:.2f}  right {o['accuracy_when_decided']:.3f}  "
              f"malignant images {list(o['malignant_images'].values())}  other images {list(o['other_images'].values())}")
    (OUT / "decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
