"""The result rule, in one place. The result page, dashboard, history and PDF all read the outcome stored from here.

  vote      every model votes for its most likely class; better models have more weight
  chance    weighted average of the models' calibrated chances
  outcome   malignant            weighted vote is malignant and its chance reaches the limit
            possible_malignant   not the row above, but at least one model says malignant -> expert review
            inconclusive         no malignant vote, but the chance is below the limit or no class holds more than half the weight
            benign / normal      everything else
A plain benign or normal is therefore never shown when any model says malignant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUTCOMES = {
    "malignant": "Malignant",
    "possible_malignant": "Inconclusive – possible malignant",
    "inconclusive": "Inconclusive",
    "benign": "Benign",
    "normal": "Normal",
}
NEEDS_REVIEW = ("malignant", "possible_malignant", "inconclusive")


@dataclass
class Decision:
    index: int             # class with the most vote weight
    share: float           # vote weight behind it, 0..1
    votes: int             # number of models behind it
    mean: np.ndarray       # weighted average chance of every class
    outcome: str


def outcome_for(predicted: str, chance: float, share: float, malignant_votes: int, limit: float) -> str:
    if predicted == "malignant" and chance >= limit:
        return "malignant"
    if malignant_votes or predicted == "malignant":
        return "possible_malignant"
    if chance < limit or share <= 0.5:
        return "inconclusive"
    return predicted


def decide(probs: np.ndarray, weights: np.ndarray, classes: list[str], limit: float) -> Decision:
    """probs: models x classes (calibrated); weights sum to 1. Same arithmetic as ml/decide_v3.py combine()."""
    votes = probs.argmax(1)
    share = np.array([weights[votes == k].sum() for k in range(len(classes))])
    mean = (probs * weights[:, None]).sum(0)
    index = int((share + 1e-6 * mean).argmax())  # the average chance only breaks exact ties
    malignant_votes = int((votes == classes.index("malignant")).sum()) if "malignant" in classes else 0
    outcome = outcome_for(classes[index], float(mean[index]), float(share[index]), malignant_votes, limit)
    return Decision(index, float(share[index]), int((votes == index).sum()), mean, outcome)


def outcome_of_saved(predicted: str, probabilities: dict, details: dict | None, limit: float) -> str:
    """Outcome of an analysis saved before outcomes were stored (versions 1 and 2: equal votes, or one model)."""
    models = (details or {}).get("models", [])
    malignant_votes = sum(m["predicted_class"] == "malignant" for m in models)
    share = details["votes_for_result"] / details["models_total"] if models else 1.0
    return outcome_for(predicted, float((probabilities or {}).get(predicted, 0)), share, malignant_votes, limit)
