"""Compares two saved analyses of one patient. It reports measured differences and never claims that a lesion grew or
shrank: two ultrasound pictures can differ in zoom, angle and position, and the images carry no scale."""
from __future__ import annotations

from datetime import date

from app.ml.rule import OUTCOMES
from app.models.entities import Prediction, Study

SMALL_CHANGE = 0.10  # differences below ten percentage points are described as "about the same"


def _gap(days: int) -> str:
    if days < 60:
        return f"{days} day{'s' if days != 1 else ''}"
    months = round(days / 30.44)
    return f"about {months} months" if months < 24 else f"about {days / 365.25:.1f} years"


def compare(old: Prediction, old_outcome: str, old_study: Study, old_day: date, new: Prediction, new_outcome: str, new_study: Study, new_day: date) -> dict:
    days = (new_day - old_day).days
    before, after = old.probabilities or {}, new.probabilities or {}
    chances = [{"class": c, "earlier": before.get(c), "later": after.get(c), "change": round(after[c] - before[c], 6)} for c in after if c in before]
    lines = [f"The two scans are {_gap(days)} apart." if days else "Both scans have the same date."]
    if old_outcome == new_outcome:
        lines.append(f"The result is the same both times: {OUTCOMES[new_outcome]}.")
    else:
        lines.append(f"The result changed from {OUTCOMES[old_outcome]} to {OUTCOMES[new_outcome]}.")
    malignant = next((c for c in chances if c["class"] == "malignant"), None)
    if malignant:
        change, text = malignant["change"], f"from {malignant['earlier'] * 100:.0f}% to {malignant['later'] * 100:.0f}%"
        lines.append(f"The chance of malignant {'stayed about the same' if abs(change) < SMALL_CHANGE else 'went up' if change > 0 else 'went down'} ({text}).")

    a, b = (old.details or {}).get("lesion"), (new.details or {}).get("lesion")
    lesion = None
    if a and b:
        lesion = {"area_earlier": a["area_fraction"], "area_later": b["area_fraction"], "ratio_earlier": a["width_to_height"], "ratio_later": b["width_to_height"]}
        lines.append(f"The outlined area covers {a['area_fraction'] * 100:.1f}% of the earlier image and {b['area_fraction'] * 100:.1f}% of the later one. "
                     f"Width divided by height: {a['width_to_height']:.2f} before, {b['width_to_height']:.2f} now.")
    elif (old.details or {}).get("schema") == 2 and (new.details or {}).get("schema") == 2 and (a or b):
        lines.append(f"A lesion outline was drawn only on the {'earlier' if a else 'later'} image.")

    cautions = ["This cannot prove that a lesion grew or shrank. The pictures have no scale, and zoom, angle and position can differ between two scans."]
    if old.model_version != new.model_version or old.model_name != new.model_name:
        cautions.append(f"The two results come from different versions of the AI ({old.model_version} and {new.model_version}). Analyse the earlier image again to compare them fairly.")
    if old_study.id == new_study.id or old_study.sha256 == new_study.sha256:
        cautions.append("Both analyses use the same image file.")
    if old_study.breast_side and new_study.breast_side and old_study.breast_side != new_study.breast_side:
        cautions.append(f"The scans show different sides ({old_study.breast_side} and {new_study.breast_side}), so they do not show the same lesion.")
    elif not (old_study.breast_side and new_study.breast_side):
        cautions.append("The breast side is not recorded for both scans. Check that they show the same lesion.")
    if not (old_study.scan_date and new_study.scan_date):
        cautions.append("A scan date is missing, so the upload date is used instead.")
    return {"days_between": days, "chances": chances, "lesion": lesion, "outcome_changed": old_outcome != new_outcome, "summary": lines, "cautions": cautions}
