"""Plain-language explanation of one result, built only from numbers measured during that analysis.

Shown on the result page, printed in the PDF and given to the chat assistant. It says what the models did; it must
never claim that a clinical sign was detected, because the models do not output clinical signs.
"""
from __future__ import annotations

EVIDENCE_NAMES = {"whole_image": "the whole image", "lesion_found": "how clearly a lesion was found",
                  "lesion_inside": "the inside of the lesion", "surrounding_ring": "the tissue around the lesion"}


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def warnings_for(predicted: str, outcome: str, chance: float, details: dict) -> list[dict]:
    out, limit = [], details["decision_limit"]
    malignant = [m["name"] for m in details["models"] if m["predicted_class"] == "malignant"]
    if outcome == "possible_malignant":
        reason = (f"The vote is malignant, but its chance ({_pct(chance)}) is below the limit of {_pct(limit)}." if predicted == "malignant"
                  else f"{_join(malignant)} predicted malignant, although most of the vote is {predicted}.")
        out.append({"code": "possible_malignant", "text": f"{reason} Do not read this as harmless: an expert should review the image."})
    elif outcome == "inconclusive":
        reasons = [t for t in (f"the chance of {predicted} ({_pct(chance)}) is below the limit of {_pct(limit)}" if chance < limit else "",
                               "no class has more than half of the vote" if not details["majority"] else "") if t]
        out.append({"code": "inconclusive", "text": f"No clear answer: {_join(reasons)}. An expert should review the image."})
    elif outcome == "malignant" and details["votes_for_result"] < details["models_total"]:
        out.append({"code": "split_vote", "text": f"{details['votes_for_result']} of {details['models_total']} models chose malignant; the others did not. An expert should review the image."})
    elif details["votes_for_result"] < details["models_total"]:
        out.append({"code": "split_vote", "text": f"Only {details['votes_for_result']} of {details['models_total']} models agree on {predicted}."})
    if details["familiarity"]["unfamiliar"]:
        out.append({"code": "unfamiliar", "text": "This image does not look like the breast ultrasound images the models learned from, so the result may be meaningless. "
                                                  "Check that it is a breast ultrasound image."})
    if details["development_split"]:
        out.append({"code": "seen_image", "text": "This exact image was used to train or tune the models, so the result looks better than it would for a new patient."})
    return out


def _evidence_line(evidence: dict) -> str:
    """What our own model added up for its own answer, compared with the runner-up class."""
    classes = list(evidence["starting_point"])
    total = {c: sum(part[c] for part in evidence.values()) for c in classes}
    first, second = sorted(classes, key=total.get, reverse=True)[:2]
    gain = {name: evidence[name][first] - evidence[name][second] for name in EVIDENCE_NAMES}
    most = max(gain, key=gain.get)
    against = [EVIDENCE_NAMES[n] for n, v in gain.items() if v < -0.1]
    return (f"Our own model chose {first} over {second} mainly because of {EVIDENCE_NAMES[most]}"
            + (f"; {_join(against)} spoke for {second}." if against else "."))


def explain(predicted: str, outcome: str, mean: dict[str, float], details: dict) -> list[str]:
    models = details["models"]
    agree = [m["name"] for m in models if m["predicted_class"] == predicted]
    others = [f"{m['name']} predicted {m['predicted_class']}" for m in models if m["predicted_class"] != predicted]
    rest = _join([f"{name} {_pct(v)}" for name, v in sorted(mean.items(), key=lambda kv: -kv[1]) if name != predicted])
    lines = [f"The vote: {len(agree)} of {len(models)} models chose {predicted} ({_join(agree)}). Together they hold {_pct(details['vote_weight'])} of the vote, "
             "because better models have more weight" + (f". {_join(others)}." if others else ".")]
    lines.append(f"The weighted average chance of {predicted} is {_pct(mean[predicted])}. The other classes: {rest}.")
    spot, before, after = details["highlight"], details["blur_check"]["before"], details["blur_check"]["after"]
    lines.append(f"The highlighted area is in the {spot['position']} of the image and covers {_pct(spot['area_fraction'])} of it. The heatmap marks it as the most important area.")
    change = f"When only that area was blurred, the chance of {predicted} went from {_pct(before)} to {_pct(after)}"
    if before - after >= 0.10:
        lines.append(f"{change}, so the models relied on it for this result.")
    elif after - before >= 0.10:
        lines.append(f"{change}. The details in that area spoke against {predicted}, so this result is doubtful.")
    else:
        lines.append(f"{change}, so the result does not depend clearly on that area. Read this heatmap with caution.")
    if details.get("evidence"):
        lines.append(_evidence_line(details["evidence"]))
        lesion = details.get("lesion")
        lines.append(f"Our own model outlined an area in the {lesion['position']} of the image that covers {lesion['area_fraction'] * 100:.1f}% of it." if lesion
                     else "Our own model did not outline any lesion.")
    nearest = [r["label"] for r in details["references"]["nearest"]]
    counts = _join([f"{nearest.count(c)} {c}" for c in sorted(set(nearest), key=lambda c: -nearest.count(c))])
    lines.append(f"Of the {len(nearest)} most similar reference images: {counts}.")
    return lines
