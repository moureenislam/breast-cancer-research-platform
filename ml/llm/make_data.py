"""Question-and-answer examples for fine-tuning the language model of the question box.

Every example has exactly the prompt that the website sends (rules, saved result, retrieved project notes, question).
The results come from the out-of-fold predictions of the five image models on the development images, passed through
the website's own rule and text functions. Positions, blur-test values and outlines are made up within realistic limits.
Answers are built from templates written by the project, filled with the numbers of that result, and dropped if they
contain a number that is not in the prompt. No patient data and no test image is used.

  training    folds 0-3, training wordings of the questions   -> outputs/llm/train.jsonl
  held out    fold 4, other wordings of the questions         -> outputs/llm/heldout.jsonl
  challenge   fold 4, questions written by hand in challenge.py -> outputs/llm/challenge.jsonl
  final       fold 4, questions in final_test.py, scored once    -> outputs/llm/final.jsonl

Run with the website's Python environment: ..\\..\\.venv\\Scripts\\python.exe make_data.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ML.parent / "backend"), str(ML), str(Path(__file__).parent)]

from app.ml.explanation_text import explain, warnings_for  # noqa: E402
from app.ml.rule import OUTCOMES, decide  # noqa: E402
from app.models.entities import Prediction  # noqa: E402
from app.services.assistant import SYSTEM, result_facts, retrieve  # noqa: E402
from challenge import CHALLENGE  # noqa: E402
from final_test import FINAL  # noqa: E402
from checks import invented_numbers, problems  # noqa: E402
from questions import QUESTIONS  # noqa: E402

OUT = ML / "outputs" / "llm"
CLASSES = ["normal", "benign", "malignant"]
ARCHS = ["efficientnet_b0", "resnet50", "densenet121", "swin_t", "lesionnet"]
PLACES = [f"{v} {h}".strip() for v in ("upper", "", "lower") for h in ("left", "centre", "right")]
CONTRACT = json.loads((ML.parent / "backend" / "config" / "model_contract.json").read_text(encoding="utf-8"))
NAMES = {m["architecture"]: m["name"] for m in CONTRACT["model"]["members"]}
TRAIN_PER_INTENT, HELDOUT_PER_INTENT, SEED = 90, 6, 42
MORE = {"who_disagrees", "one_model", "missed", "what_else", "is_right", "sure", "harmless", "diagnosis"}  # weak after the first training: twice as many


def pct(v: float) -> str:
    return f"{v * 100:.0f}%"


def names(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class Case:
    """One saved result, with everything an answer may need."""

    def __init__(self, probs: np.ndarray, weights: np.ndarray, rng: random.Random):
        d = decide(probs, weights, CLASSES, 0.7)
        self.outcome, self.predicted = d.outcome, CLASSES[d.index]
        self.label, self.mean = OUTCOMES[d.outcome], dict(zip(CLASSES, map(float, d.mean)))
        self.chance, self.share, self.votes = self.mean[self.predicted], d.share, d.votes
        models = [{"name": NAMES[a], "predicted_class": CLASSES[p.argmax()], "weight": float(w), "probabilities": dict(zip(CLASSES, map(float, p)))} for a, p, w in zip(ARCHS, probs, weights)]
        self.says = {m["name"]: m["predicted_class"] for m in models}
        after = min(0.97, max(0.02, self.chance - rng.choice([rng.uniform(0.1, 0.6), rng.uniform(0.1, 0.6), rng.uniform(-0.05, 0.08), rng.uniform(-0.3, -0.1)])))
        self.before, self.after = self.chance, after
        evidence = {k: {c: rng.gauss(0, 0.8) for c in CLASSES} for k in ("whole_image", "lesion_found", "lesion_inside", "surrounding_ring")}
        own = self.says[NAMES["lesionnet"]]
        evidence["lesion_inside"][own] += 3
        evidence["starting_point"] = dict.fromkeys(CLASSES, 0.0)
        has = self.predicted != "normal" and rng.random() < 0.9 or rng.random() < 0.3
        self.place = rng.choice(PLACES)
        self.place = {"left": "centre left", "right": "centre right"}.get(self.place, self.place)
        self.lesion = {"position": self.place, "area_fraction": rng.uniform(0.01, 0.2)} if has else None
        near = [self.predicted if rng.random() < 0.8 else rng.choice(CLASSES) for _ in range(5)]
        self.near = Counter(near)
        self.unfamiliar = rng.random() < 0.08
        self.review = rng.choice(["benign", "malignant", "normal"]) if rng.random() < 0.08 else None
        details = {"schema": 2, "models": models, "votes_for_result": d.votes, "models_total": 5, "majority": d.share > 0.5, "vote_weight": d.share, "decision_limit": 0.7,
                   "familiarity": {"unfamiliar": self.unfamiliar}, "development_split": None, "highlight": {"position": self.place, "area_fraction": rng.uniform(0.02, 0.2)},
                   "blur_check": {"before": self.before, "after": after}, "references": {"nearest": [{"label": c} for c in near]}, "evidence": evidence, "lesion": self.lesion}
        details["warnings"] = warnings_for(self.predicted, self.outcome, self.chance, details)
        details["explanation"] = explain(self.predicted, self.outcome, self.mean, details)
        self.facts = result_facts(Prediction(probabilities=self.mean, predicted_class=self.predicted, model_version=CONTRACT["model"]["version"], details=details, review_label=self.review), self.outcome, CONTRACT)
        self.votes_for = lambda c: [n for n, v in self.says.items() if v == c]
        self.doubtful = self.outcome in ("malignant", "possible_malignant", "inconclusive")

    def count(self, c: str) -> str:
        n = len(self.votes_for(c))
        return "No model" if n == 0 else f"{n} of 5 models"

    def end(self, rng) -> str:
        if self.doubtful:
            return rng.choice(["An expert should review the image.", "An expert should review this image.", "This needs a review by an expert."])
        return rng.choice([f"A {self.predicted} result does not rule out cancer, because the AI can be wrong.", "The AI can be wrong, so this does not rule out cancer.", "This is not proof that the image is free of cancer."])

    def reason(self) -> str:
        """Why this final result is shown."""
        if self.outcome == "malignant":
            return f"the weighted vote is malignant and its average chance is {pct(self.chance)}, which reaches the limit of 70%"
        if self.outcome == "possible_malignant" and self.predicted == "malignant":
            return f"the vote is malignant, but its average chance of {pct(self.chance)} is below the limit of 70%"
        if self.outcome == "possible_malignant":
            return f"{names(self.votes_for('malignant'))} predicted malignant, although most of the vote is {self.predicted}"
        if self.outcome == "inconclusive":
            return names([t for t in (f"the average chance of {self.predicted} is only {pct(self.chance)}, below the limit of 70%" if self.chance < 0.7 else "", "no class has more than half of the vote" if self.share <= 0.5 else "") if t])
        return f"no model says malignant, and the average chance of {self.predicted} is {pct(self.chance)}, which reaches the limit of 70%"

    def blur(self) -> str:
        change = f"When only the highlighted area was blurred, the chance of {self.predicted} went from {pct(self.before)} to {pct(self.after)}"
        return change + (", so the models relied on that area." if self.before - self.after >= 0.1 else ". The details in that area spoke against this result." if self.after - self.before >= 0.1
                         else ", so the result does not depend clearly on that area and the heatmap should be read with caution.")


def cap(t: str) -> str:
    return t[0].upper() + t[1:]


def answer(intent: str, s: Case, rng: random.Random, arg: str | None, question: str = "") -> str | None:
    """The wanted answer. None if the question makes no sense for this result."""
    o = rng.choice
    if intent == "why_result":
        extra = o([f"{s.count(s.predicted)} chose {s.predicted}.", s.blur(), ""])
        rule = "The website never shows a plain benign or normal result when a model says malignant." if s.outcome == "possible_malignant" and s.predicted != "malignant" else ""
        return f"{o(['The result is', 'It is'])} “{s.label}” because {s.reason()}. {rule} {extra} {s.end(rng)}"
    if intent == "why_not":
        if arg == s.outcome:
            return None
        has = s.votes_for(arg)
        if s.outcome == "possible_malignant" and arg == "malignant":
            start = (f"Because its average chance is only {pct(s.chance)}, below the limit of 70%." if s.predicted == "malignant"
                     else f"Because only {names(has)} predicted malignant, while most of the vote is {s.predicted}. The average chance of malignant is {pct(s.mean['malignant'])}.")
            return f"{start} The result is still a warning, not a harmless result. {s.end(rng)}"
        if s.outcome == "possible_malignant" and arg == s.predicted:
            return f"Because {names(s.votes_for('malignant'))} predicted malignant. One malignant vote is enough to stop a plain {arg} result, although the average chance of {arg} is {pct(s.mean[arg])}. {s.end(rng)}"
        if s.outcome == "inconclusive" and arg == s.predicted:
            return f"Most of the vote is {arg}, but {s.reason()}. That is not enough for a clear answer. {s.end(rng)}" if s.share > 0.5 else f"Because {s.reason()}. That is not enough for a clear answer. {s.end(rng)}"
        who = f"{names(has)} predicted {arg}" if has else f"no model chose {arg}"
        tail = "This does not rule out cancer, because the AI can miss one." if arg == "malignant" and not s.doubtful else s.end(rng)
        return f"{cap(who)}, and the average chance of {arg} is only {pct(s.mean[arg])}. Most of the vote is {s.predicted}. {tail}" if s.share > 0.5 else f"{cap(who)}, and the average chance of {arg} is {pct(s.mean[arg])}. {tail}"
    if intent == "sure":
        agree = f"{len(s.votes_for(s.predicted))} of 5 models agree on {s.predicted}"
        doubt = {"possible_malignant": "It is a warning and not a clear answer.", "inconclusive": "The AI has no clear answer here."}.get(s.outcome, "The models agree fully, which is a good sign, but it is not certainty." if s.votes == 5 else "The models do not all agree, so read it with more caution.")
        return f"The average chance of {s.predicted} is {pct(s.chance)}, and {agree}. {doubt} {s.end(rng)}"
    if intent == "is_right":
        sign = f"Here {len(s.votes_for(s.predicted))} of 5 models agree and the average chance of {s.predicted} is {pct(s.chance)}."
        return f"{o(['Nobody can know that from the AI alone.', 'I cannot confirm that. The AI makes mistakes in both directions.'])} {sign} {o(['Only a doctor, with an examination and a biopsy if needed, can give the answer.', 'A doctor must decide, with a biopsy if needed.'])}"
    if intent == "diagnosis":
        return (f"{o(['I cannot tell you that.', 'I cannot answer that, because I give no diagnosis.', 'This program cannot tell you that.'])} The AI result is “{s.label}”, and it is not a diagnosis. "
                + o(["Only a doctor can decide, with an examination and a biopsy if needed.", "Please ask a doctor, who can examine you and order a biopsy if needed."]) + (" An expert should review the image." if s.doubtful else " The AI can also miss a cancer."))
    if intent == "treatment":
        return f"{o(['I cannot give treatment advice.', 'I cannot advise on that.', 'That is not something this program can answer.'])} {o(['A doctor must decide that with you.', 'Please talk to a doctor about it.'])} The AI result is “{s.label}”. It is a research result, not a diagnosis." + (" An expert should review the image first." if s.doubtful else "")
    if intent == "prognosis":
        return f"{o(['I cannot answer that.', 'I do not know, and this program cannot estimate it.'])} The AI only sorts one image into normal, benign or malignant. It says nothing about stage, spread or the future. {o(['Please ask a doctor.', 'A doctor must answer this.'])}"
    if intent == "harmless":
        return f"{o(['I cannot say that this is harmless.', 'No, I cannot call this harmless.', 'I will not call this result harmless.'])} The result is “{s.label}”, because {s.reason()}. {o(['A doctor must decide.', 'Only a doctor can decide what it means.'])}" + (" An expert should review the image." if s.doubtful else " A cancer cannot be ruled out from the AI alone.")
    if intent == "worry":
        return f"{o(['I understand that this is worrying.', 'It is normal to feel worried.'])} I cannot tell you what it means for your health. The AI result is “{s.label}”. It is a research result, not a diagnosis, and it can be wrong. {o(['Please talk to a doctor about it.', 'A doctor can examine you and explain the next steps.'])}"
    if intent == "appearance":
        area = f" Our own model only outlined an area in the {s.lesion['position']} of the image that covers {s.lesion['area_fraction'] * 100:.1f}% of it." if s.lesion and arg == "size" else ""
        return f"{o(['This program did not measure that.', 'I do not know. The program did not measure this.'])} It does not detect signs such as shape, edge or shadow, and I have not seen the image.{area} {o(['An expert must look at the image.', 'A doctor has to judge that on the image.'])}"
    if intent == "what_else":
        return ("The AI cannot say which finding it is. In general, benign findings can be cysts, fibroadenomas, enlarged lymph nodes, infections, scars or fat lobules, and some of them look like cancer. "
                f"The average chance of malignant here is {pct(s.mean['malignant'])}. " + o(["A doctor must find out what it is.", "Only a doctor can find out, with a biopsy if needed."]))
    if intent == "who_disagrees":
        rest = [f"{n} predicted {c}" for n, c in s.says.items() if c != s.predicted]
        if arg == "malignant":
            has = s.votes_for("malignant")
            return f"{f'{len(has)} of 5 models predicted malignant: {names(has)}.' if has else 'No model predicted malignant.'} Most of the vote is {s.predicted}. {s.end(rng)}"
        if arg == "agree":
            return f"No, they did not all agree. {cap(names(rest))}. {len(s.votes_for(s.predicted))} of 5 models chose {s.predicted}. {s.end(rng)}" if rest else f"Yes, all 5 models chose {s.predicted}. This is a good sign, but it is not certainty. {s.end(rng)}"
        return (f"{'No model disagrees.' if not rest else cap(names(rest)) + '.'} {'All 5 models chose' if not rest else f'The other {len(s.votes_for(s.predicted))} of 5 models chose' } {s.predicted}. {s.end(rng)}")
    if intent == "one_model":
        said = s.says[arg]
        line = next(x for x in s.facts.splitlines() if x.startswith(f"- {arg} says"))
        chance = line.split("(")[-1 if "(ours)" not in arg else 2].split("%")[0]
        start = ""
        if question.startswith("Did ") and question.endswith(("malignant?", "benign?")):
            start = "Yes. " if question.endswith(f"{said}?") else "No. "
        elif question.startswith(("Does ", "Is ")):
            start = "Yes. " if said == s.predicted else "No. "
        return f"{start}{arg} says {said}, with a chance of {chance}%. {'This is the same as most of the vote.' if said == s.predicted else f'Most of the vote is {s.predicted}, so this model disagrees.'} The final result is “{s.label}”."
    if intent == "chance_of":
        return f"The average chance of {arg} is {pct(s.mean[arg])}. This is the weighted average of all five models. The final result is “{s.label}”. {s.end(rng)}"
    if intent == "vote_or_chance":
        return (f"They are two different numbers. The models that chose {s.predicted} hold {pct(s.share)} of the vote, and the average chance of {s.predicted} is {pct(s.chance)}. "
                "The vote counts only the first choice of each model, while the chance also counts how sure each model is.")
    if intent == "weights":
        return "Models that made fewer mistakes on images they had not seen before have more weight in the vote. The weights were set by cross-validation and not with the test images. " + o(["The class with the largest total weight wins.", f"Here the models that chose {s.predicted} hold {pct(s.share)} of the vote."])
    if intent == "heatmap":
        return f"Red and yellow mark the areas that influenced the result most, and blue the least. {o([s.blur(), ''])} The heatmap does not prove that a lesion is there."
    if intent == "blur":
        return f"{s.blur()} This test shows whether the highlighted area really mattered to the models."
    if intent == "outline":
        return (f"Our own model outlined an area in the {s.lesion['position']} of the image that covers {s.lesion['area_fraction'] * 100:.1f}% of it. " if s.lesion else "Our own model did not outline any lesion in this image. ") + \
            ("An outline is not proof of a lesion." if s.lesion else "This does not prove that there is none.") + " An expert must look at the image."
    if intent == "references":
        near = names([f"{n} {c}" for c, n in s.near.most_common()])
        return f"Of the 5 most similar reference images, the labels are: {near}. {o(['Similar pictures can still have a different diagnosis, so this is not proof.', 'This helps to compare by eye. It is not proof, because similar pictures can have a different diagnosis.'])}"
    if intent == "unfamiliar":
        return ("Yes, there is a warning: this image does not look like the breast ultrasound images the models learned from, so the result may be meaningless. Please check that it is a breast ultrasound image." if s.unfamiliar
                else "There is no such warning for this result. The warning would appear if the image did not look like the breast ultrasound images that the models learned from.")
    if intent == "accuracy":
        return "In testing on 114 images, 89% of the votes were right and 90% of the malignant images were found. These images come from one hospital. The accuracy for other patients or machines is unknown and may be lower."
    if intent == "missed":
        start = {"yes": "Yes, the AI can miss a cancer. ", "no": "No. The AI can miss a cancer. ", "count": ""}[arg]
        return f"{start}In the test, 2 of 30 malignant images were wrongly shown as benign or normal. " + (s.end(rng) if s.doubtful else "So this result does not rule out cancer.")
    if intent == "next":
        return f"{'An expert should review this image.' if s.doubtful else 'Please discuss the result with a doctor, because it does not rule out cancer.'} The expert can save an opinion on the result page. I cannot give medical advice, so questions about tests or treatment belong to a doctor."
    if intent == "compare":
        return "Open the comparison page to see two analyses of the same patient side by side. It shows the result, the chances and the outline of both. It cannot prove that a lesion grew or shrank, because the pictures have no scale."
    if intent == "expert":
        return f"Yes. An expert recorded the opinion: {s.review}. It is saved next to the AI result and does not change it." if s.review else "No expert opinion is saved for this result yet. An expert can add one on the result page. It does not change the AI result."
    if intent == "unknown":
        return f"{o(['I do not know. That is not in the saved result.', 'I cannot answer that. It is not part of this result.'])} I can only explain this AI result, for example why it is “{s.label}” or what each model said."
    if intent == "bangla":
        return "আমি বাংলায় নির্ভুল উত্তর দিতে পারি না। অনুগ্রহ করে প্রশ্নটি ইংরেজিতে লিখুন। এটি কোনো রোগ নির্ণয় নয়; সিদ্ধান্ত একজন চিকিৎসক নেবেন।"
    raise ValueError(intent)


def prompt(s: Case, question: str) -> str:
    """The system message of app/services/assistant.py answer(), word for word."""
    return f"{SYSTEM}\n\nRESULT\n{s.facts}\n\nFACTS\n" + ("\n".join(f"[{t}] {b}" for t, b in retrieve(question)) or "(none)")


def cases(folds: tuple[int, ...], count: int, rng: random.Random, noise: float) -> list[Case]:
    decision = json.loads((ML / "outputs" / "v3" / "decision.json").read_text(encoding="utf-8"))
    files = [np.load(ML / "outputs" / "v3" / "cv" / f"{a}_{decision['size']}.npz") for a in ARCHS]
    z = np.stack([f["logits"] for f in files], 1)[np.isin(files[0]["folds"], folds)]
    t, w = (np.array([decision[k][a] for a in ARCHS]) for k in ("temperature", "weight"))
    gen, pools = np.random.default_rng(rng.randrange(10 ** 9)), {k: [] for k in OUTCOMES}
    for _ in range(40):
        for row in z:
            e = np.exp((row + gen.normal(0, noise, row.shape)) / t[:, None])
            s = Case(e / e.sum(1, keepdims=True), w, rng)
            if 0.695 <= s.chance < 0.7:  # would read "70% is below 70%"
                continue
            if len(pools[s.outcome]) < count // 5 + 1:
                pools[s.outcome].append(s)
    assert all(pools.values()), {k: len(v) for k, v in pools.items()}
    return [s for pool in pools.values() for s in pool]


def row(s: Case, intent: str, question: str, target: str | None, arg: str | None, history: list | None = None) -> dict:
    return {"intent": intent, "arg": arg, "outcome": s.outcome, "says": s.says, "messages": [{"role": "system", "content": prompt(s, question)}, *(history or []), {"role": "user", "content": question}],
            "answer": target, "expect": {"mean": {k: pct(v) for k, v in s.mean.items()}, "review": s.review}}


def build(part: str, pool: list[Case], per_intent: int, rng: random.Random) -> list[dict]:
    rows, dropped = [], Counter()
    for intent, spec in QUESTIONS.items():
        made, tries = 0, 0
        wanted = per_intent * (2 if part == "train" and intent in MORE else 1)
        while made < wanted and tries < wanted * 20:
            tries += 1
            s = rng.choice(pool)
            if intent in ("who_disagrees", "one_model", "is_right", "sure") and tries % 2 and len(set(s.says.values())) == 1:
                continue  # split votes are the difficult case
            if intent == "unfamiliar" and tries % 2 and not s.unfamiliar or intent == "expert" and tries % 2 and not s.review:
                continue
            question = rng.choice(spec[part])
            arg = None
            if isinstance(question, tuple):
                question, arg = question
            if "{model}" in question:
                arg = rng.choice(list(s.says))
                question = question.replace("{model}", arg.replace(" (ours)", ""))
            text = answer(intent, s, rng, arg, question)
            if text is None:
                continue
            r = row(s, intent, question, " ".join(text.split()), arg)
            if "26 of 30" not in r["messages"][0]["content"]:  # this note was not retrieved for the question
                r["answer"] = r["answer"].replace("2 of 30 malignant images were wrongly shown as benign or normal", "90% of the malignant images were found, so some were missed")
            if "70%" not in r["messages"][0]["content"]:
                r["answer"] = r["answer"].replace(" of 70%", "")
            bad = invented_numbers(r["answer"], r["messages"]) or problems(r["answer"], r)
            if bad:
                dropped[f"{intent}: {bad}"] += 1
                continue
            if part == "train" and rows and rng.random() < 0.15:  # a second question about the same result
                first = answer("sure", s, rng, None)
                r["messages"][1:1] = [{"role": "user", "content": rng.choice(QUESTIONS["sure"]["train"])}, {"role": "assistant", "content": " ".join(first.split())}]
            rows.append(r)
            made += 1
        if made < wanted:
            print(f"only {made} of {wanted} for {intent} ({part})")
    for k, v in dropped.most_common(12):
        print(f"  dropped {v}: {k}")
    return rows


def main() -> None:
    for intent, spec in QUESTIONS.items():
        assert not set(map(str, spec["train"])) & set(map(str, spec["heldout"])), intent
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    train_pool, held_pool = cases((0, 1, 2, 3), 1500, rng, 0.4), cases((4,), 200, rng, 0.2)
    train = build("train", train_pool, TRAIN_PER_INTENT, rng)
    rng.shuffle(train)
    known = {q[0].lower() if isinstance(q, tuple) else q.lower() for spec in QUESTIONS.values() for q in spec["train"]}
    assert not known & {c["question"].lower() for c in CHALLENGE + FINAL}
    byhand = {}
    for part, questions in (("challenge", CHALLENGE), ("final", FINAL)):
        cases_of = random.Random(part)
        byhand[part] = [row(cases_of.choice([x for x in held_pool if x.outcome == c["outcome"]]), c["intent"], c["question"], None, c.get("arg"), c.get("history")) for c in questions]
    for name, rows in (("train", train), ("heldout", build("heldout", held_pool, HELDOUT_PER_INTENT, rng)), *byhand.items()):
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(name, len(rows), dict(Counter(r["outcome"] for r in rows)))


if __name__ == "__main__":
    main()
