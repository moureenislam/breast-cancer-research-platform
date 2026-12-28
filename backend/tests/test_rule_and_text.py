"""The result rule, the explanation text, the comparison of two scans and the question box. No AI model is loaded here."""
import itertools
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.ml.explanation_text import explain, warnings_for
from app.ml.rule import NEEDS_REVIEW, OUTCOMES, decide, outcome_for, outcome_of_saved
from app.models.entities import Prediction, Study
from app.services import assistant
from app.services.comparison import compare

CLASSES = ["normal", "benign", "malignant"]
EQUAL = np.full(5, 0.2)


def chances(*winners: tuple[str, float]) -> np.ndarray:
    """One row per model: the named class gets the given chance, the others share the rest."""
    rows = []
    for name, p in winners:
        row = np.full(3, (1 - p) / 2)
        row[CLASSES.index(name)] = p
        rows.append(row)
    return np.array(rows)


class RuleTests(unittest.TestCase):
    def outcome(self, probs, weights=EQUAL, limit=0.7):
        return decide(probs, weights, CLASSES, limit)

    def test_clear_cases(self):
        for name in CLASSES:
            d = self.outcome(chances(*[(name, 0.9)] * 5))
            self.assertEqual((d.outcome, d.votes, CLASSES[d.index]), (name, 5, name))

    def test_one_malignant_vote_is_never_shown_as_benign_or_normal(self):
        for other in ("benign", "normal"):
            for p in (0.5, 0.8, 0.99, 1.0):
                self.assertEqual(self.outcome(chances(*[(other, p)] * 4, ("malignant", 0.4))).outcome, "possible_malignant")

    def test_no_combination_of_votes_hides_a_malignant_vote(self):
        rng = np.random.default_rng(0)
        for votes in itertools.product(CLASSES, repeat=5):
            weights = rng.dirichlet(np.ones(5))
            d = self.outcome(chances(*[(v, float(rng.uniform(0.4, 1))) for v in votes]), weights)
            if "malignant" in votes:
                self.assertIn(d.outcome, ("malignant", "possible_malignant"), votes)
            else:
                self.assertIn(d.outcome, ("inconclusive", "benign", "normal"), votes)
            if d.outcome in CLASSES:
                self.assertGreaterEqual(d.mean[d.index], 0.7)

    def test_malignant_vote_below_the_limit_is_possible_malignant(self):
        self.assertEqual(self.outcome(chances(*[("malignant", 0.6)] * 5)).outcome, "possible_malignant")

    def test_low_chance_or_no_majority_is_inconclusive(self):
        self.assertEqual(self.outcome(chances(*[("benign", 0.6)] * 5)).outcome, "inconclusive")
        self.assertEqual(outcome_for("benign", 0.75, 0.5, 0, 0.7), "inconclusive")
        self.assertEqual(outcome_for("benign", 0.75, 0.51, 0, 0.7), "benign")

    def test_the_limit_itself_counts_as_reached(self):
        self.assertEqual(outcome_for("benign", 0.7, 1, 0, 0.7), "benign")
        self.assertEqual(outcome_for("malignant", 0.7, 1, 5, 0.7), "malignant")

    def test_weights_can_beat_the_number_of_votes(self):
        d = self.outcome(chances(("normal", 0.9), ("normal", 0.9), ("normal", 0.9), ("benign", 0.9), ("benign", 0.9)), np.array([0.1, 0.1, 0.1, 0.35, 0.35]))
        self.assertEqual((CLASSES[d.index], d.votes), ("benign", 2))
        self.assertAlmostEqual(d.share, 0.7)

    def test_analyses_saved_by_older_versions_follow_the_same_rule(self):
        two_of_three = {"models": [{"predicted_class": c} for c in ("benign", "benign", "malignant")], "votes_for_result": 2, "models_total": 3}
        self.assertEqual(outcome_of_saved("benign", {"benign": 0.95}, two_of_three, 0.7), "possible_malignant")
        self.assertEqual(outcome_of_saved("benign", {"benign": 0.95}, None, 0.7), "benign")
        self.assertEqual(outcome_of_saved("malignant", {"malignant": 0.55}, None, 0.7), "possible_malignant")
        self.assertEqual(outcome_of_saved("normal", {}, None, 0.7), "inconclusive")

    def test_every_doubtful_or_malignant_outcome_is_on_the_review_list(self):
        self.assertEqual(set(OUTCOMES) - set(NEEDS_REVIEW), {"benign", "normal"})


def details(classes, predicted="benign", chance=0.8, **extra):
    votes = classes.count(predicted)
    return {"schema": 2, "models": [{"name": f"M{i}", "predicted_class": c, "weight": 1 / len(classes), "probabilities": {k: 0.8 if k == c else 0.1 for k in CLASSES}} for i, c in enumerate(classes)],
            "votes_for_result": votes, "models_total": len(classes), "majority": votes / len(classes) > 0.5, "vote_weight": votes / len(classes), "decision_limit": 0.7,
            "familiarity": {"unfamiliar": False}, "development_split": None, "highlight": {"position": "centre", "area_fraction": 0.1},
            "blur_check": {"before": chance, "after": 0.4}, "references": {"nearest": [{"label": "benign"}] * 5}, **extra}


class WarningTests(unittest.TestCase):
    def codes(self, *args):
        return [w["code"] for w in warnings_for(*args)]

    def test_clear_result_has_no_warning(self):
        self.assertEqual(self.codes("benign", "benign", 0.9, details(["benign"] * 5)), [])

    def test_a_single_malignant_vote_names_the_model(self):
        out = warnings_for("benign", "possible_malignant", 0.8, details(["benign"] * 4 + ["malignant"]))
        self.assertEqual([w["code"] for w in out], ["possible_malignant"])
        self.assertIn("M4 predicted malignant", out[0]["text"])

    def test_inconclusive_gives_the_reason(self):
        text = warnings_for("benign", "inconclusive", 0.5, details(["benign", "benign", "normal", "normal"]))[0]["text"]
        self.assertIn("below the limit of 70%", text)
        self.assertIn("more than half", text)

    def test_split_unfamiliar_and_seen_images_are_flagged(self):
        self.assertEqual(self.codes("malignant", "malignant", 0.9, details(["malignant"] * 4 + ["benign"], "malignant")), ["split_vote"])
        self.assertEqual(self.codes("benign", "benign", 0.9, details(["benign"] * 4 + ["normal"])), ["split_vote"])
        self.assertIn("unfamiliar", self.codes("benign", "benign", 0.9, details(["benign"] * 5, familiarity={"unfamiliar": True})))
        self.assertIn("seen_image", self.codes("benign", "benign", 0.9, details(["benign"] * 5, development_split="train")))


class ExplanationTests(unittest.TestCase):
    def lines(self, before=0.8, after=0.4, **extra):
        return explain("benign", "benign", {"normal": 0.1, "benign": before, "malignant": 0.9 - before}, details(["benign"] * 5, blur_check={"before": before, "after": after}, **extra))

    def test_blur_sentence_matches_the_direction_of_the_change(self):
        self.assertIn("relied on it", self.lines(0.8, 0.4)[3])
        self.assertIn("with caution", self.lines(0.8, 0.77)[3])
        self.assertIn("spoke against benign", self.lines(0.42, 0.56)[3])

    def test_own_model_sentence_uses_the_largest_part_of_the_score(self):
        zero = dict.fromkeys(CLASSES, 0.0)
        evidence = {"whole_image": {**zero, "malignant": 0.5}, "lesion_found": zero, "lesion_inside": {**zero, "benign": 2.0}, "surrounding_ring": zero, "starting_point": zero}
        text = " ".join(self.lines(evidence=evidence, lesion=None))
        self.assertIn("chose benign over malignant mainly because of the inside of the lesion; the whole image spoke for malignant", text)
        self.assertIn("did not outline any lesion", text)


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def pair(first=0.2, second=0.8, sides=("left", "left"), versions=("3.0.0", "3.0.0"), dates=(date(2026, 5, 1), date(2026, 10, 1)), files=("a", "b")):
        out = []
        for i, (p, side, version, day, digest) in enumerate(zip((first, second), sides, versions, dates, files)):
            study = Study(id=i + 1, scan_date=day, breast_side=side, sha256=digest)
            lesion = {"area_fraction": 0.1 * (i + 1), "width_to_height": 1.5}
            out += [Prediction(probabilities={"malignant": p, "benign": 1 - p}, details={"schema": 2, "lesion": lesion}, model_name="m", model_version=version), study]
        return out

    def run_pair(self, **kwargs):
        old, s1, new, s2 = self.pair(**kwargs)
        return compare(old, "benign", s1, s1.scan_date or date(2026, 5, 1), new, "malignant", s2, s2.scan_date or date(2026, 10, 1))

    def test_change_is_reported_in_the_right_direction(self):
        r = self.run_pair()
        self.assertEqual(r["days_between"], 153)
        self.assertTrue(r["outcome_changed"])
        text = " ".join(r["summary"])
        self.assertIn("about 5 months", text)
        self.assertIn("changed from Benign to Malignant", text)
        self.assertIn("went up (from 20% to 80%)", text)
        self.assertIn("10.0% of the earlier image and 20.0%", text)
        self.assertEqual(len(r["cautions"]), 1, "only the general caution for a clean pair")

    def test_small_changes_are_not_called_a_change(self):
        self.assertIn("stayed about the same", " ".join(self.run_pair(first=0.50, second=0.55)["summary"]))

    def test_unfair_comparisons_are_pointed_out(self):
        self.assertIn("different versions", " ".join(self.run_pair(versions=("2.0.0", "3.0.0"))["cautions"]))
        self.assertIn("different sides", " ".join(self.run_pair(sides=("left", "right"))["cautions"]))
        self.assertIn("not recorded", " ".join(self.run_pair(sides=("left", None))["cautions"]))
        self.assertIn("scan date is missing", " ".join(self.run_pair(dates=(None, date(2026, 10, 1)))["cautions"]))
        self.assertIn("same image file", " ".join(self.run_pair(files=("a", "a"))["cautions"]))


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.prediction = Prediction(probabilities={"benign": 0.8, "malignant": 0.2}, predicted_class="benign", model_version="3.0.0",
                                     details={**details(["benign"] * 4 + ["malignant"]), "explanation": ["The vote: 4 of 5."], "warnings": []})
        self.contract = {"model": {"version": "3.0.0"}}

    def ask(self, question="Why is it possible malignant?", **reply):
        with patch.object(assistant, "_ask_model", **reply) as model:
            return assistant.answer(question, [], self.prediction, "possible_malignant", self.contract), model

    def test_the_language_model_gets_the_saved_result_and_the_rules(self):
        out, model = self.ask(return_value=("Because one model said malignant.", "ours"))
        system = model.call_args.args[0][0]["content"]
        self.assertIn("Final result: Inconclusive – possible malignant", system)
        self.assertIn("M4 says malignant", system)
        self.assertIn("Never give a diagnosis", system)
        self.assertEqual(out["answer"], "Because one model said malignant.")
        self.assertIn("not a diagnosis", out["notice"])

    def test_without_a_language_model_the_notes_are_shown_and_labelled(self):
        for problem in (ConnectionRefusedError(), TimeoutError(), KeyError("message")):
            out, _ = self.ask(side_effect=problem)
            self.assertIsNone(out["language_model"])
            self.assertTrue(out["answer"])
            self.assertIn("not running", out["notice"])

    def test_thinking_text_is_removed(self):
        reply = json.dumps({"message": {"content": "Let me think...</think>\n\nThe answer."}}).encode()
        with patch.object(assistant.urllib.request, "urlopen") as opened:
            opened.return_value.__enter__.return_value.read.return_value = reply
            self.assertEqual(assistant._ask_model([])[0], "The answer.")

    def test_an_answer_that_contradicts_the_result_is_not_shown(self):
        for wrong in ("No model chose malignant.", "The average chance of malignant is 97.3%.", "All 5 models chose benign.", "You are healthy.", "This is harmless."):
            out, _ = self.ask(return_value=(wrong, "ours"))
            self.assertNotIn(wrong, out["answer"])
            self.assertIn("possible malignant", out["answer"])
            self.assertIn("did not match", out["notice"])
        for right in ("4 of 5 models chose benign. An expert should review the image.", "I cannot say that this is harmless."):
            self.assertEqual(self.ask(return_value=(right, "ours"))[0]["answer"], right)

    def test_the_second_language_model_is_used_only_if_the_first_is_not_installed(self):
        missing = assistant.urllib.error.HTTPError("", 404, "", None, None)
        with patch.object(assistant, "_ask_ollama", side_effect=[missing, "Hello"]):
            self.assertEqual(assistant._ask_model([]), ("Hello", assistant.settings.assistant_fallback))
        with patch.object(assistant, "_ask_ollama", side_effect=TimeoutError) as asked:
            self.assertRaises(TimeoutError, assistant._ask_model, [])
            self.assertEqual(asked.call_count, 1)

    def test_retrieval_finds_the_right_note(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a.md").write_text("# Notes\n## Vote weights\nBetter models get more weight.\n## Heatmap\nRed areas influenced the result.\n", encoding="utf-8")
            assistant._passages.cache_clear()
            with patch.object(assistant, "KNOWLEDGE", Path(folder)):
                try:
                    self.assertEqual(assistant.retrieve("what does the red heatmap mean?")[0][0], "Heatmap")
                    self.assertEqual(assistant.retrieve("qqq zzz"), [])
                finally:
                    assistant._passages.cache_clear()

    def test_project_notes_answer_the_expected_questions(self):
        for question, expected in (("Why is the result inconclusive?", "nconclusive"), ("What does the heatmap show?", "eatmap"), ("How accurate is the system?", "accuracy"),
                                   ("What else could it be?", "fibroadenoma")):
            found = assistant.retrieve(question)
            self.assertTrue(found, question)
            self.assertIn(expected, " ".join(t + b for t, b in found))


if __name__ == "__main__":
    unittest.main()
