"""Model pipeline QA: input validation, Grad-CAM, and exact reproducibility of the evaluated model."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image

from app.ml.contract import contract_file, get_contract
from app.ml.explainability import GradCAM, outline_image, overlay_image
from app.ml.inference import _run_member, run_analysis
from app.ml.model import load_model
from app.ml.preprocessing import load_ultrasound, model_frame, to_tensor
from app.ml.rule import OUTCOMES

BACKEND = Path(__file__).resolve().parents[1]
PROJECT = BACKEND.parent
FIXTURE = BACKEND / "tests" / "fixtures" / "reference_predictions.json"


def synthetic_ultrasound(size=(320, 260), seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    noise = rng.normal(90, 35, size=(size[1], size[0])).clip(0, 255).astype(np.uint8)
    noise[100:160, 120:200] //= 4  # dark hypoechoic "lesion"
    return Image.fromarray(noise).convert("RGB")


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_grayscale_frame_is_accepted_and_normalised(self):
        path = self.dir / "frame.png"
        synthetic_ultrasound().save(path)
        image = load_ultrasound(path)
        for size in (224, 320):
            x = to_tensor(model_frame(image, size))
            self.assertEqual(tuple(x.shape), (1, 3, size, size))
        self.assertTrue(np.isfinite(x.numpy()).all())
        self.assertEqual(image.size, (320, 260))

    def test_colour_photograph_is_rejected(self):
        path = self.dir / "photo.jpg"
        rng = np.random.default_rng(1)
        Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)).save(path)
        with self.assertRaises(HTTPException) as error:
            load_ultrasound(path)
        self.assertEqual(error.exception.status_code, 422)

    def test_tiny_image_is_rejected(self):
        path = self.dir / "tiny.png"
        Image.new("L", (32, 32), 120).save(path)
        with self.assertRaises(HTTPException) as error:
            load_ultrasound(path)
        self.assertEqual(error.exception.status_code, 422)

    def test_corrupted_file_is_rejected(self):
        path = self.dir / "broken.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"not really a png" * 10)
        with self.assertRaises(HTTPException) as error:
            load_ultrasound(path)
        self.assertEqual(error.exception.status_code, 422)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = load_model()

    def test_heatmaps_are_normalised_and_leave_the_models_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            synthetic_ultrasound().save(path)
            x = to_tensor(model_frame(load_ultrasound(path), self.loaded.input_size))
        self.assertEqual(len(self.loaded.members), 5)
        self.assertAlmostEqual(sum(m.weight for m in self.loaded.members), 1.0, places=3)
        for member in self.loaded.members:
            layer = dict(member.network.named_modules())[member.target_layer]
            count = lambda: (len(layer._forward_hooks), len(member.head._forward_pre_hooks) if member.head is not None else 0)  # noqa: E731
            before = count()
            for method in ("gradcam", "gradcam++"):
                cam, _ = GradCAM(member.network, member.target_layer, member.architecture == "swin_t")(lambda: member.network(x), method)
                self.assertEqual(cam.shape, (224, 224))
                self.assertGreaterEqual(cam.min(), 0.0)
                self.assertLessEqual(cam.max(), 1.0 + 1e-6)
            out = _run_member(member, x)
            self.assertAlmostEqual(float(out.probs.sum()), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(out.features)), 1.0, places=5)
            self.assertEqual(count(), before, "hooks must not stay on the shared model")
            self.assertTrue(all(p.grad is None for p in member.network.parameters()), "gradients must be cleared")

    def test_own_model_score_is_exactly_the_sum_of_its_evidence(self):
        own = next(m for m in self.loaded.members if m.architecture == "lesionnet")
        x = to_tensor(model_frame(synthetic_ultrasound(), self.loaded.input_size))
        with torch.inference_mode():
            logits = own.network(x)[0].numpy()
        np.testing.assert_allclose(_run_member(own, x).evidence.sum(0), logits, atol=1e-3)

    def test_overlay_and_outline_keep_aspect_ratio(self):
        cam = np.random.rand(224, 224)
        for out in (overlay_image(synthetic_ultrasound((900, 600)), cam), outline_image(synthetic_ultrasound((900, 600)), cam > 0.5)):
            self.assertEqual(out.size, (768, 512))
            self.assertEqual(out.mode, "RGB")

    def test_run_analysis_saves_every_picture_and_explains_the_result(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            synthetic_ultrasound().save(path)
            result = run_analysis(path, Path(folder) / "explanations")
            self.assertEqual(len(result.files), 8, "combined, outline, lesion and one heatmap per model")
            for key in result.files:
                with Image.open(Path(folder) / key) as im:
                    self.assertEqual(im.format, "PNG")
        json.dumps(result.details)  # must be storable as JSON
        self.assertIn(result.predicted_class, self.loaded.classes)
        self.assertIn(result.outcome, OUTCOMES)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=4)
        self.assertGreater(result.processing_ms, 0)
        self.assertTrue(result.details["explanation"][0].startswith("The vote: "))
        self.assertEqual({c: len(v) for c, v in result.details["references"]["per_class"].items()}, {c: 2 for c in self.loaded.classes})

    def test_image_that_is_not_ultrasound_is_flagged_as_unfamiliar(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "noise.png"
            Image.fromarray(np.random.default_rng(5).integers(0, 255, (300, 400), dtype=np.uint8)).save(path)
            result = run_analysis(path, Path(folder) / "explanations")
        self.assertIn("unfamiliar", [w["code"] for w in result.details["warnings"]])

    def test_reference_library_is_complete_and_excludes_test_images(self):
        library = self.loaded.references
        self.assertEqual(library.embeddings.shape[0], len(library.items))
        np.testing.assert_allclose(np.linalg.norm(library.embeddings, axis=1), 1.0, atol=1e-2)
        folder = contract_file(get_contract()["references"]["path"]) / "images"
        self.assertTrue(all((folder / f"{i['id']}.jpg").is_file() for i in library.items))
        manifest = PROJECT / "ml" / "outputs" / "data" / "manifest.csv"
        if manifest.is_file():
            with manifest.open(encoding="utf-8") as fh:
                split = {r["image"].rsplit("/", 1)[-1]: r["split"] for r in csv.DictReader(fh)}
            self.assertNotIn("test", {split[i["source"]] for i in library.items})

    @unittest.skipUnless(FIXTURE.is_file(), "reference fixture not exported")
    def test_web_pipeline_reproduces_evaluated_ensemble(self):
        """The web backend must give the same probabilities and votes the evaluation scripts measured."""
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(fixture["checkpoint_sha256"], {m["architecture"]: m["checkpoint"]["sha256"] for m in get_contract()["model"]["members"]})
        checked = 0
        for ref in fixture["predictions"]:
            image_path = PROJECT / "ml" / ref["image"]
            if not image_path.is_file():
                continue
            with tempfile.TemporaryDirectory() as folder:
                result = run_analysis(image_path, Path(folder) / "explanations")
            for model in result.details["models"]:
                for name, value in ref["models"][model["architecture"]].items():
                    self.assertAlmostEqual(model["probabilities"][name], value, delta=1e-4)
            self.assertEqual((result.predicted_class, result.details["votes_for_result"], result.outcome), (ref["predicted_class"], ref["votes"], ref["outcome"]))
            self.assertAlmostEqual(result.probabilities[result.predicted_class], ref["chance"], delta=1e-4)
            self.assertIsNone(result.details["development_split"])
            checked += 1
        if checked == 0:
            self.skipTest("BUSI images not present in ml/data/raw")

    def test_training_image_is_recognised_and_not_offered_as_its_own_reference(self):
        item = self.loaded.references.items[0]
        path = PROJECT / "ml" / "data" / "raw" / "Dataset_BUSI_with_GT" / item["label"] / item["source"]
        if not path.is_file():
            self.skipTest("BUSI images not present in ml/data/raw")
        with tempfile.TemporaryDirectory() as folder:
            result = run_analysis(path, Path(folder) / "explanations")
        self.assertIn(result.details["development_split"], ("train", "val"))
        self.assertIn("seen_image", [w["code"] for w in result.details["warnings"]])
        self.assertNotIn(item["id"], [r["id"] for r in result.details["references"]["nearest"]])


if __name__ == "__main__":
    unittest.main()
