import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

from reportlab.pdfgen.canvas import Canvas

from app.core.config import settings
from app.ml.rule import OUTCOMES
from app.models.entities import Patient, Prediction, Study
from app.services.reports import create_pdf


class ReportServiceTests(unittest.TestCase):
    def report_text(self, outcome, **extra):
        drawn, draw = [], Canvas.drawString
        record = lambda pdf, x, y, text, *a, **k: (drawn.append(text), draw(pdf, x, y, text, *a, **k))  # noqa: E731
        with tempfile.TemporaryDirectory() as folder, patch.object(settings, "report_directory", folder), patch.object(Canvas, "drawString", record):
            patient = Patient(patient_code="TEST-ONLY", display_name="Private Name")
            study = Study(modality="Breast ultrasound", original_filename="scan.png", scan_date=date(2026, 5, 1), breast_side="left")
            prediction = Prediction(id=7, predicted_class="benign", probabilities={"benign": 0.8, "malignant": 0.2}, model_name="unit-test", model_version="0", processing_ms=1, **extra)
            key, path = create_pdf(patient, prediction, study, outcome)
            self.assertTrue(key.endswith(".pdf"))
            self.assertEqual(path.parent, Path(folder).resolve())
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))
            return " ".join(drawn)

    def test_every_outcome_is_the_title_result_and_the_notice_is_printed(self):
        for outcome, label in OUTCOMES.items():
            text = self.report_text(outcome)
            self.assertIn(f"Result: {label.replace('–', '-')}", text)
            self.assertIn("not a medical diagnosis", text)
            self.assertIn("scan date 2026-05-01, left breast", text)
            self.assertNotIn("Private Name", text, "the report uses the patient code only")

    def test_expert_opinion_is_printed_next_to_the_ai_result(self):
        text = self.report_text("possible_malignant", review_label="benign", review_note="Known cyst", reviewed_at=datetime(2026, 6, 1))
        self.assertIn("Result: Inconclusive - possible malignant", text)
        self.assertIn("Known cyst", text)


if __name__ == "__main__":
    unittest.main()
