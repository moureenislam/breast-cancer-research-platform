from pathlib import Path
from uuid import uuid4

from reportlab.lib.colors import HexColor, black
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

from app.core.config import settings
from app.ml.explanation_text import EVIDENCE_NAMES
from app.ml.rule import OUTCOMES
from app.models.entities import Patient, Prediction, Study

LEFT, WIDTH, TOP, BOTTOM = 54, 504, 744, 62
METHOD_NAMES = {"gradcam": "Grad-CAM", "gradcam++": "Grad-CAM++"}
OUTCOME_COLOURS = {"malignant": "#b42318", "possible_malignant": "#b54708", "inconclusive": "#475467", "benign": "#175cd3", "normal": "#067647"}
OUTCOME_MEANING = {
    "malignant": "The models found this image most similar to malignant cases. An expert must review it.",
    "possible_malignant": "At least one model says malignant. This result is not harmless: an expert must review it.",
    "inconclusive": "The models gave no clear answer. An expert should review the image.",
    "benign": "No model says malignant. A model can still be wrong.",
    "normal": "No model says malignant. A model can still be wrong.",
}


class Sheet:
    """Writes from top to bottom and starts a new page when the current one is full."""

    def __init__(self, path: Path, title: str):
        self.pdf = canvas.Canvas(str(path), pagesize=letter)
        self.pdf.setTitle(title)
        self.page, self.y = 1, TOP

    def finish_page(self) -> None:
        self.pdf.setFont("Helvetica-Oblique", 9)
        self.pdf.drawString(LEFT, 40, "Research output only. This report does not establish a clinical diagnosis.")
        self.pdf.drawRightString(LEFT + WIDTH, 40, f"Page {self.page}")

    def need(self, height: float) -> None:
        if self.y - height < BOTTOM:
            self.finish_page()
            self.pdf.showPage()
            self.page, self.y = self.page + 1, TOP

    def text(self, text: str, font: str = "Helvetica", size: float = 9, colour: str | None = None, keep: float = 0) -> None:
        """keep: extra height that must fit below, so that a heading is never left alone at the bottom."""
        lines = simpleSplit(str(text), font, size, WIDTH)
        self.need(len(lines) * (size + 4) + keep)
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(colour) if colour else black)
        for line in lines:
            self.pdf.drawString(LEFT, self.y, line)
            self.y -= size + 4
        self.pdf.setFillColor(black)

    def heading(self, text: str, keep: float = 40) -> None:
        self.y -= 8
        self.text(text, "Helvetica-Bold", 11, keep=keep)
        self.y -= 2

    def table(self, rows: list[list], widths: list[float], bold_last: bool = False) -> None:
        self.need(len(rows) * 14 + 4)
        for i, row in enumerate(rows):
            self.pdf.setFont("Helvetica-Bold" if i == 0 or (bold_last and i == len(rows) - 1) else "Helvetica", 9)
            x = LEFT
            for cell, width in zip(row, widths):
                self.pdf.drawString(x, self.y, str(cell))
                x += width
            self.y -= 14

    def pictures(self, entries: list[tuple[str, Path | None]], box_h: float) -> None:
        gap = 12
        box_w = (WIDTH - gap * (len(entries) - 1)) / len(entries)
        self.need(box_h + 24)
        lowest = 0.0
        for i, (label, path) in enumerate(entries):
            x = LEFT + i * (box_w + gap)
            self.pdf.setFont("Helvetica-Bold", 8.5)
            self.pdf.drawString(x, self.y, label)
            if path:
                reader = ImageReader(str(path))
                w, h = reader.getSize()
                scale = min(box_w / w, box_h / h)
                self.pdf.drawImage(reader, x, self.y - 7 - h * scale, width=w * scale, height=h * scale)
                lowest = max(lowest, h * scale)
            else:
                self.pdf.setFont("Helvetica", 9)
                self.pdf.drawString(x, self.y - 18, "Not available")
                lowest = max(lowest, 14)
        self.y -= lowest + 22

    def save(self) -> None:
        self.finish_page()
        self.pdf.save()


def _reliability(sheet: Sheet, prediction: Prediction, contract: dict) -> None:
    """Test-set results, printed only when the active contract describes the models that made this prediction."""
    model, evaluation = contract.get("model", {}), contract.get("evaluation", {})
    test = evaluation.get("test", {})
    if not test or (model.get("name"), model.get("version")) != (prediction.model_name, prediction.model_version):
        return
    sheet.heading(f"How reliable is this system? ({test['n']} test images that were not used for training)", keep=60)
    sheet.text(f"Accuracy {test['accuracy']:.3f}  |  precision {test['macro_precision']:.3f}  |  recall {test['macro_recall']:.3f}  |  "
               f"F1 {test['macro_f1']:.3f}  |  ROC-AUC {test['macro_roc_auc_ovr']:.3f}")
    mal = test["malignant_vs_rest"]
    sheet.text(f"Malignant vs rest: sensitivity {mal['sensitivity']:.3f}, specificity {mal['specificity']:.3f}")
    rule = evaluation.get("result_rule")
    if rule:
        shown, total = rule["malignant_images"], sum(rule["malignant_images"].values())
        sheet.text(f"With the result rule used here, {shown['malignant'] + shown['possible_malignant']} of {total} malignant test images were shown as malignant or possible malignant, "
                   f"{shown['inconclusive']} as inconclusive and {shown['clear']} as benign or normal.")


def create_pdf(patient: Patient, prediction: Prediction, study: Study, outcome: str, images: dict | None = None, contract: dict | None = None) -> tuple[str, Path]:
    """Build the research report from a saved prediction record. The title result is the same outcome every page shows.

    images: optional paths "study", "explanation", "outline", "lesion" and "reference_<class>".
    Analyses from earlier versions have fewer details; the missing parts are left out.
    """
    images, contract, details = images or {}, contract or {}, prediction.details or {}
    root = Path(settings.report_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    key = f"{uuid4().hex}.pdf"
    path = root / key
    sheet = Sheet(path, f"Research analysis {prediction.id}")
    sheet.text("Breast Ultrasound Research Analysis", "Helvetica-Bold", 16)
    sheet.text("Research/decision-support tool - not a medical diagnosis", size=10)
    sheet.y -= 6
    scan = ", ".join(filter(None, [f"scan date {study.scan_date}" if study.scan_date else "", f"{study.breast_side} breast" if study.breast_side else ""]))
    for line in (f"Analysis ID: {prediction.id}   |   Patient code: {patient.patient_code}",
                 f"Study: {study.modality} ({study.original_filename})" + (f"   |   {scan}" if scan else ""),
                 f"Analysis time (server local time): {prediction.created_at}",
                 f"Model: {prediction.model_name} / {prediction.model_version}   |   Processing time: {prediction.processing_ms} ms"):
        sheet.text(line)

    probabilities = {k: float(v) for k, v in prediction.probabilities.items()}
    sheet.y -= 10
    sheet.text(f"Result: {OUTCOMES.get(outcome, outcome).replace('–', '-')}", "Helvetica-Bold", 16, OUTCOME_COLOURS.get(outcome))
    sheet.text(OUTCOME_MEANING.get(outcome, ""), size=10)
    for warning in details.get("warnings", []):
        sheet.y -= 2
        sheet.text(f"Note: {warning['text']}", "Helvetica-Bold")
    sheet.y -= 8

    classes, models = list(probabilities), details.get("models", [])
    weighted = any("weight" in m for m in models)
    rows = [["Model", "Says", *(["Weight"] if weighted else []), *(f"Chance {c}" for c in classes)]]
    for m in models:
        rows.append([m["name"], m["predicted_class"], *([f"{m['weight'] * 100:.0f}%"] if weighted else []), *(f"{m['probabilities'][c] * 100:.1f}%" for c in classes)])
    if models:
        rows.append(["All models together", prediction.predicted_class, *(["100%"] if weighted else []), *(f"{probabilities[c] * 100:.1f}%" for c in classes)])
    else:
        rows.append(["Model", prediction.predicted_class, *(f"{probabilities[c] * 100:.1f}%" for c in classes)])
    sheet.table(rows, [140, 72, *([50] if weighted else []), *([80] * len(classes))], bold_last=bool(models))
    sheet.y -= 8

    pictures = [("Uploaded image", images.get("study")), ("Heatmap", images.get("explanation"))]
    if details:
        pictures.append(("Most important area", images.get("outline")))
    if details.get("lesion_key"):
        pictures.append(("Outline by our own model", images.get("lesion")))
    sheet.pictures(pictures, 150 if details else 200)
    sheet.text("Red and yellow areas influenced the result most, blue areas least. A heatmap shows where the models were sensitive; it does not prove that a lesion is present.")

    if details:
        sheet.heading("Why this result?")
        for line in details.get("explanation", []):
            sheet.text(f"-  {line}")
        evidence = details.get("evidence")
        if evidence:
            sheet.heading("How our own model added up its answer", keep=110)
            sheet.text("Each row is a part of the score. A higher number speaks more for that class. The class with the highest total wins.")
            sheet.y -= 2
            rows = [["Evidence", *classes]]
            rows += [[(EVIDENCE_NAMES.get(name) or "starting point").capitalize(), *(f"{values[c]:+.2f}" for c in classes)] for name, values in ((k, evidence[k]) for k in (*EVIDENCE_NAMES, "starting_point") if k in evidence)]
            rows.append(["Total", *(f"{sum(v[c] for v in evidence.values()):+.2f}" for c in classes)])
            sheet.table(rows, [220, *([80] * len(classes))], bold_last=True)
        similar = details.get("references", {}).get("per_class", {})
        sheet.heading("Comparison with reference images", keep=180)
        sheet.text("The most similar labelled image of each class. A yellow outline is the lesion marked by experts. Similar pictures can still have a different diagnosis.")
        sheet.y -= 6
        entries = [(f"{c} (similarity {similar[c][0]['similarity']:.2f})", images.get(f"reference_{c}")) for c in classes if similar.get(c)]
        sheet.pictures([("Uploaded image", images.get("study")), *entries], 120)
        sheet.heading("Signs to compare by eye")
        sheet.text("Often benign: oval or round shape, smooth clear edge, wider than tall.")
        sheet.text("Often malignant: irregular shape, spiky or unclear edge, taller than wide, dark shadow behind the lesion.")
        sheet.text("This is general guidance based on the ACR BI-RADS ultrasound terms. The models did not measure these signs.")
    if prediction.review_label:
        sheet.heading("Expert opinion")
        sheet.text(f"{prediction.review_label.capitalize()}, recorded {prediction.reviewed_at} (server local time)." + (f" Note: {prediction.review_note}" if prediction.review_note else ""))
    _reliability(sheet, prediction, contract)
    if details:
        same = (contract.get("model", {}).get("name"), contract.get("model", {}).get("version")) == (prediction.model_name, prediction.model_version)
        sheet.heading("Method")
        if same:
            sheet.text(contract["model"]["rule"])
        methods = ", ".join(f"{m['name']}: {METHOD_NAMES.get(m['xai_method'], m['xai_method'])}" for m in models)
        sheet.text(f"The heatmap is the average of the models that voted for the class ({methods}).")
        if contract.get("dataset", {}).get("citation"):
            sheet.text(f"Reference images and training data: {contract['dataset']['citation']}", size=8)
    sheet.save()
    return key, path
