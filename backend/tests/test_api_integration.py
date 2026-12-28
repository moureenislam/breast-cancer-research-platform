"""End-to-end API tests against a real, disposable MySQL database.

Runs only when TEST_DATABASE_URL is set, e.g.
  TEST_DATABASE_URL=mysql+pymysql://root@127.0.0.1:3307/breast_cancer_test
The database must already contain database/schema.sql. Every table is emptied first,
so NEVER point this at a database whose data you want to keep.
"""
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

TEST_DB = os.environ.get("TEST_DATABASE_URL")
PROJECT = Path(__file__).resolve().parents[2]


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def sample_ultrasound() -> bytes:
    """A real BUSI test-split frame when available, otherwise a synthetic grayscale frame."""
    for path in sorted((PROJECT / "ml" / "data" / "raw" / "Dataset_BUSI_with_GT" / "malignant").glob("malignant (1*).png")):
        if "_mask" not in path.name:
            return path.read_bytes()
    rng = np.random.default_rng(0)
    return png_bytes(Image.fromarray(rng.normal(90, 30, (300, 400)).clip(0, 255).astype(np.uint8)))


@unittest.skipUnless(TEST_DB, "set TEST_DATABASE_URL to a disposable MySQL database to run integration tests")
class ApiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from sqlalchemy import create_engine, text
        from sqlalchemy.orm import sessionmaker

        from app.core.config import settings
        from app.core.database import get_db
        from app.main import app

        cls.tmp = tempfile.TemporaryDirectory()
        cls.patches = [
            patch.object(settings, "secret_key", "integration-test-secret-key-0123456789abcdef"),
            patch.object(settings, "upload_directory", str(Path(cls.tmp.name) / "uploads")),
            patch.object(settings, "report_directory", str(Path(cls.tmp.name) / "reports")),
            patch.object(settings, "max_upload_size", 2 * 1024 * 1024),
        ]
        for p in cls.patches:
            p.start()
        cls.engine = create_engine(TEST_DB, pool_pre_ping=True)
        with cls.engine.begin() as conn:
            name = conn.execute(text("SELECT DATABASE()")).scalar()
            assert name and name.endswith("_test"), f"refusing to wipe non-test database {name!r}"
            conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))
            for table in ("reports", "predictions", "studies", "patients", "audit_logs", "revoked_tokens", "users"):
                conn.execute(text(f"DELETE FROM {table}"))
            conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))
        Session = sessionmaker(bind=cls.engine, autoflush=False, autocommit=False)

        def test_db():
            db = Session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = test_db
        cls.app = app
        cls.get_db = get_db
        cls.client = TestClient(app)
        cls.image = sample_ultrasound()

    @classmethod
    def tearDownClass(cls):
        cls.app.dependency_overrides.pop(cls.get_db, None)
        for p in cls.patches:
            p.stop()
        cls.engine.dispose()
        cls.tmp.cleanup()

    # helpers -----------------------------------------------------------------
    def register(self, email, name="Researcher"):
        r = self.client.post("/api/auth/register", json={"full_name": name, "email": email, "password": "correct-horse-battery-42"})
        self.assertEqual(r.status_code, 201, r.text)
        return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()["user"]

    def make_patient(self, headers, code):
        r = self.client.post("/api/patients", json={"patient_code": code, "display_name": f"Subject {code}"}, headers=headers)
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()

    def upload(self, headers, patient_id, name, content, mime):
        return self.client.post(f"/api/patients/{patient_id}/studies", files={"file": (name, content, mime)}, headers=headers)

    # tests ---------------------------------------------------------------------
    def test_01_health_reports_database_and_model(self):
        with patch("app.main.engine", self.engine):
            r = self.client.get("/api/health")
        self.assertEqual(r.json(), {"status": "ok", "database": "ok", "model": "ready"})
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")

    def test_02_full_analysis_workflow(self):
        headers, _ = self.register("flow@example.org")
        patient = self.make_patient(headers, "QA-FLOW-1")
        r = self.upload(headers, patient["id"], "scan.png", self.image, "image/png")
        self.assertEqual(r.status_code, 201, r.text)
        study = r.json()
        self.assertEqual(study["validation_status"], "ready_for_analysis")

        timings = []
        for _ in range(3):  # first call may include model loading; later calls are the steady state
            started = time.perf_counter()
            r = self.client.post("/api/analyses", json={"study_id": study["id"]}, headers=headers)
            timings.append(time.perf_counter() - started)
            self.assertEqual(r.status_code, 201, r.text)
        print(f"\n  analysis request seconds: first {timings[0]:.2f}, then {', '.join(f'{t:.2f}' for t in timings[1:])}")
        self.assertLess(min(timings[1:]), 5, "a warm analysis request should finish within 5 s on CPU")
        body = r.json()
        prediction = body["prediction"]
        self.assertIn(prediction["predicted_class"], ["normal", "benign", "malignant"])
        self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0, places=4)
        first_three = {(p["predicted_class"], p["outcome"]) for p in self.client.get("/api/predictions", headers=headers).json()}
        self.assertEqual(len(first_three), 1, "re-analysing the same image must give the same class (deterministic)")

        details = prediction["details"]
        votes = [m["predicted_class"] for m in details["models"]]
        self.assertEqual(len(votes), 5)
        self.assertEqual(votes.count(prediction["predicted_class"]), details["votes_for_result"])
        self.assertAlmostEqual(details["vote_weight"], sum(m["weight"] for m in details["models"] if m["predicted_class"] == prediction["predicted_class"]), places=3)
        self.assertAlmostEqual(body["confidence"], sum(m["weight"] * m["probabilities"][prediction["predicted_class"]] for m in details["models"]), places=3)
        if "malignant" in votes:
            self.assertIn(body["outcome"], ("malignant", "possible_malignant"))
        pictures = set()
        for view in ("combined", "outline", "lesion", *(m["architecture"] for m in details["models"])):
            r = self.client.get(f"/api/predictions/{prediction['id']}/explanation", params={"view": view}, headers=headers)
            self.assertEqual(r.status_code, 200, view)
            self.assertEqual(r.headers["content-type"], "image/png")
            pictures.add(r.content)
        self.assertEqual(len(pictures), 8, "every view must be a different picture")
        self.assertEqual(self.client.get(f"/api/predictions/{prediction['id']}/explanation", params={"view": "../../.env"}, headers=headers).status_code, 404)
        r = self.client.get(f"/api/studies/{study['id']}/image", headers=headers)
        self.assertEqual(r.status_code, 200)

        r = self.client.post(f"/api/predictions/{prediction['id']}/reports", headers=headers)
        self.assertEqual(r.status_code, 201, r.text)
        pdf = self.client.get(f"/api/{r.json()['download_url'].lstrip('/')}", headers=headers)
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertGreater(len(pdf.content), 20_000, "report should embed the image and heatmap")

        summary = self.client.get("/api/dashboard/summary", headers=headers).json()
        self.assertEqual(summary["patients"], 1)
        self.assertEqual(summary["analyses"], 3)
        self.assertEqual(summary["images_analysed"], 1, "an image that is analysed again counts once")
        # The same status everywhere: dashboard, history, detail, reports.
        everywhere = [summary["outcomes"][0]["outcome"], summary["recent_analyses"][0]["outcome"], self.client.get("/api/reports", headers=headers).json()[0]["outcome"],
                      self.client.get("/api/predictions", headers=headers).json()[0]["outcome"], self.client.get(f"/api/predictions/{prediction['id']}", headers=headers).json()["outcome"]]
        self.assertEqual(set(everywhere), {body["outcome"]})
        history = self.client.get(f"/api/patients/{patient['id']}/history", headers=headers).json()
        self.assertEqual(len(history["predictions"]), 3)
        self.assertEqual(history["studies"][0]["validation_status"], "analyzed")

        # Deleting the patient removes the database rows and every private file.
        uploads = Path(self.tmp.name) / "uploads"
        reports = Path(self.tmp.name) / "reports"
        self.assertTrue(any(uploads.rglob("*.png")))
        r = self.client.delete(f"/api/patients/{patient['id']}", headers=headers)
        self.assertEqual(r.status_code, 204)
        self.assertFalse(any(p.is_file() for p in uploads.rglob("*")), "uploads and heatmaps must be deleted")
        self.assertFalse(any(p.is_file() for p in reports.rglob("*")), "reports must be deleted")
        self.assertEqual(self.client.get(f"/api/predictions/{prediction['id']}", headers=headers).status_code, 404)

    def test_03_researchers_cannot_see_each_others_data(self):
        alice, _ = self.register("alice@example.org", "Alice")
        bob, _ = self.register("bob@example.org", "Bob")
        patient = self.make_patient(alice, "QA-ISO-1")
        study = self.upload(alice, patient["id"], "scan.png", self.image, "image/png").json()
        prediction = self.client.post("/api/analyses", json={"study_id": study["id"]}, headers=alice).json()["prediction"]
        for method, url in [("get", f"/api/patients/{patient['id']}"), ("get", f"/api/patients/{patient['id']}/history"),
                            ("get", f"/api/predictions/{prediction['id']}"), ("get", f"/api/predictions/{prediction['id']}/explanation"),
                            ("get", f"/api/studies/{study['id']}/image"), ("get", f"/api/patients/{patient['id']}/comparison?first={prediction['id']}&second={prediction['id'] + 1}"),
                            ("delete", f"/api/patients/{patient['id']}")]:
            self.assertEqual(getattr(self.client, method)(url, headers=bob).status_code, 404, url)
        self.assertEqual(self.client.post("/api/analyses", json={"study_id": study["id"]}, headers=bob).status_code, 404)
        self.assertEqual(self.client.put(f"/api/predictions/{prediction['id']}/review", json={"label": "benign"}, headers=bob).status_code, 404)
        self.assertEqual(self.client.post(f"/api/predictions/{prediction['id']}/chat", json={"question": "why?"}, headers=bob).status_code, 404)
        self.assertEqual(self.client.patch(f"/api/studies/{study['id']}", json={"breast_side": "left"}, headers=bob).status_code, 404)
        self.assertNotIn("QA-ISO-1", self.client.get("/api/predictions/export.csv", headers=bob).text)
        self.assertEqual(self.client.get("/api/patients", headers=bob).json()["total"], 0)
        self.assertEqual(self.client.get("/api/predictions", headers=bob).json(), [])
        self.assertEqual(self.client.get("/api/admin/users", headers=bob).status_code, 403)
        self.assertEqual(self.client.get("/api/admin/audit-logs", headers=bob).status_code, 403)

    def test_04_upload_validation(self):
        headers, _ = self.register("upload@example.org")
        patient = self.make_patient(headers, "QA-UP-1")
        pid = patient["id"]
        uploads = Path(self.tmp.name) / "uploads"
        before = {p for p in uploads.glob("*") if p.is_file()} if uploads.exists() else set()
        self.assertEqual(self.upload(headers, pid, "notes.txt", b"hello", "text/plain").status_code, 415)
        self.assertEqual(self.upload(headers, pid, "fake.png", b"GIF89a....", "image/png").status_code, 415)
        rng = np.random.default_rng(3)
        photo = png_bytes(Image.fromarray(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)))
        self.assertEqual(self.upload(headers, pid, "photo.png", photo, "image/png").status_code, 422)
        big = b"\x89PNG\r\n\x1a\n" + b"0" * (3 * 1024 * 1024)
        self.assertEqual(self.upload(headers, pid, "big.png", big, "image/png").status_code, 413)
        pdf = self.upload(headers, pid, "letter.pdf", b"%PDF-1.4\n%test\n", "application/pdf")
        self.assertEqual(pdf.status_code, 201)
        self.assertEqual(pdf.json()["validation_status"], "reference_only")
        self.assertEqual(self.client.post("/api/analyses", json={"study_id": pdf.json()["id"]}, headers=headers).status_code, 422)
        self.assertEqual(self.client.post("/api/analyses", json={"study_id": 999999}, headers=headers).status_code, 404)
        self.assertEqual(self.client.post("/api/analyses", json={"study_id": "x"}, headers=headers).status_code, 422)
        # Rejected uploads must not leave files behind: only the PDF remains.
        new_files = {p for p in uploads.glob("*") if p.is_file()} - before
        self.assertEqual([p.suffix for p in new_files], [".pdf"])

    def test_05_logout_and_password_change_revoke_tokens(self):
        headers, _ = self.register("tokens@example.org")
        self.assertEqual(self.client.get("/api/auth/me", headers=headers).status_code, 200)
        self.assertEqual(self.client.post("/api/auth/logout", headers=headers).status_code, 204)
        self.assertEqual(self.client.get("/api/auth/me", headers=headers).status_code, 401)

        login = self.client.post("/api/auth/login", json={"email": "tokens@example.org", "password": "correct-horse-battery-42"})
        old = {"Authorization": f"Bearer {login.json()['access_token']}"}
        r = self.client.post("/api/auth/password", json={"current_password": "correct-horse-battery-42", "new_password": "another-strong-pass-77"}, headers=old)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/api/auth/me", headers=old).status_code, 401)
        self.assertEqual(self.client.post("/api/auth/login", json={"email": "tokens@example.org", "password": "correct-horse-battery-42"}).status_code, 401)
        self.assertEqual(self.client.post("/api/auth/login", json={"email": "tokens@example.org", "password": "another-strong-pass-77"}).status_code, 200)

    def test_06_registration_and_login_validation(self):
        self.register("dupe@example.org")
        r = self.client.post("/api/auth/register", json={"full_name": "X", "email": "DUPE@example.org", "password": "correct-horse-battery-42"})
        self.assertEqual(r.status_code, 409)
        r = self.client.post("/api/auth/register", json={"full_name": "X", "email": "weak@example.org", "password": "short1"})
        self.assertEqual(r.status_code, 422)
        r = self.client.post("/api/auth/login", json={"email": "nobody@example.org", "password": "whatever-123"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(self.client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code, 401)

    def test_07_admin_can_manage_users_and_see_audit(self):
        from sqlalchemy import text

        headers, user = self.register("admin@example.org", "Admin")
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE users SET role='admin' WHERE id=:id"), {"id": user["id"]})
        _, other = self.register("member@example.org")
        r = self.client.patch(f"/api/admin/users/{other['id']}", json={"is_active": False}, headers=headers)
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["is_active"])
        self.assertEqual(self.client.post("/api/auth/login", json={"email": "member@example.org", "password": "correct-horse-battery-42"}).status_code, 401)
        self.assertEqual(self.client.patch(f"/api/admin/users/{user['id']}", json={"is_active": False}, headers=headers).status_code, 400)
        self.assertEqual(self.client.patch(f"/api/admin/users/{other['id']}", json={"role": "superuser"}, headers=headers).status_code, 422)
        actions = {row["action"] for row in self.client.get("/api/admin/audit-logs", headers=headers).json()}
        self.assertTrue({"register", "user_update"} <= actions)

    def test_09_reference_library(self):
        self.assertEqual(self.client.get("/api/references").status_code, 401)
        self.assertEqual(self.client.get("/api/references/0/image").status_code, 401)
        headers, _ = self.register("library@example.org")
        page = self.client.get("/api/references", params={"label": "malignant", "limit": 5}, headers=headers).json()
        self.assertEqual(len(page["items"]), 5)
        self.assertEqual({i["label"] for i in page["items"]}, {"malignant"})
        self.assertEqual(page["total"], page["class_counts"]["malignant"])
        r = self.client.get(f"/api/references/{page['items'][0]['id']}/image", headers=headers)
        self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(self.client.get("/api/references/999999/image", headers=headers).status_code, 404)

    def test_10_analysis_saved_by_the_previous_version_still_works(self):
        """Old rows have no details column value: page, report and deletion must keep working."""
        from sqlalchemy import text

        headers, _ = self.register("legacy@example.org")
        patient = self.make_patient(headers, "QA-OLD-1")
        study = self.upload(headers, patient["id"], "scan.png", self.image, "image/png").json()
        pid = self.client.post("/api/analyses", json={"study_id": study["id"]}, headers=headers).json()["prediction"]["id"]
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE predictions SET details=NULL, outcome=NULL, model_name='BUSI-EfficientNet-B0', model_version='1.0.0' WHERE id=:id"), {"id": pid})
        from sqlalchemy.orm import Session

        from app.api.routes import backfill_outcomes
        with Session(self.engine) as db:
            self.assertEqual(backfill_outcomes(db), 1)
            self.assertEqual(backfill_outcomes(db), 0)
        r = self.client.get(f"/api/predictions/{pid}", headers=headers)
        self.assertEqual(r.status_code, 200)
        self.assertIsNotNone(r.json()["confidence"])
        self.assertEqual(self.client.get(f"/api/predictions/{pid}/explanation", headers=headers).status_code, 200)
        self.assertEqual(self.client.get(f"/api/predictions/{pid}/explanation", params={"view": "outline"}, headers=headers).status_code, 404)
        self.assertEqual(self.client.post(f"/api/predictions/{pid}/reports", headers=headers).status_code, 201)
        self.assertEqual(self.client.delete(f"/api/patients/{patient['id']}", headers=headers).status_code, 204)

    def test_11_compare_two_scans_of_one_patient(self):
        headers, _ = self.register("compare@example.org")
        patient, stranger = self.make_patient(headers, "QA-CMP-1"), self.make_patient(headers, "QA-CMP-2")
        ids = []
        for owner, day in ((patient, "2026-07-01"), (patient, "2026-02-01"), (stranger, "2026-02-01")):
            r = self.client.post(f"/api/patients/{owner['id']}/studies", files={"file": ("s.png", self.image, "image/png")}, data={"scan_date": day, "breast_side": "left"}, headers=headers)
            self.assertEqual((r.status_code, r.json()["scan_date"], r.json()["breast_side"]), (201, day, "left"))
            ids.append(self.client.post("/api/analyses", json={"study_id": r.json()["id"]}, headers=headers).json()["prediction"]["id"])
        compare = lambda a, b: self.client.get(f"/api/patients/{patient['id']}/comparison", params={"first": a, "second": b}, headers=headers)  # noqa: E731
        body = compare(ids[0], ids[1]).json()
        self.assertEqual((body["earlier"]["prediction"]["id"], body["days_between"]), (ids[1], 150), "ordered by scan date, not by upload")
        self.assertFalse(body["outcome_changed"])
        self.assertIn("Both analyses use the same image file.", body["cautions"])
        self.assertEqual(compare(ids[0], ids[0]).status_code, 404)
        self.assertEqual(compare(ids[0], ids[2]).status_code, 404, "another patient's analysis must not be mixed in")
        self.assertEqual(self.client.get("/api/dashboard/summary", headers=headers).json()["follow_up"], [{"patient_id": patient["id"], "patient_code": "QA-CMP-1", "scans": 2}])

    def test_12_review_dates_chat_and_export(self):
        headers, _ = self.register("review@example.org")
        patient = self.make_patient(headers, "=QA-REV-1")
        study = self.upload(headers, patient["id"], "scan.png", self.image, "image/png").json()
        pid = self.client.post("/api/analyses", json={"study_id": study["id"]}, headers=headers).json()["prediction"]["id"]
        outcome = lambda: self.client.get(f"/api/predictions/{pid}", headers=headers).json()["outcome"]  # noqa: E731
        shown, waiting = outcome(), lambda: self.client.get("/api/dashboard/summary", headers=headers).json()["waiting_for_review"]
        self.assertEqual(waiting(), int(shown not in ("benign", "normal")))
        self.assertEqual(self.client.put(f"/api/predictions/{pid}/review", json={"label": "cancer"}, headers=headers).status_code, 422)
        r = self.client.put(f"/api/predictions/{pid}/review", json={"label": "benign", "note": " biopsy "}, headers=headers)
        self.assertEqual((r.json()["review_label"], r.json()["review_note"]), ("benign", "biopsy"))
        self.assertEqual((outcome(), waiting()), (shown, 0), "the expert opinion never changes the AI result")
        again = self.client.post("/api/analyses", json={"study_id": study["id"]}, headers=headers).json()["prediction"]
        self.assertEqual((again["review_label"], again["reviewed_at"], waiting()), ("benign", r.json()["reviewed_at"], 0), "a repeated analysis keeps the opinion about the image")
        pid = again["id"]
        self.assertIsNone(self.client.put(f"/api/predictions/{pid}/review", json={"label": None}, headers=headers).json()["reviewed_at"])

        self.assertEqual(self.client.patch(f"/api/studies/{study['id']}", json={"scan_date": "2999-01-01"}, headers=headers).status_code, 422)
        self.assertEqual(self.client.patch(f"/api/studies/{study['id']}", json={"scan_date": "2026-01-05"}, headers=headers).json()["scan_date"], "2026-01-05")

        with patch("app.services.assistant._ask_model", side_effect=ConnectionRefusedError):
            r = self.client.post(f"/api/predictions/{pid}/chat", json={"question": "Why this result?"}, headers=headers)
        self.assertEqual((r.status_code, r.json()["language_model"]), (200, None))
        self.assertEqual(self.client.post(f"/api/predictions/{pid}/chat", json={"question": "x" * 501}, headers=headers).status_code, 422)

        text = self.client.get("/api/predictions/export.csv", headers=headers).text
        self.assertIn("'=QA-REV-1", text, "a patient code must not run as a spreadsheet formula")
        self.assertNotIn("Subject", text, "names are not exported")
        self.assertEqual(self.client.get("/api/predictions", params={"outcome": shown}, headers=headers).json()[0]["id"], pid)
        self.assertEqual(self.client.get("/api/predictions", params={"outcome": "nothing"}, headers=headers).json(), [])

    def test_08_patient_crud_and_search(self):
        headers, _ = self.register("crud@example.org")
        p = self.make_patient(headers, "QA-CRUD-1")
        self.assertEqual(self.client.post("/api/patients", json={"patient_code": "QA-CRUD-1", "display_name": "dup"}, headers=headers).status_code, 409)
        r = self.client.patch(f"/api/patients/{p['id']}", json={"notes": "updated", "sex": "F"}, headers=headers)
        self.assertEqual(r.json()["notes"], "updated")
        self.assertEqual(self.client.get("/api/patients", params={"q": "CRUD"}, headers=headers).json()["total"], 1)
        self.assertEqual(self.client.get("/api/patients", params={"q": "nothing-matches"}, headers=headers).json()["total"], 0)
        self.assertEqual(self.client.get("/api/patients", params={"limit": 1000}, headers=headers).status_code, 422)


if __name__ == "__main__":
    unittest.main()
