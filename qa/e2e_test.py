"""End-to-end browser QA: drives the real React frontend + FastAPI backend in Chromium.

Starts the backend (port 8001) and a production build of the frontend (port 5174)
against a DISPOSABLE MySQL database, walks every page as a researcher and as an admin,
and fails on any assertion, browser console error, or failed API request.
Screenshots of every page are saved to docs/screenshots/v3/ for the report.

Usage: python qa/e2e_test.py mysql+pymysql://root@127.0.0.1:3307/breast_cancer_test
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots" / "v3"
API_PORT, WEB_PORT = 8001, 5174
API = f"http://127.0.0.1:{API_PORT}"
WEB = f"http://127.0.0.1:{WEB_PORT}"
PY = sys.executable
PASSWORD = "Research-passphrase-2026"
results: list[tuple[str, str, str]] = []


def step(name: str):
    def wrap(fn):
        def run(*a, **k):
            t = time.perf_counter()
            try:
                fn(*a, **k)
            except Exception as exc:
                results.append((name, "FAIL", f"{type(exc).__name__}: {exc}"[:300]))
                raise
            results.append((name, "PASS", f"{time.perf_counter() - t:.1f}s"))
        return run
    return wrap


def wait_for(url: str, timeout: float = 120):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=3)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"{url} did not start")


def test_images(tmp: Path) -> dict:
    rows = [r for r in csv.DictReader(open(ROOT / "ml" / "outputs" / "data" / "manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    answer = {r["image"]: r["shown"] for r in csv.DictReader(open(ROOT / "ml" / "outputs" / "v3" / "test_predictions.csv", encoding="utf-8"))}
    out = {}
    for label in ("malignant", "benign", "normal"):
        row = next(r for r in rows if r["label"] == label and answer[r["image"]] == ("malignant" if label == "malignant" else "clear"))
        out[label] = ROOT / "ml" / row["image"]
    shown = {status: image for image, status in answer.items() if status in ("possible_malignant", "inconclusive")}
    out.update({k: ROOT / "ml" / v for k, v in shown.items()})
    rng = np.random.default_rng(7)
    photo = tmp / "holiday-photo.jpg"
    Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(photo)
    out["photo"] = photo
    return out


def main(db_url: str) -> int:
    engine = create_engine(db_url)
    with engine.begin() as conn:
        name = conn.execute(text("SELECT DATABASE()")).scalar()
        assert name.endswith("_test"), f"refusing to wipe non-test database {name}"
        conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        for t in ("reports", "predictions", "studies", "patients", "audit_logs", "revoked_tokens", "users"):
            conn.execute(text(f"DELETE FROM {t}"))
        conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))

    SHOTS.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="bc-e2e-"))
    env = {**os.environ, "DATABASE_URL": db_url, "SECRET_KEY": "e2e-secret-key-for-disposable-test-only-0123456789",
           "UPLOAD_DIRECTORY": str(tmp / "uploads"), "REPORT_DIRECTORY": str(tmp / "reports"),
           "FRONTEND_ORIGINS": WEB, "OLLAMA_URL": os.environ.get("E2E_OLLAMA_URL", "http://127.0.0.1:9")}  # port 9: no language model, tests the fallback
    backend = subprocess.Popen([PY, "-m", "uvicorn", "app.main:app", "--port", str(API_PORT)], cwd=ROOT / "backend", env=env,
                               stdout=open(tmp / "backend.log", "w"), stderr=subprocess.STDOUT)
    web_env = {**os.environ, "VITE_API_URL": f"{API}/api"}
    npx = "npx.cmd" if os.name == "nt" else "npx"
    subprocess.run([npx, "vite", "build", "--outDir", str(tmp / "dist")], cwd=ROOT / "frontend", env=web_env, check=True, capture_output=True)
    frontend = subprocess.Popen([npx, "vite", "preview", "--outDir", str(tmp / "dist"), "--port", str(WEB_PORT), "--strictPort", "--host", "127.0.0.1"],
                                cwd=ROOT / "frontend", stdout=open(tmp / "frontend.log", "w"), stderr=subprocess.STDOUT)
    images = test_images(tmp)
    console_errors: list[str] = []
    failed_requests: list[str] = []
    try:
        wait_for(f"{API}/api/health")
        wait_for(WEB)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            page.on("console", lambda m: m.type == "error" and console_errors.append(m.text))
            page.on("response", lambda r: r.status >= 500 and failed_requests.append(f"{r.status} {r.url}"))
            run_flow(page, images, engine)
            mobile = browser.new_page(viewport={"width": 390, "height": 844})
            run_mobile(mobile)
            browser.close()
    finally:
        # On Windows npx starts node as a child: kill the tree first, or the preview server outlives the test
        # and the next run silently tests its old build.
        for proc in (frontend, backend):
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
    expected_errors = [e for e in console_errors if "status of 4" in e]  # 4xx from deliberate negative tests
    unexpected = [e for e in console_errors if e not in expected_errors]
    results.append(("No unexpected browser console errors", "PASS" if not unexpected else "FAIL", "; ".join(unexpected)[:300] or f"{len(expected_errors)} expected 4xx"))
    results.append(("No server errors (HTTP 5xx)", "PASS" if not failed_requests else "FAIL", "; ".join(failed_requests)[:300] or "none"))
    report = ROOT / "qa" / "e2e_results.json"
    report.write_text(json.dumps([{"step": s, "result": r, "detail": d} for s, r, d in results], indent=2), encoding="utf-8")
    for s, r, d in results:
        print(f"{r:4}  {s}  ({d})")
    return 0 if all(r == "PASS" for _, r, _ in results) else 1


def go(page, target: str):
    """Navigate inside the single-page app without reloading it (a reload discards the in-memory token)."""
    path = target.replace(WEB, "") or "/"
    page.evaluate("p => { history.pushState({}, '', p); dispatchEvent(new PopStateEvent('popstate')); }", path)
    page.wait_for_load_state("networkidle")


def shot(page, name):
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=True)


def run_flow(page, images, engine):
    @step("Landing page loads and links to sign-up")
    def landing():
        page.goto(WEB)
        expect(page.get_by_role("heading", level=1)).to_contain_text("Organize imaging")
        shot(page, "01-landing")
    landing()

    @step("Register a researcher account (validation + success)")
    def register():
        page.goto(f"{WEB}/register")
        page.get_by_label("Full name").fill("QA Admin")
        page.get_by_label("Email").fill("qa.admin@example.org")
        page.get_by_label("Password (12–72 characters)").fill(PASSWORD)
        page.get_by_label("Confirm password").fill("different-password-1")
        page.get_by_role("button", name="Create account").click()
        expect(page.get_by_text("Passwords do not match.")).to_be_visible()
        page.get_by_label("Confirm password").fill(PASSWORD)
        shot(page, "02-register")
        page.get_by_role("button", name="Create account").click()
        expect(page.get_by_role("heading", name="Research dashboard")).to_be_visible()
    register()

    with engine.begin() as conn:  # promote to admin, as documented in the README
        conn.execute(text("UPDATE users SET role='admin' WHERE email='qa.admin@example.org'"))

    @step("Sign out and sign in again (wrong password rejected)")
    def login():
        page.get_by_role("button", name="Sign out").click()
        expect(page).to_have_url(f"{WEB}/login")
        page.get_by_label("Email").fill("qa.admin@example.org")
        page.get_by_label("Password").fill("wrong-password-123")
        page.get_by_role("button", name="Sign in").click()
        expect(page.get_by_text("Email or password is incorrect")).to_be_visible()
        page.get_by_label("Password").fill(PASSWORD)
        shot(page, "03-login")
        page.get_by_role("button", name="Sign in").click()
        expect(page.get_by_role("link", name="User management")).to_be_visible()
    login()

    @step("Create three de-identified patients")
    def patients():
        for code, label in (("BC-101", "Research Subject A"), ("BC-102", "Research Subject B"), ("BC-103", "Research Subject C")):
            go(page, f"{WEB}/patients/new")
            page.get_by_label("Patient code").fill(code)
            page.get_by_label("Display name / research label").fill(label)
            if code == "BC-101":
                page.get_by_label("Notes").fill("Screening cohort")
                shot(page, "05-patient-new")
            page.get_by_role("button", name="Create patient").click()
            expect(page.get_by_role("heading", name=label)).to_be_visible()
        go(page, f"{WEB}/patients")
        expect(page.get_by_role("cell", name="BC-103")).to_be_visible()
        shot(page, "04-patients")
    patients()

    @step("Duplicate patient code is rejected")
    def duplicate():
        go(page, f"{WEB}/patients/new")
        page.get_by_label("Patient code").fill("BC-101")
        page.get_by_label("Display name / research label").fill("Duplicate")
        page.get_by_role("button", name="Create patient").click()
        expect(page.get_by_text("Patient code is already in use")).to_be_visible()
    duplicate()

    @step("Colour photograph is rejected with a clear message")
    def reject_photo():
        go(page, f"{WEB}/analysis/new")
        page.get_by_label("Patient").select_option(label="BC-101 · Research Subject A")
        page.get_by_label("Ultrasound images (PNG/JPEG) or PDF documents").set_input_files(str(images["photo"]))
        page.get_by_role("button", name="Upload and analyse").click()
        expect(page.get_by_text("not a grayscale breast ultrasound")).to_be_visible()
    reject_photo()

    analysis_urls = {}

    def choose(code, files):
        go(page, f"{WEB}/analysis/new")
        # The patient list loads asynchronously; all_inner_texts() does not wait for it.
        expect(page.locator("select option", has_text=code)).to_have_count(1)
        page.get_by_label("Patient").select_option(label=next(o for o in page.locator("select option").all_inner_texts() if o.startswith(code)))
        page.get_by_label("Ultrasound images (PNG/JPEG) or PDF documents").set_input_files([str(f) for f in files])

    for code, label in (("BC-101", "malignant"), ("BC-102", "benign"), ("BC-103", "normal")):
        @step(f"Upload + analyse a {label} test image ({code})")
        def analyse(code=code, label=label):
            choose(code, [images[label]])
            page.get_by_role("button", name="Upload and analyse").click()
            expect(page.get_by_role("heading", name="AI analysis result")).to_be_visible(timeout=30000)
            expect(page.get_by_alt_text("Grad-CAM heatmap overlay")).to_be_visible(timeout=15000)
            expect(page.get_by_alt_text("Uploaded ultrasound image")).to_be_visible()
            expect(page.get_by_text("How reliable is this system?")).to_be_visible()
            expect(page.locator("section", has=page.get_by_role("heading", name="What each model says")).locator("tbody tr")).to_have_count(5)
            expect(page.get_by_text(re.compile(r"^The vote: "))).to_be_visible()
            expect(page.get_by_role("heading", name="How our own model added up its answer")).to_be_visible()
            expect(page.locator(".reference-columns img")).to_have_count(6, timeout=15000)
            analysis_urls[code] = page.url
            shot(page, f"07-result-{label}")
        analyse()

    @step("Several images at once, with scan date and breast side")
    def several():
        choose("BC-103", [images["possible_malignant"], images["inconclusive"]])
        names = [images[k].name for k in ("possible_malignant", "inconclusive")]
        for name, day in zip(names, ("2026-05-04", "2026-10-06")):
            page.get_by_label(f"Scan date of {name}").fill(day)
            page.get_by_label(f"Breast side of {name}").select_option("left")
        shot(page, "06-analysis-upload")
        page.get_by_role("button", name="Upload and analyse 2 images").click()
        expect(page.get_by_text("Finished: 2 of 2 images analysed.")).to_be_visible(timeout=60000)
        table = page.locator(".upload-list")
        expect(table.get_by_text("Inconclusive – possible malignant")).to_have_count(1)
        expect(table.locator(".outcome-inconclusive")).to_have_count(1)
        for key, row in (("possible_malignant", 0), ("inconclusive", 1)):
            analysis_urls[key] = WEB + table.get_by_role("link", name="View").nth(row).get_attribute("href")
        shot(page, "21-several-images")
    several()

    @step("One status everywhere: possible malignant is never shown as harmless")
    def same_status():
        label = "Inconclusive – possible malignant"
        go(page, analysis_urls["possible_malignant"])
        expect(page.locator(".result .outcome")).to_have_text(label)
        expect(page.get_by_text("Do not read this as harmless")).to_be_visible()
        expect(page.get_by_alt_text("Grad-CAM heatmap overlay")).to_be_visible(timeout=15000)
        shot(page, "22-result-possible-malignant")
        number = analysis_urls["possible_malignant"].rsplit("/", 1)[-1]
        for path in ("/dashboard", "/history"):
            go(page, WEB + path)
            row = page.locator("tbody tr").filter(has=page.get_by_role("cell", name=f"#{number}", exact=True))
            expect(row.locator(".outcome")).to_have_text(label)
    same_status()

    @step("Compare two scans of one patient")
    def compare():
        go(page, f"{WEB}/patients")
        page.get_by_role("row", name="BC-103").get_by_role("link", name="View").click()
        page.get_by_role("link", name="Compare scans").click()
        expect(page.get_by_role("heading", name="What changed")).to_be_visible()
        first, second = (analysis_urls[k].rsplit("/", 1)[-1] for k in ("inconclusive", "possible_malignant"))
        page.get_by_label("One scan").select_option(first)
        page.get_by_label("Other scan").select_option(second)
        expect(page.get_by_text("The two scans are about 5 months apart.")).to_be_visible()
        expect(page.get_by_role("heading", name=re.compile("^Earlier"))).to_contain_text("left breast")
        expect(page.get_by_text("This cannot prove that a lesion grew or shrank.")).to_be_visible()
        expect(page.locator("figure img")).to_have_count(2, timeout=15000)
        for view in ("Heatmaps", "Outline by our own model"):
            page.get_by_role("button", name=view).click()
            expect(page.locator("figure img")).to_have_count(2, timeout=15000)
        shot(page, "23-compare")
    compare()

    @step("Expert opinion is saved and does not change the AI result")
    def review():
        go(page, analysis_urls["BC-101"])
        before = page.locator(".result .outcome").inner_text()
        page.get_by_label("Opinion").select_option("malignant")
        page.get_by_label("Expert note (optional)").fill("Confirmed by biopsy (test entry)")
        page.get_by_role("button", name="Save opinion").click()
        expect(page.get_by_text("Expert opinion saved.")).to_be_visible()
        assert page.locator(".result .outcome").inner_text() == before
    review()

    @step("Question box answers from the saved result")
    def ask():
        go(page, analysis_urls["possible_malignant"])
        page.get_by_role("button", name="Why did the AI give this result?").click()
        expect(page.locator(".chat .assistant small").first).to_contain_text("not a diagnosis", timeout=90000)
        page.get_by_label("Your question").fill("What else could it be?")
        page.get_by_role("button", name="Ask", exact=True).click()
        expect(page.locator(".chat .assistant small", has_text="not a diagnosis")).to_have_count(2, timeout=90000)
        page.locator("section.ask").screenshot(path=str(SHOTS / "24-question-box.png"))
    ask()

    @step("Heatmap views switch between the vote, the important area and each model")
    def heatmap_views():
        go(page, analysis_urls["BC-101"])
        image = page.get_by_alt_text("Grad-CAM heatmap overlay")
        expect(image).to_be_visible(timeout=15000)
        seen = {image.get_attribute("src")}
        for name in ("Most important area", "Outline by our own model", "EfficientNet-B0", "ResNet50", "DenseNet121", "Swin-T", "LesionEvidenceNet (ours)"):
            with page.expect_response(lambda r: "/explanation?view=" in r.url) as response:
                page.get_by_role("button", name=name).click()
            assert response.value.ok, response.value.status
            page.wait_for_timeout(300)
            seen.add(image.get_attribute("src"))
            if name == "Most important area":
                shot(page, "19-important-area")
        assert len(seen) == 8, f"expected 8 different pictures, got {len(seen)}"
    heatmap_views()

    @step("Reference library: switch class and load more images")
    def references():
        go(page, f"{WEB}/references")
        expect(page.get_by_alt_text("malignant reference image")).to_have_count(12, timeout=15000)
        shot(page, "20-reference-library")
        page.get_by_role("button", name="Show more").click()
        expect(page.get_by_alt_text("malignant reference image")).to_have_count(24, timeout=15000)
        page.get_by_role("button", name="benign").click()
        expect(page.get_by_alt_text("benign reference image")).to_have_count(12, timeout=15000)
        expect(page.get_by_alt_text("malignant reference image")).to_have_count(0)
    references()

    @step("Generate and download the PDF report")
    def report():
        go(page, analysis_urls["BC-101"])
        with page.expect_download() as dl:
            page.get_by_role("button", name="Generate and download PDF report").click()
        path = dl.value.path()
        data = Path(path).read_bytes()
        assert data.startswith(b"%PDF") and len(data) > 20000, f"report too small ({len(data)} bytes)"
        (SHOTS / "report-sample.pdf").write_bytes(data)
    report()

    @step("PDF reference upload is stored but not analysed")
    def pdf_ref():
        pdf = SHOTS.parent / "_ref.pdf"
        pdf.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF")
        go(page, f"{WEB}/analysis/new")
        page.get_by_label("Patient").select_option(label="BC-102 · Research Subject B")
        page.get_by_label("Ultrasound images (PNG/JPEG) or PDF documents").set_input_files(str(pdf))
        page.get_by_role("button", name="Upload reference document").click()
        expect(page.get_by_text("saved as a reference document")).to_be_visible()
        pdf.unlink()
        # Regression: the delayed redirect must not pull the user off a page they opened meanwhile.
        go(page, f"{WEB}/patients")
        page.wait_for_timeout(1600)
        expect(page).to_have_url(f"{WEB}/patients")
    pdf_ref()

    @step("Patient profile shows studies, predictions and report; re-analyse works")
    def profile():
        go(page, f"{WEB}/patients")
        page.get_by_role("row", name="BC-101").get_by_role("link", name="View").click()
        expect(page.get_by_role("heading", name="Studies")).to_be_visible()
        expect(page.get_by_role("cell", name="analyzed", exact=True)).to_be_visible()
        expect(page.get_by_role("link", name="Download PDF")).to_be_visible()
        shot(page, "08-patient-profile")
        page.get_by_role("button", name="Analyse again").click()
        expect(page.get_by_role("heading", name="AI analysis result")).to_be_visible(timeout=30000)
    profile()

    @step("Dashboard shows live counts and charts")
    def dashboard():
        go(page, f"{WEB}/dashboard")
        expect(page.locator(".card").filter(has_text="AI analyses").locator("strong")).to_have_text("6")
        expect(page.locator(".card").filter(has_text="Possible malignant").locator("strong")).not_to_have_text("0")
        expect(page.locator(".recharts-bar-rectangle").first).to_be_visible()
        expect(page.get_by_role("link", name="Compare", exact=True)).to_be_visible()
        shot(page, "09-dashboard")
    dashboard()

    @step("Prediction history lists analyses and filters by patient code")
    def history():
        go(page, f"{WEB}/history")
        expect(page.locator("tbody tr")).to_have_count(6)
        shot(page, "10-history")
        page.get_by_placeholder("Filter by patient code").fill("BC-103")
        expect(page.locator("tbody tr")).to_have_count(3)
        page.get_by_label("Filter by result").select_option("possible_malignant")
        expect(page.locator("tbody tr")).to_have_count(1)
        with page.expect_download() as dl:
            page.get_by_role("button", name="Export as CSV").click()
        rows = list(csv.reader(open(dl.value.path(), encoding="utf-8-sig")))
        assert len(rows) == 7 and rows[0][0] == "analysis", rows[:2]
    history()

    @step("Reports page lists the generated report")
    def reports():
        go(page, f"{WEB}/reports")
        expect(page.get_by_role("cell", name="BC-101")).to_be_visible()
        shot(page, "11-reports")
    reports()

    @step("Model card shows test metrics, confusion matrix and XAI evaluation")
    def model():
        go(page, f"{WEB}/model")
        expect(page.get_by_text("Verified and active")).to_be_visible()
        expect(page.get_by_role("heading", name="Per class")).to_be_visible()
        expect(page.get_by_role("heading", name="Explanation quality")).to_be_visible()
        expect(page.get_by_role("cell", name="Weighted vote (used)")).to_be_visible()
        shot(page, "12-model-card")
    model()

    @step("Profile page: name change persists")
    def profile_page():
        go(page, f"{WEB}/profile")
        page.get_by_label("Full name").fill("QA Admin (updated)")
        page.get_by_role("button", name="Save profile").click()
        expect(page.get_by_text("Profile updated.")).to_be_visible()
        shot(page, "13-profile")
    profile_page()

    @step("Admin: user management and audit log")
    def admin():
        go(page, f"{WEB}/admin/users")
        expect(page.get_by_role("cell", name="qa.admin@example.org")).to_be_visible()
        shot(page, "14-admin-users")
        go(page, f"{WEB}/admin/audit")
        expect(page.get_by_role("cell", name="analysis_run").first).to_be_visible()
        shot(page, "15-admin-audit")
    admin()

    @step("Delete a patient (confirmation dialog) removes it from the list")
    def delete():
        go(page, f"{WEB}/patients")
        page.get_by_role("row", name="BC-102").get_by_role("link", name="View").click()
        page.once("dialog", lambda d: d.accept())
        page.get_by_role("button", name="Delete").click()
        expect(page).to_have_url(f"{WEB}/patients")
        expect(page.get_by_role("cell", name="BC-102")).to_have_count(0)
    delete()

    @step("Page refresh signs the user out (token kept in memory only)")
    def refresh():
        page.goto(f"{WEB}/dashboard")
        expect(page).to_have_url(f"{WEB}/login")
    refresh()

    @step("API docs and health endpoint respond")
    def api_pages():
        body = page.request.get(f"{API}/api/health").json()
        assert body == {"status": "ok", "database": "ok", "model": "ready"}, body
        page.goto(f"{API}/api/health")
        shot(page, "16-api-health")
        page.goto(f"{API}/docs")
        expect(page.get_by_text("/api/analyses").first).to_be_visible(timeout=20000)
        shot(page, "17-api-docs")
    api_pages()


def run_mobile(page):
    @step("Responsive layout: landing and login usable at 390 px width")
    def mobile():
        page.goto(WEB)
        expect(page.get_by_role("link", name="Get started")).to_be_visible()
        width = page.evaluate("document.documentElement.scrollWidth")
        assert width <= 400, f"horizontal overflow: page is {width}px wide"
        shot(page, "18-mobile-landing")
        page.goto(f"{WEB}/login")
        expect(page.get_by_role("button", name="Sign in")).to_be_visible()
    mobile()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
