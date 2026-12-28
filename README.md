# Explainable Deep Learning for Breast Cancer Classification

A React and FastAPI research platform that classifies breast ultrasound images as **normal, benign or malignant**.
**Five models vote**, better models with more weight. Every result is explained with heatmaps, reasons, reference images and the
evidence of the project's own model. The platform keeps patient records without names, compares earlier and later scans, and
creates PDF reports. It is a research tool, not a diagnostic device, and must not be used to make clinical decisions.

## What it does

* **AI analysis.** Upload one or several PNG/JPEG B-mode ultrasound images. EfficientNet-B0, ResNet50, DenseNet121, the
  transformer Swin-T and **LesionEvidenceNet** (designed in this project) analyse each image. Vote weights and
  calibration come from cross-validation. Colour photographs, tiny or corrupt images are rejected.
* **Result rule.** The same status is shown on every page, in the PDF and in the exported list:

  | Situation | Shown |
  |---|---|
  | The weighted vote is malignant with a chance of at least 70% | **Malignant** |
  | Any model says malignant, but the first row does not apply | **Inconclusive - possible malignant** |
  | No model says malignant; chance below 70%, or no class has more than half of the vote | **Inconclusive** |
  | No model says malignant; chance of at least 70% | **Benign** or **Normal** |

* **LesionEvidenceNet.** Draws the outline of the lesion. Its score for a class is the exact sum of what the whole image, the
  presence of a lesion, the inside of the lesion and the tissue around it contributed, and the page shows these parts.
* **Explanations.** Each model's vote and chances, a combined heatmap, a blur test that checks if the marked area mattered,
  the lesion outline, similar labelled reference images, and reasons in plain language.
* **Questions.** A question box answers "why", "why not" and "could it be wrong" from the saved result and the project notes in
  `backend/knowledge/`. It uses a small language model that we fine-tuned for this task (Qwen3-1.7B base, see `ml/llm/README.md`)
  and that runs on the same computer (Ollama, optional). Every answer is compared with the saved result before it is shown. Without the model, the matching notes are shown.
* **Follow-up.** Compare two scans of one patient side by side, with the change in result, chances and outlined area.
* **Expert review.** A reviewer records an opinion next to the AI result. The dashboard lists malignant and unclear cases first.
* **Records.** Sign-in with revocable tokens, researcher and admin roles, patients, scan dates, history, CSV export, PDF reports,
  dashboard, audit log and user management.
* **Fail-closed model gate.** `backend/config/model_contract.json` names the model files and the reference library allowed to run
  and their SHA-256. If a file is missing or changed, analysis is refused and the rest of the platform keeps working.
## Project map

| Path | Contents |
|---|---|
| `frontend/` | React 18, Vite, React Router, Axios, Recharts |
| `backend/app/main.py` | FastAPI app, CORS, security headers, startup model load, `/api/health` |
| `backend/app/api/routes.py` | auth, patients, uploads, analyses, history, reports, model card, admin |
| `backend/app/ml/` | contract check, preprocessing/validation, the five models, result rule, heatmaps, inference |
| `backend/model/` | the five published model files |
| `backend/knowledge/` | the notes used by the question box |
| `backend/reference/` | the reference library (made from BUSI development images; check the dataset terms before sharing it) |
| `backend/config/model_contract.json` | verified model contract with its evaluation (written by `ml/export_model.py`) |
| `ml/` | dataset preparation, training, evaluation, XAI evaluation, export - see `ml/README.md` |
| `database/schema.sql` | MySQL schema; `upgrade_phase1_schema.sql` upgrades the earlier scaffold; `upgrade_phase2_schema.sql` and `upgrade_phase3_schema.sql` upgrade databases made before version 2 and version 3 |
| `docs/thesis/`, `docs/paper/` | the thesis and the IEEE-format paper (LaTeX) |
| `backend/tests/`, `qa/` | unit, integration and browser tests; `qa/QA-REPORT.md` is the pre-production QA report |

## Setup

Windows step-by-step instructions are in [INSTALL-WINDOWS.md](INSTALL-WINDOWS.md). In short:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt     # includes PyTorch (CPU)
Copy-Item backend\.env.example backend\.env           # set MySQL credentials and a 32+ character SECRET_KEY
cmd /c "mysql -u root -p < database\schema.sql"
cd backend; uvicorn app.main:app --reload             # API on http://127.0.0.1:8000/docs
cd frontend; npm install; npm run dev                 # app on http://127.0.0.1:5173
```

Promote the first administrator after registering it:
`UPDATE users SET role = 'admin' WHERE email = 'you@example.org';`

**From GitHub:** the trained models and the reference images are too large for the repository. Download `models-and-reference.zip` from the
*Releases* page and extract it into the project folder, so that the files land in `backend/model/` and `backend/reference/`. Without them the
website opens, but cannot analyse images. (The project zip that the group shares already contains them.)

The trained models belong in `backend/model/`. To reproduce them, download the BUSI dataset and follow `ml/README.md`.

## API overview

* Auth: `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `PATCH /api/auth/profile`, `POST /api/auth/password`
* Patients: `GET/POST /api/patients`, `GET/PATCH/DELETE /api/patients/{id}`, `GET /api/patients/{id}/history`
* Studies: `POST /api/patients/{id}/studies` (PNG/JPEG ultrasound or PDF reference), `GET /api/studies/{id}/image`
* Analysis: `POST /api/analyses` `{"study_id": n}` → vote, chances, explanation; `GET /api/predictions`, `GET /api/predictions/{id}`, `GET /api/predictions/{id}/explanation?view=combined|outline|lesion|<model>`
* Reference images: `GET /api/references?label=benign`, `GET /api/references/{id}/image`
* Reports: `POST /api/predictions/{id}/reports`, `GET /api/reports`, `GET /api/reports/{id}/download`
* Model and status: `GET /api/model/contract`, `GET /api/dashboard/summary`, `GET /api/health`
* Admin only: `GET /api/admin/users`, `PATCH /api/admin/users/{id}`, `GET /api/admin/audit-logs`

Researchers see only their own patients and everything linked to them; administrators see all.

## Tests and QA

```powershell
cd backend
python -m unittest discover -s tests -v          # unit + model tests (integration tests skip without a test DB)
$env:TEST_DATABASE_URL="mysql+pymysql://root@127.0.0.1:3307/breast_cancer_test"
python -m unittest discover -s tests -v          # adds the API integration tests (the database is WIPED)
cd ..; python qa\e2e_test.py $env:TEST_DATABASE_URL   # browser end-to-end test (Playwright)
```

Results, the security audit and known limitations are in [qa/QA-REPORT.md](qa/QA-REPORT.md).

## Security and limitations

Tokens live in browser memory only, so refreshing the page signs you out; logout and password changes revoke tokens.
Uploads, heatmaps and reports are stored outside any web root and served only to their owner. The models were trained and
tested on one public dataset from one hospital: they have no external or clinical validation, and their heatmaps show where they
were sensitive, not proof of pathology.
