import csv
from datetime import date, datetime, timezone
import hashlib
import io
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.responses import FileResponse
from sqlalchemy import case, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from uuid import uuid4
from app.core.config import settings
from app.core.database import get_db
from app.core.security import bearer, current_user, decode_token, hash_password, issue_token, require_admin, verify_password
from app.ml.contract import contract_file, get_contract, readiness
from app.ml.inference import run_analysis
from app.ml.model import load_model
from app.ml.preprocessing import load_ultrasound
from app.ml.rule import NEEDS_REVIEW, OUTCOMES, outcome_of_saved
from app.models.entities import AuditLog, Patient, Prediction, Report, RevokedToken, Study, User
from app.schemas.api import AdminUserPatch, AnalysisInput, ChatInput, LoginInput, PasswordChange, PatientInput, PatientList, PatientPatch, PatientView, ProfilePatch, RegisterInput, ReviewInput, StudyPatch, TokenView, UserView
from app.services.assistant import answer
from app.services.audit import record as audit
from app.services.comparison import compare
from app.services.reports import create_pdf

router = APIRouter(prefix="/api")

def owned_patient(patient_id: int, db: Session, user: User) -> Patient:
    query = select(Patient).where(Patient.id == patient_id)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    patient = db.scalar(query)
    if not patient:
        raise HTTPException(404, "Patient not found")
    return patient

def visible_study(study_id: int, db: Session, user: User) -> tuple[Study, Patient]:
    query = select(Study, Patient).join(Patient, Study.patient_id == Patient.id).where(Study.id == study_id)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    row = db.execute(query).first()
    if not row:
        raise HTTPException(404, "Study not found")
    return row


def private_file(root_setting: str, key: str | None) -> Path | None:
    """Resolve a stored key inside a private storage root; None if it would escape the root."""
    if not key:
        return None
    root = Path(root_setting).resolve()
    path = (root / key).resolve()
    return path if path.is_relative_to(root) else None


def confidence_of(prediction: Prediction) -> float | None:
    """Chance of the class that won the vote. This is not always the class with the highest average chance."""
    return (prediction.probabilities or {}).get(prediction.predicted_class)


def outcome_of(prediction: Prediction) -> str:
    """The one status every page and PDF shows. Analyses from versions 1 and 2 get theirs from the same rule."""
    limit = float(get_contract().get("inference", {}).get("decision_limit", 0.7))
    return prediction.outcome or outcome_of_saved(prediction.predicted_class, prediction.probabilities, prediction.details, limit)


def backfill_outcomes(db: Session) -> int:
    rows = db.scalars(select(Prediction).where(Prediction.outcome.is_(None))).all()
    for row in rows:
        row.outcome = outcome_of(row)
    db.commit()
    return len(rows)


def scan_day(study: Study) -> date:
    return study.scan_date or study.created_at.date()


def summary_row(prediction: Prediction, study: Study, patient: Patient) -> dict:
    """What lists need, without the long details."""
    details = prediction.details or {}
    return {"id": prediction.id, "patient_id": patient.id, "patient_code": patient.patient_code, "outcome": outcome_of(prediction),
            "predicted_class": prediction.predicted_class, "confidence": confidence_of(prediction),
            "malignant_chance": (prediction.probabilities or {}).get("malignant"),
            "votes_for_result": details.get("votes_for_result"), "models_total": details.get("models_total"),
            "study_id": study.id, "original_filename": study.original_filename, "scan_date": scan_day(study), "breast_side": study.breast_side,
            "model_version": prediction.model_version, "review_label": prediction.review_label, "processing_ms": prediction.processing_ms, "created_at": prediction.created_at}


def explanation_views(prediction: Prediction) -> dict[str, str]:
    """Every saved explanation picture of a prediction: view name -> storage key."""
    details = prediction.details or {}
    views = {"combined": prediction.explanation_key, "outline": details.get("outline_key"), "lesion": details.get("lesion_key")}
    views.update({m["architecture"]: m["explanation_key"] for m in details.get("models", [])})
    return {name: key for name, key in views.items() if key}


def visible_prediction(prediction_id: int, db: Session, user: User):
    query = select(Prediction, Study, Patient).join(Study, Prediction.study_id == Study.id).join(Patient, Study.patient_id == Patient.id).where(Prediction.id == prediction_id)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    row = db.execute(query).first()
    if not row:
        raise HTTPException(404, "Analysis not found")
    return row

@router.post("/auth/register", response_model=TokenView, status_code=201)
def register(body: RegisterInput, db: Session = Depends(get_db)):
    normalized = body.email.lower()
    if db.scalar(select(User).where(User.email == normalized)):
        raise HTTPException(409, "An account with this email already exists")
    user = User(full_name=body.full_name.strip(), email=normalized, password_hash=hash_password(body.password), role="researcher")
    db.add(user)
    try:
        db.flush()
        token = issue_token(user.id, user.token_version)
        audit(db, user.id, "register", "user", user.id)
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this email already exists")
    return TokenView(access_token=token, user=user)

@router.post("/auth/login", response_model=TokenView)
def login(body: LoginInput, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if not user or not user.is_active or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Email or password is incorrect", headers={"WWW-Authenticate": "Bearer"})
    user.last_login = datetime.now(timezone.utc)
    audit(db, user.id, "login", "user", user.id)
    db.commit()
    return TokenView(access_token=issue_token(user.id, user.token_version), user=user)

@router.post("/auth/logout", status_code=204)
def logout(user: User = Depends(current_user), credentials: HTTPAuthorizationCredentials = Depends(bearer), db: Session = Depends(get_db)):
    token_data = decode_token(credentials.credentials)  # already verified by current_user
    expiry = datetime.fromtimestamp(token_data["exp"], tz=timezone.utc)
    db.add(RevokedToken(jti=token_data["jti"], expires_at=expiry))
    audit(db, user.id, "logout", "user", user.id)
    db.commit()

@router.get("/auth/me", response_model=UserView)
def me(user: User = Depends(current_user)):
    return user

@router.patch("/auth/profile", response_model=UserView)
def update_profile(body: ProfilePatch, user: User = Depends(current_user), db: Session = Depends(get_db)):
    user.full_name = body.full_name.strip()
    audit(db, user.id, "profile_update", "user", user.id)
    db.commit()
    db.refresh(user)
    return user

@router.post("/auth/password")
def change_password(body: PasswordChange, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    user.token_version += 1
    audit(db, user.id, "password_change", "user", user.id)
    db.commit()
    return {"message": "Password changed. Sign in again on other sessions."}

@router.get("/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db), user: User = Depends(current_user)):
    mine = select(Patient.id) if user.role == "admin" else select(Patient.id).where(Patient.created_by == user.id)
    joined = select(Prediction, Study, Patient).join(Study, Prediction.study_id == Study.id).join(Patient, Study.patient_id == Patient.id).where(Patient.id.in_(mine))
    # An image that was analysed again counts once, with its newest result.
    newest = select(func.max(Prediction.id)).join(Study, Prediction.study_id == Study.id).where(Study.patient_id.in_(mine)).group_by(Prediction.study_id)
    latest = Prediction.id.in_(newest)
    waiting = latest & Prediction.outcome.in_(NEEDS_REVIEW) & Prediction.review_label.is_(None)
    urgency = case({"malignant": 0, "possible_malignant": 1}, value=Prediction.outcome, else_=2)

    outcomes = {row.outcome: row.count for row in db.execute(select(Prediction.outcome, func.count().label("count")).where(latest).group_by(Prediction.outcome)).all()}
    day = func.date(Prediction.created_at)
    activity: dict[str, dict] = {}
    for row in db.execute(select(day.label("day"), Prediction.outcome, func.count().label("count")).where(latest).group_by(day, Prediction.outcome).order_by(day)).all():
        activity.setdefault(str(row.day), {"day": str(row.day)})[row.outcome] = row.count
    reviewed = db.execute(select(Prediction.outcome, Prediction.review_label, func.count().label("count")).where(latest, Prediction.review_label.is_not(None))
                          .group_by(Prediction.outcome, Prediction.review_label)).all()
    follow_up = db.execute(select(Patient.id, Patient.patient_code, func.count(func.distinct(Study.id)).label("scans")).join(Study, Study.patient_id == Patient.id)
                           .join(Prediction, Prediction.study_id == Study.id).where(Patient.id.in_(mine)).group_by(Patient.id, Patient.patient_code)
                           .having(func.count(func.distinct(Study.id)) > 1).order_by(func.max(Prediction.created_at).desc()).limit(6)).all()
    average = db.scalar(select(func.avg(Prediction.processing_ms)).where(latest))
    return {
        "patients": db.scalar(select(func.count()).select_from(Patient).where(Patient.id.in_(mine))) or 0,
        "analyses": db.scalar(select(func.count()).select_from(Prediction).join(Study, Prediction.study_id == Study.id).where(Study.patient_id.in_(mine))) or 0,
        "images_analysed": sum(outcomes.values()),
        "outcomes": [{"outcome": k, "count": outcomes[k]} for k in OUTCOMES if outcomes.get(k)],
        "waiting_for_review": db.scalar(select(func.count()).select_from(Prediction).where(waiting)) or 0,
        "worklist": [summary_row(*row) for row in db.execute(joined.where(waiting).order_by(urgency, Prediction.created_at.desc()).limit(8)).all()],
        "recent_analyses": [summary_row(*row) for row in db.execute(joined.order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(8)).all()],
        "reviews": [{"outcome": r.outcome, "review_label": r.review_label, "count": r.count} for r in reviewed],
        "follow_up": [{"patient_id": r.id, "patient_code": r.patient_code, "scans": r.scans} for r in follow_up],
        "average_processing_ms": round(average) if average is not None else None,
        "activity": list(activity.values())[-30:],
    }

@router.get("/model/contract")
def model_contract(user: User = Depends(current_user)):
    contract = get_contract()
    ready, blockers = readiness(contract)
    return {**contract, "ready": ready, "blockers": blockers}

@router.get("/patients", response_model=PatientList)
def list_patients(q: str | None = Query(default=None, max_length=100), offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=100), db: Session = Depends(get_db), user: User = Depends(current_user)):
    statement, count_query = select(Patient), select(func.count()).select_from(Patient)
    if user.role != "admin":
        statement, count_query = statement.where(Patient.created_by == user.id), count_query.where(Patient.created_by == user.id)
    if q:
        pattern = f"%{q.strip()}%"
        criterion = or_(Patient.display_name.like(pattern), Patient.patient_code.like(pattern))
        statement, count_query = statement.where(criterion), count_query.where(criterion)
    rows = db.scalars(statement.order_by(Patient.created_at.desc()).offset(offset).limit(limit)).all()
    return PatientList(items=rows, total=db.scalar(count_query) or 0)

@router.post("/patients", response_model=PatientView, status_code=201)
def create_patient(body: PatientInput, db: Session = Depends(get_db), user: User = Depends(current_user)):
    patient = Patient(**body.model_dump(), created_by=user.id)
    db.add(patient)
    try:
        db.flush()
        audit(db, user.id, "patient_create", "patient", patient.id)
        db.commit()
        db.refresh(patient)
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Patient code is already in use")
    return patient

@router.get("/patients/{patient_id}", response_model=PatientView)
def get_patient(patient_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return owned_patient(patient_id, db, user)

@router.patch("/patients/{patient_id}", response_model=PatientView)
def update_patient(patient_id: int, body: PatientPatch, db: Session = Depends(get_db), user: User = Depends(current_user)):
    patient = owned_patient(patient_id, db, user)
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(patient, key, value)
    try:
        audit(db, user.id, "patient_update", "patient", patient.id)
        db.commit()
        db.refresh(patient)
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Patient code is already in use")
    return patient

@router.delete("/patients/{patient_id}", status_code=204)
def delete_patient(patient_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    patient = owned_patient(patient_id, db, user)
    # Collect private files first: the database rows cascade, but files on disk would otherwise remain.
    files = [private_file(settings.upload_directory, s.storage_key) for s in db.scalars(select(Study).where(Study.patient_id == patient.id))]
    files += [private_file(settings.upload_directory, key) for p in db.scalars(select(Prediction).join(Study).where(Study.patient_id == patient.id)) for key in explanation_views(p).values()]
    files += [private_file(settings.report_directory, r.storage_key) for r in db.scalars(select(Report).where(Report.patient_id == patient.id))]
    audit(db, user.id, "patient_delete", "patient", patient.id)
    db.delete(patient)
    db.commit()
    for path in files:
        if path is not None:
            path.unlink(missing_ok=True)

@router.get("/patients/{patient_id}/history")
def patient_history(patient_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    patient = owned_patient(patient_id, db, user)
    studies = db.scalars(select(Study).where(Study.patient_id == patient.id).order_by(Study.created_at.desc())).all()
    predictions = db.execute(select(Prediction, Study).join(Study).where(Study.patient_id == patient.id).order_by(Prediction.created_at.desc())).all()
    reports = db.scalars(select(Report).where(Report.patient_id == patient.id).order_by(Report.created_at.desc())).all()
    return {"patient": patient, "studies": studies, "predictions": [{"prediction": p, "study": s, "summary": summary_row(p, s, patient)} for p, s in predictions], "reports": reports}

@router.get("/patients/{patient_id}/comparison")
def patient_comparison(patient_id: int, first: int = Query(gt=0), second: int = Query(gt=0), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Two saved analyses of the same patient, ordered by scan date, with what changed between them."""
    patient = owned_patient(patient_id, db, user)
    rows = db.execute(select(Prediction, Study).join(Study, Prediction.study_id == Study.id).where(Study.patient_id == patient.id, Prediction.id.in_([first, second]))).all()
    if len(rows) != 2:
        raise HTTPException(404, "Choose two different analyses of this patient")
    (old, old_study), (new, new_study) = sorted(rows, key=lambda r: (scan_day(r[1]), r[0].id))
    return {"patient": patient, "earlier": {"prediction": old, "study": old_study, "summary": summary_row(old, old_study, patient)},
            "later": {"prediction": new, "study": new_study, "summary": summary_row(new, new_study, patient)},
            **compare(old, outcome_of(old), old_study, scan_day(old_study), new, outcome_of(new), new_study, scan_day(new_study))}

@router.post("/patients/{patient_id}/studies", status_code=201)
async def upload_study(patient_id: int, file: UploadFile = File(...), scan_date: date | None = Form(default=None), breast_side: str | None = Form(default=None, pattern="^(left|right)$"), user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Store a breast ultrasound image (PNG/JPEG, analysable) or a PDF (reference document only)."""
    patient = owned_patient(patient_id, db, user)
    if scan_date and scan_date > date.today():
        raise HTTPException(422, "The scan date cannot be in the future")
    original_name = Path(file.filename or "upload").name
    extension = Path(original_name).suffix.lower()
    allowed = {".png": ("image/png", b"\x89PNG\r\n\x1a\n"), ".jpg": ("image/jpeg", b"\xff\xd8\xff"), ".jpeg": ("image/jpeg", b"\xff\xd8\xff"), ".pdf": ("application/pdf", b"%PDF-")}
    if extension not in allowed:
        raise HTTPException(415, "Only PNG, JPEG (.jpg, .jpeg) and PDF files are accepted")
    root = Path(settings.upload_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    storage_name = f"{uuid4().hex}{extension}"
    destination = (root / storage_name).resolve()
    if not destination.is_relative_to(root):
        raise HTTPException(400, "Invalid upload path")
    digest, size, signature = hashlib.sha256(), 0, b""
    try:
        with destination.open("xb") as output:
            while chunk := await file.read(1024 * 1024):
                if size == 0:
                    signature = chunk[:8]
                size += len(chunk)
                if size > settings.max_upload_size:
                    raise HTTPException(413, f"File must be no larger than {settings.max_upload_size // (1024 * 1024)} MB")
                digest.update(chunk)
                output.write(chunk)
        if not signature.startswith(allowed[extension][1]):
            raise HTTPException(415, "The file content does not match its PNG, JPEG or PDF extension")
        is_image = extension != ".pdf"
        metadata = {"source_format": extension[1:].upper(), "analysis_status": "not_analyzed"}
        if is_image:
            frame = load_ultrasound(destination)  # 422 for undecodable, tiny, or colour images
            metadata.update(width=frame.width, height=frame.height)
            twin = db.scalar(select(Study).where(Study.patient_id == patient.id, Study.sha256 == digest.hexdigest()).limit(1))
            if twin:
                metadata["same_file_as_study"] = twin.id
        study = Study(patient_id=patient.id, uploaded_by=user.id, modality="Breast ultrasound" if is_image else "Reference document",
                      original_filename=original_name[:255], storage_key=storage_name, mime_type=allowed[extension][0], byte_size=size,
                      sha256=digest.hexdigest(), validation_status="ready_for_analysis" if is_image else "reference_only", sequence_metadata=metadata, scan_date=scan_date, breast_side=breast_side)
        db.add(study)
        db.flush()
        audit(db, user.id, "study_upload", "study", study.id)
        db.commit()
        db.refresh(study)
        return study
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except Exception:
        db.rollback()
        destination.unlink(missing_ok=True)
        raise HTTPException(500, "The upload could not be saved")
    finally:
        await file.close()

@router.patch("/studies/{study_id}")
def update_study(study_id: int, body: StudyPatch, db: Session = Depends(get_db), user: User = Depends(current_user)):
    study, _ = visible_study(study_id, db, user)
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(study, key, value)
    audit(db, user.id, "study_update", "study", study.id)
    db.commit()
    db.refresh(study)
    return study

@router.get("/studies/{study_id}/image")
def study_image(study_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    study, _ = visible_study(study_id, db, user)
    path = private_file(settings.upload_directory, study.storage_key)
    if study.mime_type not in {"image/png", "image/jpeg"} or path is None or not path.is_file():
        raise HTTPException(404, "Study image is not available")
    return FileResponse(path, media_type=study.mime_type)


@router.post("/analyses", status_code=201)
def create_analysis(body: AnalysisInput, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Classify a stored ultrasound image with all models and save the weighted vote with its explanation."""
    study, patient = visible_study(body.study_id, db, user)
    if study.validation_status not in {"ready_for_analysis", "analyzed"}:
        raise HTTPException(422, "Only uploaded breast ultrasound images (PNG/JPEG) can be analysed; PDF files are reference documents")
    path = private_file(settings.upload_directory, study.storage_key)
    if path is None or not path.is_file():
        raise HTTPException(404, "The stored study file is missing")
    result = run_analysis(path, Path(settings.upload_directory).resolve() / "explanations")
    prediction = Prediction(study_id=study.id, created_by=user.id, model_name=result.model_name, model_version=result.model_version,
                            predicted_class=result.predicted_class, outcome=result.outcome, probabilities=result.probabilities,
                            processing_ms=result.processing_ms, explanation_key=result.explanation_key, details=result.details)
    # The expert opinion is about the image, so a new analysis of the same image keeps it.
    earlier = db.scalar(select(Prediction).where(Prediction.study_id == study.id).order_by(Prediction.id.desc()).limit(1))
    if earlier is not None and earlier.review_label:
        prediction.review_label, prediction.review_note = earlier.review_label, earlier.review_note
        prediction.reviewed_by, prediction.reviewed_at = earlier.reviewed_by, earlier.reviewed_at
    db.add(prediction)
    study.validation_status = "analyzed"
    study.sequence_metadata = {**(study.sequence_metadata or {}), "analysis_status": "analyzed"}
    try:
        db.flush()
        audit(db, user.id, "analysis_run", "prediction", prediction.id)
        db.commit()
    except Exception:
        db.rollback()
        for key in result.files:
            explanation = private_file(settings.upload_directory, key)
            if explanation is not None:
                explanation.unlink(missing_ok=True)
        raise HTTPException(500, "The analysis could not be saved")
    db.refresh(prediction)
    return {"prediction": prediction, "study": study, "patient": patient, "confidence": confidence_of(prediction),
            "outcome": result.outcome}


@router.get("/predictions")
def prediction_history(q: str | None = Query(default=None, max_length=100), patient_id: int | None = None, offset: int = Query(default=0, ge=0), outcome: str | None = Query(default=None, max_length=32), limit: int = Query(default=50, ge=1, le=100), db: Session = Depends(get_db), user: User = Depends(current_user)):
    query = select(Prediction, Study, Patient).join(Study, Prediction.study_id == Study.id).join(Patient, Study.patient_id == Patient.id)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    if patient_id is not None:
        query = query.where(Patient.id == patient_id)
    if q:
        query = query.where(Patient.patient_code.like(f"%{q.strip()}%"))
    if outcome:
        query = query.where(Prediction.outcome == outcome)
    rows = db.execute(query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).offset(offset).limit(limit)).all()
    return [summary_row(*row) for row in rows]

@router.get("/predictions/export.csv")
def export_predictions(db: Session = Depends(get_db), user: User = Depends(current_user)):
    """All visible analyses as a spreadsheet file, without patient names."""
    query = select(Prediction, Study, Patient).join(Study, Prediction.study_id == Study.id).join(Patient, Study.patient_id == Patient.id)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["analysis", "patient_code", "scan_date", "breast_side", "result", "voted_class", "votes", "models", "chance_normal", "chance_benign", "chance_malignant",
                     "expert_opinion", "model_version", "analysed_at"])
    # A leading = + - @ would run as a formula when the file is opened in a spreadsheet program.
    safe = lambda v: f"'{v}" if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v
    for p, s, pat in db.execute(query.order_by(Prediction.id)).all():
        row, chance = summary_row(p, s, pat), p.probabilities or {}
        writer.writerow([safe(v) for v in (p.id, pat.patient_code, row["scan_date"], row["breast_side"], OUTCOMES.get(row["outcome"], row["outcome"]), p.predicted_class,
                                           row["votes_for_result"], row["models_total"], chance.get("normal"), chance.get("benign"), chance.get("malignant"),
                                           p.review_label, p.model_version, p.created_at)])
    audit(db, user.id, "predictions_export", "prediction", None)
    db.commit()
    return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=analyses.csv"})

@router.get("/predictions/{prediction_id}")
def prediction_detail(prediction_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    prediction, study, patient = visible_prediction(prediction_id, db, user)
    return {"prediction": prediction, "study": study, "patient": patient, "confidence": confidence_of(prediction),
            "outcome": outcome_of(prediction)}

@router.put("/predictions/{prediction_id}/review")
def review_prediction(prediction_id: int, body: ReviewInput, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """An expert's own opinion, saved next to the AI result. It never changes the AI result."""
    prediction, _, _ = visible_prediction(prediction_id, db, user)
    prediction.review_label, prediction.review_note = body.label, (body.note or "").strip() or None
    prediction.reviewed_by, prediction.reviewed_at = (user.id, datetime.now().replace(microsecond=0)) if body.label else (None, None)
    audit(db, user.id, "prediction_review", "prediction", prediction.id)
    db.commit()
    db.refresh(prediction)
    return prediction

@router.post("/predictions/{prediction_id}/chat")
def chat_about_prediction(prediction_id: int, body: ChatInput, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Questions about one saved result, answered on this computer. Questions and answers are not stored."""
    prediction, _, _ = visible_prediction(prediction_id, db, user)
    outcome = outcome_of(prediction)
    db.expunge(prediction)
    db.rollback()  # give the database connection back while the language model is thinking
    return answer(body.question.strip(), [t.model_dump() for t in body.history], prediction, outcome, get_contract())

@router.get("/predictions/{prediction_id}/explanation")
def prediction_explanation(prediction_id: int, view: str = Query(default="combined", max_length=40), db: Session = Depends(get_db), user: User = Depends(current_user)):
    prediction, study, patient = visible_prediction(prediction_id, db, user)
    stored = explanation_views(prediction).get(view)
    if not stored:
        raise HTTPException(404, "No saved model explanation is available for this prediction")
    path = private_file(settings.upload_directory, stored)
    if path is None or not path.is_file():
        raise HTTPException(404, "Explanation file is missing")
    return FileResponse(path, media_type="image/png")

@router.get("/references")
def list_references(label: str | None = Query(default=None, max_length=20), offset: int = Query(default=0, ge=0), limit: int = Query(default=24, ge=1, le=60), user: User = Depends(current_user)):
    """Labelled example images (training split only) that users can compare their own image with."""
    items = load_model().references.items
    counts: dict[str, int] = {}
    for item in items:
        counts[item["label"]] = counts.get(item["label"], 0) + 1
    chosen = [i for i in items if label is None or i["label"] == label]
    return {"items": chosen[offset:offset + limit], "total": len(chosen), "class_counts": counts}

@router.get("/references/{reference_id}/image")
def reference_image(reference_id: int, user: User = Depends(current_user)):
    path = contract_file(get_contract().get("references", {}).get("path", "reference")) / "images" / f"{reference_id}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Reference image not found")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

@router.post("/predictions/{prediction_id}/reports", status_code=201)
def generate_report(prediction_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    prediction, study, patient = visible_prediction(prediction_id, db, user)
    images = {"study": private_file(settings.upload_directory, study.storage_key) if study.mime_type in {"image/png", "image/jpeg"} else None,
              "explanation": private_file(settings.upload_directory, prediction.explanation_key),
              "outline": private_file(settings.upload_directory, (prediction.details or {}).get("outline_key")),
              "lesion": private_file(settings.upload_directory, (prediction.details or {}).get("lesion_key"))}
    reference_dir = contract_file(get_contract().get("references", {}).get("path", "reference")) / "images"
    for group in (prediction.details or {}).get("references", {}).get("per_class", {}).values():
        for item in group[:1]:
            images[f"reference_{item['label']}"] = reference_dir / f"{int(item['id'])}.jpg"
    key, path = create_pdf(patient, prediction, study, outcome=outcome_of(prediction), images={k: v for k, v in images.items() if v is not None and v.is_file()},
                           contract=get_contract())
    report = Report(prediction_id=prediction.id, patient_id=patient.id, created_by=user.id, storage_key=key)
    db.add(report)
    audit(db, user.id, "report_generate", "prediction", prediction.id)
    try:
        db.commit()
    except Exception:
        db.rollback()
        path.unlink(missing_ok=True)
        raise HTTPException(500, "Report could not be saved")
    db.refresh(report)
    return {"id": report.id, "download_url": f"/reports/{report.id}/download", "created_at": report.created_at}

@router.get("/reports")
def list_reports(db: Session = Depends(get_db), user: User = Depends(current_user)):
    query = select(Report, Patient, Prediction).join(Patient).join(Prediction)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    return [{"report": r, "patient_code": p.patient_code, "outcome": outcome_of(pred), "prediction_id": pred.id} for r, p, pred in db.execute(query.order_by(Report.created_at.desc())).all()]

@router.get("/reports/{report_id}/download")
def download_report(report_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)):
    query = select(Report, Patient).join(Patient).where(Report.id == report_id)
    if user.role != "admin":
        query = query.where(Patient.created_by == user.id)
    row = db.execute(query).first()
    if not row:
        raise HTTPException(404, "Report not found")
    report, patient = row
    root = Path(settings.report_directory).resolve()
    path = (root / report.storage_key).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "Report file is missing")
    return FileResponse(path, media_type="application/pdf", filename=f"research-report-{report.id}.pdf")

@router.get("/admin/users", response_model=list[UserView])
def admin_users(db: Session = Depends(get_db), admin: User = Depends(require_admin)):
    return db.scalars(select(User).order_by(User.created_at.desc())).all()

@router.patch("/admin/users/{user_id}", response_model=UserView)
def admin_update_user(user_id: int, body: AdminUserPatch, db: Session = Depends(get_db), admin: User = Depends(require_admin)):
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(404, "User not found")
    changes = body.model_dump(exclude_unset=True)
    if "role" in changes and changes["role"] not in {"admin", "researcher"}:
        raise HTTPException(422, "Role must be admin or researcher")
    if target.id == admin.id and changes.get("is_active") is False:
        raise HTTPException(400, "An administrator cannot deactivate their own account")
    for key, value in changes.items():
        setattr(target, key, value)
    audit(db, admin.id, "user_update", "user", target.id)
    db.commit()
    db.refresh(target)
    return target

@router.get("/admin/audit-logs")
def admin_audit_logs(offset: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db), admin: User = Depends(require_admin)):
    return db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).offset(offset).limit(limit)).all()
