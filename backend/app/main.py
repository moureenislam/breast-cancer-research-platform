import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from app.core.database import SessionLocal, engine
from app.core.config import settings
from app.ml.contract import readiness
from app.ml.model import load_model
from app.api.routes import backfill_outcomes, router

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load and verify the model once at startup so the first analysis is not slowed by
    # checksum verification and weight loading. A failed contract is logged, not fatal:
    # the rest of the platform keeps working and analysis requests return 503.
    try:
        load_model()
        log.info("Model contract verified; all classifiers and the reference library loaded")
    except HTTPException as exc:
        log.warning("AI analysis disabled: %s", exc.detail)
    try:  # analyses saved before version 3 have no stored outcome yet
        with SessionLocal() as db:
            if count := backfill_outcomes(db):
                log.info("Stored the outcome of %d older analyses", count)
    except Exception as exc:
        log.warning("Older analyses could not be updated: %s", type(exc).__name__)
    yield


app = FastAPI(title="Explainable Breast Cancer Research Platform", version="3.0.0", description="Research decision-support application. Not for clinical diagnosis.", lifespan=lifespan)
origins = [origin.strip() for origin in settings.frontend_origins.split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"], allow_headers=["Authorization", "Content-Type"])
app.include_router(router)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/api/") and request.url.path != "/api/health":
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.get("/api/health")
def health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception:
        db_status = "unavailable"
    model_ready, _ = readiness()
    model_status = "ready" if model_ready else "not_verified"
    healthy = db_status == "ok" and model_ready
    return {"status": "ok" if healthy else "degraded", "database": db_status, "model": model_status}
