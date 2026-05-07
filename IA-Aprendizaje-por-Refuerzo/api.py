from __future__ import annotations

import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import aiofiles
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from speech_pipeline.batch_processor import process_folder
from speech_pipeline.comparador import compare_patient_sessions, generate_comparative_report
from speech_pipeline.pipeline import run_pipeline
from speech_pipeline.sessions_db import SessionsDB
from speech_pipeline.taxonomizador import cluster_sessions


APP_ROOT = Path(__file__).resolve().parent
UPLOADS_DIR = APP_ROOT / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DB_PATH = APP_ROOT / "outputs" / "sessions.json"
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3"}

app = FastAPI(title="Clinical Speech Analysis API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _json_safe(value):
    """Convert NumPy and non-finite values into JSON-safe equivalents."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _safe_filename_part(value: str) -> str:
    """Create a filesystem-safe identifier segment."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    if not cleaned:
        raise ValueError("patient_id and session_id must contain at least one valid character.")
    return cleaned


def _validate_audio_extension(filename: str | None) -> str:
    """Validate and return the audio file extension."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError("Only .wav and .mp3 uploads are supported.")
    return suffix


async def _save_upload(upload_file: UploadFile, destination: Path):
    """Persist an uploaded file to disk without loading it all into memory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    await upload_file.seek(0)
    async with aiofiles.open(destination, "wb") as output_file:
        while chunk := await upload_file.read(1024 * 1024):
            await output_file.write(chunk)
    await upload_file.close()


def _extract_zip_safely(zip_path: Path, target_dir: Path):
    """Extract a ZIP archive while blocking path traversal entries."""
    target_dir.mkdir(parents=True, exist_ok=True)
    root_dir = target_dir.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            member_path = (target_dir / member.filename).resolve()
            if member_path != root_dir and root_dir not in member_path.parents:
                raise ValueError("ZIP archive contains an unsafe path.")
        archive.extractall(target_dir)


def _get_db() -> SessionsDB:
    """Return the application sessions database."""
    return SessionsDB(str(SESSIONS_DB_PATH))


def _sync_clusters(db: SessionsDB):
    """Recompute clusters across all stored sessions and persist them."""
    all_sessions = db.get_all_sessions()
    if all_sessions.empty:
        return

    clustered_sessions = cluster_sessions(all_sessions)
    cluster_lookup = {}
    for _, row in clustered_sessions.iterrows():
        cluster_value = _json_safe(row.get("cluster"))
        if isinstance(cluster_value, float) and cluster_value.is_integer():
            cluster_value = int(cluster_value)
        cluster_lookup[(row.get("patient_id"), row.get("session_id"))] = cluster_value

    for patient_id, sessions in db.data.items():
        for session in sessions:
            session["cluster"] = cluster_lookup.get((patient_id, session.get("session_id")))

    db._save()


def _session_payload(session: dict) -> dict:
    """Normalize a stored session for API responses."""
    return {
        "patient_id": session.get("patient_id"),
        "session_id": session.get("session_id"),
        "timestamp": session.get("timestamp"),
        "features": _json_safe(session.get("features", {})),
        "taxonomy": _json_safe(session.get("taxonomy", {})),
        "report": session.get("report"),
        "cluster": _json_safe(session.get("cluster")),
    }


def _summary_records(summary_df) -> list[dict]:
    """Convert a pandas summary DataFrame into JSON-safe records."""
    if summary_df.empty:
        return []
    return [_json_safe(record) for record in summary_df.to_dict(orient="records")]


def _error_response(exc: Exception) -> JSONResponse:
    """Return a uniform HTTP 500 response payload."""
    return JSONResponse(status_code=500, content={"error": str(exc)})


@app.get("/health")
async def health():
    try:
        return {"status": "ok", "version": "1.0"}
    except Exception as exc:  # pragma: no cover
        return _error_response(exc)


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    session_id: str = Form(...),
    feedback: float | None = Form(default=None),
):
    try:
        normalized_patient_id = patient_id.strip()
        normalized_session_id = session_id.strip()
        if not normalized_patient_id or not normalized_session_id:
            raise ValueError("patient_id and session_id are required.")

        extension = _validate_audio_extension(file.filename)
        safe_name = f"{_safe_filename_part(normalized_patient_id)}_{_safe_filename_part(normalized_session_id)}{extension}"
        saved_audio_path = UPLOADS_DIR / safe_name
        await _save_upload(file, saved_audio_path)

        result = run_pipeline(
            audio_path=str(saved_audio_path),
            patient_id=normalized_patient_id,
            session_id=normalized_session_id,
            feedback_score=feedback,
        )

        db = _get_db()
        db.save_session(
            patient_id=normalized_patient_id,
            session_id=normalized_session_id,
            features=result["features"],
            taxonomy=result["taxonomy"],
            report=result["report"],
            cluster=None,
        )
        _sync_clusters(db)

        return {
            "patient_id": normalized_patient_id,
            "session_id": normalized_session_id,
            "features": _json_safe(result["features"]),
            "taxonomy": _json_safe(result["taxonomy"]),
            "report": result["report"],
            "saved_path": str(saved_audio_path),
        }
    except Exception as exc:
        return _error_response(exc)


@app.post("/batch")
async def batch(file: UploadFile = File(...)):
    try:
        zip_suffix = Path(file.filename or "").suffix.lower()
        if zip_suffix != ".zip":
            raise ValueError("Batch uploads must be provided as a .zip file.")

        batch_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        batch_dir = UPLOADS_DIR / f"batch_{batch_timestamp}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        zip_path = batch_dir / (Path(file.filename or "batch.zip").name)
        await _save_upload(file, zip_path)
        _extract_zip_safely(zip_path, batch_dir)

        audio_files = [
            path
            for path in batch_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS
        ]
        summary_df = process_folder(str(batch_dir))
        summary = _summary_records(summary_df)
        processed_count = len(summary)
        skipped_count = max(0, len(audio_files) - processed_count)

        return {
            "processed": processed_count,
            "skipped": skipped_count,
            "summary": [
                {
                    "file": item.get("file"),
                    "patient_id": item.get("patient_id"),
                    "session_id": item.get("session_id"),
                    "pitch_hz_mean": item.get("pitch_hz_mean"),
                    "hnr_db": item.get("hnr_db"),
                    "cluster": item.get("cluster"),
                }
                for item in summary
            ],
        }
    except Exception as exc:
        return _error_response(exc)


@app.get("/patient/{patient_id}")
async def patient(patient_id: str):
    try:
        db = _get_db()
        sessions = [_session_payload(session) for session in db.get_patient_history(patient_id)]
        return {
            "patient_id": patient_id,
            "session_count": len(sessions),
            "sessions": sessions,
        }
    except Exception as exc:
        return _error_response(exc)


@app.get("/patient/{patient_id}/compare")
async def patient_compare(patient_id: str):
    try:
        db = _get_db()
        comparison = compare_patient_sessions(patient_id, db)
        report = generate_comparative_report(patient_id, db)
        return {
            "patient_id": patient_id,
            "session_count": comparison["session_count"],
            "trend_summary": comparison["trend_summary"],
            "significant_changes": comparison["significant_changes"],
            "report": report,
        }
    except Exception as exc:
        return _error_response(exc)


@app.get("/sessions")
async def sessions():
    try:
        db = _get_db()
        all_sessions = db.get_all_sessions()
        return _summary_records(all_sessions)
    except Exception as exc:
        return _error_response(exc)


@app.delete("/patient/{patient_id}/session/{session_id}")
async def delete_patient_session(patient_id: str, session_id: str):
    try:
        db = _get_db()
        deleted = db.delete_session(patient_id, session_id)
        if not deleted:
            raise ValueError(f"Session '{session_id}' for patient '{patient_id}' was not found.")
        _sync_clusters(db)
        return {
            "deleted": True,
            "patient_id": patient_id,
            "session_id": session_id,
        }
    except Exception as exc:
        return _error_response(exc)
