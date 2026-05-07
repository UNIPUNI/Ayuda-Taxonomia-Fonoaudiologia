from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

try:
    from .pipeline import run_pipeline
    from .sessions_db import SessionsDB
    from .taxonomizador import cluster_sessions
except ImportError:  # pragma: no cover
    from pipeline import run_pipeline
    from sessions_db import SessionsDB
    from taxonomizador import cluster_sessions


SUMMARY_COLUMNS = [
    "file",
    "patient_id",
    "session_id",
    "pitch_hz_mean",
    "hnr_db",
    "jitter_pct",
    "pause_ratio",
    "cluster",
    "report_saved",
]


def _parse_patient_and_session(file_path: Path) -> tuple[str, str] | None:
    """Parse patient and session identifiers from the filename stem."""
    parts = file_path.stem.split("_")
    if len(parts) < 2:
        return None

    patient_id = parts[-2].strip()
    session_id = parts[-1].strip()
    if not patient_id or not session_id:
        return None

    return patient_id, session_id


def process_folder(folder_path: str, feedback_scores: dict = None) -> pd.DataFrame:
    """Recursively process audio files in a folder and return a summary DataFrame."""
    folder = Path(folder_path)
    feedback_scores = feedback_scores or {}
    audio_files = sorted(
        [path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in {".wav", ".mp3"}]
    )

    if not audio_files:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    processed_rows = []
    total_files = len(audio_files)

    for index, audio_file in enumerate(audio_files, start=1):
        print(f"[{index}/{total_files}] Processing {audio_file}")
        parsed_ids = _parse_patient_and_session(audio_file)
        if parsed_ids is None:
            warnings.warn(
                f"Skipping file with unexpected naming pattern: {audio_file.name}",
                stacklevel=2,
            )
            continue

        patient_id, session_id = parsed_ids
        feedback_score = feedback_scores.get(audio_file.stem)

        result = run_pipeline(
            audio_path=str(audio_file),
            patient_id=patient_id,
            session_id=session_id,
            feedback_score=feedback_score,
        )

        features = result["features"]
        processed_rows.append(
            {
                "file": str(audio_file),
                "patient_id": patient_id,
                "session_id": session_id,
                "pitch_hz_mean": features.get("pitch_hz_mean"),
                "hnr_db": features.get("hnr_db"),
                "jitter_pct": features.get("jitter_pct"),
                "pause_ratio": features.get("pause_ratio"),
                "tempo_bpm": features.get("tempo_bpm"),
                "features": features,
                "taxonomy": result["taxonomy"],
                "report": result["report"],
                "saved_path": result["saved_path"],
                "report_saved": Path(result["saved_path"]).exists(),
            }
        )

    if not processed_rows:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    batch_df = pd.DataFrame(processed_rows)
    clustered_df = cluster_sessions(batch_df)

    db = SessionsDB()
    for _, row in clustered_df.iterrows():
        db.save_session(
            patient_id=row["patient_id"],
            session_id=row["session_id"],
            features=row["features"],
            taxonomy=row["taxonomy"],
            report=row["report"],
            cluster=row["cluster"],
        )

    summary = clustered_df[
        [
            "file",
            "patient_id",
            "session_id",
            "pitch_hz_mean",
            "hnr_db",
            "jitter_pct",
            "pause_ratio",
            "cluster",
            "report_saved",
        ]
    ].copy()
    return summary
