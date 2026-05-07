from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class SessionsDB:
    """Persist patient speech-analysis sessions in a JSON document."""

    def __init__(self, db_path: str = "outputs/sessions.json"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict:
        """Load the JSON database or initialize an empty record set."""
        if not self.db_path.exists():
            return {}

        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

        return data if isinstance(data, dict) else {}

    def _save(self):
        """Persist the in-memory database to disk."""
        self.db_path.write_text(json.dumps(self.data, indent=2, ensure_ascii=True), encoding="utf-8")

    def save_session(self, patient_id, session_id, features, taxonomy, report, cluster=None):
        """Append or replace a session record under the given patient."""
        timestamp = datetime.now(timezone.utc).isoformat()
        session_record = {
            "patient_id": patient_id,
            "session_id": session_id,
            "timestamp": timestamp,
            "features": features,
            "taxonomy": taxonomy,
            "report": report,
            "cluster": cluster,
        }

        patient_sessions = list(self.data.get(patient_id, []))
        replaced = False
        for index, existing_session in enumerate(patient_sessions):
            if existing_session.get("session_id") == session_id:
                patient_sessions[index] = session_record
                replaced = True
                break

        if not replaced:
            patient_sessions.append(session_record)

        self.data[patient_id] = patient_sessions
        self._save()

    def get_patient_history(self, patient_id) -> list:
        """Return all sessions for a patient sorted by timestamp."""
        sessions = list(self.data.get(patient_id, []))
        return sorted(sessions, key=lambda item: item.get("timestamp", ""))

    def delete_session(self, patient_id, session_id) -> bool:
        """Delete a single session and return whether a record was removed."""
        patient_sessions = list(self.data.get(patient_id, []))
        updated_sessions = [
            session for session in patient_sessions if session.get("session_id") != session_id
        ]

        if len(updated_sessions) == len(patient_sessions):
            return False

        if updated_sessions:
            self.data[patient_id] = updated_sessions
        else:
            self.data.pop(patient_id, None)

        self._save()
        return True

    def get_all_sessions(self) -> pd.DataFrame:
        """Return all stored sessions flattened into a DataFrame."""
        rows = []
        for patient_id, sessions in self.data.items():
            for session in sessions:
                row = {
                    "patient_id": patient_id,
                    "session_id": session.get("session_id"),
                    "timestamp": session.get("timestamp"),
                    "cluster": session.get("cluster"),
                    "report": session.get("report"),
                }
                row.update(session.get("features", {}))
                row.update(session.get("taxonomy", {}))
                rows.append(row)

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows)

    def export_csv(self, path: str):
        """Export the full sessions table to a CSV file."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.get_all_sessions().to_csv(output_path, index=False)
