from __future__ import annotations

import math

import pandas as pd
from hdbscan import HDBSCAN
from sklearn.preprocessing import StandardScaler


CLUSTER_COLUMNS = [
    "pitch_hz_mean",
    "hnr_db",
    "jitter_pct",
    "pause_ratio",
    "tempo_bpm",
]


def _safe_float(value: object) -> float:
    """Convert a value to float and return NaN on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def apply_rules(features: dict[str, object]) -> dict[str, str]:
    """Map acoustic features to an interpretable clinical taxonomy."""
    hnr_db = _safe_float(features.get("hnr_db"))
    pitch_hz_mean = _safe_float(features.get("pitch_hz_mean"))
    jitter_pct = _safe_float(features.get("jitter_pct"))
    pause_ratio = _safe_float(features.get("pause_ratio"))

    if math.isnan(hnr_db):
        hnr_status = "unknown"
    elif hnr_db > 20:
        hnr_status = "normal"
    elif 12 <= hnr_db <= 20:
        hnr_status = "slightly hoarse"
    else:
        hnr_status = "dysphonia"

    if math.isnan(pitch_hz_mean):
        pitch_status = "unknown"
    elif pitch_hz_mean > 220:
        pitch_status = "high"
    elif 120 <= pitch_hz_mean <= 220:
        pitch_status = "mid"
    else:
        pitch_status = "low"

    if math.isnan(jitter_pct):
        jitter_status = "unknown"
    elif jitter_pct < 1.0:
        jitter_status = "normal"
    else:
        jitter_status = "altered"

    if math.isnan(pause_ratio):
        pause_status = "unknown"
    elif pause_ratio < 0.10:
        pause_status = "scarce"
    elif 0.10 <= pause_ratio <= 0.20:
        pause_status = "normal"
    else:
        pause_status = "frequent"

    return {
        "hnr_status": hnr_status,
        "pitch_status": pitch_status,
        "jitter_status": jitter_status,
        "pause_status": pause_status,
    }


def cluster_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Cluster sessions with HDBSCAN using scaled acoustic features."""
    clustered = df.copy()

    if clustered.empty:
        clustered["cluster"] = pd.Series(dtype="int64")
        return clustered

    for column in CLUSTER_COLUMNS:
        if column not in clustered.columns:
            clustered[column] = float("nan")

    if len(clustered) < 3:
        clustered["cluster"] = -1
        return clustered

    model_input = clustered[CLUSTER_COLUMNS].apply(pd.to_numeric, errors="coerce")
    model_input = model_input.fillna(model_input.median(numeric_only=True)).fillna(0.0)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(model_input)

    clusterer = HDBSCAN(min_cluster_size=3)
    clustered["cluster"] = clusterer.fit_predict(scaled_features)
    return clustered
