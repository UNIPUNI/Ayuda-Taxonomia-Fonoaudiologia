from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .extractor import extract_features
    from .informe import generate_report
    from .rl_feedback import FeatureWeightAgent
    from .taxonomizador import apply_rules
except ImportError:  # pragma: no cover - supports direct script execution
    from extractor import extract_features
    from informe import generate_report
    from rl_feedback import FeatureWeightAgent
    from taxonomizador import apply_rules


FEATURE_VECTOR_COLUMNS = [
    "pitch_hz_mean",
    "pitch_hz_std",
    "hnr_db",
    "jitter_pct",
    "shimmer_pct",
    "tempo_bpm",
    "pause_ratio",
    "energy_mean",
    "energy_var",
    "mfcc_1",
    "mfcc_2",
    "mfcc_3",
    "mfcc_4",
]


def _sanitize_for_json(value: Any) -> Any:
    """Convert NumPy and non-finite values into JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(key): _sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, np.generic):
        return _sanitize_for_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_pipeline(
    audio_path: str,
    patient_id: str,
    session_id: str,
    feedback_score: float | None = None,
) -> dict[str, object]:
    """Run the full speech analysis pipeline and persist the session output."""
    base_dir = Path(__file__).resolve().parent
    outputs_dir = base_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    features = extract_features(audio_path)
    taxonomy = apply_rules(features)

    agent = FeatureWeightAgent(FEATURE_VECTOR_COLUMNS)
    weights_path = outputs_dir / "feature_weights.json"
    if weights_path.exists():
        agent.load_weights(str(weights_path))

    feature_vector = np.asarray([features.get(name, np.nan) for name in FEATURE_VECTOR_COLUMNS], dtype=float)
    rl_score = agent.score_session(feature_vector)
    top_features = agent.top_features()

    if feedback_score is not None:
        agent.update(feature_vector, feedback_score)
        agent.save_weights(str(weights_path))
        top_features = agent.top_features()

    report = generate_report(features, taxonomy, patient_id, session_id)

    session_payload = {
        "patient_id": patient_id,
        "session_id": session_id,
        "audio_path": str(Path(audio_path).resolve()),
        "features": features,
        "taxonomy": taxonomy,
        "report": report,
        "rl_score": rl_score,
        "rl_top_features": top_features,
    }

    saved_path = outputs_dir / f"{patient_id}_{session_id}.json"
    saved_path.write_text(
        json.dumps(_sanitize_for_json(session_payload), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    return {
        "features": features,
        "taxonomy": taxonomy,
        "report": report,
        "saved_path": str(saved_path),
    }
