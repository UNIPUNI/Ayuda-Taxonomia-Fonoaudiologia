from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

try:
    from .extractor import extract_features
    from .informe import generate_report
    from .rl_feedback import FeatureWeightAgent
    from .taxonomizador import apply_rules
except ImportError:  # pragma: no cover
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


def _outputs_dir() -> Path:
    """Return the repository-level outputs directory."""
    repo_root = Path(__file__).resolve().parent.parent
    output_dir = repo_root / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _json_safe(value):
    """Convert values into JSON-safe equivalents."""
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


def run_pipeline(audio_path: str, patient_id: str, session_id: str, feedback_score: float = None) -> dict:
    """Run feature extraction, taxonomy, feedback adaptation, report generation, and persistence."""
    output_dir = _outputs_dir()
    weights_path = output_dir / "feature_weights.json"

    features = extract_features(audio_path)
    taxonomy = apply_rules(features)

    agent = FeatureWeightAgent(FEATURE_VECTOR_COLUMNS)
    if weights_path.exists():
        agent.load_weights(str(weights_path))

    feature_vector = np.asarray([features.get(name, np.nan) for name in FEATURE_VECTOR_COLUMNS], dtype=float)
    rl_score = agent.score_session(feature_vector)
    rl_top_features = agent.top_features()

    if feedback_score is not None:
        agent.update(feature_vector, float(feedback_score))
        agent.save_weights(str(weights_path))
        rl_top_features = agent.top_features()

    report = generate_report(features, taxonomy, patient_id, session_id)

    payload = {
        "patient_id": patient_id,
        "session_id": session_id,
        "audio_path": str(Path(audio_path).resolve()),
        "features": features,
        "taxonomy": taxonomy,
        "report": report,
        "rl_score": rl_score,
        "rl_top_features": rl_top_features,
    }

    saved_path = output_dir / f"{patient_id}_{session_id}.json"
    saved_path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=True), encoding="utf-8")

    return {
        "features": features,
        "taxonomy": taxonomy,
        "report": report,
        "saved_path": str(saved_path),
    }
