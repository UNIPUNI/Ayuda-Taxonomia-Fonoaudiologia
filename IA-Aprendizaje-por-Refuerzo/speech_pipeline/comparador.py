from __future__ import annotations

import json
import math

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

try:
    from .sessions_db import SessionsDB
except ImportError:  # pragma: no cover
    from sessions_db import SessionsDB


TRACKED_METRICS = ["pitch_hz_mean", "hnr_db", "jitter_pct", "pause_ratio"]


def _as_float(value) -> float:
    """Convert values to float and return NaN on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _percent_change(previous_value: float, current_value: float) -> float:
    """Compute percent change between two values with zero-safe behavior."""
    if not math.isfinite(previous_value) or not math.isfinite(current_value):
        return float("nan")
    if previous_value == 0.0:
        return 0.0 if current_value == 0.0 else float("inf")
    return ((current_value - previous_value) / abs(previous_value)) * 100.0


def _determine_trend(history: list) -> str:
    """Summarize overall patient trajectory from the available sessions."""
    if len(history) < 2:
        return "stable"

    first_session = history[0]
    last_session = history[-1]

    improvement_count = 0
    decline_count = 0

    hnr_change = _percent_change(_as_float(first_session.get("hnr_db")), _as_float(last_session.get("hnr_db")))
    jitter_change = _percent_change(
        _as_float(first_session.get("jitter_pct")),
        _as_float(last_session.get("jitter_pct")),
    )
    pause_change = _percent_change(
        _as_float(first_session.get("pause_ratio")),
        _as_float(last_session.get("pause_ratio")),
    )

    if math.isfinite(hnr_change):
        if hnr_change > 5.0:
            improvement_count += 1
        elif hnr_change < -5.0:
            decline_count += 1

    if math.isfinite(jitter_change):
        if jitter_change < -5.0:
            improvement_count += 1
        elif jitter_change > 5.0:
            decline_count += 1

    if math.isfinite(pause_change):
        if pause_change < -5.0:
            improvement_count += 1
        elif pause_change > 5.0:
            decline_count += 1

    if improvement_count == 0 and decline_count == 0:
        return "stable"
    if improvement_count > 0 and decline_count == 0:
        return "improving"
    if decline_count > 0 and improvement_count == 0:
        return "declining"
    return "mixed"


def compare_patient_sessions(patient_id: str, db: SessionsDB) -> dict:
    """Compare a patient's sessions over time and flag significant changes."""
    raw_history = db.get_patient_history(patient_id)
    metrics_over_time = []
    significant_changes = []

    for index, session in enumerate(raw_history):
        features = session.get("features", {})
        metric_row = {
            "session_id": session.get("session_id"),
            "timestamp": session.get("timestamp"),
            "pitch_hz_mean": _as_float(features.get("pitch_hz_mean")),
            "hnr_db": _as_float(features.get("hnr_db")),
            "jitter_pct": _as_float(features.get("jitter_pct")),
            "pause_ratio": _as_float(features.get("pause_ratio")),
            "deltas_pct": {},
            "significant_change": False,
        }

        if index > 0:
            previous_row = metrics_over_time[index - 1]
            has_significant_change = False
            deltas = {}

            for metric_name in TRACKED_METRICS:
                delta_pct = _percent_change(previous_row.get(metric_name), metric_row.get(metric_name))
                deltas[metric_name] = delta_pct
                if math.isfinite(delta_pct):
                    if abs(delta_pct) > 15.0:
                        has_significant_change = True
                elif delta_pct == float("inf"):
                    has_significant_change = True

            metric_row["deltas_pct"] = deltas
            metric_row["significant_change"] = has_significant_change
            if has_significant_change:
                significant_changes.append(session.get("session_id"))

        metrics_over_time.append(metric_row)

    comparison = {
        "patient_id": patient_id,
        "session_count": len(metrics_over_time),
        "metrics_over_time": metrics_over_time,
        "significant_changes": significant_changes,
        "trend_summary": _determine_trend(metrics_over_time),
    }
    return comparison


def _fallback_comparative_report(patient_id: str, comparison: dict, error_message: str | None = None) -> str:
    """Return a deterministic local comparative report."""
    sections = [
        f"Longitudinal Summary\nPatient {patient_id} has {comparison['session_count']} stored session(s).",
        f"Metric Trends With Clinical Interpretation\nTrend summary: {comparison['trend_summary']}.",
        (
            "Sessions With Significant Changes Highlighted\n"
            f"{comparison['significant_changes'] if comparison['significant_changes'] else 'None'}"
        ),
        "Overall Progress Assessment\nAutomated fallback comparative report generated locally.",
    ]
    if error_message:
        sections.append(f"Report generation note: {error_message}")
    return "\n\n".join(sections)


def generate_comparative_report(patient_id: str, db: SessionsDB) -> str:
    """Generate a longitudinal comparative report for a patient."""
    comparison = compare_patient_sessions(patient_id, db)
    prompt = f"""
You are a clinical speech analysis assistant. Review this longitudinal patient summary:

{json.dumps(comparison, indent=2, ensure_ascii=True)}

Write a concise clinical report with these sections:
1. Longitudinal Summary
2. Metric Trends With Clinical Interpretation
3. Sessions With Significant Changes Highlighted
4. Overall Progress Assessment

Use careful language, avoid unsupported diagnoses, and clearly distinguish stable vs changing patterns.
""".strip()

    if anthropic is None:
        return _fallback_comparative_report(
            patient_id=patient_id,
            comparison=comparison,
            error_message="anthropic package not installed",
        )

    try:
        client = anthropic.Anthropic()
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1200,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        report = "\n".join(text_blocks).strip()
        if report:
            return report
        return _fallback_comparative_report(patient_id, comparison, "empty API response")
    except Exception as exc:
        return _fallback_comparative_report(patient_id, comparison, str(exc))
