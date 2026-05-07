from __future__ import annotations

import json

try:
    import anthropic
except ImportError:  # pragma: no cover - dependency is optional at runtime
    anthropic = None


def _fallback_report(
    features: dict[str, object],
    taxonomy: dict[str, object],
    patient_id: str,
    session_id: str,
    error_message: str | None = None,
) -> str:
    """Return a deterministic local report when the API is unavailable."""
    lines = [
        f"Executive Summary\nPatient {patient_id}, session {session_id}.",
        "Voice Analysis",
        (
            f"Mean pitch: {features.get('pitch_hz_mean')}, "
            f"HNR: {features.get('hnr_db')}, "
            f"Jitter: {features.get('jitter_pct')}, "
            f"Shimmer: {features.get('shimmer_pct')}."
        ),
        "Breathing Analysis",
        (
            f"Pause ratio: {features.get('pause_ratio')}, "
            f"Energy mean: {features.get('energy_mean')}."
        ),
        "Prosody",
        (
            f"Tempo: {features.get('tempo_bpm')}, "
            f"Pitch variability: {features.get('pitch_hz_std')}."
        ),
        "Taxonomic Profile",
        json.dumps(taxonomy, ensure_ascii=True),
        "Clinical Observations",
        "Automated narrative fallback generated because the Anthropic API was unavailable.",
    ]

    if error_message:
        lines.append(f"Report generation note: {error_message}")

    return "\n\n".join(lines)


def generate_report(
    features: dict[str, object],
    taxonomy: dict[str, object],
    patient_id: str,
    session_id: str,
) -> str:
    """Generate a clinical narrative report from extracted features and taxonomy."""
    prompt = f"""
You are a clinical speech analysis assistant. Write a concise, professional report for:
- patient_id: {patient_id}
- session_id: {session_id}

Acoustic features:
{json.dumps(features, indent=2, ensure_ascii=True)}

Taxonomy:
{json.dumps(taxonomy, indent=2, ensure_ascii=True)}

Required sections:
1. Executive Summary
2. Voice Analysis
3. Breathing Analysis
4. Prosody
5. Taxonomic Profile
6. Clinical Observations

Use clear clinical language, avoid inventing unavailable measurements, and frame observations as supportive analysis rather than diagnosis.
""".strip()

    if anthropic is None:
        return _fallback_report(
            features=features,
            taxonomy=taxonomy,
            patient_id=patient_id,
            session_id=session_id,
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
        return _fallback_report(features, taxonomy, patient_id, session_id, "empty API response")
    except Exception as exc:
        return _fallback_report(features, taxonomy, patient_id, session_id, str(exc))
