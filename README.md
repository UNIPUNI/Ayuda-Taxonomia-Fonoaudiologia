# Ayuda-Taxonomia-Fonoaudiologia
# Clinical Speech Analysis Pipeline

This project implements a compact clinical speech analysis workflow in Python:

- `extractor.py`: acoustic feature extraction with `librosa` and Parselmouth/Praat
- `taxonomizador.py`: rule-based taxonomy labels and HDBSCAN session clustering
- `rl_feedback.py`: lightweight reinforcement-style feature weighting from clinician feedback
- `informe.py`: narrative report generation with Anthropic plus a local fallback
- `pipeline.py`: end-to-end orchestration and JSON output persistence

## Installation

```bash
pip install -r speech_pipeline/requirements.txt
```

To enable Anthropic report generation, set `ANTHROPIC_API_KEY` in your environment. If the API is unavailable, the pipeline returns a deterministic local fallback report instead of failing.

## Usage

```python
from speech_pipeline.pipeline import run_pipeline

result = run_pipeline(
    audio_path="speech_pipeline/test.wav",
    patient_id="patient_001",
    session_id="session_001",
    feedback_score=4.0,
)

print(result["saved_path"])
print(result["taxonomy"])
```

Pipeline outputs are written to `speech_pipeline/outputs/`.

## Smoke Test

This example generates a 3-second, 200 Hz sine wave, saves it as `speech_pipeline/test.wav`, runs the full pipeline, and checks that it completes without exceptions:

```python
import wave
from pathlib import Path

import numpy as np

from speech_pipeline.pipeline import run_pipeline

sample_rate = 16000
duration_seconds = 3
frequency_hz = 200

time_axis = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), endpoint=False)
signal = 0.3 * np.sin(2 * np.pi * frequency_hz * time_axis)
pcm_signal = np.int16(signal * 32767)

output_path = Path("speech_pipeline/test.wav")
with wave.open(str(output_path), "wb") as wav_file:
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(sample_rate)
    wav_file.writeframes(pcm_signal.tobytes())

result = run_pipeline(
    audio_path=str(output_path),
    patient_id="smoke_patient",
    session_id="smoke_session",
)

print(result.keys())
assert result["features"]
assert result["taxonomy"]
assert result["report"]
```
