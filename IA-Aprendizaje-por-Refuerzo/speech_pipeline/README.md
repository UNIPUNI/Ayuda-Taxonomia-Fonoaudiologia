# Clinical Speech Analysis Pipeline

This package provides a lightweight clinical speech workflow with:

- acoustic feature extraction in `extractor.py`
- heuristic taxonomy and HDBSCAN clustering in `taxonomizador.py`
- reinforcement-style feature weighting in `rl_feedback.py`
- Claude-based reporting with fallback behavior in `informe.py`
- end-to-end orchestration in `pipeline.py`

## Installation

```bash
pip install -r requirements.txt
```

Set `ANTHROPIC_API_KEY` to enable Claude report generation. Without it, the report module returns a deterministic local fallback report.

## Usage

```python
from speech_pipeline.pipeline import run_pipeline

result = run_pipeline(
    audio_path="test.wav",
    patient_id="P001",
    session_id="S001",
    feedback_score=4.0,
)

print(result["saved_path"])
print(result["taxonomy"])
```

Pipeline outputs are written to `outputs/`.

## Running the web interface

Start the backend from the repository root:

```bash
bash run.sh
```

On Windows:

```bat
run.bat
```

Open `frontend/index.html` in your browser after the backend is running on `http://localhost:8000`.

Set `ANTHROPIC_API_KEY` as an environment variable to enable Claude-generated reports. Without it, the application uses the deterministic local fallback report.

## Smoke Test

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

audio_path = Path("test.wav")
with wave.open(str(audio_path), "wb") as wav_file:
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(sample_rate)
    wav_file.writeframes(pcm_signal.tobytes())

result = run_pipeline(
    audio_path=str(audio_path),
    patient_id="smoke_patient",
    session_id="smoke_session",
)

print(sorted(result.keys()))
assert result["features"]
assert result["taxonomy"]
assert result["report"]
```
