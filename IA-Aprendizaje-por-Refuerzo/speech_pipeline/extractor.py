from __future__ import annotations

import librosa
import numpy as np

try:
    import parselmouth
    from parselmouth import praat
except ImportError:  # pragma: no cover
    parselmouth = None
    praat = None


def _finite_mean(values: np.ndarray) -> float:
    """Return the mean of finite values or NaN when no finite values exist."""
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return float("nan")
    return float(np.mean(finite_values))


def _finite_std(values: np.ndarray) -> float:
    """Return the standard deviation of finite values or NaN when unavailable."""
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return float("nan")
    return float(np.std(finite_values))


def _extract_praat_features(audio_path: str) -> dict:
    """Extract HNR, jitter, and shimmer with Praat via Parselmouth."""
    praat_features = {
        "hnr_db": float("nan"),
        "jitter_pct": float("nan"),
        "shimmer_pct": float("nan"),
    }

    if parselmouth is None or praat is None:
        return praat_features

    try:
        sound = parselmouth.Sound(audio_path)
        harmonicity = praat.call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        point_process = praat.call(sound, "To PointProcess (periodic, cc)", 75, 500)

        praat_features["hnr_db"] = float(praat.call(harmonicity, "Get mean", 0, 0))
        praat_features["jitter_pct"] = float(
            praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100.0
        )
        praat_features["shimmer_pct"] = float(
            praat.call(
                [sound, point_process],
                "Get shimmer (local)",
                0,
                0,
                0.0001,
                0.02,
                1.3,
                1.6,
            )
            * 100.0
        )
    except Exception:
        return praat_features

    return praat_features


def extract_features(audio_path: str) -> dict:
    """Extract clinical speech features from an audio file."""
    y, sr = librosa.load(audio_path, sr=None, mono=True)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    f0, _, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    tempo_values = librosa.feature.tempo(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)[0]

    max_rms = float(np.max(rms)) if rms.size else 0.0
    silence_threshold = max_rms * 0.1
    pause_ratio = float(np.mean(rms < silence_threshold)) if rms.size else float("nan")

    features = {
        "pitch_hz_mean": _finite_mean(f0),
        "pitch_hz_std": _finite_std(f0),
        "tempo_bpm": float(tempo_values[0]) if tempo_values.size else float("nan"),
        "pause_ratio": pause_ratio,
        "energy_mean": _finite_mean(rms),
        "energy_var": float(np.var(rms)) if rms.size else float("nan"),
    }

    for index in range(4):
        features[f"mfcc_{index + 1}"] = float(np.mean(mfcc[index])) if mfcc.shape[1] else float("nan")

    features.update(_extract_praat_features(audio_path))
    return features
