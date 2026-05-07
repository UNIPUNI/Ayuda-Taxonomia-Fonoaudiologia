from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class FeatureWeightAgent:
    """A small reinforcement-style agent that reweights session features."""

    def __init__(self, feature_names: list, lr: float = 0.05):
        if not feature_names:
            raise ValueError("feature_names must not be empty.")

        self.feature_names = list(feature_names)
        self.lr = float(lr)
        self.weights = np.full(len(self.feature_names), 1.0 / len(self.feature_names), dtype=float)

    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        """Convert input features into a finite one-dimensional array."""
        feature_array = np.asarray(features, dtype=float).reshape(-1)
        if feature_array.size != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {feature_array.size}."
            )
        return np.nan_to_num(feature_array, nan=0.0, posinf=0.0, neginf=0.0)

    def score_session(self, features: np.ndarray) -> float:
        """Compute a weighted dot-product session score."""
        feature_array = self._prepare_features(features)
        return float(np.dot(self.weights, feature_array))

    def update(self, features: np.ndarray, reward: float):
        """Update weights using a simple REINFORCE-style positive reward signal."""
        feature_array = self._prepare_features(features)
        scaled_reward = float(np.clip((reward - 1.0) / 4.0, 0.0, 1.0))

        feature_signal = np.abs(feature_array)
        total_signal = float(np.sum(feature_signal))
        if total_signal == 0.0:
            return

        feature_signal = feature_signal / total_signal
        self.weights = self.weights + (self.lr * scaled_reward * feature_signal)
        self.weights = np.clip(self.weights, 0.0, None)

        total_weight = float(np.sum(self.weights))
        if total_weight == 0.0:
            self.weights = np.full(len(self.feature_names), 1.0 / len(self.feature_names), dtype=float)
        else:
            self.weights = self.weights / total_weight

    def top_features(self, n: int = 3) -> list:
        """Return the top-N features ranked by current weight."""
        limit = max(0, min(int(n), len(self.feature_names)))
        ranked_indices = np.argsort(self.weights)[::-1][:limit]
        return [(self.feature_names[index], float(self.weights[index])) for index in ranked_indices]

    def save_weights(self, path: str):
        """Persist learned feature weights to JSON."""
        payload = {
            "feature_names": self.feature_names,
            "weights": self.weights.tolist(),
            "lr": self.lr,
        }
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_weights(self, path: str):
        """Load feature weights from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        feature_names = payload.get("feature_names", self.feature_names)
        weights = np.asarray(payload.get("weights", []), dtype=float)

        if len(feature_names) != weights.size:
            raise ValueError("Loaded feature_names and weights lengths do not match.")

        self.feature_names = list(feature_names)
        self.lr = float(payload.get("lr", self.lr))
        self.weights = np.clip(weights, 0.0, None)

        total_weight = float(np.sum(self.weights))
        if total_weight == 0.0:
            self.weights = np.full(len(self.feature_names), 1.0 / len(self.feature_names), dtype=float)
        else:
            self.weights = self.weights / total_weight
