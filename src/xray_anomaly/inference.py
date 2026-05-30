"""Inference API for chest X-ray anomaly detection.

Wraps a trained checkpoint behind a small, dependency-light interface. This is
the module that ships inside the deployment bundle, so it intentionally only
relies on :mod:`xray_anomaly.model`.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .model import Autoencoder, image_to_tensor, load_checkpoint, reconstruction_error, resolve_device


class AnomalyDetector:
    """Load a trained model once and score many images.

    Parameters
    ----------
    checkpoint_path:
        Path to a ``model_checkpoint.pt`` produced by training.
    threshold:
        Optional decision threshold. When set, :meth:`is_anomalous` and the
        ``label`` field of :meth:`score` use it.
    """

    def __init__(self, checkpoint_path: str | Path, threshold: float | None = None) -> None:
        self.device = resolve_device()
        self.model: Autoencoder = load_checkpoint(checkpoint_path, self.device)
        self.threshold = threshold

    def predict(self, image_path: str | Path) -> float:
        """Return the raw anomaly score (reconstruction error) for one image."""
        x = image_to_tensor(image_path, self.model.image_size).to(self.device)
        with torch.no_grad():
            return float(reconstruction_error(self.model, x)[0].item())

    def is_anomalous(self, image_path: str | Path) -> bool:
        if self.threshold is None:
            raise ValueError("No threshold set on this detector.")
        return self.predict(image_path) >= self.threshold

    def score(self, image_path: str | Path) -> dict:
        s = self.predict(image_path)
        out = {"image_path": str(image_path), "anomaly_score": s}
        if self.threshold is not None:
            out["predicted_label"] = int(s >= self.threshold)
        return out


def predict(image_path: str | Path, checkpoint_path: str | Path) -> float:
    """One-shot convenience wrapper around :class:`AnomalyDetector`."""
    return AnomalyDetector(checkpoint_path).predict(image_path)
