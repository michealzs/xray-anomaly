"""Chest X-ray anomaly detection — an unsupervised autoencoder pipeline.

Public API::

    from xray_anomaly import AnomalyDetector, run_pipeline
"""
from __future__ import annotations

from .evaluate import run_evaluate
from .export import run_export
from .inference import AnomalyDetector, predict
from .model import Autoencoder, load_checkpoint, save_checkpoint
from .pipeline import run_pipeline
from .preprocess import run_preprocess
from .synthetic import generate_dataset
from .train import run_train

__version__ = "0.1.0"

__all__ = [
    "AnomalyDetector",
    "Autoencoder",
    "generate_dataset",
    "load_checkpoint",
    "predict",
    "run_evaluate",
    "run_export",
    "run_pipeline",
    "run_preprocess",
    "run_train",
    "save_checkpoint",
]
