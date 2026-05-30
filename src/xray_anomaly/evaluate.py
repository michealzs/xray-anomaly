"""Stage 3 — evaluation and threshold selection.

Anomaly scores are the raw per-image reconstruction errors (mean squared error
between the input and its reconstruction). ROC/AUC are invariant to the scale of
the score, and the operating threshold is selected from the actual score
distribution via Youden's J statistic rather than a hard-coded constant.

True labels come from the manifest (populated from the dataset's ``labels.csv``)
— they are never inferred from file paths.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from .data import XRayDataset, read_manifest, split_rows
from .model import load_checkpoint, reconstruction_error, resolve_device


def _score_images(model, rows: list[dict], image_size: int, device: torch.device, batch_size: int = 32):
    from torch.utils.data import DataLoader

    loader = DataLoader(XRayDataset(rows, image_size=image_size), batch_size=batch_size, shuffle=False)
    scores: list[float] = []
    paths: list[str] = []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_paths in loader:
            errs = reconstruction_error(model, batch_x.to(device))
            scores.extend(errs.cpu().tolist())
            paths.extend(batch_paths)
    return paths, scores


def _optimal_threshold(labels: list[int], scores: list[float]) -> float:
    fpr, tpr, thresholds = roc_curve(labels, scores)
    youden = tpr - fpr
    return float(thresholds[int(np.argmax(youden))])


def _threshold_sweep(labels: list[int], scores: list[float], n: int = 9) -> list[dict]:
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi <= lo:
        hi = lo + 1e-6
    sweep = []
    for t in np.linspace(lo, hi, n):
        preds = [1 if s >= t else 0 for s in scores]
        sweep.append(
            {
                "threshold": float(t),
                "accuracy": float(accuracy_score(labels, preds)),
                "precision": float(precision_score(labels, preds, zero_division=0)),
                "recall": float(recall_score(labels, preds, zero_division=0)),
                "f1": float(f1_score(labels, preds, zero_division=0)),
            }
        )
    return sweep


def _plot_roc(labels: list[int], scores: list[float], auc_value: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {auc_value:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Anomaly Detection")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(path, dpi=150)
    plt.close()


def run_evaluate(output_dir: str | Path) -> dict:
    """Score the test split, select a threshold and write all evaluation artifacts."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.csv"
    ckpt_path = output_dir / "model" / "model_checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found. Run train first.")

    device = resolve_device()
    model = load_checkpoint(ckpt_path, device)

    rows = read_manifest(manifest_path)
    test_rows = split_rows(rows, "test")
    if not test_rows:
        raise ValueError("Manifest contains no test images.")
    label_by_path = {r["image_path"]: r["label"] for r in test_rows}

    paths, scores = _score_images(model, test_rows, model.image_size, device)
    labels = [label_by_path[p] for p in paths]

    if len(set(labels)) < 2:
        raise ValueError(
            "Test set must contain both normal (0) and anomalous (1) labels to evaluate. "
            "Check labels.csv in the dataset."
        )

    threshold = _optimal_threshold(labels, scores)
    preds = [1 if s >= threshold else 0 for s in scores]

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = float(auc(fpr, tpr))
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "auc_roc": roc_auc,
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }

    with open(output_dir / "test_predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "anomaly_score", "predicted_label", "true_label"]
        )
        writer.writeheader()
        for p, s, pred in zip(paths, scores, preds):
            writer.writerow(
                {
                    "image_path": p,
                    "anomaly_score": s,
                    "predicted_label": pred,
                    "true_label": label_by_path[p],
                }
            )

    (output_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    _plot_roc(labels, scores, roc_auc, output_dir / "roc_curve.png")
    (output_dir / "threshold_analysis.json").write_text(
        json.dumps(
            {
                "selected_threshold": threshold,
                "selection_method": "Youden's J statistic (maximizes TPR - FPR)",
                "threshold_sensitivity": _threshold_sweep(labels, scores),
            },
            indent=2,
        )
    )
    return metrics
