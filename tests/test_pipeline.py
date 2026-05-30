import json
import zipfile

import numpy as np


def test_preprocess_outputs(trained_run):
    out, _ = trained_run
    assert (out / "manifest.csv").exists()
    assert (out / "intensity_stats.json").exists()
    assert (out / "analysis" / "histograms.png").exists()


def test_train_outputs(trained_run):
    out, _ = trained_run
    assert (out / "model" / "model_checkpoint.pt").exists()
    config = json.loads((out / "model" / "feature_config.json").read_text())
    assert config["model_type"] == "convolutional_autoencoder"
    embeddings = np.load(out / "train_embeddings.npy")
    assert embeddings.shape[0] == 12
    losses = json.loads((out / "training_metrics.json").read_text())["loss_history"]
    assert len(losses) == 3


def test_evaluate_outputs_and_metrics(trained_run):
    out, metrics = trained_run
    for key in ("accuracy", "precision", "recall", "f1", "auc_roc"):
        assert 0.0 <= metrics[key] <= 1.0
    assert (out / "test_predictions.csv").exists()
    assert (out / "roc_curve.png").exists()
    analysis = json.loads((out / "threshold_analysis.json").read_text())
    assert "selected_threshold" in analysis
    assert analysis["threshold_sensitivity"]


def test_anomalies_score_higher_than_normals(trained_run):
    """The autoencoder should, on average, score injected lesions above normals."""
    import csv

    out, _ = trained_run
    with open(out / "test_predictions.csv") as f:
        rows = list(csv.DictReader(f))
    normal = [float(r["anomaly_score"]) for r in rows if r["true_label"] == "0"]
    anom = [float(r["anomaly_score"]) for r in rows if r["true_label"] == "1"]
    assert np.mean(anom) > np.mean(normal)


def test_export_bundle_is_self_contained(trained_run):
    out, _ = trained_run
    bundle = out / "deploy" / "model_bundle.zip"
    assert bundle.exists()
    with zipfile.ZipFile(bundle) as zf:
        names = set(zf.namelist())
    assert {"model.py", "inference.py", "model_checkpoint.pt"} <= names
    assert (out / "final_report.json").exists()


def test_bundle_inference_has_no_relative_imports(trained_run):
    out, _ = trained_run
    with zipfile.ZipFile(out / "deploy" / "model_bundle.zip") as zf:
        src = zf.read("inference.py").decode()
    assert "from .model import" not in src
    assert "from model import" in src
