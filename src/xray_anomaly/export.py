"""Stage 4 — build a self-contained deployment bundle.

Rather than emit hand-written inference code as a string (which drifts from the
real model), this copies the actual :mod:`xray_anomaly.model` and
:mod:`xray_anomaly.inference` sources into a flat bundle, rewriting the package
relative imports so the bundle is importable on its own.
"""
from __future__ import annotations

import json
import zipfile
from importlib import resources
from pathlib import Path

DEPLOY_README = """# Chest X-Ray Anomaly Detection — Deployment Bundle

A trained convolutional autoencoder that flags anomalous chest X-rays by
reconstruction error. Higher score = more anomalous.

## Contents

- `model.py` — model architecture and image preprocessing
- `inference.py` — `AnomalyDetector` and `predict()`
- `model_checkpoint.pt` — trained weights
- `feature_config.json` — architecture configuration
- `evaluation_metrics.json` — test-set performance
- `threshold_analysis.json` — selected operating threshold

## Requirements

Python 3.11+, `torch`, `numpy`, `pillow`.

## Usage

```python
from inference import AnomalyDetector

detector = AnomalyDetector("model_checkpoint.pt", threshold={threshold})
print(detector.predict("chest_xray.png"))      # raw anomaly score
print(detector.is_anomalous("chest_xray.png")) # bool, using the threshold
```

```bash
python inference.py chest_xray.png
```

## Limitations

Trained on frontal-view chest radiographs. Not for clinical diagnosis without
independent validation.
"""

_STANDALONE_CLI = '''

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python inference.py <checkpoint.pt> <image.png>")
        print("   or: python inference.py <image.png>   (uses ./model_checkpoint.pt)")
        sys.exit(1)
    if len(sys.argv) == 2:
        ckpt, image = "model_checkpoint.pt", sys.argv[1]
    else:
        ckpt, image = sys.argv[1], sys.argv[2]
    print(f"Anomaly score: {predict(image, ckpt):.6f}")
'''


def _read_source(module_name: str) -> str:
    return resources.files("xray_anomaly").joinpath(module_name).read_text()


def _standalone_module(module_name: str, *, append: str = "") -> str:
    """Read a package module and flatten its relative imports for the bundle."""
    src = _read_source(module_name)
    src = src.replace("from .model import", "from model import")
    return src + append


def _load_threshold(output_dir: Path) -> float:
    path = output_dir / "threshold_analysis.json"
    if path.exists():
        return float(json.loads(path.read_text()).get("selected_threshold", 0.0))
    return 0.0


def run_export(output_dir: str | Path) -> dict:
    """Assemble ``deploy/`` and the zipped bundle; write the final report."""
    output_dir = Path(output_dir)
    deploy = output_dir / "deploy"
    deploy.mkdir(parents=True, exist_ok=True)
    threshold = _load_threshold(output_dir)

    model_src = _standalone_module("model.py")
    inference_src = _standalone_module("inference.py", append=_STANDALONE_CLI)
    (deploy / "model.py").write_text(model_src)
    (deploy / "inference.py").write_text(inference_src)
    (deploy / "README.md").write_text(DEPLOY_README.replace("{threshold}", f"{threshold:.6f}"))

    bundle_path = deploy / "model_bundle.zip"
    extras = [
        output_dir / "model" / "model_checkpoint.pt",
        output_dir / "model" / "feature_config.json",
        output_dir / "evaluation_metrics.json",
        output_dir / "threshold_analysis.json",
    ]
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.py", model_src)
        zf.writestr("inference.py", inference_src)
        zf.writestr("README.md", DEPLOY_README.replace("{threshold}", f"{threshold:.6f}"))
        for path in extras:
            if path.exists():
                zf.write(path, path.name)

    _write_final_report(output_dir, threshold)
    return {"bundle": str(bundle_path), "threshold": threshold}


def _write_final_report(output_dir: Path, threshold: float) -> None:
    def _load(name: str) -> dict:
        path = output_dir / name
        return json.loads(path.read_text()) if path.exists() else {}

    config = _load("model/feature_config.json")
    metrics = _load("evaluation_metrics.json")
    train_metrics = _load("training_metrics.json")
    stats = _load("intensity_stats.json")

    report = {
        "dataset_stats": {
            "total_images": stats.get("image_count", 0),
            "train_images": stats.get("split_counts", {}).get("train", 0),
            "test_images": stats.get("split_counts", {}).get("test", 0),
            "image_format": "PNG, grayscale",
        },
        "model_architecture": {
            **config,
            "loss_function": "MSE",
            "optimizer": "Adam",
            "epochs": train_metrics.get("epochs"),
            "final_loss": train_metrics.get("final_loss"),
        },
        "evaluation_metrics": metrics,
        "deployment": {
            "requirements": ["Python 3.11+", "torch", "numpy", "pillow"],
            "usage": "from inference import AnomalyDetector; AnomalyDetector('model_checkpoint.pt').predict('image.png')",
            "selected_threshold": threshold,
            "bundle_contents": ["model.py", "inference.py", "model_checkpoint.pt", "feature_config.json"],
        },
        "pipeline_summary": (
            "Four-stage pipeline: (1) preprocessing and exploration, (2) unsupervised "
            "autoencoder training, (3) evaluation and threshold selection, (4) deployment bundle."
        ),
    }
    (output_dir / "final_report.json").write_text(json.dumps(report, indent=2))
