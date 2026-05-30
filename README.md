# xray-anomaly

Unsupervised anomaly detection for chest X-ray images. A convolutional
autoencoder learns to reconstruct normal radiographs; images it reconstructs
poorly are flagged as anomalous by their reconstruction error.

The package covers the full lifecycle as composable stages and a single CLI:

1. **preprocess** — scan a dataset, build a manifest, compute intensity stats and histograms
2. **train** — fit the autoencoder on the normal training split
3. **evaluate** — score the test split, pick an operating threshold (Youden's J), report accuracy / precision / recall / F1 / AUC-ROC and a ROC curve
4. **export** — assemble a standalone deployment bundle with a portable `inference.py`

## Install

```bash
pip install -e .          # add ".[dev]" for tests + linting
```

This installs the `xray-anomaly` command.

## Quick start

No real dataset needed — the package can synthesize a structurally faithful
stand-in (the CheXpert images it was modelled on cannot be redistributed):

```bash
xray-anomaly synth --out data/demo
xray-anomaly run   --data-root data/demo --output-dir runs/demo --epochs 10
```

`run` executes all four stages and writes everything under `runs/demo/`.
Score a new image with the trained model:

```bash
xray-anomaly predict path/to/xray.png --checkpoint runs/demo/model/model_checkpoint.pt
```

### Stage by stage

```bash
xray-anomaly preprocess --data-root data/demo --output-dir runs/demo
xray-anomaly train      --output-dir runs/demo --epochs 10
xray-anomaly evaluate   --output-dir runs/demo
xray-anomaly export     --output-dir runs/demo
```

## Library use

```python
from xray_anomaly import run_pipeline, AnomalyDetector

run_pipeline("data/demo", "runs/demo", epochs=10)

detector = AnomalyDetector("runs/demo/model/model_checkpoint.pt", threshold=0.01)
detector.predict("xray.png")        # raw reconstruction-error score
detector.is_anomalous("xray.png")   # bool, using the threshold
```

## Bring your own data

Point `--data-root` at any directory shaped like:

```
data_root/
  train/<patient>/<image>.png   # normal images only
  test/<patient>/<image>.png    # mixed normal + anomalous
  labels.csv                    # filename,label  (1 = anomalous, 0 = normal)
```

Test-set labels come from `labels.csv` and are used for evaluation; they are
never inferred from file paths.

## Outputs

Written under the chosen `--output-dir`:

| File | Stage | Contents |
| --- | --- | --- |
| `manifest.csv` | preprocess | per-image inventory + statistics + labels |
| `intensity_stats.json`, `analysis/histograms.png` | preprocess | dataset intensity distributions |
| `model/model_checkpoint.pt`, `model/feature_config.json` | train | weights + architecture |
| `train_embeddings.npy`, `training_metrics.json` | train | latent embeddings + loss curve |
| `test_predictions.csv`, `evaluation_metrics.json` | evaluate | per-image scores + metrics |
| `roc_curve.png`, `threshold_analysis.json` | evaluate | ROC curve + threshold sweep |
| `deploy/` (`inference.py`, `model.py`, `model_bundle.zip`, `README.md`) | export | standalone deployment bundle |
| `final_report.json` | export | full pipeline summary |

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

CC BY 4.0.
