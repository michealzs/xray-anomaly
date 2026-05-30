import json
from pathlib import Path

from xray_anomaly.cli import main
from xray_anomaly.inference import AnomalyDetector, predict


def _a_test_image(dataset) -> Path:
    return next(Path(dataset / "test").rglob("*.png"))


def test_detector_predict_returns_float(trained_run, dataset):
    out, _ = trained_run
    ckpt = out / "model" / "model_checkpoint.pt"
    detector = AnomalyDetector(ckpt)
    score = detector.predict(_a_test_image(dataset))
    assert isinstance(score, float)
    assert score >= 0.0


def test_detector_threshold_label(trained_run, dataset):
    out, _ = trained_run
    ckpt = out / "model" / "model_checkpoint.pt"
    detector = AnomalyDetector(ckpt, threshold=0.0)
    # With a zero threshold every (non-negative) score is flagged anomalous.
    assert detector.is_anomalous(_a_test_image(dataset)) is True
    result = detector.score(_a_test_image(dataset))
    assert result["predicted_label"] == 1


def test_predict_convenience_matches_detector(trained_run, dataset):
    out, _ = trained_run
    ckpt = out / "model" / "model_checkpoint.pt"
    img = _a_test_image(dataset)
    assert predict(img, ckpt) == AnomalyDetector(ckpt).predict(img)


def test_cli_predict(capsys, trained_run, dataset):
    out, _ = trained_run
    ckpt = out / "model" / "model_checkpoint.pt"
    rc = main(["predict", str(_a_test_image(dataset)), "--checkpoint", str(ckpt)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "anomaly_score" in payload


def test_cli_synth(tmp_path, capsys):
    rc = main(
        [
            "synth",
            "--out",
            str(tmp_path / "ds"),
            "--n-train",
            "4",
            "--n-test-normal",
            "2",
            "--n-test-anomalous",
            "2",
            "--image-size",
            "32",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert (tmp_path / "ds" / "labels.csv").exists()
