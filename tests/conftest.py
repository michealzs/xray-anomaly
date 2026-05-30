"""Shared fixtures. A small dataset is generated once and the full pipeline is
run at a reduced image size so the suite stays fast on CPU."""
from __future__ import annotations

import pytest

from xray_anomaly.evaluate import run_evaluate
from xray_anomaly.export import run_export
from xray_anomaly.preprocess import run_preprocess
from xray_anomaly.synthetic import generate_dataset
from xray_anomaly.train import run_train

IMAGE_SIZE = 32


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    generate_dataset(
        root,
        n_train=12,
        n_test_normal=6,
        n_test_anomalous=6,
        image_size=IMAGE_SIZE,
        seed=1,
    )
    return root


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory, dataset):
    out = tmp_path_factory.mktemp("run")
    run_preprocess(dataset, out)
    run_train(out, epochs=3, image_size=IMAGE_SIZE, seed=1)
    metrics = run_evaluate(out)
    run_export(out)
    return out, metrics
