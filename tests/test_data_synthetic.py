from pathlib import Path

from xray_anomaly.data import load_labels, read_manifest, scan_dataset, split_rows


def test_generated_dataset_layout(dataset):
    assert (dataset / "train").is_dir()
    assert (dataset / "test").is_dir()
    assert (dataset / "labels.csv").exists()
    assert list(Path(dataset).rglob("*.png"))


def test_labels_cover_both_classes(dataset):
    labels = load_labels(dataset)
    values = set(labels.values())
    assert values == {0, 1}


def test_scan_dataset_records_and_labels(dataset):
    records, corrupted = scan_dataset(dataset)
    assert corrupted == []
    assert len(records) == 12 + 6 + 6
    # All training images are normal.
    assert all(r.label == 0 for r in records if r.split == "train")
    # Test set has anomalies.
    assert any(r.label == 1 for r in records if r.split == "test")


def test_manifest_roundtrip(trained_run):
    out, _ = trained_run
    rows = read_manifest(out / "manifest.csv")
    assert rows
    assert isinstance(rows[0]["image_mean"], float)
    assert isinstance(rows[0]["label"], int)
    assert split_rows(rows, "train")
    assert split_rows(rows, "test")
