"""Stage 1 — data preprocessing and exploration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import ImageRecord, scan_dataset, write_manifest


def _write_intensity_stats(records: list[ImageRecord], path: Path) -> dict:
    means = [r.image_mean for r in records]
    mins = [r.image_min for r in records]
    maxs = [r.image_max for r in records]
    stats = {
        "mean_intensity": float(np.mean(means)) if means else 0.0,
        "std_intensity": float(np.std(means)) if means else 0.0,
        "min_intensity": float(np.min(mins)) if mins else 0.0,
        "max_intensity": float(np.max(maxs)) if maxs else 0.0,
        "image_count": len(records),
        "split_counts": {
            "train": sum(1 for r in records if r.split == "train"),
            "test": sum(1 for r in records if r.split == "test"),
        },
    }
    path.write_text(json.dumps(stats, indent=2))
    return stats


def _plot_histograms(records: list[ImageRecord], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_means = [r.image_mean for r in records if r.split == "train"]
    test_means = [r.image_mean for r in records if r.split == "test"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if train_means:
        axes[0].hist(train_means, bins=30, alpha=0.7, edgecolor="black")
        axes[0].set_title("Training Set Intensity Distribution")
        axes[0].set_xlabel("Mean Intensity")
        axes[0].set_ylabel("Count")
    if test_means:
        axes[1].hist(test_means, bins=30, alpha=0.7, edgecolor="black", color="orange")
        axes[1].set_title("Test Set Intensity Distribution")
        axes[1].set_xlabel("Mean Intensity")
        axes[1].set_ylabel("Count")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def run_preprocess(data_root: str | Path, output_dir: str | Path) -> dict:
    """Scan the dataset, write the manifest, intensity stats and histograms.

    Returns a small summary dict.
    """
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    (output_dir / "analysis").mkdir(parents=True, exist_ok=True)

    records, corrupted = scan_dataset(data_root)
    if not records:
        raise FileNotFoundError(
            f"No PNG images found under {data_root}/train or {data_root}/test. "
            "Generate a dataset first (xray-anomaly synth)."
        )

    write_manifest(records, output_dir / "manifest.csv")
    stats = _write_intensity_stats(records, output_dir / "intensity_stats.json")
    _plot_histograms(records, output_dir / "analysis" / "histograms.png")

    return {
        "images": len(records),
        "corrupted": corrupted,
        "train": stats["split_counts"]["train"],
        "test": stats["split_counts"]["test"],
    }
