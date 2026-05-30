"""Generate a synthetic chest-X-ray-like dataset.

The real CheXpert images cannot be redistributed, so this module produces a
small, deterministic stand-in dataset that has the same structure the pipeline
expects: a ``train/`` split of "normal" images and a ``test/`` split mixing
normal images with visibly anomalous ones (bright artificial lesions). The
autoencoder can genuinely learn to reconstruct the normal images and flag the
anomalous ones, so the full pipeline runs end to end on real pixels.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .model import IMAGE_SIZE


def _normal_xray(rng: np.random.Generator, size: int) -> np.ndarray:
    """A smooth, roughly bilaterally-symmetric thorax-like grayscale field."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size / 2.0, size / 2.0
    # Two lung-field lobes as darker (air-filled) regions on a brighter body.
    body = 150.0 * np.exp(-(((xx - cx) / (0.55 * size)) ** 2 + ((yy - cy) / (0.6 * size)) ** 2))
    lobe_offset = 0.22 * size
    lung_l = 90.0 * np.exp(-(((xx - (cx - lobe_offset)) / (0.16 * size)) ** 2 + ((yy - cy) / (0.28 * size)) ** 2))
    lung_r = 90.0 * np.exp(-(((xx - (cx + lobe_offset)) / (0.16 * size)) ** 2 + ((yy - cy) / (0.28 * size)) ** 2))
    img = 60.0 + body - lung_l - lung_r
    img += rng.normal(0.0, 4.0, size=(size, size))
    return img


def _anomalous_xray(rng: np.random.Generator, size: int) -> np.ndarray:
    """A normal field corrupted with a bright, dense focal opacity (lesion)."""
    img = _normal_xray(rng, size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    n_lesions = int(rng.integers(1, 4))
    for _ in range(n_lesions):
        lx = rng.uniform(0.25 * size, 0.75 * size)
        ly = rng.uniform(0.25 * size, 0.75 * size)
        radius = rng.uniform(0.05 * size, 0.12 * size)
        intensity = rng.uniform(120.0, 200.0)
        img += intensity * np.exp(-(((xx - lx) / radius) ** 2 + ((yy - ly) / radius) ** 2))
    return img


def _save(arr: np.ndarray, path: Path) -> None:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path)


def generate_dataset(
    out_dir: str | Path,
    *,
    n_train: int = 40,
    n_test_normal: int = 12,
    n_test_anomalous: int = 8,
    image_size: int = IMAGE_SIZE,
    seed: int = 0,
) -> Path:
    """Write a synthetic dataset under ``out_dir`` and return its path.

    Layout::

        out_dir/
          train/patient_xxx/img_xxx.png   (all normal, label 0)
          test/patient_xxx/img_xxx.png    (normal + anomalous)
          labels.csv                      (relative_path,label) for every image
    """
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)
    label_rows: list[tuple[str, int]] = []

    def emit(split: str, idx: int, arr: np.ndarray, label: int) -> None:
        view = "PA" if idx % 2 == 0 else "AP"
        rel = Path(split) / f"patient_{idx:03d}" / f"img_{idx:03d}_{view}.png"
        _save(arr, out_dir / rel)
        label_rows.append((str(rel), label))

    counter = 0
    for _ in range(n_train):
        emit("train", counter, _normal_xray(rng, image_size), 0)
        counter += 1

    test_specs = [(False, n_test_normal), (True, n_test_anomalous)]
    test_items: list[bool] = []
    for is_anom, count in test_specs:
        test_items.extend([is_anom] * count)
    # Deterministic shuffle so normal/anomalous are interleaved.
    rng.shuffle(test_items)
    for is_anom in test_items:
        arr = _anomalous_xray(rng, image_size) if is_anom else _normal_xray(rng, image_size)
        emit("test", counter, arr, int(is_anom))
        counter += 1

    with open(out_dir / "labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(label_rows)

    return out_dir
