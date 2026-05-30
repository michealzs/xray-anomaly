"""Dataset discovery, manifest building and the torch ``Dataset`` wrapper."""
from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from .model import IMAGE_SIZE, load_image_array

SPLITS = ("train", "test")
MANIFEST_COLUMNS = [
    "image_path",
    "split",
    "patient_id",
    "view_position",
    "label",
    "image_mean",
    "image_std",
    "image_min",
    "image_max",
]


@dataclass
class ImageRecord:
    image_path: str
    split: str
    patient_id: str
    view_position: str
    label: int
    image_mean: float
    image_std: float
    image_min: float
    image_max: float


def load_labels(data_root: Path) -> dict[str, int]:
    """Load an optional ``labels.csv`` (``filename,label``) from the dataset root.

    The synthetic generator writes this file. Real datasets can ship their own.
    Keys are matched against both the file name and the relative path so either
    form works.
    """
    labels_path = data_root / "labels.csv"
    if not labels_path.exists():
        return {}
    labels: dict[str, int] = {}
    with open(labels_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("filename") or row.get("image_path")
            if name is None:
                continue
            labels[name] = int(row["label"])
            labels[Path(name).name] = int(row["label"])
    return labels


def _view_position(name: str) -> str:
    return "PA" if "PA" in name else "AP"


def scan_dataset(data_root: Path, image_size: int = IMAGE_SIZE) -> tuple[list[ImageRecord], list[str]]:
    """Walk ``train/`` and ``test/`` collecting per-image statistics.

    Returns the valid records and a list of paths that could not be opened.
    """
    data_root = Path(data_root)
    labels = load_labels(data_root)
    records: list[ImageRecord] = []
    corrupted: list[str] = []

    for split in SPLITS:
        split_dir = data_root / split
        if not split_dir.exists():
            continue
        for png_path in sorted(split_dir.rglob("*.png")):
            try:
                arr = np.asarray(Image.open(png_path).convert("L"), dtype=np.float32)
            except (UnidentifiedImageError, OSError):
                corrupted.append(str(png_path))
                continue
            rel = png_path.relative_to(data_root)
            label = labels.get(str(rel), labels.get(png_path.name, 0))
            records.append(
                ImageRecord(
                    image_path=str(png_path.resolve()),
                    split=split,
                    patient_id=png_path.parent.name,
                    view_position=_view_position(png_path.name),
                    label=int(label),
                    image_mean=float(arr.mean()),
                    image_std=float(arr.std()),
                    image_min=float(arr.min()),
                    image_max=float(arr.max()),
                )
            )
    return records, corrupted


def write_manifest(records: list[ImageRecord], manifest_path: Path) -> None:
    """Write the manifest CSV with the canonical column order."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))


def read_manifest(manifest_path: Path) -> list[dict]:
    """Read a manifest CSV into a list of dict rows with typed numeric fields."""
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["label"] = int(row["label"])
        for key in ("image_mean", "image_std", "image_min", "image_max"):
            if row.get(key) not in (None, ""):
                row[key] = float(row[key])
    return rows


class XRayDataset(Dataset):
    """Yields ``(tensor, image_path)`` pairs for a list of manifest rows."""

    def __init__(self, rows: list[dict], image_size: int = IMAGE_SIZE) -> None:
        self.rows = rows
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        path = self.rows[idx]["image_path"]
        arr = load_image_array(path, self.image_size)
        return torch.from_numpy(arr), path


def split_rows(rows: list[dict], split: str) -> list[dict]:
    return [r for r in rows if r["split"] == split]
