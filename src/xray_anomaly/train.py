"""Stage 2 — unsupervised anomaly-detection model training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import XRayDataset, read_manifest, split_rows
from .model import (
    DEFAULT_LATENT_DIM,
    IMAGE_SIZE,
    Autoencoder,
    resolve_device,
    save_checkpoint,
)


def _make_loader(rows: list[dict], image_size: int, batch_size: int) -> DataLoader:
    dataset = XRayDataset(rows, image_size=image_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)


def _train_loop(
    model: Autoencoder,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses: list[float] = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_x, _ in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            reconstructed, _ = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / max(len(loader), 1)
        losses.append(avg)
        print(f"Epoch {epoch + 1}/{epochs}  loss={avg:.6f}")
    return losses


def _extract_embeddings(model: Autoencoder, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            _, latent = model(batch_x.to(device))
            chunks.append(latent.cpu().numpy())
    if not chunks:
        return np.empty((0, model.latent_dim), dtype=np.float32)
    return np.vstack(chunks)


def run_train(
    output_dir: str | Path,
    *,
    epochs: int = 10,
    latent_dim: int = DEFAULT_LATENT_DIM,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict:
    """Train the autoencoder on the train split and persist all artifacts."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found. Run preprocess first.")

    torch.manual_seed(seed)
    rows = read_manifest(manifest_path)
    train_rows = split_rows(rows, "train")
    if not train_rows:
        raise ValueError("Manifest contains no training images.")

    device = resolve_device()
    loader = _make_loader(train_rows, image_size, batch_size)
    model = Autoencoder(latent_dim=latent_dim, image_size=image_size).to(device)

    print(f"Training on {len(train_rows)} images ({len(loader)} batches) on {device}...")
    losses = _train_loop(model, loader, device, epochs, lr)

    embeddings = _extract_embeddings(model, loader, device)
    np.save(output_dir / "train_embeddings.npy", embeddings)

    save_checkpoint(model, output_dir / "model" / "model_checkpoint.pt", training_losses=losses)
    (output_dir / "model" / "feature_config.json").write_text(
        json.dumps(model.architecture_summary(), indent=2)
    )
    (output_dir / "training_metrics.json").write_text(
        json.dumps(
            {
                "epochs": len(losses),
                "initial_loss": float(losses[0]) if losses else None,
                "final_loss": float(losses[-1]) if losses else None,
                "loss_history": [float(x) for x in losses],
            },
            indent=2,
        )
    )
    return {
        "epochs": len(losses),
        "final_loss": float(losses[-1]) if losses else None,
        "embeddings_shape": list(embeddings.shape),
    }
