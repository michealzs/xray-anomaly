"""Convolutional autoencoder used for chest X-ray anomaly detection.

This is the single source of truth for the model architecture and the image
preprocessing transform. Training, evaluation, inference and export all import
from here so the network can never drift out of sync between stages.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# Default input geometry. The encoder uses three stride-2 convolutions, so the
# spatial size is divided by 8. ``IMAGE_SIZE`` must therefore be a multiple of 8.
IMAGE_SIZE = 128
DEFAULT_LATENT_DIM = 64
_DOWNSAMPLE_FACTOR = 8


class Autoencoder(nn.Module):
    """Convolutional autoencoder.

    The model learns to reconstruct "normal" grayscale X-rays. At inference
    time the per-image reconstruction error is used as an anomaly score:
    images the model cannot reconstruct well are flagged as anomalous.
    """

    def __init__(self, latent_dim: int = DEFAULT_LATENT_DIM, image_size: int = IMAGE_SIZE) -> None:
        super().__init__()
        if image_size % _DOWNSAMPLE_FACTOR != 0:
            raise ValueError(f"image_size must be a multiple of {_DOWNSAMPLE_FACTOR}, got {image_size}")
        self.latent_dim = latent_dim
        self.image_size = image_size
        self._bottleneck = image_size // _DOWNSAMPLE_FACTOR
        flat = 128 * self._bottleneck * self._bottleneck

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(flat, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, flat),
            nn.ReLU(),
            nn.Unflatten(1, (128, self._bottleneck, self._bottleneck)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent

    def architecture_summary(self) -> dict:
        """Return a JSON-serialisable description of the architecture."""
        return {
            "model_type": "convolutional_autoencoder",
            "latent_dim": self.latent_dim,
            "input_size": [1, self.image_size, self.image_size],
            "encoder_layers": [
                "Conv2d(1,32)",
                "Conv2d(32,64)",
                "Conv2d(64,128)",
                f"Linear({128 * self._bottleneck * self._bottleneck},{self.latent_dim})",
            ],
            "decoder_layers": [
                f"Linear({self.latent_dim},{128 * self._bottleneck * self._bottleneck})",
                "ConvTranspose2d(128,64)",
                "ConvTranspose2d(64,32)",
                "ConvTranspose2d(32,1)",
            ],
            "activation": "ReLU",
            "output_activation": "Sigmoid",
        }


def resolve_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA when available (and requested), otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_image_array(image_path: str | Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Load an image as a normalised ``[1, H, W]`` float32 array in ``[0, 1]``."""
    img = Image.open(image_path).convert("L").resize((image_size, image_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[np.newaxis, ...]


def image_to_tensor(image_path: str | Path, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Load an image as a ``[1, 1, H, W]`` batch tensor ready for the model."""
    arr = load_image_array(image_path, image_size)
    return torch.from_numpy(arr[np.newaxis, ...])


def reconstruction_error(model: Autoencoder, x: torch.Tensor) -> torch.Tensor:
    """Per-sample mean squared reconstruction error for a ``[N, 1, H, W]`` batch."""
    reconstructed, _ = model(x)
    return ((reconstructed - x) ** 2).mean(dim=(1, 2, 3))


def save_checkpoint(
    model: Autoencoder,
    path: str | Path,
    *,
    training_losses: list[float] | None = None,
    extra: dict | None = None,
) -> None:
    """Persist model weights and the metadata needed to rebuild the network."""
    payload = {
        "model_state_dict": model.state_dict(),
        "latent_dim": model.latent_dim,
        "image_size": model.image_size,
        "training_losses": training_losses or [],
    }
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> Autoencoder:
    """Rebuild an :class:`Autoencoder` from a checkpoint written by :func:`save_checkpoint`."""
    device = device or resolve_device()
    ckpt = torch.load(path, weights_only=False, map_location=device)
    model = Autoencoder(
        latent_dim=ckpt["latent_dim"],
        image_size=ckpt.get("image_size", IMAGE_SIZE),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model
