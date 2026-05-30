"""Run the full preprocess → train → evaluate → export pipeline."""
from __future__ import annotations

from pathlib import Path

from .evaluate import run_evaluate
from .export import run_export
from .preprocess import run_preprocess
from .train import run_train


def run_pipeline(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 10,
    latent_dim: int = 64,
    image_size: int = 128,
    seed: int = 0,
) -> dict:
    """Execute all four stages in order and return a combined summary."""
    pre = run_preprocess(data_root, output_dir)
    train = run_train(
        output_dir, epochs=epochs, latent_dim=latent_dim, image_size=image_size, seed=seed
    )
    metrics = run_evaluate(output_dir)
    export = run_export(output_dir)
    return {"preprocess": pre, "train": train, "evaluate": metrics, "export": export}
