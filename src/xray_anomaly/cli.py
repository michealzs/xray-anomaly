"""Command-line interface: ``xray-anomaly <command>``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import run_evaluate
from .export import run_export
from .inference import AnomalyDetector
from .pipeline import run_pipeline
from .preprocess import run_preprocess
from .synthetic import generate_dataset
from .train import run_train


def _print(obj) -> None:
    print(json.dumps(obj, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xray-anomaly", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="Generate a synthetic dataset")
    p.add_argument("--out", required=True, help="Output dataset directory")
    p.add_argument("--n-train", type=int, default=40)
    p.add_argument("--n-test-normal", type=int, default=12)
    p.add_argument("--n-test-anomalous", type=int, default=8)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("preprocess", help="Scan dataset, build manifest + stats")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("train", help="Train the autoencoder")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("evaluate", help="Evaluate on the test split")
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("export", help="Build the deployment bundle")
    p.add_argument("--output-dir", required=True)

    p = sub.add_parser("run", help="Run the full pipeline end to end")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("predict", help="Score a single image with a trained model")
    p.add_argument("image", help="Path to a PNG image")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "synth":
        out = generate_dataset(
            args.out,
            n_train=args.n_train,
            n_test_normal=args.n_test_normal,
            n_test_anomalous=args.n_test_anomalous,
            image_size=args.image_size,
            seed=args.seed,
        )
        _print({"dataset": str(out)})
    elif args.command == "preprocess":
        _print(run_preprocess(args.data_root, args.output_dir))
    elif args.command == "train":
        _print(
            run_train(
                args.output_dir,
                epochs=args.epochs,
                latent_dim=args.latent_dim,
                image_size=args.image_size,
                seed=args.seed,
            )
        )
    elif args.command == "evaluate":
        _print(run_evaluate(args.output_dir))
    elif args.command == "export":
        _print(run_export(args.output_dir))
    elif args.command == "run":
        _print(
            run_pipeline(
                args.data_root,
                args.output_dir,
                epochs=args.epochs,
                latent_dim=args.latent_dim,
                image_size=args.image_size,
                seed=args.seed,
            )
        )
    elif args.command == "predict":
        detector = AnomalyDetector(args.checkpoint, threshold=args.threshold)
        result = detector.score(Path(args.image))
        _print(result)
    else:  # pragma: no cover - argparse enforces a valid command
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
