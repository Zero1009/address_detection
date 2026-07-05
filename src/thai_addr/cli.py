"""Command-line entrypoints tying together the data/train/eval/infer pipeline.

Usage:
    python -m thai_addr.cli download-data
    python -m thai_addr.cli build-dataset
    python -m thai_addr.cli train
    python -m thai_addr.cli evaluate --split synthetic_test
    python -m thai_addr.cli censor --text "..."
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence


def _cmd_download_data(args: argparse.Namespace) -> None:
    from scripts.download_data import main as download_main

    download_main(config_path=args.config)


def _cmd_build_dataset(args: argparse.Namespace) -> None:
    from scripts.build_dataset import main as build_main

    build_main(config_path=args.config)


def _cmd_train(args: argparse.Namespace) -> None:
    from thai_addr.train import main as train_main

    train_main(config_path=args.config)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from thai_addr.evaluate import main as evaluate_main

    evaluate_main(split=args.split, config_path=args.config)


def _cmd_censor(args: argparse.Namespace) -> None:
    from thai_addr.config import load_config, resolve_path
    from thai_addr.infer import AddressDetector

    config = load_config(args.config)
    out_model_dir = resolve_path(config, "out_model")
    detector = AddressDetector.from_pretrained(str(out_model_dir), config=config)
    print(detector.censor(args.text))


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser with subcommands.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(prog="thai_addr", description="Thai address detection pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_download = subparsers.add_parser("download-data", help="Download geo + ThaiNER data.")
    p_download.set_defaults(func=_cmd_download_data)

    p_build = subparsers.add_parser("build-dataset", help="Generate synthetic dataset.")
    p_build.set_defaults(func=_cmd_build_dataset)

    p_train = subparsers.add_parser("train", help="Train the token classification model.")
    p_train.set_defaults(func=_cmd_train)

    p_eval = subparsers.add_parser("evaluate", help="Evaluate the trained model.")
    p_eval.add_argument("--split", type=str, default="synthetic_test", choices=["synthetic_test", "real_gold"])
    p_eval.set_defaults(func=_cmd_evaluate)

    p_censor = subparsers.add_parser("censor", help="Censor addresses in a text string.")
    p_censor.add_argument("--text", type=str, required=True)
    p_censor.set_defaults(func=_cmd_censor)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
