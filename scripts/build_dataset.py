"""Generate the synthetic ADDR dataset (positives + negatives) and split it.

Usage:
    python scripts/build_dataset.py [--config config/config.yaml]

Writes data/synthetic/{train,val,test}.jsonl per config paths. Requires
data/geo (from scripts/download_data.py) to be populated; if missing, raises
a clear error. Does not require torch/transformers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from random import Random

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from thai_addr.config import load_config, resolve_path  # noqa: E402
from thai_addr.dataset import (  # noqa: E402
    build_combined_dataset,
    save_jsonl,
    split_examples,
)
from thai_addr.generator import AddressGenerator  # noqa: E402
from thai_addr.geo_data import load_geo  # noqa: E402
from thai_addr.negatives import templated_negatives, thainer_negatives  # noqa: E402


def main(config_path: str | None = None) -> None:
    """Build synthetic train/val/test jsonl files from config.gen settings.

    Args:
        config_path: Optional path to config YAML.
    """
    config = load_config(config_path)
    gen_cfg = config["gen"]
    seed = gen_cfg.get("seed", config.get("seed", 42))
    rng = Random(seed)

    geo_dir = resolve_path(config, "data_geo")
    if not geo_dir.exists() or not any(geo_dir.glob("*.json")):
        raise FileNotFoundError(
            f"Geo data not found at {geo_dir}. Run scripts/download_data.py first."
        )
    geo = load_geo(geo_dir)

    generator = AddressGenerator(geo=geo, rng=rng)

    n_positive = gen_cfg["n_positive"]
    n_negative = gen_cfg["n_negative"]
    hard_ratio = gen_cfg.get("hard_negative_ratio", 0.5)

    print(f"Generating {n_positive} positive examples ...")
    positives = []
    while len(positives) < n_positive:
        ex = generator.build_example(n_addresses=None)
        if ex["spans"]:
            positives.append(ex)

    n_hard = int(n_negative * hard_ratio)
    n_plain = n_negative - n_hard

    print(f"Generating {n_hard} hard negatives + {n_plain} plain negatives ...")
    hard_negatives = templated_negatives(geo, rng, n_hard)

    thainer_dir = resolve_path(config, "data_thainer")
    thainer_negs = thainer_negatives(thainer_dir / "negatives.jsonl", n_plain)

    plain_negatives = []
    remaining = n_plain - len(thainer_negs)
    while len(plain_negatives) < remaining:
        ex = generator.build_example(n_addresses=0)
        plain_negatives.append(ex)

    negatives = hard_negatives + thainer_negs + plain_negatives

    print(f"Combining {len(positives)} positives + {len(negatives)} negatives ...")
    combined = build_combined_dataset(positives, negatives, rng)

    train, val, test = split_examples(combined, rng)

    out_dir = resolve_path(config, "data_synthetic")
    save_jsonl(train, out_dir / "train.jsonl")
    save_jsonl(val, out_dir / "val.jsonl")
    save_jsonl(test, out_dir / "test.jsonl")

    print(f"Saved train={len(train)} val={len(val)} test={len(test)} to {out_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the synthetic ADDR dataset.")
    parser.add_argument("--config", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(config_path=args.config)
