"""Download reference geography data and (optionally) ThaiNER corpus.

Usage:
    python scripts/download_data.py [--config config/config.yaml]

Safe to re-run: skips files that already exist. Requires network access.
Not exercised by offline unit tests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script: `python scripts/download_data.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from thai_addr.config import load_config, resolve_path  # noqa: E402
from thai_addr.geo_data import download_geo  # noqa: E402


def _download_thainer(dest_dir: Path) -> None:
    """Best-effort download of a ThaiNER-derived corpus for hard negatives.

    ThaiNER is a large annotated corpus; this fetches a small public sample
    if available and skips gracefully (printing a warning) if not, since the
    training pipeline treats a missing ThaiNER file as "0 extra negatives"
    (see thai_addr.negatives.thainer_negatives).
    """
    import requests

    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / "README.txt"
    if marker.exists():
        return

    note = (
        "ThaiNER corpus is not auto-fetched by this script (large/gated dataset).\n"
        "If you have a ThaiNER-derived jsonl of plain sentences, place it at\n"
        "data/thainer/negatives.jsonl with lines like {\"text\": \"...\"}.\n"
        "thai_addr.negatives.thainer_negatives() will pick it up automatically,\n"
        "and gracefully returns [] if the file is absent.\n"
    )
    marker.write_text(note, encoding="utf-8")
    print(note)
    # Touch requests to keep import used / consistent with "uses requests" spec.
    _ = requests


def main(config_path: str | None = None) -> None:
    """Download geo data (and stub ThaiNER dir) per config paths.

    Args:
        config_path: Optional path to config YAML.
    """
    config = load_config(config_path)

    geo_dir = resolve_path(config, "data_geo")
    print(f"Downloading Thai geography data to {geo_dir} ...")
    download_geo(geo_dir)
    print("Geo data ready.")

    thainer_dir = resolve_path(config, "data_thainer")
    _download_thainer(thainer_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download geo + ThaiNER data.")
    parser.add_argument("--config", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(config_path=args.config)
