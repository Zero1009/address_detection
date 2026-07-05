"""Small helper for loading config/config.yaml into a plain dict.

Kept dependency-light (only pyyaml) so it can be imported without torch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config into a dict. Defaults to config/config.yaml at repo root.

    Args:
        path: Optional path to a config yaml file. If None, uses the
            default location relative to the repository root.

    Returns:
        Parsed config dictionary.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve a `paths.<key>` entry from config relative to the repo root.

    Args:
        cfg: Loaded config dict.
        key: Key under the top-level `paths` mapping (e.g. "data_geo").

    Returns:
        Absolute Path, created relative to REPO_ROOT if the config path
        is relative.
    """
    raw = cfg["paths"][key]
    p = Path(raw)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p
