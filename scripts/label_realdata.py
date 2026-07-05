"""Interactive CLI helper to hand-label real text chunks into gold jsonl spans.

Reads plain-text files from data/real/raw/*.txt (one "chunk" per file, or one
chunk per line if --per-line is passed) and walks the operator through marking
ADDR character spans, saving results to data/real/gold/<same-stem>.jsonl.

Usage:
    python scripts/label_realdata.py [--config config/config.yaml] [--per-line]

For each chunk, the operator enters spans as "start:end" pairs separated by
commas (e.g. "12:40,55:70"), or presses Enter for "no address in this chunk".
Type "skip" to skip a chunk without recording it, or "quit" to stop early.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from thai_addr.config import load_config, resolve_path  # noqa: E402
from thai_addr.dataset import save_jsonl  # noqa: E402


def _parse_span_input(raw: str) -> list[dict[str, int]]:
    """Parse a "start:end,start:end" string into a list of span dicts.

    Args:
        raw: User input string. Empty string means no spans.

    Returns:
        List of {"start": int, "end": int, "label": "ADDR"} dicts.

    Raises:
        ValueError: If the input is malformed.
    """
    raw = raw.strip()
    if not raw:
        return []
    spans = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid span '{part}', expected 'start:end'")
        start_s, end_s = part.split(":", 1)
        start, end = int(start_s), int(end_s)
        if end <= start:
            raise ValueError(f"Invalid span '{part}': end must be > start")
        spans.append({"start": start, "end": end, "label": "ADDR"})
    return spans


def _label_file(path: Path, per_line: bool) -> list[dict[str, object]]:
    """Interactively label one raw text file, returning a list of examples."""
    text = path.read_text(encoding="utf-8")
    chunks = text.splitlines() if per_line else [text]

    examples = []
    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        print("\n" + "=" * 60)
        print(f"[{path.name}] chunk {i + 1}/{len(chunks)}")
        print("-" * 60)
        print(chunk)
        print("-" * 60)
        print("Enter ADDR spans as 'start:end,start:end' (char offsets into the")
        print("chunk above), blank = no address, 'skip' to skip, 'quit' to stop.")
        raw = input("> ").strip()

        if raw.lower() == "quit":
            break
        if raw.lower() == "skip":
            continue

        try:
            spans = _parse_span_input(raw)
        except ValueError as e:
            print(f"Error: {e}. Skipping this chunk.")
            continue

        for sp in spans:
            print(f"  -> {chunk[sp['start']:sp['end']]!r}")

        examples.append({"text": chunk, "spans": spans})

    return examples


def main(config_path: str | None = None, per_line: bool = False) -> None:
    """Walk through data/real/raw/*.txt and write labeled jsonl to data/real/gold/.

    Args:
        config_path: Optional path to config YAML.
        per_line: If True, treat each line of a raw file as a separate chunk.
    """
    config = load_config(config_path)
    raw_dir = resolve_path(config, "data_real_raw")
    gold_dir = resolve_path(config, "data_real_gold")
    gold_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob("*.txt")) if raw_dir.exists() else []
    if not raw_files:
        print(f"No .txt files found in {raw_dir}. Nothing to label.")
        return

    for raw_path in raw_files:
        examples = _label_file(raw_path, per_line=per_line)
        if not examples:
            print(f"No examples labeled for {raw_path.name}, skipping save.")
            continue
        out_path = gold_dir / f"{raw_path.stem}.jsonl"
        save_jsonl(examples, out_path)
        print(f"Saved {len(examples)} labeled examples to {out_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand-label real text chunks into gold jsonl.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--per-line",
        action="store_true",
        help="Treat each line in a raw file as a separate chunk to label.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(config_path=args.config, per_line=args.per_line)
