"""Combine positive (address) and negative examples into train/val/test splits.

Saves/loads plain JSONL files (one example per line: {"text", "spans"}).
Building an HF DatasetDict is supported but `datasets` is imported lazily so
this module stays importable without the heavy ML stack installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import Any, Iterable


def save_jsonl(examples: Iterable[dict[str, Any]], path: str | Path) -> None:
    """Write examples (dicts) to a UTF-8 JSONL file, one per line.

    Args:
        examples: Iterable of JSON-serializable dicts.
        path: Destination file path (parent dirs created if needed).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts.

    Args:
        path: Source file path.

    Returns:
        List of parsed dicts, in file order.
    """
    p = Path(path)
    out: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def split_examples(
    examples: list[dict[str, Any]],
    rng: Random,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Shuffle and split examples into (train, val, test).

    Args:
        examples: Full example list.
        rng: random.Random for deterministic shuffling.
        ratios: (train, val, test) fractions; must sum to ~1.0.

    Returns:
        (train, val, test) lists.
    """
    shuffled = list(examples)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test


def build_combined_dataset(
    positives: list[dict[str, Any]],
    negatives: list[dict[str, Any]],
    rng: Random,
) -> list[dict[str, Any]]:
    """Merge positive and negative examples into one shuffled list.

    Args:
        positives: List of {"text", "spans"} with non-empty spans.
        negatives: List of {"text", "spans"} with empty spans.
        rng: random.Random for deterministic shuffling.

    Returns:
        Shuffled combined list.
    """
    combined = list(positives) + list(negatives)
    rng.shuffle(combined)
    return combined


def to_hf_dataset_dict(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> Any:
    """Build a HuggingFace DatasetDict from train/val/test example lists.

    Lazily imports `datasets` -- only call this once the heavy ML stack is
    installed (not required for offline unit tests).

    Args:
        train: Training examples.
        val: Validation examples.
        test: Test examples.

    Returns:
        datasets.DatasetDict with "train", "validation", "test" splits.
    """
    from datasets import Dataset, DatasetDict  # lazy import

    return DatasetDict(
        {
            "train": Dataset.from_list(train),
            "validation": Dataset.from_list(val),
            "test": Dataset.from_list(test),
        }
    )
