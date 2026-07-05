"""HuggingFace Trainer-based fine-tuning of WangchanBERTa for ADDR NER.

Run as: python -m thai_addr.train [--config config/config.yaml]

All heavy imports (torch, transformers, datasets, seqeval) are performed
inside functions so this module can still be *imported* (e.g. for testing
argument parsing) without those packages installed, though `main()` will
naturally require them at runtime.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from thai_addr.config import load_config, resolve_path
from thai_addr.dataset import load_jsonl


def build_compute_metrics(id2label: dict[int, str]) -> Any:
    """Build a compute_metrics function for HF Trainer using seqeval.

    Args:
        id2label: Mapping from label id to BIO label string.

    Returns:
        Callable(eval_pred) -> dict of metrics (precision, recall, f1, accuracy).
    """
    import numpy as np
    from seqeval.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)

        true_predictions = [
            [id2label[p] for p, l in zip(pred_row, label_row) if l != -100]
            for pred_row, label_row in zip(predictions, labels)
        ]
        true_labels = [
            [id2label[l] for p, l in zip(pred_row, label_row) if l != -100]
            for pred_row, label_row in zip(predictions, labels)
        ]

        return {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
            "accuracy": accuracy_score(true_labels, true_predictions),
        }

    return compute_metrics


def main(config_path: str | None = None) -> None:
    """Train the token classification model end-to-end from config.

    Args:
        config_path: Optional path to a config YAML (defaults to
            config/config.yaml at the repo root).
    """
    import torch
    from transformers import (
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from thai_addr.model import load_model, load_tokenizer
    from thai_addr.tokenize_align import align_spans_to_labels

    config = load_config(config_path)
    set_seed(config["train"]["seed"])

    tokenizer = load_tokenizer(config)
    model = load_model(config)

    synthetic_dir = resolve_path(config, "data_synthetic")
    train_examples = load_jsonl(synthetic_dir / "train.jsonl")
    val_examples = load_jsonl(synthetic_dir / "val.jsonl")

    max_len = config["max_len"]

    def _tokenize(example: dict[str, Any]) -> dict[str, Any]:
        return align_spans_to_labels(
            example["text"], example["spans"], tokenizer, max_len
        )

    train_encoded = [_tokenize(e) for e in train_examples]
    val_encoded = [_tokenize(e) for e in val_examples]

    # Use a plain torch Dataset instead of `datasets.Dataset.from_list`: the
    # latter pulls in pyarrow, which segfaults (access violation) alongside
    # torch on this Windows + py3.12 stack. A list-backed Dataset is enough
    # for in-memory token-classification data and keeps pyarrow out of the
    # process entirely.
    from torch.utils.data import Dataset as TorchDataset

    class _ListDataset(TorchDataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.rows[idx]

    train_ds = _ListDataset(train_encoded)
    val_ds = _ListDataset(val_encoded)

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    out_model_dir = resolve_path(config, "out_model")
    out_model_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config["train"]
    training_args = TrainingArguments(
        output_dir=str(out_model_dir),
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum"],
        learning_rate=train_cfg["lr"],
        num_train_epochs=train_cfg["epochs"],
        fp16=train_cfg["fp16"] and torch.cuda.is_available(),
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        seed=train_cfg["seed"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to=[],
    )

    id2label = {i: label for i, label in enumerate(config["labels"])}
    compute_metrics = build_compute_metrics(id2label)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(out_model_dir))
    tokenizer.save_pretrained(str(out_model_dir))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ADDR NER model.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML (default: config/config.yaml).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(config_path=args.config)
