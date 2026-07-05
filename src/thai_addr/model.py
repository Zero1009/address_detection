"""Model/tokenizer loading for WangchanBERTa token classification.

All heavy imports (torch, transformers) are lazy so this module can be
imported without those dependencies installed (they are only needed at
call time, not import time).
"""

from __future__ import annotations

from typing import Any

from thai_addr.tokenize_align import DEFAULT_ID2LABEL, DEFAULT_LABEL2ID


def load_tokenizer(config: dict[str, Any]) -> Any:
    """Load the AutoTokenizer specified in config["model_name"].

    Args:
        config: Loaded config dict (see thai_addr.config.load_config).

    Returns:
        A HuggingFace PreTrainedTokenizerFast instance.
    """
    from transformers import AutoTokenizer  # lazy import

    return AutoTokenizer.from_pretrained(config["model_name"])


def load_model(config: dict[str, Any], num_labels: int | None = None) -> Any:
    """Load AutoModelForTokenClassification with id2label/label2id set up.

    Args:
        config: Loaded config dict. Uses config["labels"] to build the
            id2label/label2id maps if present, else falls back to the
            default 3-label BIO scheme (O, B-ADDR, I-ADDR).
        num_labels: Optional override for number of labels.

    Returns:
        A HuggingFace AutoModelForTokenClassification instance.
    """
    from transformers import AutoModelForTokenClassification  # lazy import

    labels = config.get("labels")
    if labels:
        label2id = {label: i for i, label in enumerate(labels)}
        id2label = {i: label for i, label in enumerate(labels)}
    else:
        label2id = DEFAULT_LABEL2ID
        id2label = DEFAULT_ID2LABEL

    return AutoModelForTokenClassification.from_pretrained(
        config["model_name"],
        num_labels=num_labels or len(label2id),
        id2label=id2label,
        label2id=label2id,
    )
