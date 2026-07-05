"""Character-span to subword BIO label alignment.

The core alignment logic (`_align_offsets`) is a pure function operating on a
list of (start, end) offset tuples plus character spans -- it has no
dependency on any tokenizer library, so it is directly unit-testable. The
`align_spans_to_labels` wrapper uses a real HuggingFace tokenizer (imported
lazily) to produce offsets and then delegates to `_align_offsets`.
"""

from __future__ import annotations

from typing import Any, Sequence

DEFAULT_LABEL2ID = {"O": 0, "B-ADDR": 1, "I-ADDR": 2}
DEFAULT_ID2LABEL = {v: k for k, v in DEFAULT_LABEL2ID.items()}
IGNORE_INDEX = -100


def _align_offsets(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[dict[str, Any]],
    label2id: dict[str, int] = DEFAULT_LABEL2ID,
) -> list[int]:
    """Assign a BIO label id to each subword token given its char offsets.

    Args:
        offsets: Sequence of (start, end) char offsets, one per token, in the
            order produced by the tokenizer (including special tokens).
            Special tokens are conventionally represented as (0, 0).
        spans: List of {"start": int, "end": int, ...} character spans marking
            ADDR regions in the original text. May be empty.
        label2id: Mapping from label string to integer id. Must contain "O",
            "B-ADDR", "I-ADDR".

    Returns:
        List of integer label ids, one per input offset entry. Special tokens
        (offset == (0, 0)) get IGNORE_INDEX (-100). Overlapping non-special
        tokens get B-ADDR if they are the first token overlapping a given
        span, else I-ADDR. Tokens without any span overlap get "O".

    Notes:
        A token is considered to "overlap" a span if the intersection of
        [tok_start, tok_end) and [span_start, span_end) is non-empty (overlap
        length > 0). This also handles subwords that straddle a span
        boundary: as long as there's any overlap, the token is tagged.
    """
    o_id = label2id["O"]
    b_id = label2id["B-ADDR"]
    i_id = label2id["I-ADDR"]

    labels: list[int] = []
    # Track, per span index, whether we've already emitted a B- for it.
    span_started = [False] * len(spans)

    for start, end in offsets:
        if start == 0 and end == 0:
            labels.append(IGNORE_INDEX)
            continue

        assigned = o_id
        for idx, sp in enumerate(spans):
            sp_start, sp_end = sp["start"], sp["end"]
            overlap = min(end, sp_end) - max(start, sp_start)
            if overlap > 0:
                if not span_started[idx]:
                    assigned = b_id
                    span_started[idx] = True
                else:
                    assigned = i_id
                break
        labels.append(assigned)

    return labels


def align_spans_to_labels(
    text: str,
    spans: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_len: int,
    label2id: dict[str, int] = DEFAULT_LABEL2ID,
) -> dict[str, Any]:
    """Tokenize `text` and align character `spans` to subword BIO labels.

    Args:
        text: Raw input text.
        spans: List of {"start": int, "end": int} char spans (ADDR regions).
        tokenizer: A HuggingFace PreTrainedTokenizerFast (or compatible)
            instance supporting `return_offsets_mapping=True`.
        max_len: Max sequence length (truncation applied).
        label2id: Label-to-id mapping.

    Returns:
        dict with "input_ids", "attention_mask", "labels" (all lists of ints).
    """
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_len,
    )
    offsets = encoding["offset_mapping"]
    labels = _align_offsets(offsets, spans, label2id)

    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
        "labels": labels,
    }


def labels_to_spans(
    offsets: Sequence[tuple[int, int]],
    label_ids: Sequence[int],
    id2label: dict[int, str] = DEFAULT_ID2LABEL,
) -> list[dict[str, int]]:
    """Inverse of alignment: reconstruct character spans from token labels.

    Args:
        offsets: Sequence of (start, end) char offsets, one per token.
        label_ids: Predicted (or gold) label id per token, same length as
            offsets. IGNORE_INDEX entries are skipped.
        id2label: Mapping from label id to label string.

    Returns:
        List of {"start": int, "end": int} char spans covering contiguous
        B-ADDR/I-ADDR token runs. A new span starts on B-ADDR, or on I-ADDR
        if no B-ADDR has been seen yet (defensive against malformed output).
    """
    spans: list[dict[str, int]] = []
    current: dict[str, int] | None = None

    for (start, end), lid in zip(offsets, label_ids):
        if lid == IGNORE_INDEX:
            continue
        label = id2label.get(lid, "O")

        if label == "B-ADDR":
            if current is not None:
                spans.append(current)
            current = {"start": start, "end": end}
        elif label == "I-ADDR":
            if current is None:
                current = {"start": start, "end": end}
            else:
                current["end"] = max(current["end"], end)
        else:  # "O"
            if current is not None:
                spans.append(current)
                current = None

    if current is not None:
        spans.append(current)

    return spans
