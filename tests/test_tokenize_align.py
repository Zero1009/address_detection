"""Tests for thai_addr.tokenize_align -- pure offset<->BIO alignment logic.

These tests feed hand-crafted (start, end) offsets directly to
`_align_offsets` / `labels_to_spans`, so no real tokenizer is needed.
"""

from __future__ import annotations

from thai_addr.tokenize_align import (
    DEFAULT_LABEL2ID,
    IGNORE_INDEX,
    _align_offsets,
    labels_to_spans,
)


def test_align_offsets_simple_single_span():
    """One span covering tokens 1-2 (of a 4-token + 2-special sequence)."""
    # text: "abc def ghi" -- tokens: [CLS](0,0) "abc"(0,3) "def"(4,7) "ghi"(8,11) [SEP](0,0)
    offsets = [(0, 0), (0, 3), (4, 7), (8, 11), (0, 0)]
    spans = [{"start": 4, "end": 7, "label": "ADDR"}]

    labels = _align_offsets(offsets, spans)

    assert labels == [
        IGNORE_INDEX,
        DEFAULT_LABEL2ID["O"],
        DEFAULT_LABEL2ID["B-ADDR"],
        DEFAULT_LABEL2ID["O"],
        IGNORE_INDEX,
    ]


def test_align_offsets_multi_token_span_gets_b_then_i():
    """A span spanning multiple tokens: first overlapping token = B, rest = I."""
    # span covers tokens at (4,7) and (8,11)
    offsets = [(0, 0), (0, 3), (4, 7), (8, 11), (12, 15), (0, 0)]
    spans = [{"start": 4, "end": 11, "label": "ADDR"}]

    labels = _align_offsets(offsets, spans)

    assert labels == [
        IGNORE_INDEX,
        DEFAULT_LABEL2ID["O"],
        DEFAULT_LABEL2ID["B-ADDR"],
        DEFAULT_LABEL2ID["I-ADDR"],
        DEFAULT_LABEL2ID["O"],
        IGNORE_INDEX,
    ]


def test_align_offsets_multiple_spans():
    """Two separate spans should each get their own B-/I- sequence."""
    offsets = [(0, 0), (0, 3), (4, 7), (8, 11), (12, 15), (16, 19), (0, 0)]
    spans = [
        {"start": 0, "end": 3, "label": "ADDR"},
        {"start": 12, "end": 19, "label": "ADDR"},
    ]

    labels = _align_offsets(offsets, spans)

    assert labels == [
        IGNORE_INDEX,
        DEFAULT_LABEL2ID["B-ADDR"],
        DEFAULT_LABEL2ID["O"],
        DEFAULT_LABEL2ID["O"],
        DEFAULT_LABEL2ID["B-ADDR"],
        DEFAULT_LABEL2ID["I-ADDR"],
        IGNORE_INDEX,
    ]


def test_align_offsets_subword_straddles_span_boundary():
    """A token that partially overlaps a span (straddles the boundary) is tagged."""
    # span is [5, 9); token (3,7) overlaps [5,7) -> overlap>0 -> tagged B-ADDR
    # token (7,10) overlaps [7,9) -> overlap>0 -> tagged I-ADDR
    offsets = [(0, 0), (3, 7), (7, 10), (0, 0)]
    spans = [{"start": 5, "end": 9, "label": "ADDR"}]

    labels = _align_offsets(offsets, spans)

    assert labels == [
        IGNORE_INDEX,
        DEFAULT_LABEL2ID["B-ADDR"],
        DEFAULT_LABEL2ID["I-ADDR"],
        IGNORE_INDEX,
    ]


def test_align_offsets_no_spans_all_o():
    """No spans -> every non-special token is O."""
    offsets = [(0, 0), (0, 3), (4, 7), (0, 0)]
    labels = _align_offsets(offsets, [])
    assert labels == [
        IGNORE_INDEX,
        DEFAULT_LABEL2ID["O"],
        DEFAULT_LABEL2ID["O"],
        IGNORE_INDEX,
    ]


def test_align_offsets_zero_length_special_tokens_ignored():
    """Special tokens with (0,0) offsets always get -100, even amid spans."""
    offsets = [(0, 0), (0, 5), (0, 0)]
    spans = [{"start": 0, "end": 5, "label": "ADDR"}]
    labels = _align_offsets(offsets, spans)
    assert labels[0] == IGNORE_INDEX
    assert labels[-1] == IGNORE_INDEX
    assert labels[1] == DEFAULT_LABEL2ID["B-ADDR"]


def test_labels_to_spans_roundtrip_single_span():
    """labels_to_spans should invert _align_offsets for a simple case."""
    offsets = [(0, 0), (0, 3), (4, 7), (8, 11), (0, 0)]
    spans = [{"start": 4, "end": 11, "label": "ADDR"}]
    labels = _align_offsets(offsets, spans)

    recovered = labels_to_spans(offsets, labels)

    assert recovered == [{"start": 4, "end": 11}]


def test_labels_to_spans_multiple_spans_roundtrip():
    """labels_to_spans should recover two disjoint spans correctly."""
    offsets = [(0, 0), (0, 3), (4, 7), (8, 11), (12, 15), (16, 19), (0, 0)]
    spans = [
        {"start": 0, "end": 3, "label": "ADDR"},
        {"start": 12, "end": 19, "label": "ADDR"},
    ]
    labels = _align_offsets(offsets, spans)

    recovered = labels_to_spans(offsets, labels)

    assert recovered == [{"start": 0, "end": 3}, {"start": 12, "end": 19}]


def test_labels_to_spans_ignores_special_tokens():
    """IGNORE_INDEX entries should not break span reconstruction."""
    offsets = [(0, 0), (0, 3), (4, 7), (0, 0)]
    labels = [IGNORE_INDEX, DEFAULT_LABEL2ID["B-ADDR"], DEFAULT_LABEL2ID["I-ADDR"], IGNORE_INDEX]

    recovered = labels_to_spans(offsets, labels)

    assert recovered == [{"start": 0, "end": 7}]


def test_labels_to_spans_no_address_tokens_empty():
    """All-O labels -> no spans recovered."""
    offsets = [(0, 0), (0, 3), (4, 7), (0, 0)]
    labels = [IGNORE_INDEX, DEFAULT_LABEL2ID["O"], DEFAULT_LABEL2ID["O"], IGNORE_INDEX]

    recovered = labels_to_spans(offsets, labels)

    assert recovered == []
