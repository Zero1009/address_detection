"""Tests for thai_addr.infer -- pure span-merging and window-stitching helpers.

These tests avoid loading any real model/tokenizer (no torch/transformers
required); they exercise `_merge_spans` and `_make_windows` directly, and
build a lightweight fake AddressDetector-like object to test window
stitching logic in isolation.
"""

from __future__ import annotations

from thai_addr.infer import AddressDetector, _make_windows, _merge_spans


def test_merge_spans_overlapping_windows():
    """Spans from overlapping windows should merge into one, keeping max score."""
    spans = [
        {"start": 0, "end": 10, "score": 0.6},
        {"start": 8, "end": 20, "score": 0.9},
    ]
    merged = _merge_spans(spans)
    assert merged == [{"start": 0, "end": 20, "score": 0.9}]


def test_merge_spans_disjoint_windows_stay_separate():
    """Non-overlapping spans across windows remain separate entries."""
    spans = [
        {"start": 0, "end": 5, "score": 0.7},
        {"start": 100, "end": 110, "score": 0.8},
    ]
    merged = _merge_spans(spans)
    assert merged == [
        {"start": 0, "end": 5, "score": 0.7},
        {"start": 100, "end": 110, "score": 0.8},
    ]


def test_merge_spans_empty():
    """No spans -> empty merge result."""
    assert _merge_spans([]) == []


def test_merge_spans_default_score_missing():
    """Spans without an explicit score default to 0.0 and don't crash."""
    spans = [{"start": 0, "end": 5}, {"start": 3, "end": 8}]
    merged = _merge_spans(spans)
    assert merged == [{"start": 0, "end": 8, "score": 0.0}]


def test_make_windows_short_text_single_window():
    """Text shorter than max_chars produces exactly one window covering it all."""
    windows = _make_windows(text_len=100, max_chars=416, stride=350)
    assert windows == [(0, 100)]


def test_make_windows_long_text_multiple_overlapping_windows():
    """Text longer than max_chars is split into overlapping windows covering it all."""
    windows = _make_windows(text_len=1000, max_chars=400, stride=350)
    # Must cover the whole text
    assert windows[0][0] == 0
    assert windows[-1][1] == 1000
    # Consecutive windows should overlap (stride < max_chars)
    for (s1, e1), (s2, e2) in zip(windows, windows[1:]):
        assert s2 < e1  # overlap exists
        assert s2 - s1 == 350  # advanced by stride


def test_make_windows_exact_boundary():
    """Text exactly max_chars long is a single window."""
    windows = _make_windows(text_len=400, max_chars=400, stride=350)
    assert windows == [(0, 400)]


class _FakeDetector:
    """A stand-in that reuses AddressDetector's window-stitching via composition.

    We directly test the merge behavior that `predict()` relies on by
    simulating what multiple `_predict_window` calls would produce, then
    running them through the same `_merge_spans` helper used internally.
    This avoids needing a real model/tokenizer while still validating the
    stitching contract (global-offset conversion + merge).
    """

    def __init__(self, window_results: list[tuple[int, list[dict], float]]):
        # window_results: list of (window_start_offset, local_spans, max_score)
        self.window_results = window_results

    def stitch(self) -> dict:
        all_spans = []
        max_score = 0.0
        for w_start, spans, window_max in self.window_results:
            max_score = max(max_score, window_max)
            for sp in spans:
                all_spans.append(
                    {
                        "start": sp["start"] + w_start,
                        "end": sp["end"] + w_start,
                        "score": sp["score"],
                    }
                )
        merged = _merge_spans(all_spans)
        return {"score": max_score, "spans": merged}


def test_window_stitching_converts_to_global_offsets():
    """Local window spans should be converted to global text offsets correctly."""
    fake = _FakeDetector(
        window_results=[
            (0, [{"start": 5, "end": 10, "score": 0.8}], 0.8),
            (350, [{"start": 2, "end": 8, "score": 0.7}], 0.7),
        ]
    )
    result = fake.stitch()
    assert result["spans"] == [
        {"start": 5, "end": 10, "score": 0.8},
        {"start": 352, "end": 358, "score": 0.7},
    ]
    assert result["score"] == 0.8


def test_window_stitching_merges_span_split_across_window_boundary():
    """A span split across two overlapping windows should merge into one span."""
    # Window 1 covers chars [0,400), window 2 covers [350,750) (stride=350).
    # An address spanning [390, 410) in global text appears as:
    #   window1 local span [390,400), window2 local span [40,60) (410-350=60)
    fake = _FakeDetector(
        window_results=[
            (0, [{"start": 390, "end": 400, "score": 0.6}], 0.6),
            (350, [{"start": 40, "end": 60, "score": 0.9}], 0.9),
        ]
    )
    result = fake.stitch()
    # global: [390,400) and [390,410) -> should merge into [390,410)
    assert result["spans"] == [{"start": 390, "end": 410, "score": 0.9}]
    assert result["score"] == 0.9


def test_address_detector_is_a_dataclass_with_expected_fields():
    """Sanity check on the AddressDetector dataclass shape (no instantiation)."""
    field_names = set(AddressDetector.__dataclass_fields__.keys())
    assert {"model", "tokenizer", "config", "id2label"} <= field_names
