"""Tests for thai_addr.censor -- pure span merging and text redaction."""

from __future__ import annotations

from thai_addr.censor import _merge_spans, redact


def test_merge_spans_no_overlap():
    """Disjoint spans should remain separate, sorted by start."""
    spans = [{"start": 10, "end": 15}, {"start": 0, "end": 5}]
    merged = _merge_spans(spans)
    assert merged == [{"start": 0, "end": 5}, {"start": 10, "end": 15}]


def test_merge_spans_overlapping():
    """Overlapping spans should merge into one covering both."""
    spans = [{"start": 0, "end": 10}, {"start": 5, "end": 15}]
    merged = _merge_spans(spans)
    assert merged == [{"start": 0, "end": 15}]


def test_merge_spans_adjacent():
    """Adjacent spans (end == next start) should merge into one."""
    spans = [{"start": 0, "end": 5}, {"start": 5, "end": 10}]
    merged = _merge_spans(spans)
    assert merged == [{"start": 0, "end": 10}]


def test_merge_spans_nested():
    """A span fully contained within another should collapse into the outer one."""
    spans = [{"start": 0, "end": 20}, {"start": 5, "end": 10}]
    merged = _merge_spans(spans)
    assert merged == [{"start": 0, "end": 20}]


def test_merge_spans_empty_list():
    """Empty input -> empty output."""
    assert _merge_spans([]) == []


def test_merge_spans_multiple_groups():
    """Multiple separate overlapping clusters should each merge independently."""
    spans = [
        {"start": 0, "end": 5},
        {"start": 3, "end": 8},
        {"start": 20, "end": 25},
        {"start": 24, "end": 30},
        {"start": 50, "end": 55},
    ]
    merged = _merge_spans(spans)
    assert merged == [
        {"start": 0, "end": 8},
        {"start": 20, "end": 30},
        {"start": 50, "end": 55},
    ]


def test_redact_no_spans_unchanged():
    """No spans -> text returned unchanged."""
    text = "สวัสดีครับ ที่อยู่ของฉันคือ 123 ถนนสุขุมวิท"
    assert redact(text, []) == text


def test_redact_single_span():
    """A single span is replaced with the mask token."""
    text = "ที่อยู่คือ 123 ถนนสุขุมวิท กรุงเทพ 10110 ครับ"
    start = text.index("123")
    end = text.index("ครับ") - 1  # up to (not including) trailing space
    result = redact(text, [{"start": start, "end": end}])
    assert "[ADDRESS]" in result
    assert "123" not in result
    assert result.startswith("ที่อยู่คือ ")
    assert result.endswith(" ครับ")


def test_redact_multiple_spans():
    """Multiple disjoint spans should each be replaced independently."""
    text = "aaa BBB ccc DDD eee"
    spans = [{"start": 4, "end": 7}, {"start": 12, "end": 15}]
    result = redact(text, spans, mask="X")
    assert result == "aaa X ccc X eee"


def test_redact_overlapping_spans_merged_before_replace():
    """Overlapping spans should produce a single mask, not two."""
    text = "0123456789"
    spans = [{"start": 2, "end": 6}, {"start": 4, "end": 8}]
    result = redact(text, spans, mask="*")
    # merged span covers [2,8) -> "01" + "*" + "89"
    assert result == "01*89"


def test_redact_custom_mask_token():
    """Custom mask string should be used verbatim."""
    text = "call me at 099-999-9999 please"
    start = text.index("099")
    end = start + len("099-999-9999")
    result = redact(text, [{"start": start, "end": end}], mask="<PHONE>")
    assert result == "call me at <PHONE> please"


def test_redact_span_at_start_and_end():
    """Spans touching the very start or end of text should redact correctly."""
    text = "HEADmiddleTAIL"
    spans = [{"start": 0, "end": 4}, {"start": 10, "end": 14}]
    result = redact(text, spans, mask="#")
    assert result == "#middle#"
