"""Redact character spans from text with a mask token. Pure, no dependencies."""

from __future__ import annotations

from typing import Any, Sequence


def _merge_spans(spans: Sequence[dict[str, Any]]) -> list[dict[str, int]]:
    """Sort and merge overlapping or adjacent spans.

    Args:
        spans: Iterable of {"start": int, "end": int, ...} dicts. Extra keys
            are ignored/dropped in the output.

    Returns:
        List of merged {"start": int, "end": int} dicts, sorted by start,
        with no overlaps and adjacent spans (end == next start) merged too.
    """
    if not spans:
        return []

    sorted_spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
    merged: list[dict[str, int]] = []

    for sp in sorted_spans:
        start, end = sp["start"], sp["end"]
        if end < start:
            continue
        if merged and start <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], end)
        else:
            merged.append({"start": start, "end": end})

    return merged


def redact(
    text: str, spans: Sequence[dict[str, Any]], mask: str = "[ADDRESS]"
) -> str:
    """Replace each (merged) span in `text` with `mask`.

    Args:
        text: Original text.
        spans: List of {"start": int, "end": int} char spans to redact.
            Overlapping/adjacent spans are merged before replacement.
        mask: Replacement string for each redacted span.

    Returns:
        New string with spans replaced by `mask`. If spans is empty, returns
        `text` unchanged.
    """
    merged = _merge_spans(spans)
    if not merged:
        return text

    pieces: list[str] = []
    cursor = 0
    for sp in merged:
        start = max(0, min(sp["start"], len(text)))
        end = max(0, min(sp["end"], len(text)))
        if start < cursor:
            # Defensive: skip spans that would go backwards after clamping.
            continue
        pieces.append(text[cursor:start])
        pieces.append(mask)
        cursor = end

    pieces.append(text[cursor:])
    return "".join(pieces)
