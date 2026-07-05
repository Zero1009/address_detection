"""Inference: AddressDetector with sliding-window support for long text.

Heavy deps (torch/transformers) are imported lazily inside methods so this
module can be imported (and its pure helpers unit-tested) without them
installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from thai_addr.censor import redact
from thai_addr.tokenize_align import DEFAULT_ID2LABEL


def _merge_spans(spans: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge overlapping/adjacent character spans, keeping max score and text.

    Args:
        spans: List of {"start", "end", optionally "score", "text"} dicts.
            Need not be pre-sorted.

    Returns:
        List of merged spans sorted by start, each with "start", "end", and
        "score" (max of merged group's scores, default 0.0 if absent).
    """
    if not spans:
        return []

    sorted_spans = sorted(spans, key=lambda s: (s["start"], s["end"]))
    merged: list[dict[str, Any]] = []

    for sp in sorted_spans:
        start, end = sp["start"], sp["end"]
        score = sp.get("score", 0.0)
        if merged and start <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], end)
            merged[-1]["score"] = max(merged[-1]["score"], score)
        else:
            merged.append({"start": start, "end": end, "score": score})

    return merged


def _make_windows(text_len: int, max_chars: int, stride: int) -> list[tuple[int, int]]:
    """Compute (start, end) char windows covering `text_len` with overlap.

    Args:
        text_len: Total character length of the text.
        max_chars: Max characters per window.
        stride: Number of characters to advance between windows (overlap =
            max_chars - stride).

    Returns:
        List of (start, end) windows. Always covers [0, text_len). If
        text_len <= max_chars, returns a single window [0, text_len).
    """
    if text_len <= max_chars:
        return [(0, text_len)]

    windows = []
    start = 0
    while start < text_len:
        end = min(start + max_chars, text_len)
        windows.append((start, end))
        if end >= text_len:
            break
        start += stride
    return windows


@dataclass
class AddressDetector:
    """Detects and censors Thai addresses in text using a token-classification model.

    Construct via `AddressDetector.from_pretrained(dir, config)`. The model
    and tokenizer are held as opaque objects (loaded lazily via
    thai_addr.model) so this class has no import-time dependency on torch.
    """

    model: Any
    tokenizer: Any
    config: dict[str, Any]
    id2label: dict[int, str]

    @classmethod
    def from_pretrained(
        cls, model_dir: str, config: dict[str, Any] | None = None
    ) -> "AddressDetector":
        """Load a trained model + tokenizer from a directory.

        Args:
            model_dir: Path to a directory containing a saved
                AutoModelForTokenClassification + tokenizer.
            config: Optional config dict (loaded via thai_addr.config if not
                given). Used for max_len, threshold, window_stride.

        Returns:
            Ready-to-use AddressDetector instance.
        """
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        from thai_addr.config import load_config

        if config is None:
            config = load_config()

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForTokenClassification.from_pretrained(model_dir)
        model.eval()

        id2label = getattr(model.config, "id2label", None) or DEFAULT_ID2LABEL
        id2label = {int(k): v for k, v in id2label.items()}

        return cls(model=model, tokenizer=tokenizer, config=config, id2label=id2label)

    def _predict_window(self, text: str) -> tuple[list[dict[str, Any]], float]:
        """Run the model on a single window of text (must fit within max_len).

        Returns:
            (spans, max_b_addr_prob) where spans is a list of
            {"start", "end", "score"} in the window's local char coordinates.
        """
        import torch

        from thai_addr.tokenize_align import labels_to_spans

        max_len = self.config.get("max_len", 416)
        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        offsets = encoding.pop("offset_mapping")[0].tolist()

        with torch.no_grad():
            outputs = self.model(**encoding)
            logits = outputs.logits[0]
            probs = torch.softmax(logits, dim=-1)

        label_ids = torch.argmax(probs, dim=-1).tolist()

        label2id = {v: k for k, v in self.id2label.items()}
        b_addr_id = label2id.get("B-ADDR", 1)
        max_b_prob = float(probs[:, b_addr_id].max().item()) if probs.numel() else 0.0

        raw_spans = labels_to_spans(offsets, label_ids, self.id2label)

        # Attach per-span score = max B-ADDR/I-ADDR prob within that span's tokens.
        spans_with_score = []
        for sp in raw_spans:
            score = 0.0
            for (start, end), probs_row in zip(offsets, probs.tolist()):
                if start == 0 and end == 0:
                    continue
                if max(start, sp["start"]) < min(end, sp["end"]):
                    b_p = probs_row[b_addr_id]
                    score = max(score, b_p)
            spans_with_score.append(
                {"start": sp["start"], "end": sp["end"], "score": score}
            )

        return spans_with_score, max_b_prob

    def predict(self, text: str) -> dict[str, Any]:
        """Predict address spans in `text`, using a sliding window if too long.

        Args:
            text: Input text (any length).

        Returns:
            {"has_address": bool, "score": float, "spans": [{"start", "end",
            "text"}]} where score is the max B-ADDR probability seen across
            all windows and has_address is score >= configured threshold.
        """
        max_len = self.config.get("max_len", 416)
        infer_cfg = self.config.get("infer", {})
        threshold = infer_cfg.get("threshold", 0.5)
        stride = infer_cfg.get("window_stride", 350)

        # Approximate char budget per window: reserve some room for
        # subword expansion vs. char count; use max_len - 2 (special tokens)
        # as a rough char cap since Thai subwords are often <=1 char/token
        # in the worst case, but typically longer. This keeps windows safely
        # within max_len tokens for the tokenizer to truncate if needed.
        max_chars = max(1, (max_len - 2))

        windows = _make_windows(len(text), max_chars, stride)

        all_spans: list[dict[str, Any]] = []
        max_score = 0.0

        for w_start, w_end in windows:
            window_text = text[w_start:w_end]
            spans, window_max = self._predict_window(window_text)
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
        result_spans = [
            {"start": sp["start"], "end": sp["end"], "text": text[sp["start"] : sp["end"]]}
            for sp in merged
        ]

        return {
            "has_address": max_score >= threshold,
            "score": max_score,
            "spans": result_spans,
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run `predict` over a list of texts.

        Args:
            texts: List of input texts.

        Returns:
            List of prediction dicts, one per input text.
        """
        return [self.predict(t) for t in texts]

    def censor(self, text: str, mask: str = "[ADDRESS]") -> str:
        """Predict addresses in `text` and redact them.

        Args:
            text: Input text.
            mask: Replacement string for detected address spans.

        Returns:
            Text with detected address spans replaced by `mask`.
        """
        result = self.predict(text)
        return redact(text, result["spans"], mask=mask)
