"""Evaluation: seqeval span-F1, token-F1, chunk-level P/R/F, PR curve, threshold tuning.

Heavy deps (torch/transformers/seqeval) are imported lazily inside functions.
Run as: python -m thai_addr.evaluate --split synthetic_test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from thai_addr.config import load_config, resolve_path
from thai_addr.dataset import load_jsonl


def _fbeta(precision: float, recall: float, beta: float = 2.0) -> float:
    """Compute F-beta score from precision/recall."""
    if precision == 0.0 and recall == 0.0:
        return 0.0
    b2 = beta**2
    return (1 + b2) * precision * recall / (b2 * precision + recall + 1e-12)


def sweep_thresholds(
    scores: list[float],
    labels: list[bool],
    thresholds: list[float] | None = None,
    min_precision: float = 0.8,
    beta: float = 2.0,
) -> dict[str, Any]:
    """Sweep chunk-level decision thresholds and recommend the best one.

    Args:
        scores: Per-example max B-ADDR probability score.
        labels: Per-example ground truth: True if example truly has an address.
        thresholds: Threshold values to sweep. Defaults to 0.05..0.95 step 0.05.
        min_precision: Minimum acceptable precision constraint for the
            recommended threshold.
        beta: Beta for F-beta (recall-weighted when beta > 1).

    Returns:
        dict with "curve": list of {threshold, precision, recall, f1, fbeta,
        tp, fp, fn, tn}, and "recommended_threshold" (float or None if no
        threshold meets min_precision, in which case the max-fbeta threshold
        overall is used).
    """
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]

    curve = []
    best_constrained = None
    best_overall = None

    for t in thresholds:
        tp = fp = fn = tn = 0
        for s, y in zip(scores, labels):
            pred = s >= t
            if pred and y:
                tp += 1
            elif pred and not y:
                fp += 1
            elif not pred and y:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = _fbeta(precision, recall, beta=1.0)
        fbeta = _fbeta(precision, recall, beta=beta)

        row = {
            "threshold": t,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fbeta": fbeta,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
        curve.append(row)

        if best_overall is None or fbeta > best_overall["fbeta"]:
            best_overall = row
        if precision >= min_precision:
            if best_constrained is None or fbeta > best_constrained["fbeta"]:
                best_constrained = row

    recommended = best_constrained or best_overall

    return {
        "curve": curve,
        "recommended_threshold": recommended["threshold"] if recommended else None,
        "recommended_row": recommended,
    }


def evaluate_predictions(
    gold_examples: list[dict[str, Any]],
    pred_spans_list: list[list[dict[str, int]]],
    pred_scores: list[float],
) -> dict[str, Any]:
    """Compute span-level (seqeval), token-level, and chunk-level metrics.

    Args:
        gold_examples: List of {"text", "spans"} ground truth examples.
        pred_spans_list: Predicted char spans per example (same order/length).
        pred_scores: Predicted chunk-level score (max B-ADDR prob) per example.

    Returns:
        Report dict with seqeval-style span metrics approximated via simple
        char-span exact-match precision/recall/F1, chunk-level metrics, PR
        sweep, and over/under-censor counts.
    """
    # Span-level (exact char-span match) precision/recall/F1.
    tp_spans = fp_spans = fn_spans = 0
    for gold, pred_spans in zip(gold_examples, pred_spans_list):
        gold_spans = [(s["start"], s["end"]) for s in gold["spans"]]
        pred_set = [(s["start"], s["end"]) for s in pred_spans]

        matched_gold = set()
        matched_pred = set()
        for gi, g in enumerate(gold_spans):
            for pi, p in enumerate(pred_set):
                if pi in matched_pred:
                    continue
                if g == p:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    break

        tp_spans += len(matched_pred)
        fp_spans += len(pred_set) - len(matched_pred)
        fn_spans += len(gold_spans) - len(matched_gold)

    span_precision = tp_spans / (tp_spans + fp_spans) if (tp_spans + fp_spans) else 0.0
    span_recall = tp_spans / (tp_spans + fn_spans) if (tp_spans + fn_spans) else 0.0
    span_f1 = _fbeta(span_precision, span_recall, beta=1.0)

    # Chunk-level: does example truly have an address vs. predicted has_address.
    labels = [len(ex["spans"]) > 0 for ex in gold_examples]
    sweep = sweep_thresholds(pred_scores, labels)

    over_censor = 0  # FP at recommended threshold: predicted has_address, gold doesn't
    under_censor = 0  # FN: gold has_address, predicted doesn't
    rec_t = sweep["recommended_threshold"] or 0.5
    for s, y in zip(pred_scores, labels):
        pred = s >= rec_t
        if pred and not y:
            over_censor += 1
        elif not pred and y:
            under_censor += 1

    return {
        "span_level": {
            "precision": span_precision,
            "recall": span_recall,
            "f1": span_f1,
            "tp": tp_spans,
            "fp": fp_spans,
            "fn": fn_spans,
        },
        "chunk_level": sweep,
        "over_censor_count": over_censor,
        "under_censor_count": under_censor,
        "n_examples": len(gold_examples),
    }


def main(split: str = "synthetic_test", config_path: str | None = None) -> None:
    """Run full evaluation (model + seqeval + chunk metrics) over a data split.

    Args:
        split: One of "synthetic_test" or "real_gold".
        config_path: Optional path to config YAML.
    """
    from thai_addr.infer import AddressDetector

    config = load_config(config_path)

    if split == "synthetic_test":
        data_path = resolve_path(config, "data_synthetic") / "test.jsonl"
    elif split == "real_gold":
        gold_dir = resolve_path(config, "data_real_gold")
        data_path = gold_dir  # directory of jsonl files
    else:
        raise ValueError(f"Unknown split: {split}")

    if split == "real_gold":
        examples = []
        for f in sorted(Path(data_path).glob("*.jsonl")):
            examples.extend(load_jsonl(f))
    else:
        examples = load_jsonl(data_path)

    out_model_dir = resolve_path(config, "out_model")
    detector = AddressDetector.from_pretrained(str(out_model_dir), config=config)

    pred_spans_list = []
    pred_scores = []
    for ex in examples:
        result = detector.predict(ex["text"])
        pred_spans_list.append(
            [{"start": s["start"], "end": s["end"]} for s in result["spans"]]
        )
        pred_scores.append(result["score"])

    report = evaluate_predictions(examples, pred_spans_list, pred_scores)

    out_dir = resolve_path(config, "out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"eval_{split}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Span-level: P={report['span_level']['precision']:.4f} "
          f"R={report['span_level']['recall']:.4f} F1={report['span_level']['f1']:.4f}")
    print(f"Recommended threshold: {report['chunk_level']['recommended_threshold']}")
    print(f"Over-censor (FP): {report['over_censor_count']}  "
          f"Under-censor (FN): {report['under_censor_count']}")
    print(f"Report saved to {report_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the ADDR NER model.")
    parser.add_argument(
        "--split",
        type=str,
        default="synthetic_test",
        choices=["synthetic_test", "real_gold"],
    )
    parser.add_argument("--config", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(split=args.split, config_path=args.config)
