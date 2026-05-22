"""Evaluation utilities for binary suspicious-payment detection."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def evaluate_predictions(y_true, y_score, threshold: float = 0.50) -> Dict[str, float]:
    """Evaluate probabilistic scores with classification metrics."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics.update({"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)})
    return metrics


def print_metrics(title: str, metrics: Dict[str, float]) -> None:
    """Pretty-print metrics to the console."""
    print(f"\n{title}:")
    for key in ["roc_auc", "average_precision", "precision", "recall", "f1"]:
        print(f"  {key}: {metrics[key]:.3f}")
    print(
        "  confusion_matrix: "
        f"TN={metrics['true_negative']}, FP={metrics['false_positive']}, "
        f"FN={metrics['false_negative']}, TP={metrics['true_positive']}"
    )
