"""Probability diagnostics and threshold/capacity trade-offs."""

import json
from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


EVALUATION_FILE = "evaluation.json"
COMPARISON_THRESHOLD = 0.50
DEFAULT_THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def threshold_tradeoff(outcomes, probabilities, threshold: float, capacity: int | None = None) -> dict:
    """Evaluate a fixed alert threshold, optionally limiting outreach to a top-K queue."""
    if not 0 <= threshold <= 1:
        raise ValueError("A probability threshold must be in [0, 1].")
    if capacity is not None and capacity < 0:
        raise ValueError("Capacity must be non-negative.")
    outcomes = np.asarray(outcomes, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if outcomes.ndim != 1 or outcomes.shape != probabilities.shape:
        raise ValueError("Outcomes and probabilities must be one-dimensional and aligned.")

    alerted = np.flatnonzero(probabilities >= threshold)
    if capacity is not None:
        ranking = np.argsort(-probabilities[alerted], kind="stable")
        alerted = alerted[ranking[:capacity]]
    true_positives = int(outcomes[alerted].sum())
    positives = int(outcomes.sum())
    return {
        "threshold": float(threshold),
        "precision": true_positives / len(alerted) if len(alerted) else 0.0,
        "recall": true_positives / positives if positives else 0.0,
        "alerts": len(alerted),
        "true_positives": true_positives,
        "false_positives": len(alerted) - true_positives,
        "false_negatives": positives - true_positives,
    }


def binary_metrics(outcomes, probabilities, threshold: float = COMPARISON_THRESHOLD) -> dict:
    outcomes = np.asarray(outcomes, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    classes = probabilities >= threshold
    observed, predicted = calibration_curve(outcomes, probabilities, n_bins=8, strategy="quantile")
    return {
        "accuracy": float(accuracy_score(outcomes, classes)),
        "precision": float(precision_score(outcomes, classes, zero_division=0)),
        "recall": float(recall_score(outcomes, classes, zero_division=0)),
        "f1": float(f1_score(outcomes, classes, zero_division=0)),
        "roc_auc": float(roc_auc_score(outcomes, probabilities)) if len(np.unique(outcomes)) == 2 else None,
        "pr_auc": float(average_precision_score(outcomes, probabilities)) if outcomes.any() else 0.0,
        "brier": float(brier_score_loss(outcomes, probabilities)),
        "prevalence": float(outcomes.mean()),
        "confusion_matrix": confusion_matrix(outcomes, classes, labels=[0, 1]).tolist(),
        "calibration_curve": [
            {"mean_predicted": float(x), "observed_rate": float(y)}
            for x, y in zip(predicted, observed, strict=True)
        ],
        "thresholds": [threshold_tradeoff(outcomes, probabilities, cutoff) for cutoff in DEFAULT_THRESHOLDS],
    }


def load_evaluation(artifacts_dir: str | Path) -> dict:
    return json.loads((Path(artifacts_dir) / EVALUATION_FILE).read_text(encoding="utf-8"))
