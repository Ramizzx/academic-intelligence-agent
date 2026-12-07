"""Score active learner snapshots and apply an academic operations queue policy."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_HIGH, DEFAULT_MEDIUM
from src.ml.features import FEATURE_COLUMNS, METADATA_COLUMNS, feature_matrix


PREDICTIONS_FILE = "predictions.csv"
DEFAULT_MEDIUM_THRESHOLD = DEFAULT_MEDIUM
DEFAULT_HIGH_THRESHOLD = DEFAULT_HIGH


def classify_risk(
    probabilities,
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
):
    if not 0 <= medium_threshold < high_threshold <= 1:
        raise ValueError("Risk thresholds must satisfy 0 ≤ medium < high ≤ 1.")
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Risk classification requires finite probabilities in [0, 1].")
    risk = np.select(
        [probabilities >= high_threshold, probabilities >= medium_threshold],
        ["High", "Medium"],
        default="Low",
    )
    return risk.item() if risk.ndim == 0 else risk


def apply_policy(
    predictions: pd.DataFrame,
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
    capacity: int | None = None,
) -> pd.DataFrame:
    if capacity is not None and capacity < 0:
        raise ValueError("Intervention capacity must be non-negative.")
    result = predictions.sort_values(["dropout_probability", "learner_id"], ascending=[False, True]).copy()
    result["risk_level"] = classify_risk(result["dropout_probability"], medium_threshold, high_threshold)
    result["priority"] = np.arange(1, len(result) + 1)
    result["within_capacity"] = result["risk_level"].eq("High")
    if capacity is not None:
        result["within_capacity"] &= result["priority"].le(capacity)
    return result.reset_index(drop=True)


def score_active(artifact, rows: pd.DataFrame) -> pd.DataFrame:
    active = rows.loc[rows["target_status"].eq("Active"), list((*METADATA_COLUMNS, *FEATURE_COLUMNS))].copy()
    active["dropout_probability"] = artifact.predict_proba(feature_matrix(active)) if len(active) else []
    return apply_policy(active)


def load_predictions(artifacts_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(
        Path(artifacts_dir) / PREDICTIONS_FILE,
        dtype={"learner_id": str, "cohort_id": str},
        parse_dates=["snapshot_date", "enrollment_date", "horizon_end_date", "feature_window_start", "feature_window_end"],
    )
