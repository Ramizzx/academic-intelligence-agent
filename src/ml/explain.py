"""Model-specific SHAP values for the trained, uncalibrated decision function."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import DMatrix, XGBClassifier

from src.ml.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FEATURE_LABELS, feature_matrix, load_features
from src.ml.predict import DEFAULT_HIGH_THRESHOLD, DEFAULT_MEDIUM_THRESHOLD, classify_risk
from src.ml.train import ModelArtifact, load_artifact


def _shap_values(artifact: ModelArtifact, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    estimator = artifact.estimator
    matrix = artifact.preprocessor.transform(feature_matrix(rows))
    if isinstance(estimator, LogisticRegression):
        import shap

        shap_result = shap.LinearExplainer(estimator, artifact.background)(matrix)
        contributions = np.asarray(shap_result.values)
        baseline = np.asarray(shap_result.base_values)
        output_scale = "raw log-odds"
    elif isinstance(estimator, XGBClassifier):
        # The native TreeSHAP output includes the base margin as its last column.
        native = estimator.get_booster().predict(DMatrix(matrix, nthread=2), pred_contribs=True)
        contributions, baseline = native[:, :-1], native[:, -1]
        output_scale = "raw log-odds"
    else:
        import shap

        shap_result = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")(matrix)
        contributions = np.asarray(shap_result.values)[:, :, 1]
        baseline = np.asarray(shap_result.base_values)[:, 1]
        output_scale = "uncalibrated probability"

    encoded_names = artifact.preprocessor.get_feature_names_out().tolist()
    columns = []
    for feature in FEATURE_COLUMNS:
        if feature in CATEGORICAL_FEATURES:
            matching = [index for index, name in enumerate(encoded_names) if name.startswith(f"{feature}_")]
        else:
            matching = [encoded_names.index(feature)]
        columns.append(contributions[:, matching].sum(axis=1))
    return np.column_stack(columns), baseline, output_scale


def _display_value(feature: str, value) -> str:
    if pd.isna(value):
        return "unavailable"
    if feature in CATEGORICAL_FEATURES:
        return str(value)
    if feature.endswith("_rate"):
        return f"{value:.0%}"
    return f"{value:.1f}".removesuffix(".0")


def explain_learner(
    db_path: str | Path,
    artifacts_dir: str | Path,
    learner_id: str,
    *,
    medium_threshold: float = DEFAULT_MEDIUM_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
) -> dict:
    artifact = load_artifact(artifacts_dir)
    rows = load_features(db_path, learner_id)
    rows = rows.loc[rows["target_status"].eq("Active")]
    if rows.empty:
        raise LookupError(f"No active risk prediction is available for learner {learner_id}.")

    values, baseline, output_scale = _shap_values(artifact, rows)
    dropout_probability = float(artifact.predict_proba(feature_matrix(rows))[0])
    risk = classify_risk(dropout_probability, medium_threshold, high_threshold)
    raw = rows.iloc[0]
    contributions = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "feature_label": list(FEATURE_LABELS.values()),
            "value": [raw[feature] for feature in FEATURE_COLUMNS],
            "display_value": [_display_value(feature, raw[feature]) for feature in FEATURE_COLUMNS],
            "contribution": values[0],
        }
    )
    contributions = contributions.sort_values("contribution", key=lambda column: column.abs(), ascending=False)
    direction_sentences = []
    for direction, condition in (
        ("increased", contributions["contribution"] > 0), ("reduced", contributions["contribution"] < 0)
    ):
        top = contributions.loc[condition].head(2)
        if not top.empty:
            signals = " and ".join(f"{row.feature_label.lower()} ({row.display_value})" for row in top.itertuples())
            direction_sentences.append(f"{signals[0].upper() + signals[1:]} {direction} the model score.")
    summary = " ".join(
        [
            f"The model estimates a {dropout_probability:.1%} probability of dropout in the next eight weeks ({risk.lower()} risk).",
            *direction_sentences,
            "These signals explain the model score. Causal effects require separate evidence.",
        ]
    )
    return {
        "learner_id": learner_id,
        "dropout_probability": dropout_probability,
        "risk_level": risk,
        "base_value": float(baseline[0]),
        "explained_value": float(baseline[0] + values[0].sum()),
        "output_scale": output_scale,
        "calibrated": artifact.calibrator is not None,
        "contributions": contributions.reset_index(drop=True),
        "summary": summary,
    }


def explain_global(db_path: str | Path, artifacts_dir: str | Path, max_learners: int = 160) -> pd.DataFrame:
    if max_learners < 1:
        raise ValueError("The SHAP sample size must be positive.")
    artifact = load_artifact(artifacts_dir)
    rows = load_features(db_path)
    active = rows.loc[rows["target_status"].eq("Active")]
    if active.empty:
        raise LookupError("No active learner snapshots are available to explain.")
    active = active.sample(n=min(len(active), max_learners), random_state=42)
    values, _, output_scale = _shap_values(artifact, active)
    contribution_rows = []
    for index, feature in enumerate(FEATURE_COLUMNS):
        numeric = pd.to_numeric(active[feature], errors="coerce")
        minimum, maximum = numeric.min(), numeric.max()
        relative = (numeric - minimum) / (maximum - minimum) if maximum > minimum else numeric.where(numeric.isna(), 0.5)
        contribution_rows.append(
            pd.DataFrame(
                {
                    "learner_id": active["learner_id"],
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature],
                    "value": active[feature],
                    "numeric_value": numeric,
                    "relative_value": relative,
                    "contribution": values[:, index],
                    "output_scale": output_scale,
                }
            )
        )
    return pd.concat(contribution_rows, ignore_index=True)
