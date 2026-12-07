"""Fit candidate models, select on validation results and publish reproducible artifacts."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier

from src.ml.evaluate import COMPARISON_THRESHOLD, EVALUATION_FILE, binary_metrics
from src.ml.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    HORIZON_DAYS,
    METADATA_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    cohort_splits,
    feature_matrix,
    load_features,
    make_preprocessor,
)
from src.ml.predict import DEFAULT_HIGH_THRESHOLD, DEFAULT_MEDIUM_THRESHOLD, PREDICTIONS_FILE, score_active


MODEL_FILE = "model.joblib"
SCHEMA_FILE = "feature_schema.json"
MODEL_CONFIG_FILE = "model_config.json"
BASELINE = "Dummy Classifier"
SEED = 42


def _log_odds(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


@dataclass
class ModelArtifact:
    model_name: str
    model_version: str
    trained_at: str
    preprocessor: ColumnTransformer
    estimator: Any
    calibrator: LogisticRegression | None
    background: np.ndarray

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        matrix = self.preprocessor.transform(features)
        raw = self.estimator.predict_proba(matrix)[:, 1]
        if self.calibrator is None:
            return raw
        return self.calibrator.predict_proba(_log_odds(raw))[:, 1]


def _candidates(y_train: np.ndarray, seed: int) -> dict:
    return {
        BASELINE: DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(class_weight="balanced", C=0.55, max_iter=500, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=9,
            min_samples_leaf=12,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=3,
            min_child_weight=8,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()),
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
        ),
    }


def _split_description(rows: pd.DataFrame) -> dict:
    return {
        "learners": len(rows),
        "cohorts": sorted(rows["cohort_id"].unique().tolist()),
        "first_snapshot": None if rows.empty else rows["snapshot_date"].min().date().isoformat(),
        "last_snapshot": None if rows.empty else rows["snapshot_date"].max().date().isoformat(),
        "prevalence": None if rows.empty else float(rows[TARGET_COLUMN].mean()),
    }


def _json_parameters(estimator) -> dict:
    return {
        name: "NaN" if isinstance(value, float) and np.isnan(value) else value
        for name, value in estimator.get_params().items()
    }


def _validate_calibration(probability: np.ndarray, validation: pd.DataFrame):
    dates = validation.groupby("cohort_id")["snapshot_date"].min().sort_values()
    calibration_cohort = dates.index[0]
    fit_mask = validation["cohort_id"].eq(calibration_cohort).to_numpy()
    outcomes = validation[TARGET_COLUMN].to_numpy(dtype=int)
    holdout_y = outcomes[~fit_mask]
    holdout_raw = probability[~fit_mask]
    report = {
        "method": "None",
        "fit_cohorts": [calibration_cohort],
        "comparison_cohorts": dates.index[1:].tolist(),
        "uncalibrated_brier": float(brier_score_loss(holdout_y, holdout_raw)),
        "candidate_brier": None,
        "minimum_brier_improvement": 0.002,
    }
    calibrator = None
    holdout_probability = holdout_raw
    if len(np.unique(outcomes[fit_mask])) == 2:
        candidate = LogisticRegression().fit(_log_odds(probability[fit_mask]), outcomes[fit_mask])
        calibrated = candidate.predict_proba(_log_odds(holdout_raw))[:, 1]
        report["candidate_brier"] = float(brier_score_loss(holdout_y, calibrated))
        if report["uncalibrated_brier"] - report["candidate_brier"] >= report["minimum_brier_improvement"]:
            calibrator = candidate
            holdout_probability = calibrated
            report["method"] = "Sigmoid on raw log-odds"
    return calibrator, report, holdout_y, holdout_probability


def train_models(db_path: str | Path, artifacts_dir: str | Path, seed: int = SEED) -> dict:
    rows = load_features(db_path)
    splits = cohort_splits(rows)
    preprocessor = make_preprocessor()
    x_train = preprocessor.fit_transform(feature_matrix(splits.train))
    x_validation = preprocessor.transform(feature_matrix(splits.validation))
    y_train = splits.train[TARGET_COLUMN].to_numpy(dtype=int)
    y_validation = splits.validation[TARGET_COLUMN].to_numpy(dtype=int)

    candidates = _candidates(y_train, seed)
    evaluation: dict[str, dict] = {}
    validation_probabilities = {}
    for name, estimator in candidates.items():
        estimator.fit(x_train, y_train)
        probabilities = estimator.predict_proba(x_validation)[:, 1]
        validation_probabilities[name] = probabilities
        evaluation[name] = {"validation": binary_metrics(y_validation, probabilities)}

    selected_name = max(
        (name for name in candidates if name != BASELINE),
        key=lambda name: (evaluation[name]["validation"]["pr_auc"], -evaluation[name]["validation"]["brier"]),
    )
    calibrator, calibration, validation_y, validation_probability = _validate_calibration(
        validation_probabilities[selected_name], splits.validation
    )
    x_test = preprocessor.transform(feature_matrix(splits.test))
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=int)
    for name, estimator in candidates.items():
        evaluation[name]["test"] = binary_metrics(y_test, estimator.predict_proba(x_test)[:, 1])

    configuration = {
        "seed": seed,
        "horizon_days": HORIZON_DAYS,
        "heldout_cohorts_per_split": 2,
        "selection_metric": "Validation average precision (PR-AUC), then lower Brier score",
        "comparison_threshold": COMPARISON_THRESHOLD,
        "default_risk_policy": {
            "medium_threshold": DEFAULT_MEDIUM_THRESHOLD,
            "high_threshold": DEFAULT_HIGH_THRESHOLD,
        },
        "calibration": calibration,
        "candidate_parameters": {name: _json_parameters(estimator) for name, estimator in candidates.items()},
    }
    sha = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes())
    sha.update(json.dumps(configuration, sort_keys=True).encode())
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    background_rows = np.random.default_rng(seed).choice(len(x_train), size=min(100, len(x_train)), replace=False)
    artifact = ModelArtifact(
        model_name=selected_name,
        model_version=sha.hexdigest()[:12],
        trained_at=trained_at,
        preprocessor=preprocessor,
        estimator=candidates[selected_name],
        calibrator=calibrator,
        background=x_train[background_rows],
    )
    test_probabilities = artifact.predict_proba(feature_matrix(splits.test))
    predictions = score_active(artifact, rows)
    result = {
        "synthetic": True,
        "selected_model": selected_name,
        "selected_validation": binary_metrics(validation_y, validation_probability),
        "selected_test": binary_metrics(y_test, test_probabilities),
        "models": evaluation,
        "splits": {name: _split_description(getattr(splits, name)) for name in ("train", "validation", "test", "purged")},
        "calibration": calibration,
        "trained_at": artifact.trained_at,
        "model_version": artifact.model_version,
        "prediction_count": len(predictions),
        "test_outcomes": y_test.tolist(),
        "test_probabilities": test_probabilities.tolist(),
    }

    feature_schema = {
        "model_version": artifact.model_version,
        "model_inputs": [{"name": key, "label": FEATURE_LABELS[key]} for key in FEATURE_COLUMNS],
        "numeric_columns": NUMERIC_FEATURES,
        "categorical_columns": CATEGORICAL_FEATURES,
        "metadata_columns": METADATA_COLUMNS,
        "target_column": TARGET_COLUMN,
        "transformed_columns": preprocessor.get_feature_names_out().tolist(),
    }
    destination = Path(artifacts_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temporary:
        stage = Path(temporary)
        for name, payload in (
            (EVALUATION_FILE, result), (SCHEMA_FILE, feature_schema), (MODEL_CONFIG_FILE, configuration)
        ):
            (stage / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        predictions.to_csv(stage / PREDICTIONS_FILE, index=False)
        joblib.dump(artifact, stage / MODEL_FILE, compress=3)
        for name in (EVALUATION_FILE, SCHEMA_FILE, MODEL_CONFIG_FILE, PREDICTIONS_FILE, MODEL_FILE):
            (stage / name).replace(destination / name)
    return result


def load_artifact(artifacts_dir: str | Path) -> ModelArtifact:
    """Read the trusted local artifact generated by bootstrap."""
    return joblib.load(Path(artifacts_dir) / MODEL_FILE)
