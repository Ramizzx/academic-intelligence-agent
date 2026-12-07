import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import build_database
from src.ml.evaluate import load_evaluation, threshold_tradeoff
from src.ml.explain import explain_global, explain_learner
from src.ml.features import (
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    METADATA_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    cohort_splits,
    feature_matrix,
    load_features,
)
from src.ml.predict import apply_policy, classify_risk, load_predictions
from src.ml.train import BASELINE, load_artifact, train_models


@pytest.fixture(scope="module")
def ml_demo(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ml")
    db_path = directory / "academic.duckdb"
    build_database(db_path)
    return db_path, directory


@pytest.fixture(scope="module")
def trained_demo(ml_demo):
    db_path, directory = ml_demo
    train_models(db_path, directory)
    return ml_demo


def test_feature_allowlist_and_chronological_label_availability(ml_demo):
    db_path, _ = ml_demo
    snapshots = load_features(db_path)
    matrix = feature_matrix(snapshots)
    assert tuple(matrix.columns) == FEATURE_COLUMNS
    assert set(matrix).isdisjoint((*METADATA_COLUMNS, TARGET_COLUMN, "target_status"))
    assert snapshots["learner_id"].is_unique
    assert snapshots[TARGET_COLUMN].isna().equals(snapshots["target_status"].eq("Active"))
    assert (snapshots["feature_window_end"] <= snapshots["snapshot_date"]).all()
    assert (snapshots["feature_window_start"] >= snapshots["snapshot_date"] - pd.Timedelta(days=21)).all()
    assert (snapshots["horizon_end_date"] - snapshots["snapshot_date"]).dt.days.eq(HORIZON_DAYS).all()

    splits = cohort_splits(snapshots)
    horizon = pd.Timedelta(days=HORIZON_DAYS)
    for older, newer in ((splits.train, splits.validation), (splits.validation, splits.test)):
        assert set(older["learner_id"]).isdisjoint(newer["learner_id"])
        assert set(older["cohort_id"]).isdisjoint(newer["cohort_id"])
        assert older["snapshot_date"].max() + horizon < newer["snapshot_date"].min()
    assert len(splits.purged) > 0
    assert set(splits.train["cohort_id"]).isdisjoint(splits.test["cohort_id"])


def test_persisted_training_and_active_predictions(trained_demo):
    db_path, directory = trained_demo
    evaluation = load_evaluation(directory)
    artifact = load_artifact(directory)
    predictions = load_predictions(directory)
    snapshots = load_features(db_path)
    assert len(evaluation["models"]) == 4
    assert evaluation["selected_model"] != BASELINE
    assert evaluation["selected_model"] == max(
        (name for name in evaluation["models"] if name != BASELINE),
        key=lambda name: (
            evaluation["models"][name]["validation"]["pr_auc"],
            -evaluation["models"][name]["validation"]["brier"],
        ),
    )
    assert evaluation["models"][BASELINE]["test"]["roc_auc"] == pytest.approx(0.5)
    selected = evaluation["selected_test"]
    assert selected["pr_auc"] > 0
    assert 0 <= selected["brier"] <= 1
    assert np.sum(selected["confusion_matrix"]) == evaluation["splits"]["test"]["learners"]
    assert predictions["dropout_probability"].between(0, 1).all()
    assert set(predictions["learner_id"]) == set(snapshots.loc[snapshots["target_status"].eq("Active"), "learner_id"])
    assert len(predictions) == evaluation["prediction_count"]
    train_numeric = cohort_splits(snapshots).train.loc[:, list(NUMERIC_FEATURES)]
    imputer = artifact.preprocessor.named_transformers_["numeric"].named_steps["simpleimputer"]
    np.testing.assert_allclose(imputer.statistics_, train_numeric.median().fillna(0.0))


def test_risk_threshold_boundaries_and_capacity():
    assert classify_risk(0.30) == "Medium"
    assert classify_risk(0.50) == "High"
    assert classify_risk([0.0, 0.3, 0.5, 1.0]).tolist() == ["Low", "Medium", "High", "High"]
    with pytest.raises(ValueError, match="thresholds"):
        classify_risk(0.20, 0.50, 0.30)
    rows = pd.DataFrame({"learner_id": ["L4", "L3", "L2", "L1"], "dropout_probability": [0.10, 0.60, 0.80, 0.80]})
    queue = apply_policy(rows, capacity=1)
    assert queue["learner_id"].tolist() == ["L1", "L2", "L3", "L4"]
    assert queue["within_capacity"].tolist() == [True, False, False, False]
    assert queue["risk_level"].tolist() == ["High", "High", "High", "Low"]
    tradeoff = threshold_tradeoff([0, 1, 1], [0.8, 0.95, 0.71], 0.7, capacity=1)
    assert tradeoff["precision"] == 1
    assert tradeoff["recall"] == 0.5


def test_selected_model_shap_is_additive(trained_demo):
    db_path, directory = trained_demo
    first = load_predictions(directory).iloc[0]
    explanation = explain_learner(db_path, directory, first["learner_id"])
    contributions = explanation["contributions"]
    assert explanation["dropout_probability"] == pytest.approx(first["dropout_probability"])
    assert set(contributions["feature"]) == set(FEATURE_COLUMNS)
    model = load_artifact(directory)
    rows = load_features(db_path, first["learner_id"])
    transformed = model.preprocessor.transform(feature_matrix(rows))
    raw_probability = model.estimator.predict_proba(transformed)[0, 1]
    raw_expected = raw_probability
    if explanation["output_scale"] == "raw log-odds":
        raw_expected = np.log(raw_probability / (1 - raw_probability))
    assert explanation["explained_value"] == pytest.approx(raw_expected, abs=1e-4)
    assert "next eight weeks" in explanation["summary"]

    global_frame = explain_global(db_path, directory, max_learners=4)
    assert len(global_frame) == len(FEATURE_COLUMNS) * 4
    assert global_frame["contribution"].notna().all()
