"""Model feature allowlist and label-availability-aware cohort splits."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.database import connect
from src.data.generate_data import PREDICTION_HORIZON_DAYS


FEATURE_LABELS = {
    "attendance_rate": "Attendance rate",
    "recorded_hours": "Recorded content hours",
    "assignment_completion_rate": "Assignment completion rate",
    "overdue_assignments": "Overdue assignments",
    "assessment_score": "Assessment score",
    "assessment_attempts": "Assessment attempts",
    "days_since_last_login": "Days since last login",
    "weekly_learning_hours": "Weekly learning hours",
    "mentor_interactions": "Mentor interactions",
    "support_tickets": "Support tickets",
    "feedback_rating": "Feedback rating",
    "engagement_trend": "Recent change in weekly learning hours",
    "previous_interventions": "Previous interventions",
    "program_name": "Academic program",
}
FEATURE_COLUMNS = tuple(FEATURE_LABELS)
NUMERIC_FEATURES = FEATURE_COLUMNS[:-1]
CATEGORICAL_FEATURES = ("program_name",)
METADATA_COLUMNS = (
    "learner_id", "cohort_id", "cohort_name", "enrollment_date", "snapshot_date", "horizon_end_date",
    "observed_weeks", "feature_window_start", "feature_window_end",
)
TARGET_COLUMN = "dropout_label"
HORIZON_DAYS = PREDICTION_HORIZON_DAYS


@dataclass
class CohortSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    purged: pd.DataFrame


def load_features(db_path: str | Path, learner_id: str | None = None) -> pd.DataFrame:
    columns = (*METADATA_COLUMNS, "target_status", TARGET_COLUMN, *FEATURE_COLUMNS)
    condition = "WHERE learner_id = ?" if learner_id is not None else ""
    parameters = [learner_id] if learner_id is not None else []
    with connect(db_path, read_only=True) as connection:
        return connection.execute(
            f"SELECT {', '.join(columns)} FROM vw_dropout_features {condition} ORDER BY learner_id", parameters
        ).df()


def feature_matrix(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.loc[:, list(FEATURE_COLUMNS)]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()),
                list(NUMERIC_FEATURES),
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        verbose_feature_names_out=False,
    )


def cohort_splits(rows: pd.DataFrame, heldout_cohorts: int = 2) -> CohortSplits:
    """Hold out the newest cohorts and purge each preceding label horizon."""
    if heldout_cohorts < 2:
        raise ValueError("At least two cohorts are required in validation and test.")
    if rows["learner_id"].duplicated().any():
        raise ValueError("The feature view must contain one snapshot per learner.")

    history = rows.loc[rows[TARGET_COLUMN].notna()].copy()
    if history.empty or not history[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Historical learners must have binary dropout outcomes.")
    if (
        history["target_status"].eq("Active").any()
        or rows.loc[rows[TARGET_COLUMN].isna(), "target_status"].ne("Active").any()
    ):
        raise ValueError("Dropout labels must be restricted to mature historical learners.")

    history["snapshot_date"] = pd.to_datetime(history["snapshot_date"])
    cohorts = history.groupby("cohort_id").agg(first=("snapshot_date", "min"), labels_mature=("horizon_end_date", "max"))
    cohorts = cohorts.sort_values(["first", "cohort_id"])
    if len(cohorts) < 2 * heldout_cohorts + 1:
        raise ValueError("The dataset has too few historical cohorts for a chronological split.")

    test_ids = cohorts.tail(heldout_cohorts).index
    test_start = cohorts.loc[test_ids, "first"].min()
    validation_ids = cohorts.loc[cohorts["labels_mature"] < test_start].tail(heldout_cohorts).index
    if len(validation_ids) < heldout_cohorts:
        raise ValueError("Too few validation cohorts mature before testing starts.")
    validation_start = cohorts.loc[validation_ids, "first"].min()
    train_ids = cohorts.loc[cohorts["labels_mature"] < validation_start].index

    train = history.loc[history["cohort_id"].isin(train_ids)]
    validation = history.loc[history["cohort_id"].isin(validation_ids)]
    test = history.loc[history["cohort_id"].isin(test_ids)]
    purged = history.loc[~history["cohort_id"].isin([*train_ids, *validation_ids, *test_ids])]
    if any(frame[TARGET_COLUMN].nunique() != 2 for frame in (train, validation, test)):
        raise ValueError("Each model split must contain both dropout classes.")
    return CohortSplits(train, validation, test, purged)
