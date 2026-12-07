from datetime import timedelta

import pandas as pd
import pytest

from src.analytics.metrics import Filters, assessment_performance, get_kpis, weekly_engagement
from src.analytics.root_cause import investigate_kpi_change
from src.data.database import connect
from src.data.generate_data import AS_OF_DATE, FIRST_COHORT_DATE, generate_data
from src.data.ingestion import DataQualityError, build_database, read_quality


@pytest.fixture(scope="module")
def warehouse(tmp_path_factory):
    db = tmp_path_factory.mktemp("data") / "demo.duckdb"
    build_database(db)
    return db


def test_synthetic_data_is_reproducible_and_relational():
    source = generate_data()
    again = generate_data()
    for name in source:
        pd.testing.assert_frame_equal(source[name], again[name])
    assert len(source["learners"]) == 5000
    assert len(source["cohorts"]) == 25
    assert len(source["programs"]) == 6
    assert set(source["enrollments"]["target_status"]) == {"Active", "Completed", "Dropped out"}
    assert source["engagement_events"]["week_start"].min().date() == FIRST_COHORT_DATE
    assert source["engagement_events"]["week_start"].max().date() == AS_OF_DATE


def test_validation_reconciles_and_rejects_bad_publish(warehouse):
    previous = read_quality(warehouse)
    assert previous["status"] == "passed"
    assert previous["records_processed"] == sum(previous["rows_by_table"].values())
    assert all(counts["source"] == counts["raw"] == counts["validated"] for counts in previous["reconciliation"].values())

    with pytest.raises(DataQualityError) as error:
        build_database(warehouse, inject_error=True)
    report = error.value.report
    assert report["duplicate_records"] == 1
    assert report["invalid_records"] == 1
    assert {"attendance_events: duplicates", "attendance_events: valid values"} <= set(report["failed_rules"])
    assert read_quality(warehouse) == previous


def test_kpis_use_correct_grain_and_date_denominators(warehouse):
    with connect(warehouse) as conn:
        kpis = get_kpis(conn)
        attended, scheduled = conn.execute(
            "SELECT sum(sessions_attended), sum(sessions_scheduled) FROM validated.attendance_events"
        ).fetchone()
        assert kpis["total_learners"] == 5000
        assert kpis["active_learners"] == 1200
        assert kpis["matured_learners"] == 3800
        assert kpis["attendance_rate"] == pytest.approx(attended / scheduled)
        assert kpis["course_completion_rate"] + kpis["dropout_rate"] == pytest.approx(1)

        latest = get_kpis(conn, Filters(cohort="C25", start=AS_OF_DATE, end=AS_OF_DATE))
        weeks = weekly_engagement(conn, Filters(cohort="C25", start=AS_OF_DATE, end=AS_OF_DATE))
        assert latest["active_learners"] == 200
        assert latest["course_completion_rate"] is None
        assert latest["dropout_rate"] is None
        assert len(weeks) == 1
        assert latest["attendance_rate"] == pytest.approx(weeks.iloc[0]["attendance_rate"])

        distinct_units = conn.execute(
            "SELECT count(*) FROM (SELECT DISTINCT learner_id, week_start, assessment_name FROM validated.assessment_attempts)"
        ).fetchone()[0]
        assert kpis["assessed_units"] == distinct_units
        assert assessment_performance(conn)["assessed_units"].sum() == distinct_units


def test_snapshot_view_hides_outcome_windows_from_features(warehouse):
    with connect(warehouse) as conn:
        rows = conn.execute(
            """
            SELECT f.*, e.outcome_date FROM vw_dropout_features f
            JOIN validated.enrollments e USING (learner_id)
            """
        ).df()
    assert rows["learner_id"].is_unique
    assert rows["observed_weeks"].eq(4).all()
    assert rows["feature_window_end"].eq(rows["snapshot_date"]).all()
    assert (rows["snapshot_date"] - rows["feature_window_start"]).dt.days.eq(21).all()
    active = rows["target_status"].eq("Active")
    assert rows.loc[active, "dropout_label"].isna().all()
    assert rows.loc[~active, "dropout_label"].notna().all()
    dropouts = rows[rows["dropout_label"].eq(1)]
    assert (dropouts["outcome_date"] > dropouts["snapshot_date"]).all()
    assert (dropouts["outcome_date"] <= dropouts["horizon_end_date"]).all()


def test_investigation_returns_comparable_metrics_and_checks_coverage(warehouse):
    with connect(warehouse) as conn:
        result = investigate_kpi_change(conn, Filters(cohort="C25"))
        insufficient = investigate_kpi_change(conn, Filters(cohort="C25", start=AS_OF_DATE - timedelta(days=7)))
    assert result["status"] == "ok"
    assert result["change"] < 0
    assert result["current"]["coverage"] == 1
    assert result["previous"]["coverage"] == 1
    assert result["segments"][0]["cohort_id"] == "C25"
    assert result["related_metrics"]
    assert sum(row["matched_learners"] for row in result["learner_segments"]) == 200
    assert insufficient["status"] == "insufficient_data"
    assert insufficient["change"] is None
