"""Parameterized reads over the business-ready DuckDB views."""

from dataclasses import dataclass
from datetime import date, datetime

import duckdb
import pandas as pd

KPI_DEFINITIONS = {
    "total_learners": "Learners in cohort enrollment windows that overlap the selected dates.",
    "active_learners": "Enrolled learners with no terminal outcome by the final selected date.",
    "attendance_rate": "Live sessions attended divided by live sessions scheduled in the selected dates.",
    "assignment_completion_rate": "Submitted assignments divided by assignments due in the selected dates.",
    "assessment_pass_rate": "Learner-assessment units with a best score of 60 or above divided by attempted units. Retakes count as one unit.",
    "course_completion_rate": "Learners who completed divided by all learners in cohorts due to finish in the selected dates with observed outcomes.",
    "dropout_rate": "Learners who withdrew divided by all learners in cohorts due to finish in the selected dates with observed outcomes.",
    "weekly_learning_hours": "Total learning hours divided by observed learner-weeks in the selected dates.",
    "retention_rate": "Original cohort enrollees who have yet to withdraw as of that program week, divided by original cohort enrollees.",
}


@dataclass(frozen=True)
class Filters:
    program: str | None = None
    cohort: str | None = None
    start: date | str | None = None
    end: date | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _date(self.start))
        object.__setattr__(self, "end", _date(self.end))
        if self.start and self.end and self.start > self.end:
            raise ValueError("Start date must be on or before end date.")


def _date(value: date | str | None) -> date | None:
    if isinstance(value, str):
        return date.fromisoformat(value)
    if isinstance(value, datetime):
        return value.date()
    return value


def filter_options(conn: duckdb.DuckDBPyConnection) -> dict:
    programs = [row[0] for row in conn.execute("SELECT program_name FROM validated.programs ORDER BY program_name").fetchall()]
    cohorts = conn.execute(
        """
        SELECT DISTINCT cohort_id, cohort_name, program_name, enrollment_date, planned_end_date
        FROM vw_enrollment_dimension ORDER BY enrollment_date, cohort_id
        """
    ).df()
    start, end = conn.execute(
        "SELECT (SELECT min(enrollment_date) FROM validated.enrollments), as_of_date FROM demo_clock"
    ).fetchone()
    return {"programs": programs, "cohorts": cohorts, "start": start, "end": end}


def _scope(filters: Filters) -> list:
    return [filters.program, filters.cohort, filters.start, filters.end]


def get_kpis(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> dict:
    query = conn.execute(
        """
        SELECT coalesce(sum(total_learners), 0) AS total_learners,
            coalesce(sum(active_learners), 0) AS active_learners,
            metric_ratio(sum(attended_sessions), sum(scheduled_sessions)) AS attendance_rate,
            metric_ratio(sum(assignments_submitted), sum(assignments_due)) AS assignment_completion_rate,
            metric_ratio(sum(passed_units), sum(assessed_units)) AS assessment_pass_rate,
            metric_ratio(sum(completed_learners), sum(matured_learners)) AS course_completion_rate,
            metric_ratio(sum(dropped_learners), sum(matured_learners)) AS dropout_rate,
            metric_ratio(sum(engagement_hours), sum(learner_weeks)) AS weekly_learning_hours,
            coalesce(sum(scheduled_sessions), 0) AS scheduled_sessions,
            coalesce(sum(assignments_due), 0) AS assignments_due,
            coalesce(sum(assessed_units), 0) AS assessed_units,
            coalesce(sum(matured_learners), 0) AS matured_learners,
            coalesce(sum(completed_learners), 0) AS completed_learners,
            coalesce(sum(dropped_learners), 0) AS dropped_learners
        FROM cohort_scorecard(?, ?, ?, ?)
        """,
        _scope(filters),
    )
    return dict(zip((column[0] for column in query.description), query.fetchone()))


def cohort_health(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> pd.DataFrame:
    return conn.execute(
        "SELECT * FROM cohort_scorecard(?, ?, ?, ?) ORDER BY enrollment_date, cohort_id", _scope(filters)
    ).df()


def _event_filter(filters: Filters, date_col: str = "week_start") -> tuple[str, list]:
    clauses = []
    params = []
    if filters.program is not None:
        clauses.append("program_name = ?")
        params.append(filters.program)
    if filters.cohort is not None:
        clauses.append("(cohort_id = ? OR cohort_name = ?)")
        params.extend((filters.cohort, filters.cohort))
    if filters.start is not None:
        clauses.append(f"{date_col} >= ?")
        params.append(filters.start)
    if filters.end is not None:
        clauses.append(f"{date_col} <= ?")
        params.append(filters.end)
    return ("WHERE " + " AND ".join(clauses) if clauses else ""), params


def weekly_engagement(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> pd.DataFrame:
    where, params = _event_filter(filters)
    return conn.execute(
        f"""
        SELECT week_start, sum(learners)::INTEGER AS learners,
            metric_ratio(sum(attended_sessions), sum(scheduled_sessions)) AS attendance_rate,
            metric_ratio(sum(assignments_submitted), sum(assignments_due)) AS assignment_completion_rate,
            metric_ratio(sum(passed_units), sum(assessed_units)) AS assessment_pass_rate,
            metric_ratio(sum(engagement_hours), sum(learners)) AS weekly_learning_hours,
            sum(engagement_hours) AS engagement_hours, sum(scheduled_sessions)::INTEGER AS scheduled_sessions,
            sum(assignments_due)::INTEGER AS assignments_due, sum(assessed_units)::INTEGER AS assessed_units
        FROM vw_weekly_engagement {where}
        GROUP BY week_start ORDER BY week_start
        """,
        params,
    ).df()


def assessment_performance(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> pd.DataFrame:
    where, params = _event_filter(filters)
    return conn.execute(
        f"""
        SELECT cohort_id, cohort_name, program_name, assessment_name,
            count(*)::INTEGER AS assessed_units, sum(passed)::INTEGER AS passed_units,
            metric_ratio(sum(passed), count(*)) AS assessment_pass_rate, avg(best_score) AS mean_score
        FROM vw_assessment_performance {where}
        GROUP BY ALL ORDER BY cohort_id, assessment_name
        """,
        params,
    ).df()


def assignment_performance(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> pd.DataFrame:
    where, params = _event_filter(filters)
    return conn.execute(
        f"""
        SELECT program_name, assignment_name, count(*)::INTEGER AS assignments_due,
            count(*) FILTER (WHERE submitted)::INTEGER AS submissions,
            count(*) FILTER (WHERE NOT submitted)::INTEGER AS overdue_assignments,
            count(score)::INTEGER AS scored_submissions, coalesce(sum(failed), 0)::INTEGER AS failed_submissions,
            metric_ratio(sum(failed), count(score)) AS failure_rate,
            metric_ratio(count(*) FILTER (WHERE submitted), count(*)) AS assignment_completion_rate
        FROM vw_assignment_performance {where}
        GROUP BY ALL ORDER BY failure_rate DESC NULLS LAST, program_name, assignment_name
        """,
        params,
    ).df()


def retention(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> pd.DataFrame:
    where, params = _event_filter(filters)
    return conn.execute(
        f"""
        SELECT *, metric_ratio(retained_learners, eligible_learners) AS retention_rate
        FROM vw_retention {where} ORDER BY week_start, cohort_id
        """,
        params,
    ).df()


def learner_table(conn: duckdb.DuckDBPyConnection, filters: Filters = Filters()) -> pd.DataFrame:
    where, params = _event_filter(filters, "snapshot_date")
    return conn.execute(f"SELECT * FROM vw_learner_360 {where} ORDER BY learner_id", params).df()
