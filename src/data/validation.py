"""Validate source types, business rules, referential integrity and freshness."""

from dataclasses import dataclass

import duckdb
import pandas as pd
from pandas.api import types

from src.data.generate_data import AS_OF_DATE


@dataclass(frozen=True)
class Table:
    columns: dict[str, str]
    key: tuple[str, ...]
    optional: tuple[str, ...] = ()
    invalid: str = "FALSE"


EVENT_COLUMNS = {"learner_id": "VARCHAR", "week_start": "DATE"}
EVENT_KEY = ("learner_id", "week_start")
TABLES = {
    "programs": Table({"program_id": "VARCHAR", "program_name": "VARCHAR"}, ("program_id",)),
    "cohorts": Table(
        {"cohort_id": "VARCHAR", "program_id": "VARCHAR", "cohort_name": "VARCHAR",
         "enrollment_date": "DATE", "planned_end_date": "DATE"},
        ("cohort_id",), invalid="planned_end_date <= enrollment_date",
    ),
    "learners": Table({"learner_id": "VARCHAR", "learner_name": "VARCHAR"}, ("learner_id",)),
    "enrollments": Table(
        {"learner_id": "VARCHAR", "cohort_id": "VARCHAR", "enrollment_date": "DATE",
         "outcome_date": "DATE", "target_status": "VARCHAR"},
        ("learner_id",), ("outcome_date",),
        "target_status NOT IN ('Active', 'Completed', 'Dropped out') "
        "OR ((target_status = 'Active') <> (outcome_date IS NULL)) OR outcome_date < enrollment_date",
    ),
    "attendance_events": Table(
        {**EVENT_COLUMNS, "sessions_scheduled": "INTEGER", "sessions_attended": "INTEGER"},
        EVENT_KEY, invalid="sessions_scheduled < 1 OR sessions_attended < 0 OR sessions_attended > sessions_scheduled",
    ),
    "assessment_attempts": Table(
        {**EVENT_COLUMNS, "assessment_name": "VARCHAR", "attempt_number": "INTEGER", "score": "DOUBLE"},
        (*EVENT_KEY, "assessment_name", "attempt_number"), invalid="attempt_number NOT BETWEEN 1 AND 2 OR score NOT BETWEEN 0 AND 100",
    ),
    "assignment_submissions": Table(
        {**EVENT_COLUMNS, "assignment_name": "VARCHAR", "submitted": "BOOLEAN", "score": "DOUBLE"},
        (*EVENT_KEY, "assignment_name"), ("score",),
        "(submitted <> (score IS NOT NULL)) OR score NOT BETWEEN 0 AND 100",
    ),
    "engagement_events": Table(
        {**EVENT_COLUMNS, "learning_hours": "DOUBLE", "recorded_hours": "DOUBLE", "days_since_last_login": "INTEGER",
         "support_tickets": "INTEGER"},
        EVENT_KEY, invalid="learning_hours NOT BETWEEN 0 AND 168 OR recorded_hours NOT BETWEEN 0 AND learning_hours "
        "OR days_since_last_login < 0 OR support_tickets < 0",
    ),
    "mentor_interactions": Table({**EVENT_COLUMNS, "interactions": "INTEGER"}, EVENT_KEY, invalid="interactions < 0"),
    "learner_feedback": Table(
        {**EVENT_COLUMNS, "feedback_rating": "INTEGER"}, EVENT_KEY, invalid="feedback_rating NOT BETWEEN 1 AND 5",
    ),
    "intervention_history": Table({**EVENT_COLUMNS, "intervention_name": "VARCHAR"}, EVENT_KEY),
}

TYPE_CHECKS = {
    "VARCHAR": types.is_string_dtype,
    "DATE": types.is_datetime64_any_dtype,
    "INTEGER": types.is_integer_dtype,
    "DOUBLE": types.is_numeric_dtype,
    "BOOLEAN": types.is_bool_dtype,
}


def validate_tables(conn: duckdb.DuckDBPyConnection, frames: dict[str, pd.DataFrame]) -> dict:
    """Register staging relations and return a publish-gate quality report."""
    rows_by_table = {name: len(frame) for name, frame in frames.items()}
    report = {
        "status": "passed",
        "as_of_date": AS_OF_DATE.isoformat(),
        "records_processed": sum(rows_by_table.values()),
        "rows_by_table": rows_by_table,
        "duplicate_records": 0,
        "missing_values": 0,
        "invalid_records": 0,
        "checks": [],
        "failed_rules": [],
        "freshness": {},
        "reconciliation": {},
    }
    _record(report, "schema", "input tables", len(frames.keys() ^ TABLES.keys()))
    for name, table in TABLES.items():
        if name not in frames:
            continue
        frame = frames[name]
        actual_columns = set(frame.columns)
        expected_columns = set(table.columns)
        schema_failures = len(actual_columns ^ expected_columns)
        schema_failures += sum(
            not TYPE_CHECKS[table.columns[col]](frame[col]) for col in actual_columns & expected_columns
        )
        _record(report, name, "schema", schema_failures)
        if not schema_failures:
            conn.register(f"source_{name}", frame)

    if report["failed_rules"]:
        return report

    for name, table in TABLES.items():
        relation = f"source_{name}"
        key = ", ".join(table.key)
        duplicates = _count(conn, f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) n FROM {relation} GROUP BY {key})")
        report["duplicate_records"] += duplicates
        _record(report, name, "duplicates", duplicates)

        required = (col for col in table.columns if col not in table.optional)
        null_counts = " + ".join(f"count(*) FILTER (WHERE {col} IS NULL)" for col in required)
        missing = _count(conn, f"SELECT {null_counts} FROM {relation}")
        report["missing_values"] += missing
        _record(report, name, "required values", missing)

        blank_checks = [f"length(trim({col})) = 0" for col, dtype in table.columns.items() if dtype == "VARCHAR"]
        invalid_filter = " OR ".join([table.invalid, *blank_checks])
        invalid = _count(conn, f"SELECT count(*) FROM {relation} WHERE {invalid_filter}")
        report["invalid_records"] += invalid
        _record(report, name, "valid values", invalid)

    relations = [
        ("cohorts", "programs", "program_id"),
        ("enrollments", "cohorts", "cohort_id"),
        ("enrollments", "learners", "learner_id"),
    ]
    relations.extend((name, "enrollments", "learner_id") for name in TABLES if "week_start" in TABLES[name].columns)
    for name, parent, column in relations:
        orphaned = _count(conn, f"SELECT count(*) FROM source_{name} ANTI JOIN source_{parent} USING ({column})")
        _record(report, name, f"foreign key {parent}.{column}", orphaned)

    incorrect_enrollments = _count(
        conn,
        """
        SELECT count(*) FROM source_enrollments e JOIN source_cohorts c USING (cohort_id)
        WHERE e.enrollment_date <> c.enrollment_date OR e.enrollment_date > ?
            OR (e.target_status = 'Completed' AND e.outcome_date <> c.planned_end_date)
            OR (e.target_status = 'Active' AND c.planned_end_date <= ?)
            OR (e.target_status = 'Dropped out' AND date_diff('day', e.enrollment_date, e.outcome_date) NOT BETWEEN 22 AND 77)
            OR e.outcome_date > ?
        """,
        [AS_OF_DATE, AS_OF_DATE, AS_OF_DATE],
    )
    _record(report, "enrollments", "outcome windows", incorrect_enrollments)
    report["invalid_records"] += incorrect_enrollments

    for name, table in TABLES.items():
        if "week_start" not in table.columns:
            continue
        count = _count(
            conn,
            f"""
            SELECT count(*) FROM source_{name} s
            JOIN source_enrollments e USING (learner_id) JOIN source_cohorts c USING (cohort_id)
            WHERE dayofweek(s.week_start) <> 1 OR s.week_start NOT BETWEEN e.enrollment_date AND c.planned_end_date
                OR s.week_start > ? OR (e.target_status = 'Dropped out' AND s.week_start >= e.outcome_date)
            """,
            [AS_OF_DATE],
        )
        report["invalid_records"] += count
        _record(report, name, "event windows", count)

    for name in ("engagement_events", "attendance_events", "assignment_submissions"):
        latest = conn.execute(f"SELECT max(week_start)::DATE FROM source_{name}").fetchone()[0]
        lag_days = (AS_OF_DATE - latest).days if latest else None
        report["freshness"][name] = {"latest_date": latest.isoformat() if latest else None, "lag_days": lag_days}
        _record(report, name, "freshness within one demo week", int(lag_days is None or not 0 <= lag_days <= 7))

    return report


def reconcile(conn: duckdb.DuckDBPyConnection, report: dict) -> None:
    for name, source_count in report["rows_by_table"].items():
        raw_count = _count(conn, f"SELECT count(*) FROM raw.{name}")
        target_count = _count(conn, f"SELECT count(*) FROM validated.{name}")
        report["reconciliation"][name] = {"source": source_count, "raw": raw_count, "validated": target_count}
        _record(report, name, "source-to-target reconciliation", abs(source_count - raw_count) + abs(raw_count - target_count))

    learner_count = _count(conn, "SELECT count(*) FROM main.vw_learner_360")
    snapshot_count = _count(conn, "SELECT count(*) FROM main.vw_dropout_features")
    source_learners = report["rows_by_table"]["learners"]
    _record(report, "analytics", "learner and prediction grains", abs(source_learners - learner_count) + abs(source_learners - snapshot_count))


def _record(report: dict, table: str, rule: str, failures: int) -> None:
    report["checks"].append({"table": table, "rule": rule, "failures": failures, "passed": failures == 0})
    if failures:
        report["status"] = "failed"
        report["failed_rules"].append(f"{table}: {rule}")


def _count(conn: duckdb.DuckDBPyConnection, query: str, params: list | None = None) -> int:
    return int(conn.execute(query, params or []).fetchone()[0])
