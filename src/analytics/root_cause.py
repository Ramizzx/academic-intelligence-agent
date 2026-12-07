"""Compare equivalent calendar periods for the same cohorts using verified data."""

from datetime import date, timedelta

import duckdb

from src.analytics.metrics import Filters, _event_filter


METRICS = {
    "attendance_rate": ("Attendance", "attended_sessions", "scheduled_sessions", "attendance_observed", "retained_learners"),
    "assignment_completion_rate": ("Assignment completion", "assignments_submitted", "assignments_due", "assignment_observed", "retained_learners"),
    "assessment_pass_rate": ("Assessment pass rate", "passed_units", "assessed_units", "assessed_units", "expected_assessments"),
    "weekly_learning_hours": ("Weekly learning hours", "engagement_hours", "learners", "learners", "retained_learners"),
}
MIN_COVERAGE = 0.85
LEARNER_MEASURES = {
    "attendance_rate": ("sessions_attended", "sessions_scheduled"),
    "assignment_completion_rate": ("assignments_submitted", "assignments_due"),
    "assessment_pass_rate": ("passed_units", "assessed_units"),
    "weekly_learning_hours": ("learning_hours", "1"),
}


def investigate_kpi_change(
    conn: duckdb.DuckDBPyConnection,
    filters: Filters = Filters(),
    metric: str = "attendance_rate",
    period_weeks: int = 2,
) -> dict:
    """Return signed changes, comparable segments, coverage and an action to verify."""
    if metric not in METRICS:
        raise ValueError(f"Unsupported investigation metric: {metric}")
    if not 1 <= period_weeks <= 8:
        raise ValueError("Comparison periods must be between one and eight weeks.")

    clock = conn.execute("SELECT as_of_date FROM demo_clock").fetchone()[0]
    requested_end = min(filters.end or clock, clock)
    last = requested_end - timedelta(days=requested_end.weekday())
    first_current = last - timedelta(weeks=period_weeks - 1)
    last_previous = first_current - timedelta(weeks=1)
    first_previous = first_current - timedelta(weeks=period_weeks)
    periods = ((first_previous, last_previous), (first_current, last))
    result = {
        "status": "insufficient_data", "metric": metric, "change": None, "segments": [], "learner_segments": [],
        "related_metrics": [], "comparable_cohorts": 0, "excluded_cohorts": [],
        "summary": "", "recommendation": "Select a date range covering both comparison windows.",
        "previous": _period(*periods[0]), "current": _period(*periods[1]),
    }
    if filters.start and first_previous < filters.start:
        result["summary"] = "The selected date range does not cover both full comparison windows."
        return result

    scope = Filters(filters.program, filters.cohort, first_previous, last)
    rows = _comparison_rows(conn, scope, first_current)
    by_cohort = {}
    for row in rows:
        by_cohort.setdefault(row["cohort_id"], {})[row["period"]] = row
    comparable = [
        (parts["previous"], parts["current"]) for parts in by_cohort.values()
        if all(part in parts and parts[part]["weeks"] == period_weeks for part in ("previous", "current"))
    ]
    compared_ids = {previous["cohort_id"] for previous, _ in comparable}
    result["comparable_cohorts"] = len(compared_ids)
    result["excluded_cohorts"] = sorted(by_cohort.keys() - compared_ids)
    if not comparable:
        result["summary"] = "No selected cohort was scheduled in every week of both comparison windows."
        return result

    before = [previous for previous, _ in comparable]
    after = [current for _, current in comparable]
    result["previous"] = _period(*periods[0], before, metric)
    result["current"] = _period(*periods[1], after, metric)
    if not all(_usable(result[period]) for period in ("previous", "current")):
        result["summary"] = (
            "The comparison needs observations and at least 85% coverage of expected records in each window. "
            "The current selection does not meet both conditions."
        )
        result["recommendation"] = "Check source attendance, assignment, assessment or engagement logs before interpreting the change."
        return result

    previous_value = result["previous"]["value"]
    current_value = result["current"]["value"]
    change = current_value - previous_value
    segments = []
    for previous_row, current_row in comparable:
        prior = _period(*periods[0], [previous_row], metric)
        current = _period(*periods[1], [current_row], metric)
        if _usable(prior) and _usable(current):
            segments.append(
                {"cohort_id": current_row["cohort_id"], "cohort_name": current_row["cohort_name"],
                 "program_name": current_row["program_name"], "previous": prior["value"],
                 "current": current["value"], "change": current["value"] - prior["value"],
                 "previous_coverage": prior["coverage"], "current_coverage": current["coverage"]}
            )
    segments.sort(key=lambda segment: segment["change"], reverse=change > 0)

    related = []
    for other in METRICS:
        if other == metric:
            continue
        prior = _period(*periods[0], before, other)
        current = _period(*periods[1], after, other)
        if _usable(prior) and _usable(current):
            related.append({"metric": other, "previous": prior["value"], "current": current["value"],
                            "change": current["value"] - prior["value"]})

    direction = "declined" if change < 0 else "increased" if change > 0 else "held steady"
    suffix = f" {segments[0]['cohort_name']} moved {_change(segments[0]['change'], metric)}." if segments else ""
    label = METRICS[metric][0]
    result.update(
        status="ok", change=change, segments=segments, related_metrics=related,
        learner_segments=_learner_segments(conn, scope, first_current, period_weeks, sorted(compared_ids), metric),
        summary=(f"{label} {direction} from {_value(previous_value, metric)} to {_value(current_value, metric)} "
                 f"across {len(comparable)} comparable cohort{'s' if len(comparable) != 1 else ''}.{suffix} "
                 "Changes describe observed associations across these windows."),
        recommendation=_recommend(change, segments),
    )
    return result


def _comparison_rows(conn: duckdb.DuckDBPyConnection, filters: Filters, first_current: date) -> list[dict]:
    where, params = _event_filter(filters)
    query = conn.execute(
        f"""
        WITH schedule AS (SELECT * FROM vw_retention {where})
        SELECT s.cohort_id, s.cohort_name, s.program_name,
            CASE WHEN s.week_start < ? THEN 'previous' ELSE 'current' END AS period,
            count(*) AS weeks, sum(s.retained_learners) AS retained_learners,
            sum(s.retained_learners) FILTER (
                WHERE date_diff('week', s.enrollment_date, s.week_start) % 2 = 0
            ) AS expected_assessments,
            sum(k.engagement_hours) AS engagement_hours, sum(k.learners) AS learners,
            sum(k.attended_sessions) AS attended_sessions, sum(k.scheduled_sessions) AS scheduled_sessions,
            sum(k.attendance_observed) AS attendance_observed,
            sum(k.assignments_submitted) AS assignments_submitted, sum(k.assignments_due) AS assignments_due,
            sum(k.assignment_observed) AS assignment_observed,
            sum(k.passed_units) AS passed_units, sum(k.assessed_units) AS assessed_units
        FROM schedule s LEFT JOIN vw_academic_kpis k USING (cohort_id, week_start)
        GROUP BY ALL ORDER BY s.cohort_id, period
        """,
        [*params, first_current],
    )
    columns = [column[0] for column in query.description]
    return [dict(zip(columns, row)) for row in query.fetchall()]


def _learner_segments(
    conn: duckdb.DuckDBPyConnection, scope: Filters, first_current: date,
    period_weeks: int, cohort_ids: list[str], metric: str,
) -> list[dict]:
    numerator, denominator = LEARNER_MEASURES[metric]
    query = conn.execute(
        f"""
        WITH scoped AS (
            SELECT *, week_start < ? AS is_previous
            FROM vw_learner_week_metrics
            WHERE week_start BETWEEN ? AND ? AND cohort_id IN (SELECT unnest(?))
        ), baseline AS (
            SELECT learner_id, avg(learning_hours) FILTER (WHERE is_previous) AS prior_hours
            FROM scoped GROUP BY learner_id
            HAVING count(*) FILTER (WHERE is_previous) = ? AND count(*) FILTER (WHERE NOT is_previous) = ?
        ), matching AS (
            SELECT s.*,
                CASE WHEN b.prior_hours < 3 THEN 'Below 3 hours'
                     WHEN b.prior_hours < 6 THEN '3 to under 6 hours'
                     ELSE '6 hours or more' END AS prior_weekly_hours_band
            FROM scoped s JOIN baseline b USING (learner_id)
        ), grouped AS (
            SELECT prior_weekly_hours_band, count(DISTINCT learner_id) AS matched_learners,
                metric_ratio(sum({numerator}) FILTER (WHERE is_previous),
                    sum({denominator}) FILTER (WHERE is_previous)) AS previous,
                metric_ratio(sum({numerator}) FILTER (WHERE NOT is_previous),
                    sum({denominator}) FILTER (WHERE NOT is_previous)) AS current
            FROM matching GROUP BY prior_weekly_hours_band
        )
        SELECT *, current - previous AS change FROM grouped
        WHERE matched_learners >= 10 AND previous IS NOT NULL AND current IS NOT NULL
        ORDER BY change, prior_weekly_hours_band
        """,
        [first_current, scope.start, scope.end, cohort_ids, period_weeks, period_weeks],
    )
    columns = [column[0] for column in query.description]
    return [dict(zip(columns, row)) for row in query.fetchall()]


def _period(start: date, end: date, rows: list[dict] | None = None, metric: str = "attendance_rate") -> dict:
    _, numerator, denominator, observed, expected = METRICS[metric]
    rows = rows or []
    totals = {column: sum((row[column] or 0) for row in rows) for column in (numerator, denominator, observed, expected)}
    expected_count = totals[expected]
    return {
        "start": start.isoformat(), "end": end.isoformat(),
        "value": totals[numerator] / totals[denominator] if totals[denominator] else None,
        "numerator": totals[numerator], "denominator": totals[denominator],
        "observed_learner_weeks": totals[observed], "expected_learner_weeks": expected_count,
        "coverage": totals[observed] / expected_count if expected_count else None,
    }


def _usable(period: dict) -> bool:
    return period["value"] is not None and (period["coverage"] or 0) >= MIN_COVERAGE


def _value(value: float, metric: str) -> str:
    return f"{value:.2f} hours" if metric == "weekly_learning_hours" else f"{value:.1%}"


def _change(change: float, metric: str) -> str:
    return f"{change:+.2f} hours" if metric == "weekly_learning_hours" else f"{100 * change:+.1f} percentage points"


def _recommend(change: float, segments: list[dict]) -> str:
    if change >= 0 or not segments:
        return "Monitor the next complete reporting window and verify any individual cohort declines before taking action."
    focus = segments[0]["cohort_name"]
    return f"Review schedule changes and mentor notes for {focus}, then follow up with learners whose recent activity also declined."
