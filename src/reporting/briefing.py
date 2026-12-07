"""Assemble evidence-backed briefing bundles for download and scheduled execution."""

from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd

from src import config
from src.analytics.metrics import Filters, cohort_health, filter_options, get_kpis
from src.analytics.root_cause import investigate_kpi_change
from src.data.database import connect
from src.experiments.interventions import recommend
from src.ml.predict import apply_policy, load_predictions

AUDIENCES = {
    "Academic Operations Manager": "Confirm the affected cohorts, check reporting coverage, and assign owners to priority actions.",
    "Program Manager": "Review the weakest cohort and verify curriculum or scheduling changes with the delivery team.",
    "Mentor": "Review the learner queue and use the observed signals to guide individual conversations.",
    "Leadership": "Review the historical outcomes and current active risk exposure separately when allocating capacity.",
}
KINDS = ("Daily health", "Weekly cohort performance", "High-risk learner report")
CHANGE_LIMITS = {"attendance_rate": .03, "assignment_completion_rate": .03,
                 "assessment_pass_rate": .03, "weekly_learning_hours": .5}


def _rate(value: float | None) -> str:
    return f"{value:.1%}" if value is not None and pd.notna(value) else "Unavailable"


def generate_briefing(db_path: Path, artifacts_dir: Path, audience: str, kind: str,
                      filters: Filters | None = None, capacity: int = config.DEFAULT_CAPACITY,
                      medium_threshold: float = config.DEFAULT_MEDIUM,
                      high_threshold: float = config.DEFAULT_HIGH) -> dict:
    if audience not in AUDIENCES or kind not in KINDS:
        raise ValueError("Choose a supported briefing template and cadence.")
    filters = filters or Filters()
    with connect(db_path) as conn:
        options = filter_options(conn)
        kpis = get_kpis(conn, filters)
        cohorts = cohort_health(conn, filters)
        investigations = {
            metric: investigate_kpi_change(conn, filters, metric=metric, period_weeks=1 if kind == KINDS[0] else 2)
            for metric in CHANGE_LIMITS
        } if kind != KINDS[2] else {}

    predictions = load_predictions(artifacts_dir)
    if filters.program:
        predictions = predictions.loc[predictions["program_name"].eq(filters.program)]
    if filters.cohort:
        predictions = predictions.loc[predictions["cohort_id"].eq(filters.cohort)
                                      | predictions["cohort_name"].eq(filters.cohort)]
    queue = apply_policy(predictions, medium_threshold=medium_threshold,
                         high_threshold=high_threshold, capacity=capacity)
    items = queue.loc[queue["within_capacity"]].copy()
    actions = [recommend(row)["intervention"] for row in items.to_dict("records")]
    items["recommended_intervention"] = actions
    risk_columns = ["learner_id", "program_name", "cohort_id", "dropout_probability", "risk_level",
                    "recommended_intervention"]
    queue_sample = [f"{row['learner_id']} · {_rate(row['dropout_probability'])} risk · {row['recommended_intervention']}"
                    for row in items.head(8)[risk_columns].to_dict("records")]
    cohort_sample = []
    for row in cohorts.dropna(subset=["attendance_rate"]).nsmallest(5, "attendance_rate").to_dict("records"):
        cohort_sample.append(f"{row['cohort_name']} · {_rate(row['attendance_rate'])} attendance · "
                             f"{row['scheduled_sessions']:,} scheduled sessions")
    total_high = int(queue["risk_level"].eq("High").sum())
    metrics = [
        f"Learners in scope · {kpis['total_learners']:,}",
        f"Active learners · {kpis['active_learners']:,}",
        f"Attendance · {_rate(kpis['attendance_rate'])} across {kpis['scheduled_sessions']:,} scheduled sessions",
        f"Assignment completion · {_rate(kpis['assignment_completion_rate'])} across {kpis['assignments_due']:,} due assignments",
        f"Assessment pass rate · {_rate(kpis['assessment_pass_rate'])} across {kpis['assessed_units']:,} assessed units",
        f"Matured course completion · {_rate(kpis['course_completion_rate'])} across {kpis['matured_learners']:,} matured learners",
        f"Matured dropout · {_rate(kpis['dropout_rate'])} across {kpis['matured_learners']:,} matured learners",
        f"Current model queue · {total_high:,} high-risk learners at a {_rate(high_threshold)} threshold, {len(items):,} within capacity",
    ]
    changes = [evidence for metric, evidence in investigations.items()
               if evidence.get("status") == "ok" and abs(evidence["change"]) >= CHANGE_LIMITS[metric]]
    change_lines = []
    for evidence in changes:
        change_lines.append(evidence["summary"])
        period_lines = []
        for label in ("previous", "current"):
            period = evidence[label]
            period_lines.append(f"{period['start']}–{period['end']} · numerator {period['numerator']:,.1f}, "
                                f"denominator {period['denominator']:,} · {_rate(period['coverage'])} source coverage")
        change_lines.append("Weekly observations · " + " | ".join(period_lines))
    change_lines.extend(dict.fromkeys(evidence["recommendation"] for evidence in changes))
    if investigations and not change_lines:
        change_lines.append(investigations["attendance_rate"]["summary"])
    if changes:
        change_lines.append("Reporting thresholds are 3 percentage points or 0.50 learning hours per learner-week.")
    sections = {"Academic health": metrics}
    if kind == KINDS[2] or audience == "Mentor":
        sections["Learner queue preview"] = queue_sample or ["No high-risk learners fit the selected scope and capacity."]
    if kind != KINDS[2]:
        sections["Lowest recorded cohort attendance"] = cohort_sample or ["No attendance observations in scope."]
        sections["Recent KPI changes"] = change_lines
    sections["Suggested next action"] = [AUDIENCES[audience]]

    from src.ai.prompts import narrate_verified

    narrative = narrate_verified(sections, audience=audience)
    if narrative:
        sections = {"Executive summary": [narrative], **sections}

    generated_at = datetime.now(timezone.utc)
    title = f"{kind} · {audience}"
    metadata = [
        "Independent portfolio demonstration using synthetic data and fictional policies.",
        f"Generated {generated_at:%Y-%m-%d %H:%M UTC} · Program {filters.program or 'All'} · Cohort {filters.cohort or 'All'}",
        f"SQL activity window {filters.start or options['start']} to {filters.end or options['end']} · "
        f"Active model scoring date {options['end']}",
    ]
    markdown = [f"# {title}", "", *metadata]
    html = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
            f"<title>{escape(title)}</title>",
            "<style>body{max-width:820px;margin:3rem auto;padding:0 1rem;font:16px/1.6 system-ui;color:#111e44}h1,h2{line-height:1.2}h2{color:#143da6}</style>",
            f"<body><h1>{escape(title)}</h1>", *(f"<p>{escape(line)}</p>" for line in metadata)]
    for heading, lines in sections.items():
        markdown.extend(["", f"## {heading}", "", *(f"- {line}" for line in lines)])
        html.extend([f"<h2>{escape(heading)}</h2><ul>", *(f"<li>{escape(line)}</li>" for line in lines), "</ul>"])
    html.append("</body></html>")
    csv = items[risk_columns] if kind == KINDS[2] or audience == "Mentor" else cohorts
    return {"title": title, "markdown": "\n".join(markdown) + "\n", "html": "\n".join(html),
            "csv": csv.to_csv(index=False), "generated_at": generated_at.isoformat()}
