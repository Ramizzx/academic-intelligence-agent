"""Validated arguments and a fixed set of read-only copilot tools."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from .rag import PolicyIndex

ToolName = Literal[
    "get_cohort_metrics", "get_at_risk_learners", "compare_cohorts",
    "investigate_kpi_change", "explain_learner_prediction", "get_intervention_recommendations",
    "retrieve_academic_policy", "get_assignment_outliers",
]
Metric = Literal["attendance_rate", "assignment_completion_rate", "assessment_pass_rate", "weekly_learning_hours"]
METRIC_LABELS = {
    "attendance_rate": "live attendance",
    "assignment_completion_rate": "assignment completion",
    "assessment_pass_rate": "assessment pass rate",
    "weekly_learning_hours": "weekly learning hours",
}


class ToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    question: str = Field(min_length=1, max_length=500)
    program: str | None = Field(default=None, min_length=1, max_length=100)
    cohort: str | None = Field(default=None, min_length=1, max_length=100)
    learner_id: str | None = Field(default=None, min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    start: date | None = None
    end: date | None = None
    limit: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def validate_dates(self) -> ToolRequest:
        if self.start and self.end and self.start > self.end:
            raise ValueError("The start date must precede the end date")
        return self


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1, max_length=160)
    section: str = Field(min_length=1, max_length=160)
    detail: str = Field(min_length=1, max_length=1800)


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str = Field(min_length=1, max_length=4500)
    sources: list[Evidence] = Field(default_factory=list, max_length=10)
    evidence: dict = Field(default_factory=dict)
    status: Literal["ok", "insufficient_evidence", "failed"] = "ok"
    retrieval_mode: str | None = None

    @model_validator(mode="after")
    def validate_grounding(self) -> ToolResult:
        if self.status == "ok" and (not self.sources or not self.evidence):
            raise ValueError("Successful answers require citations and structured supporting evidence")
        json.dumps(self.evidence, allow_nan=False)
        return self


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _pct(value) -> str:
    return f"{value:.1%}" if value is not None and pd.notna(value) else "unavailable"


def _change(value, metric: str) -> str:
    if value is None:
        return "unavailable"
    return f"{value:+.2f} hours" if metric == "weekly_learning_hours" else f"{value * 100:+.1f} pp"


def _value(value, metric: str) -> str:
    if metric == "weekly_learning_hours" and value is not None:
        return f"{value:.2f} hours"
    return _pct(value)


def _insufficient(answer: str) -> ToolResult:
    return ToolResult(answer=answer, status="insufficient_evidence")


def _mentions(question: str, value: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)", question.casefold()))


@dataclass(frozen=True)
class Scope:
    program: str | None
    cohorts: tuple[str, ...]
    as_of: date


def _resolve_scope(conn, request: ToolRequest) -> Scope:
    from src.analytics.metrics import filter_options

    options = filter_options(conn)
    mentioned_program = next((p for p in options["programs"] if _mentions(request.question, p)), None)
    program = mentioned_program or request.program
    mentioned_cohorts = [value.upper() for value in re.findall(r"(?<!\w)C\d{2}(?!\w)", request.question, re.I)]
    context_cohort = None
    for row in options["cohorts"].itertuples():
        if _mentions(request.question, row.cohort_id) or _mentions(request.question, row.cohort_name):
            mentioned_cohorts.append(row.cohort_id)
        if request.cohort and request.cohort.casefold() in {row.cohort_id.casefold(), row.cohort_name.casefold()}:
            if not mentioned_program or row.program_name == mentioned_program:
                context_cohort = row.cohort_id
    if mentioned_cohorts:
        if context_cohort and _mentions(request.question, "this cohort"):
            mentioned_cohorts.append(context_cohort)
        return Scope(None, tuple(dict.fromkeys(mentioned_cohorts)), options["end"])
    return Scope(program, (context_cohort,) if context_cohort else (), options["end"])


def _asks_for_latest_week(request: ToolRequest) -> bool:
    return bool(re.search(r"\b(?:this|latest|most recent) week\b", request.question, re.IGNORECASE))


def _filters(scope: Scope, request: ToolRequest, *, include_cohort: bool = True, compare_windows: bool = False):
    from src.analytics.metrics import Filters

    start, end = request.start, request.end
    if not compare_windows and _asks_for_latest_week(request):
        end = min(end or scope.as_of, scope.as_of)
        start = max(start or date.min, end - timedelta(days=6))
    return Filters(
        program=scope.program,
        cohort=scope.cohorts[0] if include_cohort and len(scope.cohorts) == 1 else None,
        start=start, end=end,
    )


class AcademicTools:
    def __init__(self, db_path: Path | str, artifacts_dir: Path | str, policy_index: PolicyIndex):
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.policy_index = policy_index
        self.approved = {
            "get_cohort_metrics": self.get_cohort_metrics,
            "get_at_risk_learners": self.get_at_risk_learners,
            "compare_cohorts": self.compare_cohorts,
            "investigate_kpi_change": self.investigate_kpi_change,
            "explain_learner_prediction": self.explain_learner_prediction,
            "get_intervention_recommendations": self.get_intervention_recommendations,
            "retrieve_academic_policy": self.retrieve_academic_policy,
            "get_assignment_outliers": self.get_assignment_outliers,
        }

    def run(self, name: ToolName, request: ToolRequest) -> ToolResult:
        return self.approved[name](request)

    def _connect(self):
        from src.data.database import connect

        return connect(self.db_path, read_only=True)

    def get_cohort_metrics(self, request: ToolRequest) -> ToolResult:
        from src.analytics.metrics import get_kpis

        with self._connect() as conn:
            scope = _resolve_scope(conn, request)
            result = get_kpis(conn, _filters(scope, request))
        if not result["total_learners"]:
            return _insufficient("The current filters have no learner enrollments.")
        metrics = {key: None if pd.isna(value) else value for key, value in result.items()}
        label = scope.cohorts[0] if len(scope.cohorts) == 1 else scope.program or "The selected portfolio"
        hours = metrics["weekly_learning_hours"]
        engagement = f" Average learning time was {hours:.2f} hours per observed learner-week." if hours is not None else ""
        answer = (
            f"**{label}** has {metrics['total_learners']:,} learners, with {metrics['active_learners']:,} active. "
            f"Live attendance is {_pct(metrics['attendance_rate'])}, assignment completion is "
            f"{_pct(metrics['assignment_completion_rate'])}, and the assessment pass rate is "
            f"{_pct(metrics['assessment_pass_rate'])}.{engagement} Among {metrics['matured_learners']:,} matured "
            f"enrollments, completion is {_pct(metrics['course_completion_rate'])} and observed "
            f"dropout is {_pct(metrics['dropout_rate'])}."
        )
        return ToolResult(answer=answer, sources=[Evidence(
            title="vw_academic_kpis", section="Filtered academic KPIs",
            detail="Engagement rates use scheduled sessions, assignments due, or assessed units. "
                   "Historical outcome rates use matured enrollments.",
        )], evidence={"metrics": metrics})

    def compare_cohorts(self, request: ToolRequest) -> ToolResult:
        from src.analytics.metrics import cohort_health

        with self._connect() as conn:
            scope = _resolve_scope(conn, request)
            filters = _filters(scope, request, include_cohort=False)
            table = cohort_health(conn, filters)
        if scope.cohorts:
            table = table[table["cohort_id"].isin(scope.cohorts)]
            qualifier = "Selected cohorts, ordered by live attendance."
        else:
            table = table[table["active_learners"] > 0]
            qualifier = "Active cohorts with the lowest observed live attendance in the selected period."
        if filters.start and filters.end:
            qualifier += f" Activity window {filters.start.isoformat()} to {filters.end.isoformat()}."
        columns = [
            "cohort_id", "cohort_name", "program_name", "active_learners", "attendance_rate",
            "assignment_completion_rate", "assessment_pass_rate",
        ]
        rows = _records(table.dropna(subset=["attendance_rate"])
                        .sort_values(["attendance_rate", "cohort_id"]).head(request.limit)[columns])
        if not rows:
            return _insufficient("There are no matching cohorts with observed attendance in the selected period.")
        lines = [
            f"- **{row['cohort_name']}** ({row['cohort_id']}) · {_pct(row['attendance_rate'])} live attendance, "
            f"{_pct(row['assignment_completion_rate'])} assignment completion, "
            f"{_pct(row['assessment_pass_rate'])} assessment pass rate"
            for row in rows
        ]
        return ToolResult(answer="\n".join([qualifier, "", *lines]), sources=[Evidence(
            title="vw_cohort_health", section="Cohort comparison",
            detail="Cohorts are ranked by observed live attendance; displayed assignment and assessment "
                   "rates are calculated for the same filter scope.",
        )], evidence={"cohorts": rows})

    def investigate_kpi_change(self, request: ToolRequest) -> ToolResult:
        from src.analytics.root_cause import investigate_kpi_change

        question = request.question.lower()
        metric: Metric = "weekly_learning_hours"
        if "attendance" in question:
            metric = "attendance_rate"
        elif "assignment" in question:
            metric = "assignment_completion_rate"
        elif any(term in question for term in ("assessment", "pass rate", "scores")):
            metric = "assessment_pass_rate"
        with self._connect() as conn:
            scope = _resolve_scope(conn, request)
            findings = investigate_kpi_change(
                conn, _filters(scope, request, compare_windows=True), metric=metric,
                period_weeks=1 if _asks_for_latest_week(request) else 2,
            )
        source = Evidence(
            title="vw_weekly_engagement", section="Matched-period KPI change",
            detail="Previous and current complete windows, observation coverage, affected segments, "
                   "and related metrics. Changes in related metrics are observational.",
        )
        if findings["status"] != "ok":
            return ToolResult(
                answer=f"{findings['summary']} {findings['recommendation']}",
                status="insufficient_evidence", sources=[source], evidence={"investigation": findings},
            )

        previous, current = findings["previous"], findings["current"]
        lines = [
            f"**{METRIC_LABELS[metric].capitalize()}** moved from {_value(previous['value'], metric)} "
            f"({previous['start']} to {previous['end']}) to {_value(current['value'], metric)} "
            f"({current['start']} to {current['end']}), a change of **{_change(findings['change'], metric)}**.",
            f"Data coverage was {_pct(previous['coverage'])} and {_pct(current['coverage'])} across the two periods.",
        ]
        if findings["comparable_cohorts"] > 1 and findings["segments"]:
            biggest = findings["segments"][0]
            lines.append(
                f"Across {findings['comparable_cohorts']} comparable cohorts, **{biggest['cohort_name']}** "
                f"had the strongest movement in that direction ({_change(biggest['change'], metric)})."
            )
        if findings["related_metrics"]:
            related = [
                f"{METRIC_LABELS[row['metric']]} ({_change(row['change'], row['metric'])})"
                for row in findings["related_metrics"]
            ]
            lines.append(f"Related changes over the same periods include {', '.join(related)}. "
                         "These are observed associations.")
        if findings["recommendation"]:
            lines.append(findings["recommendation"])
        return ToolResult(answer="\n\n".join(lines), sources=[source], evidence={"investigation": findings})

    def _predictions(self, request: ToolRequest, *, single_learner: bool = False) -> pd.DataFrame:
        from src.ml.predict import load_predictions

        with self._connect() as conn:
            scope = _resolve_scope(conn, request)
        table = load_predictions(self.artifacts_dir)
        if scope.program:
            table = table[table["program_name"] == scope.program]
        if scope.cohorts:
            table = table[table["cohort_id"].isin(scope.cohorts)]
        use_context = single_learner or _mentions(request.question, "this learner")
        learner_id = self._learner_id(request, use_context=use_context)
        if learner_id:
            table = table[table["learner_id"].str.casefold() == learner_id.casefold()]
        return table.sort_values(["dropout_probability", "learner_id"], ascending=[False, True])

    @staticmethod
    def _learner_id(request: ToolRequest, *, use_context: bool = True) -> str | None:
        match = re.search(r"(?<!\w)L(?:EARNER)?[-_]?\d{3,8}(?!\w)", request.question, re.IGNORECASE)
        return match.group(0) if match else request.learner_id if use_context else None

    def get_at_risk_learners(self, request: ToolRequest) -> ToolResult:
        table = self._predictions(request)
        rows = _records(table.head(request.limit)[
            ["learner_id", "cohort_id", "program_name", "snapshot_date", "dropout_probability", "risk_level"]
        ])
        if not rows:
            return _insufficient("The current filters have no active learners with generated predictions.")
        return ToolResult(answer="\n".join([
            "Active learners with the highest predicted dropout probability in scope.",
            "",
            *(f"- **{row['learner_id']}** · {row['program_name']} · {_pct(row['dropout_probability'])} "
              f"predicted risk ({row['risk_level']})" for row in rows),
        ]), sources=[Evidence(
            title="Active learner predictions", section="Stored model scoring snapshot",
            detail="The risk tiers use the model's saved operating thresholds. Individual scores are forecasts.",
        )], evidence={"predictions": rows})

    def explain_learner_prediction(self, request: ToolRequest) -> ToolResult:
        from src.ml.explain import explain_learner

        learner_id = self._learner_id(request)
        if learner_id is None:
            return _insufficient("Select a learner in the copilot context or include a learner ID in the question.")
        table = self._predictions(request, single_learner=True)
        if table.empty:
            return _insufficient("This learner has no generated prediction in the selected scope.")
        learner_id = str(table.iloc[0]["learner_id"])
        result = explain_learner(self.db_path, self.artifacts_dir, learner_id)
        contributions = _records(result["contributions"].head(request.limit))
        return ToolResult(answer=f"**{learner_id}**\n\n{result['summary']}", sources=[Evidence(
            title="SHAP learner explanation", section="Local model contributions",
            detail=f"Feature contributions are shown on the {result['output_scale']} scale and describe "
                   "influence on this model prediction.",
        )], evidence={
            "learner_id": learner_id, "dropout_probability": float(result["dropout_probability"]),
            "risk_level": result["risk_level"], "contributions": contributions,
        })

    def get_intervention_recommendations(self, request: ToolRequest) -> ToolResult:
        from src.experiments.interventions import recommend

        table = self._predictions(request)
        if table.empty:
            return _insufficient("There are no active predictions to prioritize for intervention review.")
        interventions = [
            {"learner_id": row["learner_id"], "dropout_probability": row["dropout_probability"], **recommend(row)}
            for row in _records(table.head(request.limit))
        ]
        lines = [
            f"- **{row['learner_id']}** · {row['intervention']} · {row['rationale']}"
            for row in interventions
        ]
        return ToolResult(answer="\n".join(["Suggested actions for staff review, ordered by predicted risk.", "", *lines]),
                          sources=[Evidence(
            title="Intervention rules and active predictions", section="Recommended staff actions",
            detail="Recommendations match observed signals to a transparent intervention rule for manual review.",
        )], evidence={"interventions": interventions})

    def retrieve_academic_policy(self, request: ToolRequest) -> ToolResult:
        hits = self.policy_index.search(request.question, k=min(request.limit, 3))
        if not hits:
            return _insufficient("I could not find sufficient evidence for this question in the fictional policy library.")
        primary = hits[0]
        return ToolResult(
            answer=f"**{primary.section}** [1]\n\n{primary.text}",
            sources=[Evidence(title=hit.title, section=hit.section, detail=hit.text) for hit in hits],
            evidence={"policies": [hit.model_dump() for hit in hits]},
            retrieval_mode=primary.retrieval_mode,
        )

    def get_assignment_outliers(self, request: ToolRequest) -> ToolResult:
        from src.analytics.metrics import assignment_performance

        with self._connect() as conn:
            scope = _resolve_scope(conn, request)
            assignments = assignment_performance(conn, _filters(scope, request))
        scored = int(assignments["scored_submissions"].sum())
        if not scored:
            return _insufficient("The selected period has no scored assignment submissions.")
        observed_rate = float(assignments["failed_submissions"].sum() / scored)
        eligible = assignments[(assignments["scored_submissions"] >= 10) & (assignments["failure_rate"] > observed_rate)]
        rows = _records(eligible.sort_values(["failure_rate", "scored_submissions"], ascending=False).head(request.limit))
        lines = [
            f"- **{row['assignment_name']}** ({row['program_name']}) · {_pct(row['failure_rate'])} failures "
            f"among {row['scored_submissions']:,} scored submissions"
            for row in rows
        ]
        intro = f"The scoped failure rate is {_pct(observed_rate)} across {scored:,} scored submissions."
        eligibility = ("The assignments below exceed that rate with at least 10 scored submissions."
                       if rows else "No assignment with at least 10 scored submissions exceeds that rate.")
        return ToolResult(answer="\n".join([intro, eligibility, "", *lines]).strip(), sources=[Evidence(
            title="vw_assignment_performance", section="Observed assignment failure rates",
            detail="Failure rate is failed submissions divided by scored submissions. This comparison ranks "
                   "observed differences without testing statistical significance.",
        )], evidence={"scoped_failure_rate": observed_rate, "scored_submissions": scored, "assignments": rows})
