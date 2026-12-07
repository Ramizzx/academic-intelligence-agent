import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src.analytics.metrics import assessment_performance, assignment_performance, cohort_health, weekly_engagement
from src.analytics.root_cause import investigate_kpi_change
from src.data.database import connect

ui.page_header("Cohort Analytics", "Compare cohort performance and investigate changes using attendance, engagement, and academic records.")
filters = ui.filter_bar("cohorts")
with connect(config.DATABASE) as conn:
    cohorts = cohort_health(conn, filters)
    weekly = weekly_engagement(conn, filters)
    assessments = assessment_performance(conn, filters)
    assignments = assignment_performance(conn, filters)

trend, investigate, assessment_tab = st.tabs(["Cohort comparison", "Investigate a change", "Assessments & assignments"])
with trend:
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Cohort attendance")
        bars = cohorts.dropna(subset=["attendance_rate"]).sort_values("attendance_rate")
        if bars.empty:
            st.info("No attendance records in this window.")
        else:
            bars = bars.head(12)
            fig = go.Figure(go.Bar(y=bars["cohort_name"], x=bars["attendance_rate"], orientation="h",
                                   marker_color=ui.TEAL, hovertemplate="%{y}<br>%{x:.1%}<extra></extra>"))
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
            ui.chart(fig, height=390, legend=False)
    with right, st.container(border=True):
        st.subheader("Weekly learning hours")
        if weekly.empty:
            st.info("No weekly observations in this window.")
        else:
            fig = go.Figure()
            ui.line(fig, weekly["week_start"], weekly["weekly_learning_hours"], "Hours per reporting learner", ui.BLUE, False)
            fig.update_yaxes(title="Hours per learner", rangemode="tozero")
            ui.chart(fig, height=390, legend=False)
    for rate in ("attendance_rate", "assignment_completion_rate", "assessment_pass_rate", "course_completion_rate", "dropout_rate"):
        cohorts[rate] = cohorts[rate].map(ui.percent)
    ui.table(cohorts, {"cohort_name": "Cohort", "program_name": "Program", "total_learners": "Enrolled",
                       "attendance_rate": "Attendance", "assignment_completion_rate": "Assignments", "assessment_pass_rate": "Assessments",
                       "course_completion_rate": "Matured completion", "dropout_rate": "Matured dropout"})

with investigate:
    st.subheader("KPI change investigation")
    st.caption("Choose AI Engineering Cohort E to inspect a decline built into the synthetic activity history.")
    choices = {"Attendance": "attendance_rate", "Assignment completion": "assignment_completion_rate",
               "Assessment pass rate": "assessment_pass_rate", "Learning hours": "weekly_learning_hours"}
    col1, col2 = st.columns(2)
    label = col1.selectbox("KPI", list(choices))
    weeks = col2.select_slider("Weeks per comparison period", options=[1, 2, 3, 4], value=2)
    if st.button("Investigate KPI change", type="primary"):
        with connect(config.DATABASE) as conn:
            findings = investigate_kpi_change(conn, filters, metric=choices[label], period_weeks=weeks)
        st.session_state["kpi_findings"] = (filters, label, weeks, findings)
    prior = st.session_state.get("kpi_findings")
    if prior and prior[:3] == (filters, label, weeks):
        findings = prior[3]
        st.write(findings.get("summary") or findings.get("message") or "Review the evidence for the selected comparison.")
        if findings["status"] == "ok":
            hours = choices[label] == "weekly_learning_hours"
            period_metrics = st.columns(3)
            for column, period in zip(period_metrics[:2], ("previous", "current"), strict=True):
                values = findings[period]
                formatted = f"{values['value']:.2f} h" if hours else ui.percent(values["value"])
                column.metric(f"{period.title()} period", formatted)
                column.caption(f"{values['start']} to {values['end']} · {ui.percent(values['coverage'], 0)} coverage")
            change = findings["change"]
            period_metrics[2].metric("Change", f"{change:+.2f} h" if hours else f"{change * 100:+.1f} pp")
            related = pd.DataFrame(findings["related_metrics"])
            if not related.empty:
                labels = {value: key for key, value in choices.items()}
                related["label"] = related["metric"].map(labels)
                related["movement"] = related.apply(lambda row: f"{row['change']:+.2f} h"
                                                     if row["metric"] == "weekly_learning_hours"
                                                     else f"{row['change'] * 100:+.1f} pp", axis=1)
                st.markdown("**Other metrics in the same periods**")
                ui.table(related, {"label": "KPI", "movement": "Change"}, height=150)
            segments = pd.DataFrame(findings["learner_segments"])
            if not segments.empty:
                segments["movement"] = segments["change"].map(lambda value: f"{value:+.2f} h" if hours else f"{value * 100:+.1f} pp")
                st.markdown("**Matched learners by prior weekly activity**")
                ui.table(segments, {"prior_weekly_hours_band": "Prior activity", "matched_learners": "Learners", "movement": "Change"}, height=150)
        if findings.get("recommendation"):
            st.info(findings["recommendation"])
        st.caption("These are observed changes and associated patterns. Establishing a cause requires additional investigation.")
        with st.expander("Supporting metrics and completeness", expanded=True):
            st.json(findings, expanded=2)

with assessment_tab:
    st.subheader("Assessment pass rate by cohort")
    if assessments.empty:
        st.info("No completed assessment attempts in this window.")
    else:
        heat = assessments.pivot_table(index="cohort_name", columns="assessment_name", values="assessment_pass_rate", aggfunc="mean")
        if heat.empty:
            st.info("No pass rates are available.")
        else:
            fig = go.Figure(go.Heatmap(x=heat.columns, y=heat.index, z=heat.to_numpy(), zmin=0, zmax=1,
                                       colorscale=[[0, "#eef4ff"], [.5, "#83c8cb"], [1, "#087f79"]],
                                       colorbar={"tickformat": ".0%"}, hovertemplate="%{y}<br>%{x}: %{z:.1%}<extra></extra>"))
            ui.chart(fig, height=min(720, max(320, len(heat) * 23 + 65)), legend=False)
    st.subheader("Assignment submissions")
    for field in ("failure_rate", "assignment_completion_rate"):
        assignments[field] = assignments[field].map(ui.percent)
    ui.table(assignments, {"program_name": "Program", "assignment_name": "Assignment", "assignments_due": "Due",
                           "submissions": "Submitted", "overdue_assignments": "Overdue", "failure_rate": "Failure rate",
                           "assignment_completion_rate": "Completion"})
    st.caption("Failure rate is the share of scored submissions below 60%. Overdue assignments are tracked separately.")
