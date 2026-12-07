import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src.analytics.metrics import KPI_DEFINITIONS, cohort_health, get_kpis, retention, weekly_engagement
from src.data.database import connect

ui.page_header("Executive Overview", "Turning learner data into proactive academic decisions.", "Academic operations")
filters = ui.filter_bar("overview")
with connect(config.DATABASE) as conn:
    kpis = get_kpis(conn, filters)
    weekly = weekly_engagement(conn, filters)
    cohorts = cohort_health(conn, filters)
    retained = retention(conn, filters)
predictions = ui.prediction_scope(filters)
high = predictions["risk_level"].eq("High").sum()

first = st.columns(4)
first[0].metric("Total learners", f"{kpis['total_learners']:,}", help=KPI_DEFINITIONS["total_learners"])
first[1].metric("Active learners", f"{kpis['active_learners']:,}", help=KPI_DEFINITIONS["active_learners"])
first[2].metric("High risk · current model", f"{high:,}", help="Scored active learners at or above the default 50% risk threshold.")
first[3].metric("Average attendance", ui.percent(kpis["attendance_rate"]), help=f"Attended sessions / {kpis['scheduled_sessions']:,} scheduled sessions.")

second = st.columns(4)
second[0].metric("Assignment completion", ui.percent(kpis["assignment_completion_rate"]), help=f"Submitted / {kpis['assignments_due']:,} due assignments.")
second[1].metric("Assessment pass rate", ui.percent(kpis["assessment_pass_rate"]), help=f"Passed / {kpis['assessed_units']:,} assessed learner-assessment units.")
second[2].metric("Matured completion", ui.percent(kpis["course_completion_rate"]), help=f"Completed / {kpis['matured_learners']:,} learners in matured cohorts.")
second[3].metric("Matured dropout", ui.percent(kpis["dropout_rate"]), help=f"Dropped out / {kpis['matured_learners']:,} learners in matured cohorts.")
st.caption("Active counts use the end date. Historical outcomes include cohorts due to finish in the date window. Model risk uses the latest active snapshot.")

left, right = st.columns([1.35, 1])
with left, st.container(border=True):
    st.subheader("Weekly academic engagement")
    if weekly.empty:
        st.info("No activity in this date window.")
    else:
        fig = go.Figure()
        ui.line(fig, weekly["week_start"], weekly["attendance_rate"], "Attendance", ui.TEAL)
        ui.line(fig, weekly["week_start"], weekly["assignment_completion_rate"], "Assignments", ui.BLUE)
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        ui.chart(fig, height=288)
with right, st.container(border=True):
    st.subheader("Weekly learner retention")
    if retained.empty:
        st.info("No retention observations in this date window.")
    else:
        retention_by_week = retained.groupby("week_start", as_index=False)[["eligible_learners", "retained_learners"]].sum()
        rates = retention_by_week["retained_learners"] / retention_by_week["eligible_learners"].replace(0, float("nan"))
        fig = go.Figure()
        ui.line(fig, retention_by_week["week_start"], rates, "Retention", ui.TEAL)
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        ui.chart(fig, height=288, legend=False)
        st.caption("Weighted by original enrollment for the cohorts scheduled each week.")

st.subheader("Cohort performance")
cohorts = cohorts.copy()
for rate in ("attendance_rate", "assignment_completion_rate", "assessment_pass_rate", "dropout_rate"):
    cohorts[rate] = cohorts[rate].map(ui.percent)
ui.table(cohorts, {"cohort_name": "Cohort", "program_name": "Program", "total_learners": "Enrolled",
                   "active_learners": "Active", "attendance_rate": "Attendance", "assignment_completion_rate": "Assignments",
                   "assessment_pass_rate": "Assessments", "dropout_rate": "Matured dropout"}, height=300)
