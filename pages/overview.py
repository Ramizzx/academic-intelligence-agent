from html import escape

import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src.analytics.metrics import Filters, KPI_DEFINITIONS, cohort_health, get_kpis, retention, weekly_engagement
from src.analytics.root_cause import investigate_kpi_change
from src.data.database import connect
from src.data.generate_data import AS_OF_DATE
from src.watchlist import saved_learner_ids

st.html('<header class="aia-hero"><div><p class="aia-kicker">Academic operations</p>'
        '<h1 class="aia-page-title">Executive Overview</h1>'
        '<p class="aia-subtitle">Turning learner data into proactive academic decisions.</p></div>'
        f'<div class="aia-snapshot"><span>Synthetic model snapshot</span><strong>{AS_OF_DATE:%d %b %Y}</strong></div></header>')
with st.container(border=True):
    filters = ui.filter_bar("overview")
with connect(config.DATABASE) as conn:
    kpis = get_kpis(conn, filters)
    weekly = weekly_engagement(conn, filters)
    cohorts = cohort_health(conn, filters)
    retained = retention(conn, filters)
    attendance_change = investigate_kpi_change(conn, filters, period_weeks=2)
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

left, right = st.columns([1.65, 1])
with left, st.container(border=True):
    st.subheader("Portfolio trends")
    engagement_tab, retention_tab = st.tabs(["Engagement", "Retention"])
    with engagement_tab:
        if weekly.empty:
            st.info("No weekly activity in this date window.")
        else:
            fig = go.Figure()
            ui.line(fig, weekly["week_start"], weekly["attendance_rate"], "Attendance", ui.COBALT)
            ui.line(fig, weekly["week_start"], weekly["assignment_completion_rate"], "Assignments", ui.BLUE)
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            ui.chart(fig, height=286)
    with retention_tab:
        retention_by_week = retained.groupby("week_start", as_index=False)[["eligible_learners", "retained_learners"]].sum()
        if retention_by_week.empty:
            st.info("No retention observations in this date window.")
        else:
            rates = retention_by_week["retained_learners"] / retention_by_week["eligible_learners"].replace(0, float("nan"))
            fig = go.Figure()
            ui.line(fig, retention_by_week["week_start"], rates, "Retention", ui.COBALT)
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            ui.chart(fig, height=286, legend=False)
            st.caption("Retention is weighted by original enrollment for the cohorts scheduled each week.")

with right, st.container(border=True):
    st.subheader("Attendance watch")
    st.caption("Largest declines across comparable two-week periods.")
    declines = sorted((row for row in attendance_change["segments"] if row["change"] < 0), key=lambda row: row["change"])[:3]
    if declines:
        rows = []
        for row in declines:
            rows.append(f'<div class="aia-watch-row"><div><strong>{escape(row["cohort_name"])}</strong>'
                        f'<small>{row["previous"]:.1%} to {row["current"]:.1%} attendance</small></div>'
                        f'<span class="aia-watch-delta">{row["change"] * 100:+.1f} pp</span></div>')
        st.html("".join(rows))
        names = {row["cohort_id"]: row["cohort_name"] for row in declines}
        cohort_id = st.selectbox("Cohort to investigate", list(names), format_func=names.__getitem__)
        if st.button("Investigate attendance", type="primary", width="stretch"):
            st.session_state["pending_cohort_investigation"] = Filters(cohort=cohort_id, start=filters.start, end=filters.end)
            st.switch_page("pages/cohorts.py")
    elif attendance_change["status"] == "ok":
        st.info("Attendance held steady or improved in all comparable cohorts.")
    else:
        st.info("The selected scope needs two complete comparison periods with enough attendance records.")
    if saved_count := len(saved_learner_ids()):
        st.page_link("pages/learners.py", label=f"Learner watchlist · {saved_count} saved", icon=":material/bookmarks:",
                     query_params={"view": "watchlist"})

st.subheader("Cohort performance")
cohorts = cohorts.copy()
for rate in ("attendance_rate", "assignment_completion_rate", "assessment_pass_rate", "dropout_rate"):
    cohorts[rate] = cohorts[rate].map(ui.percent)
ui.table(cohorts, {"cohort_name": "Cohort", "program_name": "Program", "total_learners": "Enrolled",
                   "active_learners": "Active", "attendance_rate": "Attendance", "assignment_completion_rate": "Assignments",
                   "assessment_pass_rate": "Assessments", "dropout_rate": "Matured dropout"}, height=300)
