import streamlit as st

from src import config, ui
from src.reporting.briefing import AUDIENCES, KINDS, generate_briefing

ui.page_header("Automated Briefings", "Generate a stakeholder-specific summary using validated metrics and the current learner-risk queue.")
filters = ui.filter_bar("briefing")
left, right = st.columns(2)
audience = left.selectbox("Audience", list(AUDIENCES))
kind = right.selectbox("Briefing format", KINDS)
if st.button("Generate briefing", type="primary"):
    with st.spinner("Assembling the academic briefing…"):
        report = generate_briefing(config.DATABASE, config.ARTIFACTS, audience, kind, filters)
    st.session_state["briefing"] = (filters, audience, kind, report)

saved = st.session_state.get("briefing")
if saved and saved[:3] == (filters, audience, kind):
    report = saved[3]
    first, second, third = st.columns(3)
    first.download_button("Download Markdown", report["markdown"], "academic-briefing.md", "text/markdown", width="stretch")
    second.download_button("Download HTML", report["html"], "academic-briefing.html", "text/html", width="stretch")
    third.download_button("Download CSV", report["csv"], "academic-briefing.csv", "text/csv", width="stretch")
    with st.container(border=True):
        st.markdown(report["markdown"])

with st.expander("Run briefings on a schedule"):
    st.code('python -m src.reporting.scheduler --kind "Weekly cohort performance"', language="bash")
    st.write("Run this command from the project directory using cron or Windows Task Scheduler. Job logs and report bundles appear in the local artifacts directory.")
