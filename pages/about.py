import streamlit as st

from src import branding, ui

ui.page_header("About & Architecture", "An independent portfolio demonstration for academic operations teams.")
st.html(f'<div class="aia-credit"><img src="{branding.image_url(branding.WORDMARK)}" '
        'alt="Great Learning 12-year anniversary wordmark">'
        '<div><strong>Brand inspiration · Great Learning</strong>'
        '<p>Academic Intelligence Agent is an independent portfolio project. '
        'All learner records, policies, and results are synthetic.</p></div></div>')
st.subheader("From weekly activity to academic decisions")
st.write("This demo brings learner attendance, coursework, engagement, and support signals into one workflow for monitoring cohorts, reviewing dropout risk, investigating changes, and preparing stakeholder reports.")
left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("Data and predictive modelling")
    st.markdown("""
- Seeded EdTech activity lands in a typed DuckDB warehouse. Validation and reconciliation gate publication.
- Reusable SQL views drive cohort analytics and point-in-time features.
- Chronological, separated cohorts support model selection and final testing. SHAP attributes model predictions to academic signals.
""")
with right, st.container(border=True):
    st.subheader("Academic intelligence")
    st.markdown("""
- LangGraph routes each question to one approved analytical or retrieval tool.
- Chroma retrieves cited fictional policy sections. An optional OpenAI-compatible provider can phrase the results.
- Transparent intervention rules, a simulated randomized experiment, and downloadable reports complete the operating workflow.
""")
st.subheader("KPI definitions")
st.markdown("""
| KPI | Definition |
|---|---|
| Attendance | Attended sessions divided by scheduled sessions in the activity window. |
| Assignment completion | Submitted assignments divided by assignments due in the activity window. |
| Assessment pass rate | Learner-assessment units with a best attempt of at least 60% divided by all attempted units. |
| Course completion / dropout | Completed / dropped-out learners divided by enrolled learners in matured cohorts, respectively. |
| Weekly retention | Original enrollees who have yet to withdraw by that program week, divided by original enrollees. |
| High-risk learners | Active learners with scores at or above the selected alert threshold. |
""")
st.subheader("Scope and limitations")
st.write("The data, policies, and experiments are synthetic. Model performance reflects this simulation. Predictions and observed KPI changes can guide a review. Decisions about causality or treatment effectiveness need appropriately designed real-world evidence.")
