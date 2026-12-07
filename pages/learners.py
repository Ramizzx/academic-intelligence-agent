import streamlit as st

from src import config, ui
from src.experiments.interventions import recommend
from src.ml.explain import explain_learner

ui.page_header("Learner Intelligence", "Review current risk, inspect the strongest signals, and prioritize learner support.")
filters = ui.filter_bar("learners", dates=False)
with st.expander("Intervention thresholds and capacity"):
    medium, high, capacity = ui.risk_controls("learners")
rows = ui.prediction_scope(filters, medium, high, capacity)
if rows.empty:
    st.info("There are no scored active learners in this scope. Choose an active cohort.")
    st.stop()

snapshot = rows["snapshot_date"].iloc[0]
metrics = st.columns(3)
metrics[0].metric("Scored learners", f"{len(rows):,}")
metrics[1].metric("High risk", f"{rows['risk_level'].eq('High').sum():,}")
metrics[2].metric("Within capacity", f"{rows['within_capacity'].sum():,}")
st.caption(f"Active snapshot {str(snapshot)[:10]} · 56-day risk horizon · High risk starts at {high:.0%}.")

query, levels = st.columns(2)
search = query.text_input("Search learner ID", placeholder="e.g. L04601")
selected_levels = levels.multiselect("Risk level", ("High", "Medium", "Low"), default=("High", "Medium", "Low"))
rows = rows.loc[rows["risk_level"].isin(selected_levels)]
if search.strip():
    rows = rows.loc[rows["learner_id"].str.contains(search.strip(), case=False, regex=False)]
display = rows.copy()
for field in ("attendance_rate", "dropout_probability"):
    display[field] = display[field].map(ui.percent)
ui.table(display, {"learner_id": "Learner", "program_name": "Program", "cohort_id": "Cohort", "risk_level": "Risk band",
                   "dropout_probability": "Dropout risk", "attendance_rate": "Attendance", "overdue_assignments": "Overdue",
                   "days_since_last_login": "Days inactive", "within_capacity": "In queue"})
if rows.empty:
    st.info("No learners match those filters.")
    st.stop()

st.subheader("Learner profile")
learner_id = st.selectbox("Inspect learner", rows["learner_id"].tolist())
learner = rows.loc[rows["learner_id"].eq(learner_id)].iloc[0]
explanation = explain_learner(config.DATABASE, config.ARTIFACTS, learner_id,
                              medium_threshold=medium, high_threshold=high)
action = recommend(learner)
with st.container(border=True):
    st.markdown(f"**{learner_id} · {learner['program_name']} · {learner['cohort_id']}**")
    signals = st.columns(4)
    signals[0].metric("Predicted risk", ui.percent(learner["dropout_probability"]))
    signals[1].metric("Risk band", learner["risk_level"])
    signals[2].metric("Attendance", ui.percent(learner["attendance_rate"]))
    signals[3].metric("Overdue assignments", f"{learner['overdue_assignments']:.0f}")
    st.write(explanation["summary"])
    st.markdown(f"**Suggested action · {action['intervention']}**")
    st.write(action["rationale"])
    st.page_link("pages/explain.py", label="Open Explainable AI", icon=":material/account_tree:")
