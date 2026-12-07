import streamlit as st

from src import config, ui
from src.experiments.interventions import recommend
from src.ml.explain import explain_learner
from src.watchlist import remove_saved_learner, save_learner_button, saved_learner_ids

ui.page_header("Learner Intelligence", "Review dropout risk, save learners for follow-up, and export a filtered queue.")
filters = ui.filter_bar("learners", dates=False)
with st.expander("Intervention thresholds and capacity"):
    medium, high, capacity = ui.risk_controls("learners")
rows = ui.prediction_scope(filters, medium, high, capacity)
saved_ids = saved_learner_ids()

metrics = st.columns(4)
metrics[0].metric("Scored learners", f"{len(rows):,}")
metrics[1].metric("High risk", f"{rows['risk_level'].eq('High').sum():,}")
metrics[2].metric("Within capacity", f"{rows['within_capacity'].sum():,}")
metrics[3].metric("Watchlist", f"{len(saved_ids):,}", help="Saved learners across all programs in this browser session.")
if not rows.empty:
    snapshot = rows["snapshot_date"].iloc[0].date()
    st.caption(f"Active snapshot {snapshot} · 56-day risk horizon · High risk starts at {high:.0%}.")

if saved_ids:
    with st.expander("Manage watchlist", icon=":material/bookmarks:"):
        saved, removal = st.columns([2, 1], vertical_alignment="bottom")
        learner_to_remove = saved.selectbox("Saved learner ID", sorted(saved_ids))
        removal.button("Remove saved learner", on_click=remove_saved_learner, args=(learner_to_remove,))
        st.caption("Your watchlist is available across pages for this browser session.")

with st.container(border=True):
    controls = st.columns([1, 1.4, .8], vertical_alignment="center")
    search = controls[0].text_input("Search learner ID", placeholder="e.g. L04601")
    selected_levels = controls[1].multiselect("Risk level", ("High", "Medium", "Low"), default=("High", "Medium", "Low"))
    watchlist_only = controls[2].toggle("Watchlist only", value=st.query_params.get("view") == "watchlist",
                                        key="learners_watchlist_only")

if rows.empty:
    st.info("There are no scored active learners in this scope. Choose an active cohort.")
    st.stop()
rows = rows.loc[rows["risk_level"].isin(selected_levels)]
if search.strip():
    rows = rows.loc[rows["learner_id"].str.contains(search.strip(), case=False, regex=False)]
if watchlist_only:
    rows = rows.loc[rows["learner_id"].isin(saved_ids)]
if rows.empty:
    if watchlist_only and not saved_ids:
        st.info("Your watchlist is empty. Turn off Watchlist only, inspect a learner, and save their profile.")
    elif watchlist_only:
        st.info("No saved learners match these filters. Adjust the filters or open Manage watchlist above.")
    else:
        st.info("No learners match those filters.")
    st.stop()

fields = {"learner_id": "Learner", "program_name": "Program", "cohort_name": "Cohort", "risk_level": "Risk band",
          "dropout_probability": "Dropout risk", "attendance_rate": "Attendance", "overdue_assignments": "Overdue",
          "days_since_last_login": "Days inactive", "within_capacity": "In queue"}
ui.table(rows, fields, column_config={
    "Learner": st.column_config.TextColumn(pinned=True),
    "Dropout risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
    "Attendance": st.column_config.NumberColumn(format="percent"),
})
st.download_button("Download filtered watchlist" if watchlist_only else "Download filtered learners",
                   rows[[*fields, "snapshot_date", "horizon_end_date"]].to_csv(index=False),
                   file_name="learner-watchlist.csv" if watchlist_only else "learner-risk-scope.csv",
                   mime="text/csv", icon=":material/download:", on_click="ignore",
                   help="Exports the rows matching your current filters. Probability and attendance are fractions from 0 to 1.")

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
    actions = st.columns([1, 1])
    with actions[0]:
        save_learner_button(learner_id)
    actions[1].page_link("pages/explain.py", label="Explain this prediction", icon=":material/account_tree:",
                         query_params={"learner": learner_id})
