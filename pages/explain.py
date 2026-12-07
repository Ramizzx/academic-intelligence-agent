import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src.analytics.metrics import Filters
from src.experiments.interventions import recommend
from src.ml.explain import explain_global, explain_learner
from src.watchlist import save_learner_button

ui.page_header("Explainable AI", "See how the trained model uses academic signals across learners and within a single prediction.")
predictions = ui.prediction_scope(Filters())
learner_ids = predictions["learner_id"].tolist()
requested_learner = st.query_params.get("learner")
if not learner_ids:
    st.info("There are no scored active learners to explain.")
    st.stop()
requested_index = learner_ids.index(requested_learner) if requested_learner in learner_ids else None
global_tab, local_tab = st.tabs(["Global explanation", "Single learner"],
                               default="Single learner" if requested_index is not None else "Global explanation")


@st.cache_data(show_spinner="Calculating SHAP values…")
def global_shap(stamp: int):
    return explain_global(config.DATABASE, config.ARTIFACTS)


with global_tab:
    values = global_shap(config.READY.stat().st_mtime_ns)
    importance = values.assign(magnitude=values["contribution"].abs()).groupby("feature_label")["magnitude"].mean()
    importance = importance.nlargest(10).sort_values()
    left, right = st.columns([1, 1.25])
    with left, st.container(border=True):
        st.subheader("Global feature importance")
        bars = go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h", marker_color=ui.COBALT))
        bars.update_xaxes(title="Mean absolute SHAP contribution")
        ui.chart(bars, height=382, legend=False)
    with right, st.container(border=True):
        st.subheader("SHAP contribution distribution")
        sample = values.loc[values["feature_label"].isin(importance.index)].copy()
        labels = {feature: position for position, feature in enumerate(importance.index)}
        position = sample["feature_label"].map(labels).astype(float) + np.random.default_rng(7).uniform(-.22, .22, len(sample))
        fig = go.Figure(go.Scattergl(x=sample["contribution"], y=position, text=sample["feature_label"], mode="markers",
                                    marker={"size": 6, "opacity": .60, "color": sample["relative_value"].fillna(.5),
                                            "colorscale": [[0, ui.COBALT], [1, "#cc8140"]], "cmin": 0, "cmax": 1,
                                            "colorbar": {"tickvals": [0, 1], "ticktext": ["Low", "High"]}, "showscale": True},
                                    hovertemplate="%{text}<br>Contribution %{x:.3f}<extra></extra>"))
        fig.add_vline(x=0, line_color="#8191aa", line_width=1)
        fig.update_yaxes(tickmode="array", tickvals=list(labels.values()), ticktext=list(labels))
        fig.update_xaxes(title="SHAP contribution")
        ui.chart(fig, height=382, legend=False)
    st.caption(f"Explanations use a reproducible sample of {values['learner_id'].nunique():,} active learners. Color reflects relative feature value where numeric.")

with local_tab:
    learner = st.selectbox("Learner", learner_ids, index=requested_index or 0, key="shap_learner")
    detail = explain_learner(config.DATABASE, config.ARTIFACTS, learner)
    row = predictions.loc[predictions["learner_id"].eq(learner)].iloc[0]
    action = recommend(row)
    stats = st.columns(4)
    stats[0].metric("Predicted risk", ui.percent(detail["dropout_probability"]))
    stats[1].metric("Risk band", detail["risk_level"])
    stats[2].metric("Attendance", ui.percent(row["attendance_rate"]))
    stats[3].metric("Days inactive", f"{row['days_since_last_login']:.0f}")
    st.write(detail["summary"])
    all_contributions = detail["contributions"]
    top = all_contributions.loc[all_contributions["contribution"].abs().nlargest(7).index]
    other = float(all_contributions["contribution"].sum() - top["contribution"].sum())
    right_labels = ["Baseline", *top["feature_label"].tolist(), "Other features", "Model output"]
    fig = go.Figure(go.Waterfall(orientation="h", measure=["absolute", *(["relative"] * (len(top) + 1)), "total"],
                                 y=right_labels, x=[detail["base_value"], *top["contribution"].tolist(), other, 0],
                                 increasing={"marker": {"color": ui.RISK}}, decreasing={"marker": {"color": ui.TEAL}},
                                 totals={"marker": {"color": ui.BLUE}}, connector={"line": {"color": "#aab9ce"}}))
    fig.update_xaxes(title=detail["output_scale"])
    fig.update_yaxes(autorange="reversed")
    with st.container(border=True):
        st.subheader("Learner SHAP waterfall")
        ui.chart(fig, height=370, legend=False)
    st.caption(f"Contributions use the model's {detail['output_scale']} scale. The displayed risk comes from the prediction pipeline. SHAP describes model behavior and cannot establish a cause.")
    st.markdown(f"**Suggested action · {action['intervention']}**")
    st.write(action["rationale"])
    save_learner_button(learner)
    ui.table(top, {"feature_label": "Signal", "display_value": "Observed value", "contribution": "SHAP contribution"}, height=240)
