import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src.ml.evaluate import load_evaluation, threshold_tradeoff

ui.page_header("Model Evaluation", "Compare four candidates on chronological cohorts and inspect the final model's threshold behavior.")
evaluation = load_evaluation(config.ARTIFACTS)
chosen = evaluation["selected_model"]
test = evaluation["selected_test"]
first, second, third, fourth = st.columns(4)
first.metric("Selected model", chosen)
second.metric("Final test PR-AUC", f"{test['pr_auc']:.3f}")
third.metric("Final test ROC-AUC", f"{test['roc_auc']:.3f}")
fourth.metric("Test dropout prevalence", ui.percent(test["prevalence"]))

comparison, threshold_tab, validation = st.tabs(["Model comparison", "Threshold trade-offs", "Split and calibration"])
metrics = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
           "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier score"}
with comparison:
    split = st.radio("Evaluation split", ("Validation", "Test"), horizontal=True)
    model_rows = []
    for name, values in evaluation["models"].items():
        scores = values[split.lower()]
        model_rows.append({"model": name, **{metric: scores[metric] for metric in metrics}})
    st.dataframe(pd.DataFrame(model_rows).rename(columns={"model": "Model", **metrics}).round(3),
                 width="stretch", hide_index=True)
    st.caption("PR-AUC uses average precision. Validation PR-AUC determines model selection. Precision, recall and F1 use a 50% probability threshold.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Final test confusion matrix")
        confusion = pd.DataFrame(test["confusion_matrix"], columns=["Predicted stay", "Predicted dropout"],
                                 index=["Observed stay", "Observed dropout"])
        st.dataframe(confusion, width="stretch")
    with right, st.container(border=True):
        st.subheader("Final probability metrics")
        labels = ["Accuracy", "Precision", "Recall", "F1", "Brier score"]
        values = [f"{test[metric]:.3f}" for metric in ("accuracy", "precision", "recall", "f1", "brier")]
        st.dataframe(pd.DataFrame({"Metric": labels, "Value": values}), hide_index=True, width="stretch")

with threshold_tab:
    first, second = st.columns(2)
    threshold = first.slider("High-risk alert threshold", .05, .95, config.DEFAULT_HIGH, .01)
    capacity = int(second.number_input("Maximum test alerts", min_value=0, max_value=len(evaluation["test_outcomes"]),
                                       value=min(config.DEFAULT_CAPACITY, len(evaluation["test_outcomes"]))))
    trade = threshold_tradeoff(evaluation["test_outcomes"], evaluation["test_probabilities"], threshold, capacity)
    columns = st.columns(4)
    columns[0].metric("Alerts within capacity", trade["alerts"])
    columns[1].metric("Precision", ui.percent(trade["precision"]))
    columns[2].metric("Recall", ui.percent(trade["recall"]))
    columns[3].metric("False alerts", trade["false_positives"])
    st.caption(f"At this operating point, {trade['false_negatives']:,} observed dropouts in the held-out test cohorts fall outside the queue.")
    points = pd.DataFrame([threshold_tradeoff(evaluation["test_outcomes"], evaluation["test_probabilities"],
                                             p / 100, capacity) for p in range(5, 96, 5)])
    fig = go.Figure()
    for name, color in (("precision", ui.COBALT), ("recall", ui.BLUE)):
        fig.add_scatter(x=points["threshold"], y=points[name], name=name.title(), mode="lines+markers",
                        line={"color": color, "width": 2.5}, hovertemplate="At %{x:.0%}: %{y:.1%}<extra></extra>")
    fig.add_vline(x=threshold, line_color=ui.MUTED, line_dash="dash")
    fig.update_xaxes(tickformat=".0%", title="Alert threshold")
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    with st.container(border=True):
        ui.chart(fig)
    st.caption("The held-out trade-off is diagnostic. Operating thresholds would be set on independent operational data before real use.")

with validation:
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Reliability curve · final test")
        calibration = pd.DataFrame(test["calibration_curve"])
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Reference", line={"color": ui.MUTED, "dash": "dot"})
        fig.add_scatter(x=calibration["mean_predicted"], y=calibration["observed_rate"], mode="lines+markers",
                        name=chosen, line={"color": ui.COBALT, "width": 2.5})
        fig.update_xaxes(title="Mean predicted probability", range=[0, 1], tickformat=".0%")
        fig.update_yaxes(title="Observed dropout rate", range=[0, 1], tickformat=".0%")
        ui.chart(fig)
    with right, st.container(border=True):
        st.subheader("Chronological cohort splits")
        st.json(evaluation["splits"], expanded=2)
        st.subheader("Calibration decision")
        st.json(evaluation["calibration"], expanded=2)
