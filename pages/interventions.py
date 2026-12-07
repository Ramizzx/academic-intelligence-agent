import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.experiments.ab_testing import analyze_trial, sample_size_per_arm, simulate_trial
from src.experiments.interventions import recommend

ui.page_header("Interventions & Experiments", "Build a capacity-aware support queue and explore a randomized intervention study.")
queue_tab, experiment_tab = st.tabs(["Intervention queue", "Simulated A/B study"])
with queue_tab:
    filters = ui.filter_bar("queue", dates=False)
    with st.expander("Risk thresholds and capacity"):
        medium, high, capacity = ui.risk_controls("queue")
    predictions = ui.prediction_scope(filters, medium, high, capacity)
    priority = predictions.loc[predictions["within_capacity"]].copy()
    outcomes = [recommend(row) for row in priority.to_dict("records")]
    for field in ("intervention", "rationale"):
        priority[field] = [outcome[field] for outcome in outcomes]
    priority["dropout_probability"] = priority["dropout_probability"].map(ui.percent)
    st.metric("Learners queued for review", f"{len(priority):,}", help="Highest predicted risk above the high-risk threshold, up to capacity.")
    if priority.empty:
        st.info("The current scope and thresholds produce an empty support queue.")
    else:
        ui.table(priority, {"priority": "Priority", "learner_id": "Learner", "program_name": "Program", "cohort_id": "Cohort",
                            "dropout_probability": "Predicted risk", "intervention": "Suggested action", "rationale": "Observed signal"}, height=440)
    st.caption("Recommendations apply transparent rules to academic signals. An operator reviews each action.")

with experiment_tab:
    st.subheader("Assignment reminder experiment")
    st.caption("Outcomes are simulated with random assignment. The dropout score does not estimate treatment effects.")
    a, b, c = st.columns(3)
    n = a.number_input("Total participant count", min_value=100, max_value=20000, value=1200, step=100)
    baseline = b.slider("Assumed control completion (%)", 10, 80, 60)
    uplift = c.slider("Assumed absolute treatment lift (pp)", 1, 15, 6)
    study = analyze_trial(simulate_trial(int(n), baseline / 100, uplift / 100))
    a, b, c, d = st.columns(4)
    a.metric("Control completion", ui.percent(study["control_rate"]), help=f"{study['control_n']:,} learners assigned to control.")
    b.metric("Treatment completion", ui.percent(study["treatment_rate"]), help=f"{study['treatment_n']:,} learners assigned to treatment.")
    c.metric("Absolute uplift", f"{study['absolute_uplift'] * 100:+.1f} pp")
    d.metric("Relative uplift", ui.percent(study["relative_uplift"]))
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Simulated outcome by group")
        fig = go.Figure(go.Bar(x=["Control", "Treatment"], y=[study["control_rate"], study["treatment_rate"]],
                               marker_color=[ui.BLUE, ui.COBALT], hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        ui.chart(fig, height=280, legend=False)
    with right, st.container(border=True):
        st.subheader("Study diagnostics")
        st.write(f"95% interval for absolute uplift · {study['ci_low'] * 100:+.1f} to {study['ci_high'] * 100:+.1f} percentage points")
        st.write(f"Two-sided p-value · {study['p_value']:.4f} · {'Significant' if study['significant'] else 'Inconclusive'} at 5%")
        st.write(f"Sample ratio mismatch · p={study['srm_p_value']:.3f} · {'Flagged' if study['srm_flag'] else 'Within expected variation'}")
        balance = study["engagement_smd"]
        st.write(f"Arm sizes · {study['control_n']:,} control · {study['treatment_n']:,} treatment")
        if balance is not None:
            st.write(f"Pre-trial engagement · {study['control_engagement']:.1%} control · {study['treatment_engagement']:.1%} treatment · SMD {balance:+.3f}")
        power = st.select_slider("Target power", options=[.70, .80, .90, .95], value=.80, format_func=lambda n: f"{n:.0%}")
        st.metric("Planned sample per arm", f"{sample_size_per_arm(baseline / 100, uplift / 100, power):,}",
                  help="Equal allocation, two-sided 5% test, normal approximation.")
