import json

import pandas as pd
import streamlit as st

from src import config, ui
from src.data.ingestion import demonstrate_validation_error, read_quality
from src.ml.evaluate import load_evaluation

ui.page_header("Data Quality & System Health", "Inspect the pipeline checks, source coverage, model artifacts, and copilot executions.")
quality = read_quality(config.DATABASE)
evaluation = load_evaluation(config.ARTIFACTS)
first, second, third, fourth = st.columns(4)
first.metric("Records processed", f"{quality['records_processed']:,}")
second.metric("Duplicate records", f"{quality['duplicate_records']:,}")
third.metric("Missing values", f"{quality['missing_values']:,}")
fourth.metric("Invalid records", f"{quality['invalid_records']:,}")
st.caption(f"Last successful run {quality['finished_at']} · Synthetic reference date {quality['as_of_date']}")

validation, model, agent = st.tabs(["Pipeline validation", "Model and scoring", "Copilot activity"])
with validation:
    if quality["failed_rules"]:
        st.error("\n".join(quality["failed_rules"]))
    else:
        st.success(f"All {len(quality['checks']):,} validation and reconciliation checks passed.")
    left, right = st.columns(2)
    with left:
        st.subheader("Source freshness")
        freshness = pd.DataFrame.from_dict(quality["freshness"], orient="index").rename_axis("Source").reset_index()
        ui.table(freshness, {"Source": "Source", "latest_date": "Latest source date", "lag_days": "Lag (demo days)"}, height=240)
    with right:
        st.subheader("Source-to-target reconciliation")
        counts = pd.DataFrame.from_dict(quality["reconciliation"], orient="index").rename_axis("Source").reset_index()
        ui.table(counts, {"Source": "Source", "source": "Source rows", "raw": "Raw rows", "validated": "Validated rows"}, height=240)
    with st.expander("See validation rules"):
        ui.table(pd.DataFrame(quality["checks"]), {"table": "Source", "rule": "Rule", "failures": "Failures", "passed": "Passed"}, height=330)
    if st.button("Run isolated fault injection"):
        with st.spinner("Validating a modified copy of the synthetic input…"):
            st.session_state["fault_demo"] = demonstrate_validation_error()
    if fault := st.session_state.get("fault_demo"):
        st.warning(f"Quality gate {fault['status']} · {fault['duplicate_records']} duplicate · {fault['invalid_records']} invalid.")
        st.write(fault["failed_rules"])
        st.caption("The test validates a separate copy in memory. The published warehouse stays available.")

with model:
    first, second, third = st.columns(3)
    first.metric("Selected model", evaluation["selected_model"])
    second.metric("Active predictions", f"{evaluation['prediction_count']:,}")
    third.metric("Model version", evaluation["model_version"])
    st.caption(f"Trained {evaluation['trained_at']}")

with agent:
    if config.AGENT_LOG.exists():
        lines = config.AGENT_LOG.read_text(encoding="utf-8").splitlines()[-30:]
        entries = []
        for line in lines:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if entries:
            st.dataframe(pd.json_normalize(entries[::-1]), hide_index=True, width="stretch")
    else:
        st.info("Ask a question in AI Copilot to create the first execution record.")
    st.caption("The log records route, tool count, result status, and provider usage when available.")
