import os

import streamlit as st

from src import config, ui
from src.ai.agent import EXAMPLE_QUESTIONS, AcademicCopilot

ui.page_header("AI Copilot", "Ask academic operations questions and follow each answer back to its evidence.")
filters = ui.filter_bar("copilot", dates=False)
st.caption("Live wording configured" if os.environ.get("OPENAI_API_KEY", "").strip()
           else "Offline answers from approved analytical tools and the fictional policy library.")


@st.cache_resource(show_spinner=False)
def copilot_for(stamp: int) -> AcademicCopilot:
    return AcademicCopilot(config.DATABASE, config.ARTIFACTS, knowledge_dir=config.KNOWLEDGE,
                           logs_path=config.AGENT_LOG)


history = st.session_state.setdefault("copilot_history", [])
with st.expander("Learner context"):
    predictions = ui.prediction_scope(filters)
    learner_id = st.selectbox("Active learner (optional)", [None, *predictions["learner_id"].tolist()],
                              format_func=lambda value: value or "Choose a learner")
    st.caption("Select a learner for questions about an individual prediction, or include their learner ID in the question.")
with st.container(border=True):
    sample, action = st.columns([4, 1], vertical_alignment="bottom")
    example = sample.selectbox("Example questions", EXAMPLE_QUESTIONS, index=7)
    run_example = action.button("Ask example", width="stretch")
prompt = st.chat_input("Ask about cohort health, learner risk, or an academic policy", max_chars=500)
question = example if run_example else (prompt or "").strip()
if question:
    with st.spinner("Checking the academic evidence…"):
        copilot = copilot_for(config.READY.stat().st_mtime_ns)
        result = copilot.ask(question, program=filters.program, cohort=filters.cohort, learner_id=learner_id)
    history.append((question, result))
    del history[:-8]

for asked, result in history:
    with st.chat_message("user"):
        st.write(asked)
    with st.chat_message("assistant"):
        st.markdown(result.answer)
        if result.sources:
            st.markdown("**Sources**")
            for index, source in enumerate(result.sources, start=1):
                st.markdown(f"- [{index}] {source.title} · {source.section}")
        with st.expander("Evidence and workflow"):
            st.caption(f"{result.mode} · {result.tool_calls} approved tool call · {result.status.replace('_', ' ')}")
            st.write(" → ".join(stage.replace("_", " ") for stage in result.trace))
            if result.retrieval_mode:
                st.caption(result.retrieval_mode)
            if result.usage:
                st.json(result.usage.model_dump(), expanded=False)
            if result.evidence:
                st.json(result.evidence, expanded=False)
            for source in result.sources:
                st.markdown(f"**{source.section}**")
                st.write(source.detail)
