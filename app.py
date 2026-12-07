"""Streamlit entry point for Academic Intelligence Agent."""

import os

import streamlit as st

from src import config

st.set_page_config(page_title="Academic Intelligence Agent", page_icon=":material/insights:", layout="wide")
st.html(config.ROOT / "assets" / "theme.css")

PAGES = (
    ("Executive Overview", "overview", "space_dashboard"),
    ("Learner Intelligence", "learners", "group"),
    ("Cohort Analytics", "cohorts", "monitoring"),
    ("Explainable AI", "explain", "account_tree"),
    ("AI Copilot", "copilot", "chat"),
    ("Interventions & Experiments", "interventions", "science"),
    ("Automated Briefings", "briefings", "article"),
    ("Model Evaluation", "models", "query_stats"),
    ("Data Quality & System Health", "health", "health_and_safety"),
    ("About & Architecture", "about", "info"),
)

pages = [st.Page(f"pages/{name}.py", title=title, icon=f":material/{icon}:", default=index == 0)
         for index, (title, name, icon) in enumerate(PAGES)]
selected = st.navigation(pages, position="hidden")

with st.sidebar:
    st.html('<div class="aia-brand"><span class="aia-brand-mark">AI</span>'
            '<span>Academic<br>Intelligence Agent</span></div>')
    for page in pages:
        st.page_link(page, label=page.title, icon=page.icon)
    st.divider()
    st.caption("Independent portfolio demo · Synthetic data")
    if os.environ.get("OPENAI_API_KEY", "").strip():
        st.caption("Live AI configured")
    else:
        st.caption("Offline mode · No API key required")

if not config.READY.is_file() or not config.DATABASE.is_file():
    from scripts.bootstrap import bootstrap

    try:
        with st.spinner("Preparing the synthetic warehouse and training the demo models…", show_time=True):
            bootstrap()
    except Exception as exc:
        st.error("The demo could not initialize. Run `python scripts/bootstrap.py --force` from the project directory.")
        st.exception(exc)
        st.stop()

selected.run()
