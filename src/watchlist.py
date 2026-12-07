"""Learner IDs saved by the current Streamlit session."""

import streamlit as st

WATCHLIST_KEY = "learner_watchlist"


def saved_learner_ids() -> frozenset[str]:
    return st.session_state.get(WATCHLIST_KEY, frozenset())


def toggle_saved_learner(learner_id: str) -> None:
    st.session_state[WATCHLIST_KEY] = saved_learner_ids() ^ {learner_id}


def remove_saved_learner(learner_id: str) -> None:
    st.session_state[WATCHLIST_KEY] = saved_learner_ids() - {learner_id}


def save_learner_button(learner_id: str) -> None:
    saved = learner_id in saved_learner_ids()
    st.button("Remove from watchlist" if saved else "Save to watchlist",
              icon=":material/bookmark_remove:" if saved else ":material/bookmark_add:",
              on_click=toggle_saved_learner, args=(learner_id,))
