"""Shared presentation controls for the Streamlit pages."""

from datetime import date
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.analytics.metrics import Filters, filter_options
from src.data.database import connect
from src.ml.predict import apply_policy, load_predictions

TEAL = "#087f79"
COBALT = "#143da6"
BLUE = "#537cea"
INK = "#111e44"
MUTED = "#4d5e80"
RISK = "#ae3656"
GRID = "#e5ebf7"


def page_header(title: str, subtitle: str, section: str = "") -> None:
    label = f'<p class="aia-kicker">{escape(section)}</p>' if section else ""
    st.html(f'<header class="aia-heading">{label}<h1 class="aia-page-title">{escape(title)}</h1>'
            f'<p class="aia-subtitle">{escape(subtitle)}</p></header>')


def percent(value: float | None, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if value is not None and pd.notna(value) else "—"


@st.cache_data(show_spinner=False)
def _options(stamp: int) -> dict:
    with connect(config.DATABASE) as conn:
        return filter_options(conn)


def filter_bar(key: str, dates: bool = True, *, initial_dates: tuple[date, date] | None = None) -> Filters:
    options = _options(config.DATABASE.stat().st_mtime_ns)
    columns = st.columns([1, 1.15, 1.35] if dates else 2)
    with columns[0]:
        program = st.selectbox("Program", ["All programs", *options["programs"]], key=f"{key}_program")
    cohort_table = options["cohorts"]
    if program != "All programs":
        cohort_table = cohort_table.loc[cohort_table["program_name"].eq(program)]
    cohort_names = dict(zip(cohort_table["cohort_id"], cohort_table["cohort_name"]))
    with columns[1]:
        cohort = st.selectbox("Cohort", [None, *cohort_names],
                              format_func=lambda value: cohort_names.get(value, "All cohorts"),
                              key=f"{key}_cohort")
    start = end = None
    if dates:
        with columns[2]:
            date_window = initial_dates or (options["start"], options["end"])
            selected = st.date_input("Activity date range", date_window,
                                     min_value=options["start"], max_value=options["end"], key=f"{key}_dates")
        if len(selected) != 2:
            st.info("Choose both dates to apply the activity window.")
            st.stop()
        start, end = selected
    return Filters(program=None if program == "All programs" else program, cohort=cohort, start=start, end=end)


def risk_controls(key: str) -> tuple[float, float, int]:
    medium, high = st.slider("Risk thresholds", min_value=.05, max_value=.95,
                             value=(config.DEFAULT_MEDIUM, config.DEFAULT_HIGH), step=.01,
                             format="%0.2f", key=f"{key}_thresholds")
    if medium == high:
        st.info("Set two distinct risk thresholds.")
        st.stop()
    capacity = st.number_input("Intervention capacity", min_value=0, max_value=1200,
                               value=config.DEFAULT_CAPACITY, step=10, key=f"{key}_capacity")
    return medium, high, int(capacity)


@st.cache_data(show_spinner=False)
def _predictions(stamp: int) -> pd.DataFrame:
    return load_predictions(config.ARTIFACTS)


def prediction_scope(filters: Filters, medium: float = config.DEFAULT_MEDIUM,
                     high: float = config.DEFAULT_HIGH, capacity: int = config.DEFAULT_CAPACITY) -> pd.DataFrame:
    rows = _predictions(config.READY.stat().st_mtime_ns)
    if filters.program:
        rows = rows.loc[rows["program_name"].eq(filters.program)]
    if filters.cohort:
        rows = rows.loc[rows["cohort_id"].eq(filters.cohort)]
    return apply_policy(rows, medium_threshold=medium, high_threshold=high, capacity=capacity)


def chart(fig: go.Figure, *, height: int = 320, legend: bool = True, key: str | None = None) -> None:
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor="#fff", plot_bgcolor="#fff",
        font={"family": "Inter, system-ui, sans-serif", "color": MUTED, "size": 12},
        margin={"l": 12, "r": 12, "t": 22, "b": 15}, showlegend=legend,
        legend={"orientation": "h", "y": 1.11, "x": 0},
        hoverlabel={"bgcolor": "white", "font_color": INK},
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def table(frame: pd.DataFrame, columns: dict[str, str], height: int = 300,
          column_config: dict | None = None) -> None:
    present = {field: label for field, label in columns.items() if field in frame.columns}
    st.dataframe(frame[list(present)].rename(columns=present), hide_index=True,
                 width="stretch", height=height, column_config=column_config)


def line(fig: go.Figure, dates, values, name: str, color: str, percentage: bool = True) -> None:
    template = "%{y:.1%}" if percentage else "%{y:.2f}"
    fig.add_scatter(x=dates, y=values, name=name, mode="lines", line={"color": color, "width": 2.6},
                    hovertemplate=f"%{{x|%b %d}} · {template}<extra>{name}</extra>")
