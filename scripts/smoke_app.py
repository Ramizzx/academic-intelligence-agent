"""Run Streamlit's page scripts with synthetic artifacts and assert key interactions."""

import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGES = ("overview", "learners", "cohorts", "explain", "copilot", "interventions",
         "briefings", "models", "health", "about")


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def _assert_clean(app, name):
    if app.exception:
        raise AssertionError(f"{name}: {[item.message for item in app.exception]}")
    if app.error:
        raise AssertionError(f"{name}: {[item.value for item in app.error]}")


if __name__ == "__main__":
    os.environ["OPENAI_API_KEY"] = ""
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    _assert_clean(app, "initial launch")
    for name in PAGES:
        app.switch_page(f"pages/{name}.py").run()
        _assert_clean(app, name)
        if name == "overview":
            assert any(metric.label == "Total learners" and metric.value == "5,000" for metric in app.metric)
            assert _button(app, "Investigate attendance")
        if name == "learners":
            _button(app, "Save to watchlist").click().run()
            _assert_clean(app, "watchlist save")
            assert any(metric.label == "Watchlist" and metric.value == "1" for metric in app.metric)
            app.toggle(key="learners_watchlist_only").set_value(True).run()
            _assert_clean(app, "watchlist filter")
            assert len(app.get("download_button")) == 1
            _button(app, "Remove from watchlist").click().run()
            _assert_clean(app, "watchlist removal")
            assert any("Your watchlist is empty" in entry.value for entry in app.info)
        if name == "cohorts":
            assert app.selectbox(key="cohort_pair_reference").value != app.selectbox(key="cohort_pair_comparison").value
            assert len(app.get("download_button")) == 1
            app.selectbox(key="cohorts_cohort").set_value("C25")
            _button(app, "Investigate KPI change").click().run()
            _assert_clean(app, "investigation")
            assert any("declined" in block.value for block in app.markdown)
        if name == "copilot":
            _button(app, "Ask example").click().run()
            _assert_clean(app, "copilot policy question")
            assert any("Sources" in block.value for block in app.markdown)
        if name == "briefings":
            _button(app, "Generate briefing").click().run()
            _assert_clean(app, "briefing generation")
            assert len(app.get("download_button")) == 3
        if name == "health":
            _button(app, "Run isolated fault injection").click().run()
            _assert_clean(app, "fault demonstration")
            assert any("failed" in alert.value.lower() for alert in app.warning)
        print(f"PASS {name}", flush=True)
