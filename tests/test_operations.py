from pathlib import Path

import pandas as pd
import pytest

from scripts.bootstrap import bootstrap
from src.analytics.metrics import Filters
from src.experiments.ab_testing import analyze_trial, sample_size_per_arm, simulate_trial
from src.experiments.interventions import recommend
from src.reporting.briefing import generate_briefing


@pytest.fixture(scope="module")
def warehouse(tmp_path_factory):
    directory = tmp_path_factory.mktemp("briefing")
    bootstrap(directory)
    return directory


def test_trial_determinism_and_statistical_outputs():
    sample = simulate_trial()
    pd.testing.assert_frame_equal(sample, simulate_trial())
    report = analyze_trial(sample)
    assert report["control_n"] + report["treatment_n"] == len(sample)
    assert report["absolute_uplift"] == pytest.approx(report["treatment_rate"] - report["control_rate"])
    assert report["ci_low"] < report["absolute_uplift"] < report["ci_high"]
    assert 0 <= report["p_value"] <= 1
    assert 0 <= report["srm_p_value"] <= 1
    assert sample_size_per_arm(.6, .03) > sample_size_per_arm(.6, .06)
    assert sample_size_per_arm(.6, .06, power=.9) > sample_size_per_arm(.6, .06, power=.8)


def test_recommendations_prioritize_repeat_tickets():
    result = recommend({"support_tickets": 2, "days_since_last_login": 10})
    assert result["signal"] == "support_tickets"
    assert recommend({"days_since_last_login": 10})["intervention"] == "Mentor outreach"
    assert recommend({"attendance_rate": float("nan")})["signal"] == "manual_review"


def test_report_exports_are_grounded_and_scoped(warehouse: Path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    brief = generate_briefing(warehouse / "academic.duckdb", warehouse, "Academic Operations Manager",
                              "Weekly cohort performance", Filters(cohort="C25"))
    assert "5,000" not in brief["markdown"]
    assert "synthetic data" in brief["markdown"]
    assert "Weekly cohort performance" in brief["markdown"]
    assert "AI Engineering Cohort E" in brief["markdown"]
    assert "C25," in brief["csv"] and "C24," not in brief["csv"]
    assert "<h2>Academic health</h2>" in brief["html"]
