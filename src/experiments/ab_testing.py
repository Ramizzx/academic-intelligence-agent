"""Randomized synthetic study and standard frequentist diagnostics."""

from math import ceil, sqrt

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm


def simulate_trial(n: int = 1200, baseline: float = 0.60, effect: float = 0.06,
                   seed: int = 2026) -> pd.DataFrame:
    if n < 20 or not 0 < baseline < 1 or not 0 < baseline + effect < 1:
        raise ValueError("Use at least 20 learners and outcome probabilities strictly between zero and one.")
    rng = np.random.default_rng(seed)
    treated = rng.random(n) < 0.5
    prior_engagement = rng.beta(4, 3, n)
    offset = 0.20 * (prior_engagement - 4 / 7)
    outcome_probability = np.clip(baseline + effect * treated + offset, 0, 1)
    return pd.DataFrame({
        "group": np.where(treated, "Treatment", "Control"),
        "prior_engagement": prior_engagement,
        "completed": (rng.random(n) < outcome_probability).astype(int),
    })


def analyze_trial(rows: pd.DataFrame, alpha: float = 0.05) -> dict:
    control = rows.loc[rows["group"].eq("Control")]
    treatment = rows.loc[rows["group"].eq("Treatment")]
    n0, n1 = len(control), len(treatment)
    if min(n0, n1) < 2 or n0 + n1 != len(rows):
        raise ValueError("The study requires two valid arms with at least two observations each.")
    if not rows["completed"].isin([0, 1]).all() or not 0 < alpha < 1:
        raise ValueError("Use binary outcomes and an alpha strictly between zero and one.")
    p0, p1 = float(control["completed"].mean()), float(treatment["completed"].mean())
    change = p1 - p0
    unpooled_se = sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    margin = float(norm.ppf(1 - alpha / 2)) * unpooled_se
    pooled = (p0 * n0 + p1 * n1) / (n0 + n1)
    pooled_se = sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))
    p_value = float(2 * norm.sf(abs(change) / pooled_se)) if pooled_se else 1.0
    srm_p = float(chisquare([n0, n1]).pvalue)
    engagement0 = float(control["prior_engagement"].mean())
    engagement1 = float(treatment["prior_engagement"].mean())
    engagement_sd = sqrt((control["prior_engagement"].var() + treatment["prior_engagement"].var()) / 2)
    return {
        "control_n": n0, "treatment_n": n1, "control_rate": p0, "treatment_rate": p1,
        "absolute_uplift": change, "relative_uplift": change / p0 if p0 else None,
        "ci_low": max(-1.0, change - margin), "ci_high": min(1.0, change + margin),
        "p_value": p_value, "significant": p_value < alpha,
        "srm_p_value": srm_p, "srm_flag": srm_p < 0.01,
        "control_engagement": engagement0, "treatment_engagement": engagement1,
        "engagement_smd": (engagement1 - engagement0) / engagement_sd if engagement_sd else None,
    }


def sample_size_per_arm(baseline: float, lift: float, power: float = .80,
                        alpha: float = .05) -> int:
    """Normal approximation for equal allocation and a two-sided difference in proportions."""
    treatment = baseline + lift
    if not (0 < baseline < 1 and 0 < treatment < 1 and lift and .5 < power < 1 and 0 < alpha < 1):
        raise ValueError("Use two distinct, valid probabilities and valid power and alpha.")
    mean_rate = (baseline + treatment) / 2
    null_sd = sqrt(2 * mean_rate * (1 - mean_rate))
    alternative_sd = sqrt(baseline * (1 - baseline) + treatment * (1 - treatment))
    numerator = norm.ppf(1 - alpha / 2) * null_sd + norm.ppf(power) * alternative_sd
    return ceil((numerator / lift) ** 2)
