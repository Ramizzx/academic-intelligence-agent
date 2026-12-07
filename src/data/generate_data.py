"""Create a reproducible, relational EdTech demo without personal data."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

SEED = 427
AS_OF_DATE = date(2026, 11, 30)
FIRST_COHORT_DATE = date(2025, 12, 8)
PREDICTION_HORIZON_DAYS = 56
SNAPSHOT_WEEK = 3
COURSE_WEEKS = 16
HISTORICAL_COHORTS = 19
LEARNERS_PER_COHORT = 200
PROGRAMS = (
    "AI Engineering",
    "Data Science",
    "Business Analytics",
    "Cybersecurity",
    "Cloud Computing",
    "Product Management",
)


def _sigmoid(value):
    return 1 / (1 + np.exp(-value))


def generate_data(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Generate fixed calendar dates and tracked weekly activity for 25 cohorts.

    An early snapshot precedes all observed dropout events. The eventual outcomes
    depend on hidden learner characteristics, measured signals and a random draw.
    Active enrollments have no observed outcome or future activity.
    """
    rng = np.random.default_rng(seed)
    cohorts = _cohorts()
    n_learners = len(cohorts) * LEARNERS_PER_COHORT
    learner_index = np.arange(n_learners)
    learner_id = np.array([f"L{i + 1:05d}" for i in learner_index])
    cohort_index = np.repeat(np.arange(len(cohorts)), LEARNERS_PER_COHORT)
    enrolled = cohorts["enrollment_date"].to_numpy()[cohort_index]
    planned_end = cohorts["planned_end_date"].to_numpy()[cohort_index]
    historical = cohort_index < HISTORICAL_COHORTS
    weeks = np.arange(COURSE_WEEKS)
    week_dates = enrolled[:, None] + weeks * np.timedelta64(7, "D")

    drive = rng.normal(0, 0.95, n_learners)
    stability = rng.normal(0, 0.9, n_learners)
    preparation = 0.3 * drive + rng.normal(0, 0.95, n_learners)
    momentum = 0.22 * drive + rng.normal(0, 0.8, n_learners)
    cohort_effect = rng.normal(0, 0.19, len(cohorts))[cohort_index]
    holiday = np.isin(pd.DatetimeIndex(week_dates.ravel()).month, (1, 7)).reshape(week_dates.shape)
    late_november = week_dates >= np.datetime64("2026-11-23")
    # A synthetic incident makes the latest comparison useful during a demo.
    incident = np.isin(cohort_index, (20, 24))[:, None] * late_november
    activity = (
        drive[:, None]
        + 0.32 * stability[:, None]
        + cohort_effect[:, None]
        + 0.52 * momentum[:, None] * np.minimum(weeks, 7) / 7
        - 0.21 * holiday
        - 0.98 * incident
        + rng.normal(0, 0.57, week_dates.shape)
    )
    live_sessions = np.broadcast_to(np.where(weeks % 4 == 0, 3, 2), activity.shape)
    attendance = rng.binomial(live_sessions, _sigmoid(1.22 + 0.95 * activity))
    submitted = rng.binomial(1, _sigmoid(1.48 + 0.79 * activity + 0.23 * preparation[:, None]))
    scores = np.clip(
        72 + 7.5 * preparation[:, None] + 6 * activity + rng.normal(0, 11, activity.shape), 0, 100
    ).round(1)
    hours = np.clip(4.8 + 1.9 * activity + rng.normal(0, 1.5, activity.shape), 0, 16).round(1)
    recordings = np.minimum(hours, np.clip(1.58 + 0.54 * activity + rng.normal(0, 0.68, activity.shape), 0, 6)).round(1)
    last_login = np.clip(rng.poisson(np.clip(np.exp(1.15 - 0.68 * activity), 0, 32)), 0, 35)
    mentor = rng.poisson(np.clip(0.26 + 0.14 * np.maximum(-activity, 0), 0, 1.2))
    tickets = rng.poisson(np.clip(0.14 + 0.18 * np.maximum(-activity, 0), 0, 1.3))
    feedback_given = rng.random(activity.shape) < 0.64
    feedback = np.clip(np.rint(3.8 + 0.36 * activity + rng.normal(0, 0.78, activity.shape)), 1, 5).astype(int)
    intervention = rng.binomial(1, _sigmoid(-3.0 - 0.75 * activity + 0.38 * (1 - submitted)))

    early_attendance = attendance[:, :4].sum(axis=1) / live_sessions[:, :4].sum(axis=1)
    recent_momentum = hours[:, 2:4].mean(axis=1) - hours[:, :2].mean(axis=1)
    dropout_likelihood = _sigmoid(
        -1.72 - 0.84 * drive - 0.55 * stability - 0.29 * preparation
        - 1.45 * (early_attendance - 0.68) - 0.23 * recent_momentum
        + 0.85 * (1 - submitted[:, :4].mean(axis=1))
        + rng.normal(0, 0.74, n_learners)
    )
    dropout = historical & (rng.random(n_learners) < dropout_likelihood)
    dropout_week = rng.integers(SNAPSHOT_WEEK + 2, SNAPSHOT_WEEK + 9, n_learners)
    dropout_date = enrolled + dropout_week * np.timedelta64(7, "D")
    outcome_date = np.where(dropout, dropout_date, planned_end)
    outcome_date = np.where(historical, outcome_date, np.datetime64("NaT"))
    observed = (week_dates <= np.datetime64(AS_OF_DATE)) & (~dropout[:, None] | (weeks < dropout_week[:, None]))

    learner_row, week_row = np.nonzero(observed)
    keys = {"learner_id": learner_id[learner_row], "week_start": week_dates[observed]}
    assessment_mask = observed & (weeks % 2 == 0)
    assessment_learner, assessment_week = np.nonzero(assessment_mask)
    assessment_scores = scores[assessment_mask]
    retake = (assessment_scores < 72) & (rng.random(len(assessment_scores)) < 0.52)
    assessment_attempts = pd.concat(
        [
            _assessment_rows(learner_id[assessment_learner], week_dates[assessment_mask], assessment_week, 1, assessment_scores),
            _assessment_rows(
                learner_id[assessment_learner[retake]],
                week_dates[assessment_mask][retake],
                assessment_week[retake],
                2,
                np.clip(assessment_scores[retake] + rng.normal(8, 7, retake.sum()), 0, 100).round(1),
            ),
        ],
        ignore_index=True,
    )
    assignment_scores = np.clip(scores + rng.normal(0, 10, scores.shape), 0, 100).round(1)
    assignment_names = np.array([f"Project {week + 1:02d}" for week in weeks])
    intervention_choices = np.array(["Assignment reminder", "Mentor check-in", "Support follow-up"])
    intervention_mask = observed & (intervention > 0)
    feedback_mask = observed & feedback_given
    return {
        "programs": pd.DataFrame(
            {"program_id": [f"P{i + 1:02d}" for i in range(len(PROGRAMS))], "program_name": PROGRAMS}
        ),
        "cohorts": cohorts,
        "learners": pd.DataFrame({"learner_id": learner_id, "learner_name": [f"Learner {i[1:]}" for i in learner_id]}),
        "enrollments": pd.DataFrame(
            {
                "learner_id": learner_id,
                "cohort_id": cohorts["cohort_id"].to_numpy()[cohort_index],
                "enrollment_date": enrolled,
                "outcome_date": outcome_date,
                "target_status": np.select([dropout, historical], ["Dropped out", "Completed"], default="Active"),
            }
        ),
        "attendance_events": pd.DataFrame(
            {**keys, "sessions_scheduled": live_sessions[observed], "sessions_attended": attendance[observed]}
        ),
        "assessment_attempts": assessment_attempts,
        "assignment_submissions": pd.DataFrame(
            {
                **keys,
                "assignment_name": assignment_names[week_row],
                "submitted": submitted[observed].astype(bool),
                "score": np.where(submitted[observed] > 0, assignment_scores[observed], np.nan),
            }
        ),
        "engagement_events": pd.DataFrame(
            {**keys, "learning_hours": hours[observed], "recorded_hours": recordings[observed],
             "days_since_last_login": last_login[observed], "support_tickets": tickets[observed]}
        ),
        "mentor_interactions": pd.DataFrame({**keys, "interactions": mentor[observed]}),
        "learner_feedback": pd.DataFrame(
            {"learner_id": np.broadcast_to(learner_id[:, None], feedback.shape)[feedback_mask],
             "week_start": week_dates[feedback_mask], "feedback_rating": feedback[feedback_mask]}
        ),
        "intervention_history": pd.DataFrame(
            {"learner_id": np.broadcast_to(learner_id[:, None], intervention.shape)[intervention_mask],
             "week_start": week_dates[intervention_mask],
             "intervention_name": rng.choice(intervention_choices, intervention_mask.sum())}
        ),
    }


def _cohorts() -> pd.DataFrame:
    counts = dict.fromkeys(PROGRAMS, 0)
    starts = [FIRST_COHORT_DATE + timedelta(weeks=2 * i) for i in range(HISTORICAL_COHORTS)]
    starts.extend(date(2026, 10, 5) + timedelta(weeks=i) for i in range(6))
    rows = []
    for i, start in enumerate(starts):
        program = PROGRAMS[i % len(PROGRAMS)]
        letter = chr(ord("A") + counts[program])
        counts[program] += 1
        rows.append(
            (f"C{i + 1:02d}", f"P{i % len(PROGRAMS) + 1:02d}", f"{program} Cohort {letter}",
             start, start + timedelta(weeks=COURSE_WEEKS - 1))
        )
    cohorts = pd.DataFrame(rows, columns=["cohort_id", "program_id", "cohort_name", "enrollment_date", "planned_end_date"])
    for column in ("enrollment_date", "planned_end_date"):
        cohorts[column] = pd.to_datetime(cohorts[column])
    return cohorts


def _assessment_rows(learner_ids, dates, weeks, attempt_number, scores) -> pd.DataFrame:
    return pd.DataFrame(
        {"learner_id": learner_ids, "week_start": dates,
         "assessment_name": [f"Knowledge Check {week // 2 + 1:02d}" for week in weeks],
         "attempt_number": attempt_number, "score": scores}
    )
