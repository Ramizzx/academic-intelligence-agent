"""Deterministic triage guidance based on visible academic signals."""

from collections.abc import Mapping
from math import isfinite


def _number(row: Mapping, field: str, default: float) -> float:
    try:
        value = float(row.get(field, default))
    except (TypeError, ValueError):
        return default
    return value if isfinite(value) else default


def recommend(row: Mapping) -> dict[str, str]:
    """Return the first matching rule in operational priority order."""
    rules = (
        ("support_tickets", _number(row, "support_tickets", 0) >= 2,
         "Support ticket review", "Review repeat support tickets and escalate open blockers."),
        ("days_since_last_login", _number(row, "days_since_last_login", 0) >= 8,
         "Mentor outreach", "Check in about barriers after eight or more days without a login."),
        ("overdue_assignments", _number(row, "overdue_assignments", 0) >= 2,
         "Assignment reminder", "Agree on a catch-up plan for two or more overdue assignments."),
        ("assessment_score", _number(row, "assessment_score", 100) < 60,
         "Concept revision session", "Offer guided practice after a recent assessment average below 60%."),
        ("attendance_rate", _number(row, "attendance_rate", 1) < 0.6,
         "Academic counselling", "Discuss scheduling or participation barriers when attendance is below 60%."),
    )
    for signal, matched, intervention, rationale in rules:
        if matched:
            return {"intervention": intervention, "rationale": rationale, "signal": signal}
    return {
        "intervention": "Review at next check-in",
        "rationale": "Review recent activity with the learner before assigning targeted support.",
        "signal": "manual_review",
    }
