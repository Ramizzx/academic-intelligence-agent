"""Measure section retrieval on a small, public fictional policy question set."""

from __future__ import annotations

import json

from .rag import PolicyIndex

EVALUATION_QUERIES: tuple[tuple[str, str | None], ...] = (
    ("Do on-demand replays count as live attendance?", "attendance:attendance-expectation"),
    ("When must a mentor follow up on poor attendance?", "attendance:attendance-follow-up"),
    ("I was marked absent by mistake. How do I correct attendance?", "attendance:attendance-corrections"),
    ("How long can I turn in late homework?", "assignments:deadlines-and-overdue-work"),
    ("Can I request an extension on my assignment deadline?", "assignments:extension-request"),
    ("What should a mentor do about two overdue assignments?", "assignments:missing-assignment-outreach"),
    ("What should my mentor review before first contact?", "mentoring:mentor-first-contact"),
    ("What must be included in the intervention log?", "mentoring:intervention-records"),
    ("When can a mentor refer someone for academic counselling?", "mentoring:academic-counselling-referral"),
    ("How soon should a standard support ticket be acknowledged?", "support:standard-support-tickets"),
    ("How long should an unresolved support ticket wait before escalation?", "support:escalation-criteria"),
    ("Who handles an urgent learner wellbeing concern?", "support:urgent-wellbeing-escalation"),
    ("What is the passing score for a graded assessment?", "assessments:pass-mark"),
    ("How many retakes are allowed after an unsuccessful assessment?", "assessments:assessment-retakes"),
    ("How many days after results can I request a score review?", "assessments:assessment-review"),
    ("What requirements must I meet to receive a completion certificate?", "completion:completion-and-certification"),
    ("What happens if I only meet some requirements during the make-up period?", "completion:pending-completion"),
    ("Which enrollments count in historical dropout reporting?", "completion:outcome-reporting"),
    ("How do I compare complete weeks in the cohort review?", "operations:weekly-cohort-review"),
    ("How should I prioritize the risk review queue within available capacity?", "operations:risk-review-queue"),
    ("Does the briefing get distributed or downloaded?", "operations:briefing-distribution"),
    ("What is the policy for parking permits?", None),
    ("How do I submit a travel reimbursement?", None),
    ("What is the tuition refund policy?", None),
    ("What are the campus cafeteria hours?", None),
)


def evaluate_retrieval(index: PolicyIndex | None = None, *, k: int = 3) -> dict:
    """Report one annotated target section per answerable query and abstention on negatives."""
    index = index or PolicyIndex()
    rows = []
    for question, expected in EVALUATION_QUERIES:
        hits = index.search(question, k=k)
        retrieved = [hit.chunk_id for hit in hits]
        rank = retrieved.index(expected) + 1 if expected in retrieved else None
        rows.append({
            "question": question, "expected": expected, "retrieved": retrieved, "rank": rank,
        })

    positive = [row for row in rows if row["expected"] is not None]
    negative = [row for row in rows if row["expected"] is None]
    return {
        "k": k,
        "questions": len(rows),
        "answerable_questions": len(positive),
        "unanswerable_questions": len(negative),
        "top_1_accuracy": sum(row["rank"] == 1 for row in positive) / len(positive),
        "recall_at_k": sum(row["rank"] is not None for row in positive) / len(positive),
        "mrr_at_k": sum(1 / row["rank"] for row in positive if row["rank"]) / len(positive),
        "abstention_accuracy": sum(not row["retrieved"] for row in negative) / len(negative),
        "queries": rows,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_retrieval(), indent=2))
