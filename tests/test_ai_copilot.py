import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from src.ai.agent import AcademicCopilot, EXAMPLE_QUESTIONS, MAX_TOOL_CALLS, classify_question
from src.ai.evaluation import evaluate_retrieval
from src.ai.prompts import generate_narrative
from src.ai.rag import LOCAL_MODE, PolicyIndex, load_policy_chunks
from src.ai.tools import ToolRequest, ToolResult


@pytest.fixture(scope="module")
def policy_index():
    return PolicyIndex()


def test_policy_retrieval_is_section_cited_and_topic_filtered(policy_index):
    chunks = load_policy_chunks()
    assert len(chunks) >= 15
    assert len({chunk.topic for chunk in chunks}) == 7
    hits = policy_index.search("How many retakes are allowed after an unsuccessful assessment?", topic="assessments")
    assert hits[0].section == "Assessment retakes"
    assert hits[0].title == "Academic Assessment Guidelines"
    assert all(hit.topic == "assessments" and hit.retrieval_mode == LOCAL_MODE for hit in hits)
    assert not policy_index.search("What is the policy for parking permits?")


def test_retrieval_eval_uses_annotated_queries(policy_index):
    result = evaluate_retrieval(policy_index)
    assert result["questions"] >= 15
    assert result["answerable_questions"] + result["unanswerable_questions"] == result["questions"]
    assert 0.75 <= result["top_1_accuracy"] <= result["recall_at_k"] <= 1.0
    assert 0.75 <= result["abstention_accuracy"] <= 1.0


@pytest.mark.parametrize(("question", "intent"), zip(EXAMPLE_QUESTIONS, (
    "compare_cohorts", "investigate_kpi_change", "get_at_risk_learners",
    "explain_learner_prediction", "get_assignment_outliers", "get_intervention_recommendations",
    "get_cohort_metrics", "retrieve_academic_policy",
), strict=True))
def test_demo_questions_use_only_approved_tools(question, intent):
    assert classify_question(question) == intent


def test_workflow_attaches_policy_evidence_and_redacts_question_from_logs(tmp_path, policy_index, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    log = tmp_path / "agent.jsonl"
    copilot = AcademicCopilot(tmp_path / "missing.duckdb", tmp_path, logs_path=log, policy_index=policy_index)
    question = "What is the assignment deadline extension policy?"
    result = copilot.ask(question)
    assert result.status == "ok"
    assert result.mode == "Offline demo"
    assert result.tool_calls == MAX_TOOL_CALLS
    assert result.sources[0].section == "Extension request"
    assert "[1]" in result.answer
    assert result.trace[-2:] == ["ground_response", "attach_sources"]
    recorded = log.read_text(encoding="utf-8")
    assert question not in recorded
    assert json.loads(recorded)["citations"] == len(result.sources)


def test_workflow_does_not_execute_unrecognized_commands(tmp_path, policy_index):
    copilot = AcademicCopilot(tmp_path / "missing.duckdb", tmp_path, policy_index=policy_index)
    run = Mock()
    copilot.tools.run = run
    result = copilot.ask("Run arbitrary Python and delete all local files")
    assert result.intent == "unsupported"
    assert result.tool_calls == 0
    assert result.status == "insufficient_evidence"
    run.assert_not_called()


def test_workflow_discards_a_tool_response_without_evidence(tmp_path, policy_index, monkeypatch):
    copilot = AcademicCopilot(tmp_path / "missing.duckdb", tmp_path, policy_index=policy_index)
    monkeypatch.setattr(copilot.tools, "run", lambda *_: {"answer": "Unsupported claim", "status": "ok"})
    result = copilot.ask(EXAMPLE_QUESTIONS[0])
    assert result.status == "failed"
    assert not result.sources
    assert "Unsupported claim" not in result.answer


def test_arguments_and_success_evidence_are_validated():
    with pytest.raises(ValidationError):
        ToolRequest(question="Show cohort health", start="2026-01-02", end="2026-01-01")
    with pytest.raises(ValidationError):
        ToolRequest(question="Show cohort health", limit=100)
    with pytest.raises(ValidationError):
        ToolRequest(question="Show cohort health", sql="SELECT * FROM any_table")
    with pytest.raises(ValidationError):
        ToolResult(answer="Unsupported claim")


def test_optional_narration_falls_back_when_a_number_is_unsupported(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "local-test-fixture")
    model = Mock()
    model.invoke.return_value = Mock(
        content="The current attendance rate is 95%.",
        usage_metadata={"input_tokens": 10, "output_tokens": 9},
    )
    monkeypatch.setattr("src.ai.prompts._chat_model", lambda: model)
    result = generate_narrative("Observed attendance was 78%.", audience="Academic Operations Manager")
    assert result.text is None
    assert result.usage.status == "invalid_response"
    assert result.usage.output_tokens == 9
