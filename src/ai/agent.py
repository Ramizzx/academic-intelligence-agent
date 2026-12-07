"""Bounded LangGraph workflow for read-only academic questions."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, date, datetime
from pathlib import Path
from threading import Lock

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict

from .prompts import NarrativeUsage, generate_narrative, live_ai_configured
from .rag import DEFAULT_KNOWLEDGE_DIR, PolicyIndex
from .tools import AcademicTools, Evidence, ToolName, ToolRequest, ToolResult

MAX_TOOL_CALLS = 1
LOG_LOCK = Lock()

EXAMPLE_QUESTIONS = (
    "Which cohorts require my attention this week?",
    "Why has attendance declined in AI Engineering Cohort E?",
    "Which active learners are most likely to drop out?",
    "What factors contribute to this learner's risk?",
    "Which assignments have unusually high failure rates?",
    "What intervention should I prioritize?",
    "Summarize the academic health of the Data Science program.",
    "What is our policy for learners with overdue assignments?",
)

OUT_OF_SCOPE = (
    "I can answer questions about cohort health, changes in academic KPIs, active dropout risk, "
    "individual predictions, intervention priorities, assignment failure rates, or the fictional policy library."
)


class CopilotResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    intent: str
    mode: str
    status: str
    sources: list[Evidence] = Field(default_factory=list)
    evidence: dict = Field(default_factory=dict)
    trace: list[str] = Field(default_factory=list)
    tool_calls: int = Field(default=0, ge=0, le=MAX_TOOL_CALLS)
    retrieval_mode: str | None = None
    usage: NarrativeUsage | None = None


class GraphState(TypedDict, total=False):
    request: ToolRequest
    intent: ToolName | None
    selected_tool: ToolName | None
    output: ToolResult
    trace: list[str]
    tool_calls: int
    mode: str
    answer: str
    usage: NarrativeUsage | None
    result: CopilotResult


def classify_question(question: str) -> ToolName | None:
    text = question.lower()
    if re.search(r"\b(policy|policies|guidelines?|sop|procedures?|extensions?|retakes?|certificate|certification)\b", text):
        return "retrieve_academic_policy"
    if re.search(r"score review|can i turn in|pass mark|passing score|wellbeing concern|escalation criteria|"
                 r"support ticket.*(?:escalat|acknowledg)|intervention (?:records?|log)|completion requirements|"
                 r"count as live attendance|attendance.*(?:correct|mistake)|correct attendance|mentor follow up|"
                 r"mentor.*overdue assignments|mentor.*first contact|counselling referral|make-up period|"
                 r"historical dropout reporting|cohort review|risk review queue|briefing.*(?:distribut|download)", text):
        return "retrieve_academic_policy"
    if re.search(r"\b(why|explain|factors?|contribut\w*)\b", text) and re.search(
        r"risk|prediction|\bl[-_]?\d{3,8}\b", text,
    ):
        return "explain_learner_prediction"
    if re.search(r"\b(?:declin\w*|decreas\w*|chang\w*|dropp?ed|drop|dipp?ed|dip|improv\w*|trend)\b", text) and re.search(
        r"attendance|engagement|hours|assignment completion|assessment|pass rate|\bkpi\b", text,
    ):
        return "investigate_kpi_change"
    if "assignment" in text and re.search(r"fail\w*|outliers?|unusually", text):
        return "get_assignment_outliers"
    if re.search(r"\b(interventions?|outreach|reminders?)\b", text):
        return "get_intervention_recommendations"
    if re.search(r"(?:risk|drop out|dropout)", text) and not re.search(r"(?:observed|historical) dropout|dropout rate", text):
        return "get_at_risk_learners"
    if re.search(r"cohorts|compare\b.*\bcohort|cohort\b.*\battention", text):
        return "compare_cohorts"
    if re.search(
        r"health|cohort|program|attendance|academic|engagement|dropout rate|completion rate|assessment|assignment",
        text,
    ):
        return "get_cohort_metrics"
    return None


class AcademicCopilot:
    """Execute one approved analytical or retrieval call per question."""

    def __init__(
        self,
        db_path: Path | str,
        artifacts_dir: Path | str,
        *,
        knowledge_dir: Path | str = DEFAULT_KNOWLEDGE_DIR,
        logs_path: Path | str | None = None,
        policy_index: PolicyIndex | None = None,
    ):
        self.logs_path = Path(logs_path) if logs_path else None
        self.tools = AcademicTools(
            db_path, artifacts_dir, policy_index or PolicyIndex(knowledge_dir, live=live_ai_configured()),
        )
        builder = StateGraph(GraphState)
        stages = (
            ("understand_question", self._understand),
            ("select_approved_tool", self._select_tool),
            ("execute_read_only_tool", self._execute),
            ("validate_evidence", self._validate),
            ("ground_response", self._ground),
            ("attach_sources", self._attach_sources),
        )
        for name, handler in stages:
            builder.add_node(name, handler)
        path = [START, *(name for name, _ in stages), END]
        for first, second in zip(path, path[1:]):
            builder.add_edge(first, second)
        self.graph = builder.compile()

    @staticmethod
    def _understand(state: GraphState) -> dict:
        return {"intent": classify_question(state["request"].question), "trace": ["understand_question"]}

    def _select_tool(self, state: GraphState) -> dict:
        candidate = state["intent"]
        return {
            "selected_tool": candidate if candidate in self.tools.approved else None,
            "trace": [*state["trace"], "select_approved_tool"],
        }

    def _execute(self, state: GraphState) -> dict:
        tool = state["selected_tool"]
        count = state.get("tool_calls", 0)
        if tool is None or count >= MAX_TOOL_CALLS:
            result = ToolResult(answer=OUT_OF_SCOPE, status="insufficient_evidence")
        else:
            count += 1
            try:
                result = self.tools.run(tool, state["request"])
            except Exception:
                result = ToolResult(
                    answer="The selected evidence is temporarily unavailable. Check the data pipeline and model artifacts in System Health.",
                    status="failed",
                )
        return {"output": result, "tool_calls": count, "trace": [*state["trace"], "execute_read_only_tool"]}

    @staticmethod
    def _validate(state: GraphState) -> dict:
        try:
            # Revalidate serialized output even when a tool returns an existing model instance.
            raw_output = state["output"]
            result = ToolResult.model_validate(
                raw_output.model_dump() if isinstance(raw_output, ToolResult) else raw_output,
            )
        except (ValueError, TypeError):
            result = ToolResult(answer="The returned evidence could not be validated.", status="failed")
        return {"output": result, "trace": [*state["trace"], "validate_evidence"]}

    @staticmethod
    def _ground(state: GraphState) -> dict:
        result = state["output"]
        answer, mode, usage = result.answer, "Offline demo", None
        if result.status == "ok" and live_ai_configured():
            # Preserve per-learner rows and comparison evidence in lists.
            source = result.answer.split("\n\n-", 1)[0]
            narrative = generate_narrative(source, audience="Academic Operations Manager")
            usage = narrative.usage
            if narrative.text:
                mode = "Live AI"
                if state["intent"] == "retrieve_academic_policy":
                    answer = f"{narrative.text} [1]"
                else:
                    _, separator, details = result.answer.partition("\n\n-")
                    answer = f"{narrative.text}{separator}{details}"
            elif usage is not None:
                mode = "Offline fallback"
        return {"answer": answer, "mode": mode, "usage": usage, "trace": [*state["trace"], "ground_response"]}

    @staticmethod
    def _attach_sources(state: GraphState) -> dict:
        output = state["output"]
        return {"result": CopilotResult(
            answer=state["answer"], intent=state["intent"] or "unsupported", mode=state["mode"],
            status=output.status, sources=output.sources, evidence=output.evidence,
            trace=[*state["trace"], "attach_sources"], tool_calls=state["tool_calls"],
            retrieval_mode=output.retrieval_mode, usage=state.get("usage"),
        )}

    def _log(self, result: CopilotResult, start_time: float) -> None:
        if self.logs_path is None:
            return
        entry = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "intent": result.intent, "mode": result.mode, "status": result.status,
            "tool_calls": result.tool_calls, "citations": len(result.sources), "trace": result.trace,
            "retrieval_mode": result.retrieval_mode,
            "latency_ms": int((time.perf_counter() - start_time) * 1000),
            "llm": result.usage.model_dump() if result.usage else None,
        }
        try:
            with LOG_LOCK:
                self.logs_path.parent.mkdir(parents=True, exist_ok=True)
                with self.logs_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry) + "\n")
        except OSError:
            # Logging should not block a read-only answer.
            return

    def ask(
        self,
        question: str,
        *,
        program: str | None = None,
        cohort: str | None = None,
        learner_id: str | None = None,
        start: date | str | None = None,
        end: date | str | None = None,
        limit: int = 5,
    ) -> CopilotResult:
        start_time = time.perf_counter()
        request = ToolRequest(
            question=question, program=program, cohort=cohort, learner_id=learner_id,
            start=start, end=end, limit=limit,
        )
        result = self.graph.invoke({"request": request, "tool_calls": 0}, {"recursion_limit": 10})["result"]
        self._log(result, start_time)
        return result
