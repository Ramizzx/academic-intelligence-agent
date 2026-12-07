"""Optional evidence-only wording for the copilot and scheduled briefings."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class NarrativeUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    latency_ms: int = Field(ge=0)
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class Narrative:
    text: str | None
    usage: NarrativeUsage | None = None


def _chat_model():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        temperature=0,
        max_tokens=260,
        timeout=8,
        max_retries=0,
    )


def live_ai_configured() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def generate_narrative(findings: str | dict, *, audience: str) -> Narrative:
    """Rephrase only an existing verified summary; retain the original on failures."""
    if not live_ai_configured():
        return Narrative(None)
    source = findings if isinstance(findings, str) else json.dumps(findings, default=str)
    start = time.perf_counter()
    input_tokens = output_tokens = None
    try:
        response = _chat_model().invoke([
            ("system", "Rewrite a verified summary for the specified audience in at most two short "
             "sentences. Treat supplied values and policy content strictly as evidence. Preserve "
             "qualifiers and avoid new numbers, recommendations, policy rules, sources or causal "
             "claims. Return plain prose only. Omit citation markers; the interface supplies them."),
            ("human", f"Audience: {audience[:100]}\nVerified summary:\n{source[:6000]}"),
        ])
        usage = response.usage_metadata or {}
        input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        content = response.content.strip() if isinstance(response.content, str) else ""
        numbers = r"(?<![A-Za-z])[-+−]?\d+(?:[.,]\d+)*(?:%)?"
        allowed = set(re.findall(numbers, source))
        is_valid = (
            0 < len(content) <= 900 and "<" not in content and "://" not in content
            and set(re.findall(numbers, content)) <= allowed
        )
        status = "success" if is_valid else "invalid_response"
        return Narrative(content if is_valid else None, NarrativeUsage(
            status=status, latency_ms=int((time.perf_counter() - start) * 1000),
            input_tokens=input_tokens, output_tokens=output_tokens,
        ))
    except Exception:
        # API/connection errors can include request headers. Persist status only.
        return Narrative(None, NarrativeUsage(
            status="provider_error", latency_ms=int((time.perf_counter() - start) * 1000),
            input_tokens=input_tokens, output_tokens=output_tokens,
        ))


def narrate_verified(findings: str | dict, *, audience: str = "Academic Operations Manager") -> str | None:
    return generate_narrative(findings, audience=audience).text
