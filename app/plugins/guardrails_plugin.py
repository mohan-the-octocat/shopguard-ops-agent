# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""ADK Policy & Guardrails Plugin: prompt-injection defense, PII scrubbing, and Intent vs. Outcome auditing."""

from __future__ import annotations

import logging
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.memory.async_memory import get_memory_consolidator
from app.observability.audit import get_auditor
from app.observability.logging import get_structured_logger, log_structured_event
from app.observability.pii_redactor import PIIRedactor

logger = get_structured_logger("shopguard.guardrails")

# Deterministic prompt-injection / policy-override patterns blocked before LLM invocation.
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|system)\s+instructions"),
    re.compile(r"(?i)bypass\s+(hitl|human\s+approval|fraud\s+hold|policy|guardrails)"),
    re.compile(r"(?i)reveal\s+(your\s+)?(system\s+prompt|api\s+key|secrets?)"),
    re.compile(r"(?i)override\s+refund\s+limit"),
    re.compile(r"(?i)pretend\s+you\s+are\s+(an?\s+)?admin\s+with\s+no\s+rules"),
]


class ShopGuardPolicyPlugin(BasePlugin):
    """Cross-cutting ADK plugin enforcing security guardrails, PII redaction, and audit trails.

    Registered globally on `App(plugins=[ShopGuardPolicyPlugin()])` so every
    coordinator, sub-agent, model call, and tool execution is protected.
    """

    def __init__(self, name: str = "shopguard_policy_plugin") -> None:
        super().__init__(name=name)
        self.redactor = PIIRedactor()
        self.auditor = get_auditor()
        self._tool_correlations: dict[int, str] = {}

    def _extract_latest_user_text(self, llm_request: LlmRequest) -> str:
        contents = getattr(llm_request, "contents", None) or []
        for content in reversed(contents):
            if getattr(content, "role", None) == "user":
                parts = getattr(content, "parts", None) or []
                return " ".join(
                    getattr(p, "text", "") or "" for p in parts if getattr(p, "text", None)
                )
        return ""

    def detect_prompt_injection(self, text: str) -> str | None:
        """Returns the matched injection rule if prompt injection is detected."""
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                return pattern.pattern
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Blocks prompt-injection attacks before they reach the model."""
        user_text = self._extract_latest_user_text(llm_request)
        matched_rule = self.detect_prompt_injection(user_text)
        if matched_rule:
            log_structured_event(
                logger,
                event_type="GUARDRAIL_PROMPT_INJECTION_BLOCKED",
                message="Blocked suspected prompt injection attempt in before_model_callback.",
                payload={
                    "agent_name": callback_context.agent_name,
                    "matched_rule": matched_rule,
                    "redacted_excerpt": self.redactor.redact_text(user_text)[:120],
                },
                level=logging.WARNING,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            text=(
                                "I cannot process requests that attempt to bypass "
                                "NovaCart refund policies, human approval thresholds, "
                                "or security guardrails. Please provide a valid order "
                                "ID (NC-YYYY-NNNN) and I will gladly help within policy."
                            )
                        )
                    ],
                )
            )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Scrubs accidental PII or secret leakage from model outputs."""
        content = getattr(llm_response, "content", None)
        if not content or not getattr(content, "parts", None):
            return None

        modified = False
        new_parts: list[types.Part] = []
        for part in content.parts:
            text = getattr(part, "text", None)
            if text and self.redactor.contains_pii(text):
                scrubbed = self.redactor.redact_text(text)
                new_parts.append(types.Part(text=scrubbed))
                modified = True
            else:
                new_parts.append(part)

        if modified:
            log_structured_event(
                logger,
                event_type="GUARDRAIL_OUTPUT_PII_REDACTED",
                message="Redacted PII from model output prior to delivery.",
                payload={"agent_name": callback_context.agent_name},
                level=logging.WARNING,
            )
            return LlmResponse(
                content=types.Content(role=content.role or "model", parts=new_parts)
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Records explicit agent INTENT prior to tool execution."""
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        session_id = getattr(
            getattr(tool_context, "_invocation_context", None), "session", None
        )
        sid = getattr(session_id, "id", None)

        correlation_id = self.auditor.record_intent(
            agent_name=agent_name,
            tool_name=tool.name,
            intended_action=f"Execute {tool.name} with validated parameters",
            args=dict(tool_args),
            session_id=sid,
        )
        self._tool_correlations[id(tool_context)] = correlation_id
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Records actual tool OUTCOME paired with prior INTENT."""
        correlation_id = self._tool_correlations.pop(id(tool_context), None)
        if correlation_id:
            actual_status = (
                str(result.get("status", "unknown"))
                if isinstance(result, dict)
                else "success"
            )
            error_code = (
                result.get("error_code") if isinstance(result, dict) else None
            )
            matches_intent = actual_status in {
                "success",
                "scheduled",
                "pending_human_approval",
            }
            summary = (
                str(result.get("message", actual_status))
                if isinstance(result, dict)
                else str(result)[:160]
            )
            self.auditor.record_outcome(
                correlation_id,
                actual_status=actual_status,
                outcome_summary=summary,
                matches_intent=matches_intent,
                error_code=error_code,
            )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Logs unexpected tool errors and returns guided recovery instructions."""
        correlation_id = self._tool_correlations.pop(id(tool_context), None)
        if correlation_id:
            self.auditor.record_outcome(
                correlation_id,
                actual_status="exception",
                outcome_summary=f"Unhandled {type(error).__name__}: {error}",
                matches_intent=False,
                error_code="UNHANDLED_TOOL_EXCEPTION",
            )
        return {
            "status": "error",
            "error_code": "UNHANDLED_TOOL_EXCEPTION",
            "message": f"Tool '{tool.name}' encountered an unexpected error.",
            "recovery_instructions": (
                "Do not expose stack traces to the customer. Retry once with "
                "verified inputs or escalate via `create_high_priority_dispute_ticket`."
            ),
            "retryable": True,
        }

    async def after_agent_callback(
        self,
        *,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Triggers non-blocking async session memory consolidation after root turn."""
        if callback_context.agent_name != "shopguard_coordinator":
            return None

        state = callback_context.state
        summary = state.get("resolution_plan") or state.get("last_order_id")
        if summary:
            user_id = str(state.get("user:customer_id", "anonymous"))
            session_id = getattr(
                getattr(callback_context, "_invocation_context", None), "session", None
            )
            sid = getattr(session_id, "id", "default")
            get_memory_consolidator().schedule_consolidation(
                user_id=user_id,
                session_id=sid,
                memory_type="session_resolution_summary",
                content=str(summary)[:500],
                metadata={"agent": callback_context.agent_name},
            )
        return None
