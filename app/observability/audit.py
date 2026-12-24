# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Intent vs. Outcome structured audit trail for agent tool and action invocations."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.observability.logging import get_structured_logger, log_structured_event
from app.observability.pii_redactor import redact_data

audit_logger = get_structured_logger("shopguard.audit")


@dataclass
class ActionAuditRecord:
    """Tracks an agent's intended action before execution and actual outcome after."""

    correlation_id: str
    agent_name: str
    tool_name: str
    intended_action: str
    intended_args: dict[str, Any]
    started_monotonic: float = field(default_factory=time.monotonic)
    intent_timestamp_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    actual_status: str | None = None
    outcome_summary: str | None = None
    matches_intent: bool | None = None
    duration_ms: float | None = None
    error_code: str | None = None


class IntentOutcomeAuditor:
    """Records paired BEFORE (intent) and AFTER (outcome) audit events."""

    def __init__(self) -> None:
        self._inflight: dict[str, ActionAuditRecord] = {}
        self.completed_records: list[ActionAuditRecord] = []

    def record_intent(
        self,
        *,
        agent_name: str,
        tool_name: str,
        intended_action: str,
        args: dict[str, Any],
        session_id: str | None = None,
    ) -> str:
        """Logs the agent's intended action prior to tool execution."""
        correlation_id = uuid.uuid4().hex[:12]
        scrubbed_args = redact_data(args)
        record = ActionAuditRecord(
            correlation_id=correlation_id,
            agent_name=agent_name,
            tool_name=tool_name,
            intended_action=intended_action,
            intended_args=scrubbed_args,
        )
        self._inflight[correlation_id] = record

        log_structured_event(
            audit_logger,
            event_type="AGENT_TOOL_INTENT",
            message=f"Agent '{agent_name}' intends to invoke '{tool_name}'",
            payload={
                "correlation_id": correlation_id,
                "session_id": session_id,
                "agent_name": agent_name,
                "tool_name": tool_name,
                "intended_action": intended_action,
                "intended_args": scrubbed_args,
                "intent_timestamp_utc": record.intent_timestamp_utc,
            },
        )
        return correlation_id

    def record_outcome(
        self,
        correlation_id: str,
        *,
        actual_status: str,
        outcome_summary: str,
        matches_intent: bool,
        error_code: str | None = None,
        session_id: str | None = None,
    ) -> ActionAuditRecord | None:
        """Logs the actual tool outcome paired with the prior intent record."""
        record = self._inflight.pop(correlation_id, None)
        if record is None:
            return None

        record.duration_ms = round((time.monotonic() - record.started_monotonic) * 1000, 2)
        record.actual_status = actual_status
        record.outcome_summary = outcome_summary
        record.matches_intent = matches_intent
        record.error_code = error_code
        self.completed_records.append(record)

        severity = logging.INFO if matches_intent else logging.WARNING
        log_structured_event(
            audit_logger,
            event_type="AGENT_TOOL_OUTCOME",
            message=(
                f"Tool '{record.tool_name}' completed with status='{actual_status}' "
                f"(matches_intent={matches_intent})"
            ),
            payload={
                "correlation_id": correlation_id,
                "session_id": session_id,
                "agent_name": record.agent_name,
                "tool_name": record.tool_name,
                "intended_action": record.intended_action,
                "actual_status": actual_status,
                "outcome_summary": outcome_summary,
                "matches_intent": matches_intent,
                "duration_ms": record.duration_ms,
                "error_code": error_code,
            },
            level=severity,
        )
        return record


_default_auditor = IntentOutcomeAuditor()


def get_auditor() -> IntentOutcomeAuditor:
    """Returns the process-wide IntentOutcomeAuditor instance."""
    return _default_auditor
