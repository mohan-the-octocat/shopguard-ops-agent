# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Observability package: structured logging, OpenTelemetry tracing, PII redaction, and audit trails."""

from app.observability.audit import IntentOutcomeAuditor, get_auditor
from app.observability.logging import get_structured_logger, log_structured_event
from app.observability.pii_redactor import PIIRedactor, redact_data, redact_text
from app.observability.tracing import get_tracer, traced_operation

__all__ = [
    "IntentOutcomeAuditor",
    "PIIRedactor",
    "get_auditor",
    "get_structured_logger",
    "get_tracer",
    "log_structured_event",
    "redact_data",
    "redact_text",
    "traced_operation",
]
