# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Structured JSON logging with automatic OpenTelemetry trace correlation and PII scrubbing."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from app.observability.pii_redactor import redact_data, redact_text


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON compatible with Google Cloud Logging."""

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else None
        )
        span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx and span_ctx.is_valid
            else None
        )

        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
            "event_type": getattr(record, "event_type", "general"),
            "trace_id": trace_id,
            "span_id": span_id,
        }

        payload = getattr(record, "payload", None)
        if payload is not None:
            log_entry["payload"] = redact_data(payload)

        if record.exc_info:
            log_entry["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(log_entry, default=str)


def get_structured_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Returns a logger configured with StructuredJsonFormatter."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(
        isinstance(h.formatter, StructuredJsonFormatter) for h in logger.handlers
    ):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def log_structured_event(
    logger: logging.Logger,
    event_type: str,
    message: str,
    payload: dict[str, Any] | None = None,
    level: int = logging.INFO,
) -> None:
    """Emits a structured JSON log record with PII-scrubbed payload."""
    logger.log(
        level,
        message,
        extra={"event_type": event_type, "payload": payload or {}},
    )
