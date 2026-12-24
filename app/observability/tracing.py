# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""OpenTelemetry distributed tracing helpers for ShopGuard Ops Agent."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

TRACER_NAME = "shopguard.ops.agent"


def get_tracer() -> trace.Tracer:
    """Returns the OpenTelemetry tracer for ShopGuard Ops Agent."""
    return trace.get_tracer(TRACER_NAME)


@contextmanager
def traced_operation(
    span_name: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """Context manager that creates a linked OpenTelemetry child span."""
    tracer = get_tracer()
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, str(value))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
