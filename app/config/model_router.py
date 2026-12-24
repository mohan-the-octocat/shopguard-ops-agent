# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Strategic model routing: Flash for low-latency tasks, Pro for complex reasoning."""

from __future__ import annotations

import os
from enum import StrEnum

from google.adk.models import Gemini
from google.genai import types


class ModelTier(StrEnum):
    """Logical model tiers mapped to Gemini models based on task complexity."""

    FAST = "fast"  # Triage, lookup, RAG retrieval, summarization, self-eval
    REASONING = "reasoning"  # Complex policy analysis, fraud assessment, planning


DEFAULT_FAST_MODEL = "gemini-2.5-flash"
DEFAULT_REASONING_MODEL = "gemini-2.5-pro"

TASK_ROUTING_TABLE: dict[str, ModelTier] = {
    "coordinator": ModelTier.FAST,
    "intake_lookup": ModelTier.FAST,
    "policy_search": ModelTier.FAST,
    "refund_execution": ModelTier.FAST,
    "self_evaluation": ModelTier.FAST,
    "history_compaction": ModelTier.FAST,
    "policy_reasoning": ModelTier.REASONING,
    "fraud_assessment": ModelTier.REASONING,
    "dispute_planning": ModelTier.REASONING,
}


def resolve_model_name(task_type: str) -> str:
    """Resolves the concrete Gemini model ID for a given agent task type."""
    tier = TASK_ROUTING_TABLE.get(task_type, ModelTier.FAST)
    if tier == ModelTier.REASONING:
        return os.getenv("SHOPGUARD_PRO_MODEL", DEFAULT_REASONING_MODEL)
    return os.getenv("SHOPGUARD_FAST_MODEL", DEFAULT_FAST_MODEL)


def get_model_for_task(task_type: str, retry_attempts: int = 3) -> Gemini:
    """Returns a configured ADK Gemini model instance with retry options."""
    model_name = resolve_model_name(task_type)
    return Gemini(
        model=model_name,
        retry_options=types.HttpRetryOptions(attempts=retry_attempts),
    )
