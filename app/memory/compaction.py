# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Context bloat management: ADK EventsCompactionConfig + deterministic sliding window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer

from app.config.model_router import get_model_for_task
from app.observability.pii_redactor import redact_text


def build_adk_compaction_config(
    compaction_interval: int = 12,
    overlap_size: int = 3,
) -> EventsCompactionConfig:
    """Builds ADK native EventsCompactionConfig backed by a fast Flash summarizer."""
    return EventsCompactionConfig(
        compaction_interval=compaction_interval,
        overlap_size=overlap_size,
        summarizer=LlmEventSummarizer(llm=get_model_for_task("history_compaction")),
    )


def build_context_cache_config(
    min_tokens: int = 2048,
    ttl_seconds: int = 1800,
    cache_intervals: int = 10,
) -> ContextCacheConfig:
    """Builds ADK ContextCacheConfig to cache large system/policy context windows."""
    return ContextCacheConfig(
        min_tokens=min_tokens,
        ttl_seconds=ttl_seconds,
        cache_intervals=cache_intervals,
    )


@dataclass
class CompactionResult:
    """Outcome of compacting a conversation turn list."""

    summary: str
    retained_turns: list[dict[str, str]]
    compacted_turn_count: int
    estimated_tokens_before: int
    estimated_tokens_after: int


class SlidingWindowContextCompactor:
    """Token-aware sliding-window compactor for long customer support sessions.

    Preserves the most recent `window_size` turns verbatim and condenses older
    turns into a PII-redacted structured summary when total estimated tokens
    exceed `max_token_budget`.
    """

    def __init__(self, max_token_budget: int = 2000, window_size: int = 4) -> None:
        self.max_token_budget = max_token_budget
        self.window_size = window_size

    @staticmethod
    def estimate_tokens(turns: list[dict[str, Any]]) -> int:
        """Rough 4-chars-per-token estimator for deterministic budget checks."""
        total_chars = sum(len(str(t.get("content", ""))) for t in turns)
        return max(1, total_chars // 4) if total_chars > 0 else 0

    def compact(self, turns: list[dict[str, str]]) -> CompactionResult:
        """Compacts older turns into a summary if the session exceeds token budget."""
        tokens_before = self.estimate_tokens(turns)
        if tokens_before <= self.max_token_budget or len(turns) <= self.window_size:
            return CompactionResult(
                summary="",
                retained_turns=list(turns),
                compacted_turn_count=0,
                estimated_tokens_before=tokens_before,
                estimated_tokens_after=tokens_before,
            )

        older = turns[: -self.window_size]
        recent = turns[-self.window_size :]

        summary_lines = [
            f"- {turn.get('role', 'unknown')}: {redact_text(turn.get('content', ''))[:160]}"
            for turn in older
        ]
        summary = "Compacted earlier session history:\n" + "\n".join(summary_lines)
        tokens_after = self.estimate_tokens(recent) + (len(summary) // 4)

        return CompactionResult(
            summary=summary,
            retained_turns=recent,
            compacted_turn_count=len(older),
            estimated_tokens_before=tokens_before,
            estimated_tokens_after=tokens_after,
        )
