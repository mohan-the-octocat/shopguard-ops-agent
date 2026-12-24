# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""ShopGuard Ops Agent entrypoint: Coordinator + Multi-Agent Pipeline + ADK App."""

from __future__ import annotations

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App, ResumabilityConfig
from google.genai import types

from app.agents.specialists import resolution_pipeline
from app.config.model_router import get_model_for_task
from app.memory.compaction import (
    build_adk_compaction_config,
    build_context_cache_config,
)
from app.plugins.guardrails_plugin import ShopGuardPolicyPlugin
from app.prompts.constitution import COORDINATOR_CONSTITUTION
from app.tools.order_tools import (
    lookup_customer_order_details,
    save_customer_preference_to_memory,
    search_refund_policy_knowledge_base,
)


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Initializes default session state keys to prevent KeyError on turn 1."""
    state = callback_context.state
    state.setdefault("customer_tier", "standard")
    state.setdefault("customer_preferences", "None recorded yet")
    state.setdefault("order_context", "Not yet looked up")
    state.setdefault("policy_context", "Not yet searched")
    state.setdefault("resolution_plan", "Pending analysis")
    state.setdefault("execution_outcome", "No action taken yet")


root_agent = Agent(
    name="shopguard_coordinator",
    model=get_model_for_task("coordinator"),
    description=(
        "Root coordinator for NovaCart e-commerce support, refund operations, "
        "policy lookup, and fraud escalation."
    ),
    instruction=COORDINATOR_CONSTITUTION,
    before_agent_callback=initialize_session_state,
    tools=[
        lookup_customer_order_details,
        search_refund_policy_knowledge_base,
        save_customer_preference_to_memory,
    ],
    sub_agents=[resolution_pipeline],
    generate_content_config=types.GenerateContentConfig(temperature=0.1),
)

# ADK App configuration:
# - name="app" matches the agent package directory (required by ADK eval & runner)
# - plugins: global security guardrails, PII redaction, and intent-vs-outcome audit
# - events_compaction_config: automatic sliding-window LLM history compaction
# - context_cache_config: Google Cloud / Gemini context caching for large prompts
# - resumability_config: enables Human-in-the-Loop pause & resume confirmation
app = App(
    name="app",
    root_agent=root_agent,
    plugins=[ShopGuardPolicyPlugin()],
    events_compaction_config=build_adk_compaction_config(),
    context_cache_config=build_context_cache_config(),
    resumability_config=ResumabilityConfig(is_resumable=True),
)
