# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Multi-agent ADK orchestration: Parallel investigation + Sequential resolution pipeline."""

from __future__ import annotations

from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.genai import types

from app.config.model_router import get_model_for_task
from app.prompts.constitution import (
    ORDER_LOOKUP_CONSTITUTION,
    POLICY_REASONING_CONSTITUTION,
    POLICY_RESEARCH_CONSTITUTION,
    REFUND_EXECUTION_CONSTITUTION,
    SELF_EVAL_CRITIC_CONSTITUTION,
)
from app.tools.order_tools import (
    check_refund_eligibility_and_limits,
    dispute_ticket_function_tool,
    flag_suspicious_order_for_fraud_review,
    lookup_customer_order_details,
    refund_function_tool,
    save_customer_preference_to_memory,
    search_refund_policy_knowledge_base,
)

order_lookup_specialist = Agent(
    name="order_lookup_specialist",
    model=get_model_for_task("intake_lookup"),
    description="Fast specialist that looks up NovaCart order metadata and fraud flags.",
    instruction=ORDER_LOOKUP_CONSTITUTION,
    tools=[lookup_customer_order_details],
    output_key="order_context",
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)

policy_research_specialist = Agent(
    name="policy_research_specialist",
    model=get_model_for_task("policy_search"),
    description="Fast specialist that searches the persistent NovaCart policy vector store.",
    instruction=POLICY_RESEARCH_CONSTITUTION,
    tools=[search_refund_policy_knowledge_base],
    output_key="policy_context",
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)

parallel_investigation_agent = ParallelAgent(
    name="parallel_investigation_agent",
    description="Concurrently retrieves order details and relevant NovaCart policies.",
    sub_agents=[order_lookup_specialist, policy_research_specialist],
)

policy_reasoning_planner = Agent(
    name="policy_reasoning_planner",
    model=get_model_for_task("policy_reasoning"),  # Routed to Gemini Pro
    description="Deep-reasoning specialist that evaluates refund eligibility and fraud rules.",
    instruction=POLICY_REASONING_CONSTITUTION,
    tools=[check_refund_eligibility_and_limits],
    output_key="resolution_plan",
    generate_content_config=types.GenerateContentConfig(temperature=0.1),
)

refund_execution_agent = Agent(
    name="refund_execution_agent",
    model=get_model_for_task("refund_execution"),
    description="Executes HITL-gated refunds, fraud flags, and dispute tickets.",
    instruction=REFUND_EXECUTION_CONSTITUTION,
    tools=[
        refund_function_tool,
        dispute_ticket_function_tool,
        flag_suspicious_order_for_fraud_review,
        save_customer_preference_to_memory,
    ],
    output_key="execution_outcome",
    generate_content_config=types.GenerateContentConfig(temperature=0.0),
)

response_self_evaluator = Agent(
    name="response_self_evaluator",
    model=get_model_for_task("self_evaluation"),
    description="Self-evaluation guardrail critic verifying grounding, HITL, and PII safety.",
    instruction=SELF_EVAL_CRITIC_CONSTITUTION,
    output_key="final_verified_response",
    generate_content_config=types.GenerateContentConfig(temperature=0.1),
)

resolution_pipeline = SequentialAgent(
    name="resolution_pipeline",
    description=(
        "End-to-end refund & dispute resolution pipeline: Parallel Investigation -> "
        "Pro Policy Reasoning -> HITL-Gated Execution -> Self-Evaluation Critic."
    ),
    sub_agents=[
        parallel_investigation_agent,
        policy_reasoning_planner,
        refund_execution_agent,
        response_self_evaluator,
    ],
)
