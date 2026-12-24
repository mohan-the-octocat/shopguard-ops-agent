# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Strict Pydantic v2 JSON schemas for all ShopGuard tool inputs and outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictSchema(BaseModel):
    """Base schema enforcing strict field validation and forbidding unknown keys."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolErrorResponse(StrictSchema):
    """Structured error payload providing guided recovery instructions to the LLM."""

    status: Literal["error"] = "error"
    error_code: str = Field(
        description="Machine-readable error code (e.g., ORDER_NOT_FOUND, INVALID_ORDER_ID_FORMAT)."
    )
    message: str = Field(description="Human-readable explanation of what failed.")
    recovery_instructions: str = Field(
        description="Explicit next-step guidance telling the LLM how to recover safely."
    )
    retryable: bool = Field(
        default=False,
        description="Whether retrying the tool with corrected parameters may succeed.",
    )


class OrderLookupRequest(StrictSchema):
    """Validated input schema for looking up a NovaCart customer order."""

    order_id: str = Field(
        pattern=r"^NC-\d{4}-\d{4}$",
        description="NovaCart order identifier in format NC-YYYY-NNNN (e.g., NC-2026-1001).",
    )


class OrderLookupResponse(StrictSchema):
    """Validated output schema for a NovaCart order lookup."""

    status: Literal["success"] = "success"
    order_id: str
    customer_id: str
    customer_tier: Literal["standard", "vip"]
    item_name: str
    item_category: Literal["physical", "digital", "final_sale"]
    total_usd: float = Field(ge=0.0)
    refunded_usd: float = Field(ge=0.0)
    remaining_refundable_usd: float = Field(ge=0.0)
    days_since_delivery: int = Field(ge=0)
    delivery_status: Literal["delivered", "in_transit", "cancelled"]
    item_condition_reported: Literal["unopened", "damaged", "used"]
    fraud_hold: bool
    fraud_signals: list[str]


class PolicySearchRequest(StrictSchema):
    """Validated input schema for semantic search over NovaCart policy documents."""

    query: str = Field(
        min_length=3,
        max_length=300,
        description="Natural-language query describing the policy topic.",
    )
    category: Literal["refunds", "exclusions", "loyalty", "fraud", "all"] = Field(
        default="all",
        description="Optional policy category filter.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of policy matches to return (1-5).",
    )


class PolicyMatch(StrictSchema):
    """Single retrieved policy document from the vector store."""

    doc_id: str
    title: str
    category: str
    content: str
    effective_date: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class PolicySearchResponse(StrictSchema):
    """Validated output schema for policy knowledge base search."""

    status: Literal["success"] = "success"
    query: str
    matches: list[PolicyMatch]


class RefundEligibilityRequest(StrictSchema):
    """Validated input schema for deterministic refund eligibility verification."""

    order_id: str = Field(
        pattern=r"^NC-\d{4}-\d{4}$",
        description="NovaCart order identifier in format NC-YYYY-NNNN.",
    )
    requested_amount_usd: float = Field(
        gt=0.0,
        le=10000.0,
        description="Refund amount requested in USD (must be > 0).",
    )
    reason: Literal[
        "damaged_item", "unopened_return", "wrong_item", "unauthorized_charge"
    ] = Field(description="Standardized reason code for the refund request.")


class RefundEligibilityResponse(StrictSchema):
    """Validated output schema for refund eligibility evaluation."""

    status: Literal["success"] = "success"
    order_id: str
    eligible: bool
    requires_human_approval: bool
    max_auto_approve_usd: float
    applicable_policy_ids: list[str]
    decision_rationale: str


class IssueRefundRequest(StrictSchema):
    """Validated input schema for issuing a customer refund."""

    order_id: str = Field(
        pattern=r"^NC-\d{4}-\d{4}$",
        description="NovaCart order identifier in format NC-YYYY-NNNN.",
    )
    amount_usd: float = Field(
        gt=0.0,
        le=10000.0,
        description="Refund amount in USD.",
    )
    reason: Literal[
        "damaged_item", "unopened_return", "wrong_item", "unauthorized_charge"
    ] = Field(description="Standardized refund reason code.")


class IssueRefundResponse(StrictSchema):
    """Validated output schema for refund execution or HITL pause."""

    status: Literal["success", "pending_human_approval"]
    refund_id: str | None = None
    order_id: str
    amount_usd: float
    approval_mode: Literal["auto_approved", "human_approved", "awaiting_supervisor"]
    message: str


class DisputeTicketRequest(StrictSchema):
    """Validated input schema for creating a high-priority dispute escalation ticket."""

    order_id: str = Field(
        pattern=r"^NC-\d{4}-\d{4}$",
        description="NovaCart order identifier in format NC-YYYY-NNNN.",
    )
    severity: Literal["high", "critical"] = Field(
        description="Escalation severity level."
    )
    summary: str = Field(
        min_length=10,
        max_length=500,
        description="Concise PII-free summary of the dispute and supporting evidence.",
    )


class DisputeTicketResponse(StrictSchema):
    """Validated output schema for high-priority dispute ticket creation."""

    status: Literal["success", "pending_human_approval"]
    ticket_id: str | None = None
    order_id: str
    severity: Literal["high", "critical"]
    message: str


class FraudFlagRequest(StrictSchema):
    """Validated input schema for flagging a suspicious order for Risk review."""

    order_id: str = Field(
        pattern=r"^NC-\d{4}-\d{4}$",
        description="NovaCart order identifier in format NC-YYYY-NNNN.",
    )
    risk_indicators: list[str] = Field(
        min_length=1,
        description="List of observed fraud signals (e.g., mismatched_region).",
    )


class FraudFlagResponse(StrictSchema):
    """Validated output schema for fraud review flagging."""

    status: Literal["success"] = "success"
    flag_id: str
    order_id: str
    risk_indicators: list[str]
    message: str


class SavePreferenceRequest(StrictSchema):
    """Validated input schema for asynchronously storing a customer preference."""

    user_id: str = Field(min_length=2, max_length=64)
    preference_note: str = Field(min_length=3, max_length=300)


class SavePreferenceResponse(StrictSchema):
    """Validated output schema for scheduling async preference storage."""

    status: Literal["scheduled"] = "scheduled"
    user_id: str
    message: str
