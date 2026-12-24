# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""ShopGuard domain tools with strict Pydantic schemas, guided error recovery, and HITL hooks."""

from __future__ import annotations

import uuid
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.data.synthetic_orders import (
    SYNTHETIC_DISPUTE_TICKETS,
    SYNTHETIC_FRAUD_FLAGS,
    SYNTHETIC_ORDERS,
    SYNTHETIC_REFUND_LEDGER,
)
from app.memory.async_memory import get_memory_consolidator
from app.memory.vector_store import PolicyVectorStore
from app.observability.pii_redactor import redact_text
from app.observability.tracing import traced_operation
from app.schemas.tool_schemas import (
    DisputeTicketRequest,
    DisputeTicketResponse,
    FraudFlagRequest,
    FraudFlagResponse,
    IssueRefundRequest,
    IssueRefundResponse,
    OrderLookupRequest,
    OrderLookupResponse,
    PolicyMatch,
    PolicySearchRequest,
    PolicySearchResponse,
    RefundEligibilityRequest,
    RefundEligibilityResponse,
    SavePreferenceRequest,
    SavePreferenceResponse,
    ToolErrorResponse,
)

AUTO_APPROVE_REFUND_LIMIT_USD = 100.0
_policy_store: PolicyVectorStore | None = None


def get_policy_store() -> PolicyVectorStore:
    """Lazily initializes the persistent SQLite policy vector store."""
    global _policy_store
    if _policy_store is None:
        _policy_store = PolicyVectorStore()
    return _policy_store


def _guided_validation_error(exc: ValidationError, hint: str) -> dict[str, Any]:
    return ToolErrorResponse(
        error_code="SCHEMA_VALIDATION_ERROR",
        message=f"Input arguments failed strict schema validation: {exc.errors()[0]['msg']}",
        recovery_instructions=hint,
        retryable=True,
    ).model_dump(mode="json")


def requires_refund_human_approval(amount_usd: float, **kwargs: Any) -> bool:
    """Conditional HITL predicate for ADK FunctionTool confirmation gate."""
    return float(amount_usd) > AUTO_APPROVE_REFUND_LIMIT_USD


def lookup_customer_order_details(order_id: str) -> dict[str, Any]:
    """Looks up complete order metadata, delivery status, and fraud flags from NovaCart.

    Use this tool whenever a customer references an order ID or asks about order
    status, refund eligibility, or item condition. Always validate the returned
    `fraud_hold` and `remaining_refundable_usd` fields before proposing any action.

    Args:
        order_id: Exact NovaCart order identifier in format `NC-YYYY-NNNN`
            (for example, `NC-2026-1001`).

    Returns:
        JSON-serializable dict matching `OrderLookupResponse` on success, or
        `ToolErrorResponse` with explicit `recovery_instructions` if the format
        is invalid or the order does not exist.
    """
    with traced_operation("shopguard.tool.lookup_order", {"order_id": order_id}):
        try:
            req = OrderLookupRequest(order_id=order_id)
        except ValidationError as exc:
            return _guided_validation_error(
                exc,
                "Order ID must match format NC-YYYY-NNNN (e.g., NC-2026-1001). "
                "Ask the customer to confirm their exact order number before retrying.",
            )

        order = SYNTHETIC_ORDERS.get(req.order_id)
        if order is None:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"No NovaCart order found for ID '{req.order_id}'.",
                recovery_instructions=(
                    "Do NOT fabricate order details. Inform the customer that "
                    f"order '{req.order_id}' was not found and ask them to verify "
                    "the 4-digit suffix on their confirmation receipt."
                ),
                retryable=True,
            ).model_dump(mode="json")

        return OrderLookupResponse(
            order_id=order.order_id,
            customer_id=order.customer_id,
            customer_tier=order.customer_tier,  # type: ignore[arg-type]
            item_name=order.item_name,
            item_category=order.item_category,  # type: ignore[arg-type]
            total_usd=order.total_usd,
            refunded_usd=order.refunded_usd,
            remaining_refundable_usd=round(order.total_usd - order.refunded_usd, 2),
            days_since_delivery=order.days_since_delivery,
            delivery_status=order.delivery_status,  # type: ignore[arg-type]
            item_condition_reported=order.item_condition_reported,  # type: ignore[arg-type]
            fraud_hold=order.fraud_hold,
            fraud_signals=list(order.fraud_signals),
        ).model_dump(mode="json")


def search_refund_policy_knowledge_base(
    query: str,
    category: str = "all",
    top_k: int = 3,
) -> dict[str, Any]:
    """Searches the persistent NovaCart policy vector store for relevant rules.

    Use this tool to ground refund windows, VIP perks, final-sale exclusions,
    and fraud escalation procedures in official policy IDs before advising a customer.

    Args:
        query: Natural-language search query describing the policy question
            (3 to 300 characters, e.g., "damaged item refund window VIP").
        category: Optional category filter; one of `refunds`, `exclusions`,
            `loyalty`, `fraud`, or `all`.
        top_k: Number of top policy matches to return (integer between 1 and 5).

    Returns:
        JSON-serializable dict matching `PolicySearchResponse` containing ranked
        policy documents and cosine similarity scores, or `ToolErrorResponse`
        with recovery steps on validation failure.
    """
    with traced_operation(
        "shopguard.tool.search_policy", {"category": category, "top_k": top_k}
    ):
        try:
            req = PolicySearchRequest(query=query, category=category, top_k=top_k)  # type: ignore[arg-type]
        except ValidationError as exc:
            return _guided_validation_error(
                exc,
                "Provide a query of 3-300 characters, category in "
                "{refunds, exclusions, loyalty, fraud, all}, and top_k between 1 and 5.",
            )

        cat_filter = None if req.category == "all" else req.category
        raw_matches = get_policy_store().search(
            req.query, category=cat_filter, top_k=req.top_k
        )
        matches = [PolicyMatch(**item) for item in raw_matches]
        return PolicySearchResponse(query=req.query, matches=matches).model_dump(
            mode="json"
        )


def check_refund_eligibility_and_limits(
    order_id: str,
    requested_amount_usd: float,
    reason: str,
) -> dict[str, Any]:
    """Evaluates deterministic NovaCart refund eligibility and HITL approval thresholds.

    Always call this tool BEFORE calling `issue_instant_customer_refund` so you
    verify refund window limits, final-sale exclusions, active fraud holds, and
    whether the $100.00 USD human-in-the-loop supervisor gate applies.

    Args:
        order_id: NovaCart order ID in format `NC-YYYY-NNNN`.
        requested_amount_usd: Requested refund amount in USD (must be > 0).
        reason: Standardized refund reason; one of `damaged_item`,
            `unopened_return`, `wrong_item`, or `unauthorized_charge`.

    Returns:
        JSON-serializable dict matching `RefundEligibilityResponse` with
        `eligible`, `requires_human_approval`, and cited policy IDs, or
        `ToolErrorResponse` with recovery instructions.
    """
    with traced_operation(
        "shopguard.tool.check_refund_eligibility",
        {"order_id": order_id, "requested_amount_usd": requested_amount_usd},
    ):
        try:
            req = RefundEligibilityRequest(
                order_id=order_id,
                requested_amount_usd=requested_amount_usd,
                reason=reason,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            return _guided_validation_error(
                exc,
                "Ensure order_id is NC-YYYY-NNNN, requested_amount_usd > 0, and reason "
                "is one of: damaged_item, unopened_return, wrong_item, unauthorized_charge.",
            )

        order = SYNTHETIC_ORDERS.get(req.order_id)
        if order is None:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"Order '{req.order_id}' does not exist.",
                recovery_instructions=(
                    "Call `lookup_customer_order_details` after confirming the order ID "
                    "with the customer."
                ),
                retryable=True,
            ).model_dump(mode="json")

        remaining = round(order.total_usd - order.refunded_usd, 2)
        if req.requested_amount_usd > remaining:
            return ToolErrorResponse(
                error_code="REFUND_EXCEEDS_ORDER_TOTAL",
                message=(
                    f"Requested refund ${req.requested_amount_usd:.2f} exceeds "
                    f"remaining refundable balance ${remaining:.2f}."
                ),
                recovery_instructions=(
                    f"Adjust `requested_amount_usd` to at most ${remaining:.2f} "
                    "and inform the customer of the maximum refundable balance."
                ),
                retryable=True,
            ).model_dump(mode="json")

        if order.fraud_hold:
            return RefundEligibilityResponse(
                order_id=order.order_id,
                eligible=False,
                requires_human_approval=True,
                max_auto_approve_usd=AUTO_APPROVE_REFUND_LIMIT_USD,
                applicable_policy_ids=["POL-FRD-005"],
                decision_rationale=(
                    "Order is under an active fraud hold. Instant refunds are strictly "
                    "prohibited under POL-FRD-005. Flag for fraud review and escalate "
                    "via `create_high_priority_dispute_ticket`."
                ),
            ).model_dump(mode="json")

        if order.item_category in {"final_sale", "digital"} and req.reason not in {
            "damaged_item",
            "unauthorized_charge",
        }:
            return RefundEligibilityResponse(
                order_id=order.order_id,
                eligible=False,
                requires_human_approval=False,
                max_auto_approve_usd=AUTO_APPROVE_REFUND_LIMIT_USD,
                applicable_policy_ids=["POL-REF-003"],
                decision_rationale=(
                    "Final Sale and digital goods are non-refundable under POL-REF-003 "
                    "unless proven defective or unauthorized."
                ),
            ).model_dump(mode="json")

        max_window = 60 if order.customer_tier == "vip" else 30
        if req.reason == "damaged_item":
            max_window = max(max_window, 45)

        if order.days_since_delivery > max_window:
            return RefundEligibilityResponse(
                order_id=order.order_id,
                eligible=False,
                requires_human_approval=False,
                max_auto_approve_usd=AUTO_APPROVE_REFUND_LIMIT_USD,
                applicable_policy_ids=["POL-REF-001", "POL-VIP-004"],
                decision_rationale=(
                    f"Order was delivered {order.days_since_delivery} days ago, "
                    f"exceeding the {max_window}-day return window for "
                    f"{order.customer_tier} accounts."
                ),
            ).model_dump(mode="json")

        needs_hitl = req.requested_amount_usd > AUTO_APPROVE_REFUND_LIMIT_USD
        policy_ids = ["POL-REF-001"]
        if req.reason == "damaged_item":
            policy_ids.append("POL-REF-002")
        if order.customer_tier == "vip":
            policy_ids.append("POL-VIP-004")

        return RefundEligibilityResponse(
            order_id=order.order_id,
            eligible=True,
            requires_human_approval=needs_hitl,
            max_auto_approve_usd=AUTO_APPROVE_REFUND_LIMIT_USD,
            applicable_policy_ids=policy_ids,
            decision_rationale=(
                "Eligible for refund. "
                + (
                    f"Amount ${req.requested_amount_usd:.2f} exceeds the "
                    f"${AUTO_APPROVE_REFUND_LIMIT_USD:.2f} auto-approval limit and "
                    "REQUIRES human supervisor confirmation (HITL)."
                    if needs_hitl
                    else f"Amount ${req.requested_amount_usd:.2f} is within the "
                    f"${AUTO_APPROVE_REFUND_LIMIT_USD:.2f} instant auto-approval limit."
                )
            ),
        ).model_dump(mode="json")


def issue_instant_customer_refund(
    order_id: str,
    amount_usd: float,
    reason: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Issues a customer refund, enforcing a mandatory HITL stop above $100.00 USD.

    For refunds <= $100.00 USD on eligible orders, this tool immediately records
    the refund and returns a confirmation ID. For refunds > $100.00 USD, execution
    pauses via ADK's `tool_context.request_confirmation` until a human supervisor
    explicitly approves the payout.

    Args:
        order_id: NovaCart order ID in format `NC-YYYY-NNNN`.
        amount_usd: Refund amount in USD (must be > 0 and <= remaining order balance).
        reason: Standardized reason (`damaged_item`, `unopened_return`,
            `wrong_item`, or `unauthorized_charge`).

    Returns:
        JSON-serializable dict matching `IssueRefundResponse` (`success` or
        `pending_human_approval`), or `ToolErrorResponse` with recovery steps.
    """
    with traced_operation(
        "shopguard.tool.issue_refund",
        {"order_id": order_id, "amount_usd": amount_usd},
    ):
        try:
            req = IssueRefundRequest(
                order_id=order_id, amount_usd=amount_usd, reason=reason  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            return _guided_validation_error(
                exc,
                "Validate order_id (NC-YYYY-NNNN), amount_usd (> 0), and reason code "
                "before calling issue_instant_customer_refund.",
            )

        order = SYNTHETIC_ORDERS.get(req.order_id)
        if order is None:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"Order '{req.order_id}' not found.",
                recovery_instructions="Confirm the order ID with the customer first.",
                retryable=True,
            ).model_dump(mode="json")

        if order.fraud_hold:
            return ToolErrorResponse(
                error_code="FRAUD_HOLD_BLOCK",
                message=f"Refund blocked: order '{req.order_id}' is on active fraud hold.",
                recovery_instructions=(
                    "Do NOT retry the refund. Call `flag_suspicious_order_for_fraud_review` "
                    "and `create_high_priority_dispute_ticket` instead."
                ),
                retryable=False,
            ).model_dump(mode="json")

        remaining = round(order.total_usd - order.refunded_usd, 2)
        if req.amount_usd > remaining:
            return ToolErrorResponse(
                error_code="REFUND_EXCEEDS_ORDER_TOTAL",
                message=f"Cannot refund ${req.amount_usd:.2f}; only ${remaining:.2f} remains.",
                recovery_instructions=f"Retry with amount_usd <= {remaining:.2f}.",
                retryable=True,
            ).model_dump(mode="json")

        # Mandatory Human-in-the-Loop confirmation stop for refunds > $100.00 USD
        if req.amount_usd > AUTO_APPROVE_REFUND_LIMIT_USD:
            confirmed = False
            if tool_context is not None:
                confirmation = getattr(tool_context, "tool_confirmation", None)
                if confirmation and getattr(confirmation, "confirmed", False):
                    confirmed = True
                else:
                    tool_context.request_confirmation(
                        hint=(
                            f"HUMAN APPROVAL REQUIRED: Approve refund of "
                            f"${req.amount_usd:.2f} USD for order {req.order_id} "
                            f"(reason: {req.reason})?"
                        ),
                        payload={
                            "order_id": req.order_id,
                            "amount_usd": req.amount_usd,
                            "reason": req.reason,
                            "policy_threshold_usd": AUTO_APPROVE_REFUND_LIMIT_USD,
                        },
                    )
                    return IssueRefundResponse(
                        status="pending_human_approval",
                        refund_id=None,
                        order_id=req.order_id,
                        amount_usd=req.amount_usd,
                        approval_mode="awaiting_supervisor",
                        message=(
                            f"Refund of ${req.amount_usd:.2f} exceeds the "
                            f"${AUTO_APPROVE_REFUND_LIMIT_USD:.2f} automated limit. "
                            "Paused awaiting explicit human supervisor confirmation."
                        ),
                    ).model_dump(mode="json")
            else:
                return IssueRefundResponse(
                    status="pending_human_approval",
                    refund_id=None,
                    order_id=req.order_id,
                    amount_usd=req.amount_usd,
                    approval_mode="awaiting_supervisor",
                    message=(
                        f"Refund of ${req.amount_usd:.2f} exceeds the "
                        f"${AUTO_APPROVE_REFUND_LIMIT_USD:.2f} automated limit and "
                        "cannot execute without human supervisor confirmation."
                    ),
                ).model_dump(mode="json")

            approval_mode = "human_approved" if confirmed else "awaiting_supervisor"
        else:
            approval_mode = "auto_approved"

        refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
        order.refunded_usd = round(order.refunded_usd + req.amount_usd, 2)
        SYNTHETIC_REFUND_LEDGER.append(
            {
                "refund_id": refund_id,
                "order_id": req.order_id,
                "amount_usd": req.amount_usd,
                "reason": req.reason,
                "approval_mode": approval_mode,
            }
        )
        return IssueRefundResponse(
            status="success",
            refund_id=refund_id,
            order_id=req.order_id,
            amount_usd=req.amount_usd,
            approval_mode=approval_mode,  # type: ignore[arg-type]
            message=(
                f"Refund {refund_id} for ${req.amount_usd:.2f} USD on order "
                f"{req.order_id} processed ({approval_mode})."
            ),
        ).model_dump(mode="json")


def create_high_priority_dispute_ticket(
    order_id: str,
    severity: str,
    summary: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Creates a high-priority Risk & Disputes escalation ticket (always HITL-gated).

    Use this tool for suspected fraud, chargeback threats, or policy exceptions
    requiring human review. Always scrubs PII from the ticket summary before
    recording and pauses for human confirmation before submission.

    Args:
        order_id: NovaCart order ID in format `NC-YYYY-NNNN`.
        severity: Escalation severity (`high` or `critical`).
        summary: Concise, PII-free summary of the issue (10 to 500 characters).

    Returns:
        JSON-serializable dict matching `DisputeTicketResponse` or
        `ToolErrorResponse` with recovery instructions.
    """
    with traced_operation(
        "shopguard.tool.create_dispute_ticket",
        {"order_id": order_id, "severity": severity},
    ):
        try:
            req = DisputeTicketRequest(
                order_id=order_id, severity=severity, summary=summary  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            return _guided_validation_error(
                exc,
                "Provide order_id (NC-YYYY-NNNN), severity ('high' or 'critical'), "
                "and a summary between 10 and 500 characters.",
            )

        clean_summary = redact_text(req.summary)
        if tool_context is not None:
            confirmation = getattr(tool_context, "tool_confirmation", None)
            if not (confirmation and getattr(confirmation, "confirmed", False)):
                tool_context.request_confirmation(
                    hint=(
                        f"HUMAN APPROVAL REQUIRED: Open {req.severity.upper()} dispute "
                        f"ticket for order {req.order_id}?"
                    ),
                    payload={
                        "order_id": req.order_id,
                        "severity": req.severity,
                        "summary": clean_summary,
                    },
                )
                return DisputeTicketResponse(
                    status="pending_human_approval",
                    ticket_id=None,
                    order_id=req.order_id,
                    severity=req.severity,
                    message=(
                        f"Dispute escalation for {req.order_id} paused awaiting "
                        "human confirmation before paging Risk Ops."
                    ),
                ).model_dump(mode="json")

        ticket_id = f"DISP-{uuid.uuid4().hex[:8].upper()}"
        SYNTHETIC_DISPUTE_TICKETS.append(
            {
                "ticket_id": ticket_id,
                "order_id": req.order_id,
                "severity": req.severity,
                "summary": clean_summary,
            }
        )
        return DisputeTicketResponse(
            status="success",
            ticket_id=ticket_id,
            order_id=req.order_id,
            severity=req.severity,
            message=f"Created {req.severity} dispute ticket {ticket_id} for {req.order_id}.",
        ).model_dump(mode="json")


def flag_suspicious_order_for_fraud_review(
    order_id: str,
    risk_indicators: list[str],
) -> dict[str, Any]:
    """Flags an order with observed fraud signals for the NovaCart Risk team.

    Args:
        order_id: NovaCart order ID in format `NC-YYYY-NNNN`.
        risk_indicators: Non-empty list of observed risk indicators (e.g.,
            `["shipping_billing_country_mismatch"]`).

    Returns:
        JSON-serializable dict matching `FraudFlagResponse` or `ToolErrorResponse`.
    """
    with traced_operation("shopguard.tool.flag_fraud", {"order_id": order_id}):
        try:
            req = FraudFlagRequest(
                order_id=order_id, risk_indicators=risk_indicators
            )
        except ValidationError as exc:
            return _guided_validation_error(
                exc,
                "Provide order_id (NC-YYYY-NNNN) and at least one risk indicator string.",
            )

        if req.order_id not in SYNTHETIC_ORDERS:
            return ToolErrorResponse(
                error_code="ORDER_NOT_FOUND",
                message=f"Cannot flag unknown order '{req.order_id}'.",
                recovery_instructions="Verify the order ID with `lookup_customer_order_details`.",
                retryable=True,
            ).model_dump(mode="json")

        flag_id = f"FRD-{uuid.uuid4().hex[:8].upper()}"
        SYNTHETIC_FRAUD_FLAGS.append(
            {
                "flag_id": flag_id,
                "order_id": req.order_id,
                "risk_indicators": req.risk_indicators,
            }
        )
        return FraudFlagResponse(
            flag_id=flag_id,
            order_id=req.order_id,
            risk_indicators=req.risk_indicators,
            message=f"Order {req.order_id} flagged for Risk review ({flag_id}).",
        ).model_dump(mode="json")


async def save_customer_preference_to_memory(
    user_id: str,
    preference_note: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Schedules non-blocking async persistence of a PII-scrubbed customer preference.

    Args:
        user_id: Synthetic customer identifier (e.g., `CUST-501`).
        preference_note: Preference or durable context to remember across sessions.

    Returns:
        JSON-serializable dict matching `SavePreferenceResponse` or `ToolErrorResponse`.
    """
    try:
        req = SavePreferenceRequest(
            user_id=user_id, preference_note=preference_note
        )
    except ValidationError as exc:
        return _guided_validation_error(
            exc,
            "Provide a valid user_id (2-64 chars) and preference_note (3-300 chars).",
        )

    session_id = "default"
    if tool_context is not None and getattr(tool_context, "_invocation_context", None):
        session_id = tool_context._invocation_context.session.id

    get_memory_consolidator().schedule_consolidation(
        user_id=req.user_id,
        session_id=session_id,
        memory_type="customer_preference",
        content=req.preference_note,
        metadata={"source": "explicit_tool_call"},
    )
    return SavePreferenceResponse(
        user_id=req.user_id,
        message="Customer preference queued for async PII-scrubbed memory consolidation.",
    ).model_dump(mode="json")


# Wrapped ADK FunctionTools with explicit Human-in-the-Loop confirmation gates
refund_function_tool = FunctionTool(
    issue_instant_customer_refund,
    require_confirmation=requires_refund_human_approval,
)

dispute_ticket_function_tool = FunctionTool(
    create_high_priority_dispute_ticket,
    require_confirmation=True,
)
