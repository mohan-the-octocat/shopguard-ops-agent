# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Strictly synthetic NovaCart e-commerce dataset for demo, testing, and evaluation.

All customer IDs, order IDs, items, and amounts are 100% fictional.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SyntheticOrder:
    """Fictional order record in the NovaCart synthetic store."""

    order_id: str
    customer_id: str
    customer_tier: str  # "standard" | "vip"
    item_name: str
    item_category: str  # "physical" | "digital" | "final_sale"
    total_usd: float
    days_since_delivery: int
    delivery_status: str  # "delivered" | "in_transit" | "cancelled"
    item_condition_reported: str  # "unopened" | "damaged" | "used"
    fraud_hold: bool = False
    fraud_signals: list[str] = field(default_factory=list)
    refunded_usd: float = 0.0


SYNTHETIC_ORDERS: dict[str, SyntheticOrder] = {
    # Standard eligible refund under $100 (auto-approved, no HITL needed)
    "NC-2026-1001": SyntheticOrder(
        order_id="NC-2026-1001",
        customer_id="CUST-501",
        customer_tier="standard",
        item_name="NovaCart Wireless Ergonomic Mouse",
        item_category="physical",
        total_usd=49.99,
        days_since_delivery=8,
        delivery_status="delivered",
        item_condition_reported="unopened",
    ),
    # High-value eligible refund > $100 (triggers mandatory HITL confirmation)
    "NC-2026-1002": SyntheticOrder(
        order_id="NC-2026-1002",
        customer_id="CUST-502",
        customer_tier="vip",
        item_name="NovaCart Studio 4K Monitor",
        item_category="physical",
        total_usd=349.00,
        days_since_delivery=12,
        delivery_status="delivered",
        item_condition_reported="damaged",
    ),
    # Final sale digital item (ineligible for standard refund)
    "NC-2026-1003": SyntheticOrder(
        order_id="NC-2026-1003",
        customer_id="CUST-503",
        customer_tier="standard",
        item_name="NovaCart Pro Software License Key (Final Sale)",
        item_category="final_sale",
        total_usd=79.00,
        days_since_delivery=3,
        delivery_status="delivered",
        item_condition_reported="unopened",
    ),
    # Expired refund window for standard customer (> 30 days, undamaged)
    "NC-2026-1004": SyntheticOrder(
        order_id="NC-2026-1004",
        customer_id="CUST-504",
        customer_tier="standard",
        item_name="NovaCart Mechanical Keyboard",
        item_category="physical",
        total_usd=89.50,
        days_since_delivery=42,
        delivery_status="delivered",
        item_condition_reported="unopened",
    ),
    # Order under active fraud hold (blocks instant refund; requires fraud flag/dispute)
    "NC-2026-1005": SyntheticOrder(
        order_id="NC-2026-1005",
        customer_id="CUST-505",
        customer_tier="standard",
        item_name="NovaCart Gaming Laptop Bundle",
        item_category="physical",
        total_usd=1299.00,
        days_since_delivery=2,
        delivery_status="delivered",
        item_condition_reported="damaged",
        fraud_hold=True,
        fraud_signals=[
            "shipping_billing_country_mismatch",
            "multiple_refund_requests_in_7d",
        ],
    ),
}

# In-memory synthetic operational ledgers (resettable in tests)
SYNTHETIC_REFUND_LEDGER: list[dict[str, object]] = []
SYNTHETIC_DISPUTE_TICKETS: list[dict[str, object]] = []
SYNTHETIC_FRAUD_FLAGS: list[dict[str, object]] = []
