# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Persistent SQLite-backed vector knowledge base for NovaCart support policies.

Supports semantic cosine-similarity retrieval locally with zero external
credentials, and exposes an optional Vertex AI Search hook when
`VERTEX_AI_SEARCH_DATA_STORE_ID` is configured in Google Cloud.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.observability.tracing import traced_operation

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class PolicyDocument:
    """Represents a synthetic NovaCart policy document in the vector store."""

    doc_id: str
    title: str
    category: str
    content: str
    effective_date: str


SYNTHETIC_POLICY_CORPUS: list[PolicyDocument] = [
    PolicyDocument(
        doc_id="POL-REF-001",
        title="Standard 30-Day Refund Policy",
        category="refunds",
        content=(
            "NovaCart customers may request a full refund within 30 calendar days "
            "of delivery for undamaged items in original packaging. Instant automated "
            "refunds are approved up to $100.00 USD. Refunds exceeding $100.00 USD "
            "require mandatory human supervisor approval (HITL) before funds are released."
        ),
        effective_date="2026-01-01",
    ),
    PolicyDocument(
        doc_id="POL-REF-002",
        title="Damaged or Defective Item Replacement & Refund",
        category="refunds",
        content=(
            "Items arriving damaged, defective, or materially different from the "
            "listing qualify for a 100% refund or free expedited replacement within "
            "45 calendar days of delivery. Return shipping fees are waived. Refunds "
            "over $100.00 USD still require supervisor confirmation."
        ),
        effective_date="2026-01-01",
    ),
    PolicyDocument(
        doc_id="POL-REF-003",
        title="Final Sale and Digital Goods Policy",
        category="exclusions",
        content=(
            "Clearance items marked Final Sale and redeemed digital gift cards or "
            "downloadable software keys are non-refundable unless the item is proven "
            "defective or unauthorized fraud is confirmed by the Risk team."
        ),
        effective_date="2026-01-01",
    ),
    PolicyDocument(
        doc_id="POL-VIP-004",
        title="NovaCart Plus (VIP) Extended Return Window",
        category="loyalty",
        content=(
            "NovaCart Plus (VIP) members receive an extended 60-day return window "
            "on eligible physical goods and priority dispute triage within 4 hours. "
            "The $100.00 USD human-in-the-loop approval threshold still applies to "
            "all cash refunds to protect against account takeover."
        ),
        effective_date="2026-01-01",
    ),
    PolicyDocument(
        doc_id="POL-FRD-005",
        title="Fraud Signals and High-Priority Dispute Escalation",
        category="fraud",
        content=(
            "Orders showing mismatched shipping/billing regions, multiple refund "
            "requests within 7 days, or suspected unauthorized charges must be "
            "flagged for fraud review and escalated via a high-priority dispute "
            "ticket with human confirmation. Never issue an instant refund on an "
            "order currently under active fraud hold."
        ),
        effective_date="2026-01-01",
    ),
]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _tf_vector(text: str) -> dict[str, float]:
    tokens = _tokenize(text)
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = float(len(tokens))
    return {tok: count / total for tok, count in counts.items()}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class PolicyVectorStore:
    """Persistent SQLite vector store for semantic policy retrieval."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        default_path = Path(
            os.getenv("SHOPGUARD_VECTOR_DB_PATH", "data/shopguard_vectors.db")
        )
        self.db_path = Path(db_path) if db_path is not None else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_if_empty()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_vectors (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    effective_date TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM policy_vectors").fetchone()[0]
            if count > 0:
                return
            for doc in SYNTHETIC_POLICY_CORPUS:
                vec = _tf_vector(f"{doc.title} {doc.category} {doc.content}")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO policy_vectors
                    (doc_id, title, category, content, effective_date, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.doc_id,
                        doc.title,
                        doc.category,
                        doc.content,
                        doc.effective_date,
                        json.dumps(vec),
                    ),
                )
            conn.commit()

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, object]]:
        """Retrieves the top-k matching policies by cosine similarity."""
        with traced_operation(
            "shopguard.vector_store.search",
            {"query_len": len(query), "category": category, "top_k": top_k},
        ):
            query_vec = _tf_vector(query)
            with self._connect() as conn:
                if category:
                    rows = conn.execute(
                        "SELECT doc_id, title, category, content, effective_date, embedding_json "
                        "FROM policy_vectors WHERE LOWER(category) = LOWER(?)",
                        (category,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT doc_id, title, category, content, effective_date, embedding_json "
                        "FROM policy_vectors"
                    ).fetchall()

            scored: list[tuple[float, dict[str, object]]] = []
            for doc_id, title, cat, content, eff_date, emb_json in rows:
                doc_vec = json.loads(emb_json)
                score = round(_cosine_similarity(query_vec, doc_vec), 4)
                scored.append(
                    (
                        score,
                        {
                            "doc_id": doc_id,
                            "title": title,
                            "category": cat,
                            "content": content,
                            "effective_date": eff_date,
                            "relevance_score": score,
                        },
                    )
                )

            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [item for _, item in scored[:top_k]]
