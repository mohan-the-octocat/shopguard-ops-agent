# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Async background memory consolidation with PII scrubbing and SQLite persistence."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.observability.logging import get_structured_logger, log_structured_event
from app.observability.pii_redactor import redact_data, redact_text
from app.observability.tracing import traced_operation

logger = get_structured_logger("shopguard.memory")


class AsyncMemoryConsolidator:
    """Persists long-term customer preferences and session summaries asynchronously.

    Expensive memory extraction and database writes are scheduled on background
    `asyncio.Task`s so the user-facing response path is never blocked. Every
    payload is scrubbed by `PIIRedactor` prior to storage.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        default_path = Path(
            os.getenv("SHOPGUARD_MEMORY_DB_PATH", "data/shopguard_memory.db")
        )
        self.db_path = Path(db_path) if db_path is not None else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customer_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _write_memory_sync(
        self,
        *,
        user_id: str,
        session_id: str,
        memory_type: str,
        content: str,
        metadata: dict[str, Any],
    ) -> None:
        safe_content = redact_text(content)
        safe_metadata = redact_data(metadata)
        now_utc = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO customer_memories
                (user_id, session_id, memory_type, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    session_id,
                    memory_type,
                    safe_content,
                    json.dumps(safe_metadata),
                    now_utc,
                ),
            )
            conn.commit()

    async def consolidate_async(
        self,
        *,
        user_id: str,
        session_id: str,
        memory_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Runs PII-scrubbed memory consolidation off the event loop thread."""
        with traced_operation(
            "shopguard.memory.consolidate",
            {"user_id": user_id, "session_id": session_id, "memory_type": memory_type},
        ):
            await asyncio.to_thread(
                self._write_memory_sync,
                user_id=user_id,
                session_id=session_id,
                memory_type=memory_type,
                content=content,
                metadata=metadata or {},
            )
            log_structured_event(
                logger,
                event_type="ASYNC_MEMORY_CONSOLIDATED",
                message=f"Consolidated '{memory_type}' memory asynchronously.",
                payload={
                    "user_id": user_id,
                    "session_id": session_id,
                    "memory_type": memory_type,
                },
            )

    def schedule_consolidation(
        self,
        *,
        user_id: str,
        session_id: str,
        memory_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> asyncio.Task[None]:
        """Fire-and-forget background task so UI/API responses return immediately."""
        task = asyncio.create_task(
            self.consolidate_async(
                user_id=user_id,
                session_id=session_id,
                memory_type=memory_type,
                content=content,
                metadata=metadata,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def flush(self) -> None:
        """Awaits all in-flight background consolidation tasks (used in tests/shutdown)."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    def fetch_memories(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieves the most recent PII-scrubbed memories for a customer."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, memory_type, content, metadata_json, created_at
                FROM customer_memories
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "session_id": sid,
                "memory_type": mtype,
                "content": content,
                "metadata": json.loads(meta_json),
                "created_at": created_at,
            }
            for sid, mtype, content, meta_json, created_at in rows
        ]


_default_consolidator = AsyncMemoryConsolidator()


def get_memory_consolidator() -> AsyncMemoryConsolidator:
    """Returns the process-wide AsyncMemoryConsolidator."""
    return _default_consolidator
