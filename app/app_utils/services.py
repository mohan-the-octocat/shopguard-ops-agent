# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Process-wide ADK session/artifact services with persistent SQLite & Cloud SQL support."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from urllib.parse import quote

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.cli.utils.service_factory import create_session_service_from_options

from app.config.secrets import get_secret

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"

_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


@functools.cache
def get_session_service():
    """Returns a persistent DatabaseSessionService (Cloud SQL in prod, SQLite locally)."""
    db_user = os.environ.get("DB_USER", "postgres")
    db_name = os.environ.get("DB_NAME", "postgres")
    db_pass = get_secret("shopguard-ops-agent-db-password", env_var="DB_PASS")
    instance_connection_name = os.environ.get("INSTANCE_CONNECTION_NAME")

    if instance_connection_name and db_pass:
        encoded_user = quote(db_user, safe="")
        encoded_pass = quote(db_pass, safe="")
        encoded_instance = instance_connection_name.replace(":", "%3A")
        session_service_uri = (
            f"postgresql+asyncpg://{encoded_user}:{encoded_pass}@"
            f"/{db_name}?host=/cloudsql/{encoded_instance}"
        )
        return create_session_service_from_options(
            base_dir=_AGENT_DIR, session_service_uri=session_service_uri
        )

    # Local persistent SQLite session storage (falls back to in-memory if requested)
    if os.environ.get("SHOPGUARD_USE_IN_MEMORY_SESSIONS", "false").lower() == "true":
        from google.adk.sessions.in_memory_session_service import InMemorySessionService

        return InMemorySessionService()

    sqlite_path = Path(
        os.environ.get("SHOPGUARD_SESSION_DB_PATH", "data/shopguard_sessions.db")
    ).resolve()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return create_session_service_from_options(
        base_dir=_AGENT_DIR,
        session_service_uri=f"sqlite+aiosqlite:///{sqlite_path}",
    )


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())
