# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Secure secret management backed by Google Cloud Secret Manager."""

from __future__ import annotations

import os
from typing import Any

from app.observability.logging import get_structured_logger, log_structured_event

logger = get_structured_logger("shopguard.secrets")


class SecretAccessError(RuntimeError):
    """Raised when a required secret cannot be loaded from Secret Manager or env."""


class SecretManagerProvider:
    """Fetches secrets from Google Cloud Secret Manager with local env fallback.

    No API keys or credentials are ever hardcoded in source code. In production
    (Cloud Run / Vertex AI), secrets are mounted via Terraform `secret_key_ref`
    or fetched on demand via `google-cloud-secret-manager`.
    """

    def __init__(self, project_id: str | None = None) -> None:
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", "")
        self._client: Any | None = None
        self._cache: dict[tuple[str, str], str] = {}

    def _get_client(self) -> Any | None:
        if not self.project_id:
            return None
        if self._client is None:
            try:
                from google.cloud import secretmanager

                self._client = secretmanager.SecretManagerServiceClient()
            except Exception:
                return None
        return self._client

    def get_secret(
        self,
        secret_id: str,
        *,
        env_var: str | None = None,
        version: str = "latest",
        required: bool = False,
    ) -> str | None:
        """Retrieves a secret from env (injected by Cloud Run) or Secret Manager.

        Args:
            secret_id: Secret name in Google Cloud Secret Manager.
            env_var: Optional environment variable name checked first (populated
                by Cloud Run `secret_key_ref` or local `.env`).
            version: Secret version identifier (default: ``latest``).
            required: If True, raises ``SecretAccessError`` when unavailable.
        """
        cache_key = (secret_id, version)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if env_var:
            env_value = os.getenv(env_var)
            if env_value:
                self._cache[cache_key] = env_value
                log_structured_event(
                    logger,
                    event_type="SECRET_LOADED",
                    message=f"Loaded secret '{secret_id}' from runtime environment binding.",
                    payload={"secret_id": secret_id, "source": "env_binding"},
                )
                return env_value

        client = self._get_client()
        if client is not None:
            try:
                name = (
                    f"projects/{self.project_id}/secrets/{secret_id}"
                    f"/versions/{version}"
                )
                response = client.access_secret_version(request={"name": name})
                secret_value = response.payload.data.decode("utf-8")
                self._cache[cache_key] = secret_value
                log_structured_event(
                    logger,
                    event_type="SECRET_LOADED",
                    message=f"Loaded secret '{secret_id}' from Google Cloud Secret Manager.",
                    payload={
                        "secret_id": secret_id,
                        "source": "gcp_secret_manager",
                        "version": version,
                    },
                )
                return secret_value
            except Exception as exc:
                log_structured_event(
                    logger,
                    event_type="SECRET_FETCH_FAILED",
                    message=f"Secret Manager lookup failed for '{secret_id}': {type(exc).__name__}",
                    payload={"secret_id": secret_id, "error_type": type(exc).__name__},
                )

        if required:
            raise SecretAccessError(
                f"Required secret '{secret_id}' is not available via env '{env_var}' "
                "or Google Cloud Secret Manager."
            )
        return None


_default_provider = SecretManagerProvider()


def get_secret(
    secret_id: str,
    *,
    env_var: str | None = None,
    version: str = "latest",
    required: bool = False,
) -> str | None:
    """Convenience accessor using the default SecretManagerProvider."""
    return _default_provider.get_secret(
        secret_id, env_var=env_var, version=version, required=required
    )
