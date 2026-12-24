# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""PII redaction pipeline with Google Cloud DLP and deterministic local fallback."""

from __future__ import annotations

import os
import re
from typing import Any

# Compiled patterns for deterministic, zero-latency local PII scrubbing.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "[REDACTED_SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "[REDACTED_CARD]",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
    ),
    (
        "[REDACTED_SECRET]",
        re.compile(
            r"(?i)\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b"
        ),
    ),
]

_SENSITIVE_KEYS = frozenset(
    {
        "email",
        "customer_email",
        "phone",
        "phone_number",
        "ssn",
        "credit_card",
        "card_number",
        "api_key",
        "password",
        "db_pass",
        "secret",
        "token",
        "authorization",
    }
)


class PIIRedactor:
    """Actively scrubs PII and secrets before logging or memory persistence.

    Supports Google Cloud DLP (`google-cloud-dlp`) when `ENABLE_CLOUD_DLP=true`
    and `GOOGLE_CLOUD_PROJECT` is configured, with an always-on local regex
    scrubber as defense-in-depth and offline fallback.
    """

    def __init__(
        self,
        project_id: str | None = None,
        enable_cloud_dlp: bool | None = None,
    ) -> None:
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", "")
        if enable_cloud_dlp is None:
            enable_cloud_dlp = (
                os.getenv("ENABLE_CLOUD_DLP", "false").lower() == "true"
            )
        self.enable_cloud_dlp = enable_cloud_dlp and bool(self.project_id)
        self._dlp_client: Any | None = None

    def _get_dlp_client(self) -> Any | None:
        if not self.enable_cloud_dlp:
            return None
        if self._dlp_client is None:
            try:
                from google.cloud import dlp_v2

                self._dlp_client = dlp_v2.DlpServiceClient()
            except Exception:
                self.enable_cloud_dlp = False
                return None
        return self._dlp_client

    def _redact_with_cloud_dlp(self, text: str) -> str:
        client = self._get_dlp_client()
        if client is None:
            return text
        try:
            parent = f"projects/{self.project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "US_SOCIAL_SECURITY_NUMBER"},
                    {"name": "STREET_ADDRESS"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "inspect_config": inspect_config,
                    "deidentify_config": deidentify_config,
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception:
            # Always degrade gracefully to deterministic local redaction.
            return text

    def redact_text(self, text: str) -> str:
        """Scrubs PII and secrets from a text string."""
        if not text:
            return text
        scrubbed = self._redact_with_cloud_dlp(text)
        for replacement, pattern in _PII_PATTERNS:
            scrubbed = pattern.sub(replacement, scrubbed)
        return scrubbed

    def redact_data(self, data: Any) -> Any:
        """Recursively scrubs PII from strings, dicts, lists, and tuples."""
        if isinstance(data, str):
            return self.redact_text(data)
        if isinstance(data, dict):
            redacted: dict[str, Any] = {}
            for key, value in data.items():
                if str(key).lower() in _SENSITIVE_KEYS:
                    redacted[key] = "[REDACTED_FIELD]"
                else:
                    redacted[key] = self.redact_data(value)
            return redacted
        if isinstance(data, list):
            return [self.redact_data(item) for item in data]
        if isinstance(data, tuple):
            return tuple(self.redact_data(item) for item in data)
        return data

    def contains_pii(self, text: str) -> bool:
        """Returns True if any known PII pattern is detected in text."""
        if not text:
            return False
        return any(pattern.search(text) for _, pattern in _PII_PATTERNS)


_default_redactor = PIIRedactor()


def redact_text(text: str) -> str:
    """Module-level convenience wrapper for redacting text."""
    return _default_redactor.redact_text(text)


def redact_data(data: Any) -> Any:
    """Module-level convenience wrapper for redacting structured payloads."""
    return _default_redactor.redact_data(data)
