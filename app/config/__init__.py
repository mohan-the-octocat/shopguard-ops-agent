# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Configuration package: strategic model routing and Secret Manager integration."""

from app.config.model_router import ModelTier, get_model_for_task, resolve_model_name
from app.config.secrets import SecretAccessError, SecretManagerProvider, get_secret

__all__ = [
    "ModelTier",
    "SecretAccessError",
    "SecretManagerProvider",
    "get_model_for_task",
    "get_secret",
    "resolve_model_name",
]
