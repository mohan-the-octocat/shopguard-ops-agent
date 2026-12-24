# Copyright 2026 ShopGuard Ops Agent Contributors
# Licensed under the Apache License, Version 2.0

"""Context & Memory package: persistent vector store, history compaction, and async memory."""

from app.memory.async_memory import AsyncMemoryConsolidator, get_memory_consolidator
from app.memory.compaction import (
    CompactionResult,
    SlidingWindowContextCompactor,
    build_adk_compaction_config,
    build_context_cache_config,
)
from app.memory.vector_store import PolicyVectorStore

__all__ = [
    "AsyncMemoryConsolidator",
    "CompactionResult",
    "PolicyVectorStore",
    "SlidingWindowContextCompactor",
    "build_adk_compaction_config",
    "build_context_cache_config",
    "get_memory_consolidator",
]
