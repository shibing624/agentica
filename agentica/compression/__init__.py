# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Compression module for managing context compression.
"""
from agentica.compression.evict import (
    prune_tool_results,
    prune_text,
    PruneResult,
    live_tool_round_start,
    carries_tool_results,
    tool_result_blocks,
    is_irreducible_prompt_too_long,
    PRUNE_TARGET_RATIO,
)
from agentica.compression.manager import (
    CompressionManager,
    parse_compact_token_limit,
    parse_compact_token_limit_setting,
    default_compact_token_limit,
    effective_compact_token_limit,
    working_context_window,
    auto_compact_threshold,
    AUTO_COMPACT_THRESHOLD_RATIO,
    LARGE_CONTEXT_WINDOW_THRESHOLD,
    DEFAULT_LARGE_CONTEXT_COMPACT_LIMIT,
    UNLIMITED_COMPACT_LIMIT,
)
from agentica.compression.new_window import (
    notes_path_for,
    start_new_context_window,
)
from agentica.compression.notes import (
    compose_transcript_digest,
    notes_are_ready,
    rollover_handover,
)
from agentica.compression.notes_author import (
    flatten_transcript_for_notes,
)
from agentica.compression.recent_context import (
    DEFAULT_KEEP_TOKENS,
    build_active_work_snapshot,
    build_recent_context,
    recent_keep_budget,
)
from agentica.compression.token_budget import (
    REMINDER_REMAINING_RATIO,
    full_window_text,
    remaining_text,
    reminder_threshold,
)
from agentica.compression.tool_result_storage import (
    maybe_persist_result,
    maybe_persist_agent_result,
    enforce_tool_batch_budget,
    can_recover_spill,
    can_agent_recover_spill,
    DEFAULT_MAX_RESULT_SIZE_CHARS,
    TOOL_BATCH_BUDGET_RATIO,
)
from agentica.compression.tool_result_classification import (
    ToolResultClass,
    classify_tool_result,
    describe_media,
)

__all__ = [
    "CompressionManager",
    "parse_compact_token_limit",
    "parse_compact_token_limit_setting",
    "default_compact_token_limit",
    "effective_compact_token_limit",
    "working_context_window",
    "auto_compact_threshold",
    "AUTO_COMPACT_THRESHOLD_RATIO",
    "LARGE_CONTEXT_WINDOW_THRESHOLD",
    "DEFAULT_LARGE_CONTEXT_COMPACT_LIMIT",
    "UNLIMITED_COMPACT_LIMIT",
    "notes_path_for",
    "start_new_context_window",
    "compose_transcript_digest",
    "notes_are_ready",
    "rollover_handover",
    "flatten_transcript_for_notes",
    "DEFAULT_KEEP_TOKENS",
    "build_active_work_snapshot",
    "build_recent_context",
    "recent_keep_budget",
    "REMINDER_REMAINING_RATIO",
    "full_window_text",
    "remaining_text",
    "reminder_threshold",
    "prune_tool_results",
    "prune_text",
    "PruneResult",
    "live_tool_round_start",
    "carries_tool_results",
    "tool_result_blocks",
    "is_irreducible_prompt_too_long",
    "PRUNE_TARGET_RATIO",
    "maybe_persist_result",
    "maybe_persist_agent_result",
    "enforce_tool_batch_budget",
    "can_recover_spill",
    "can_agent_recover_spill",
    "DEFAULT_MAX_RESULT_SIZE_CHARS",
    "TOOL_BATCH_BUDGET_RATIO",
    "ToolResultClass",
    "classify_tool_result",
    "describe_media",
]
