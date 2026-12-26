# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Centralized state for the agentic tool loop.

Replaces scattered per-run counters (_loop_turn_count, _max_tokens_recovery_count,
_reactive_compact_done, _consecutive_all_error_turns) that were stored as mutable
attributes on the Model instance.

Created fresh at the start of each agentic loop in Runner._run_impl().
"""
import sys
from dataclasses import dataclass, field
from typing import Optional, Set


@dataclass
class LoopState:
    """Centralized state for one agentic loop invocation.

    All counters are per-loop (not per-run). A fresh LoopState is created
    each time Runner._run_impl() enters its agentic loop.
    """

    # Turn tracking. None = no limit (main agent default).
    # Subagents set max_turns=100 as a safety net.
    turn_count: int = 0
    max_turns: Optional[int] = None
    # Wall-clock run timeout (seconds) from RunConfig, used to inject a
    # one-shot graceful wrap-up notice before hard cancellation.
    run_timeout: Optional[float] = None
    run_start_monotonic: float = 0.0
    wrapup_nudged: bool = False

    # Max-tokens recovery (finish_reason == "length")
    max_tokens_recovery_count: int = 0
    max_tokens_recovery_limit: int = 3
    # The loop ended on a reply that was still cut off at max_tokens, with no
    # recovery attempt left.
    output_truncated: bool = False

    # Empty-response recovery: the provider answered 200 with no text, no
    # reasoning and no tool call. Counts consecutive empties; any non-empty
    # reply resets it, so a long run survives isolated hiccups.
    empty_response_retry_count: int = 0
    empty_response_retry_limit: int = 3
    # Exponential backoff base delay (seconds) between consecutive empty-reply
    # retries, so transient upstream hiccups clear before the next attempt.
    empty_response_retry_base_delay: float = 1.5
    # The loop ended on an empty reply after every retry came back empty too.
    empty_response: bool = False
    # The reply that ended the run carried reasoning but no text and no tool
    # call: the turn spent itself thinking and stopped without an answer.
    # Shares the empty-response retry budget (same failure, same escalation),
    # and only changes what the give-up message tells the user.
    silent_reply: bool = False

    # API call attempts per model in Runner-level retry/fallback handling.
    # 1 means no same-model retry; fallback can still switch models immediately.
    # The streaming consume site uses the same budget for mid-stream drops.
    max_api_retry: int = 1

    # Death spiral detection
    consecutive_all_error_turns: int = 0
    death_spiral_threshold: int = 5

    # Reactive compact (one-shot per loop invocation)
    reactive_compact_done: bool = False

    # A provider-native checkpoint is not portable across fallback providers.
    # Compact the transcript locally at most once before switching providers.
    portable_fallback_compacted: bool = False

    # Set when a compression stage *removed* messages from the in-flight list.
    # That invalidates the `num_input_messages` prefix boundary the runner uses
    # to slice out "this turn's new messages", so persistence must switch to
    # storing the whole surviving list instead. Content-only compaction (tool
    # result truncation, tool-result eviction) leaves the boundary intact and does not
    # set this.
    context_collapsed: bool = False
    # Identity of the messages that were already in the in-flight list when
    # the turn started, i.e. not this turn's output. Once the context has
    # collapsed, the flat archive keeps only what is not in this set. A stage
    # that rebuilds surviving messages as new objects must add them here, or
    # they are archived a second time.
    input_message_ids: Set[int] = field(default_factory=set)

    # Tool-history sanitize (one-shot per loop invocation)
    tool_history_sanitized_done: bool = False

    # Cross-provider fallback bookkeeping for the most recent successful LLM call.
    # Set by Runner._call_with_retry; consumed by Runner._run_impl to keep
    # RunResponse.model truthful when a fallback (not the primary) actually
    # answered. Resets on every call -- this is per-call state, not per-run.
    last_used_model_id: Optional[str] = None
    # Index of the model in [primary, *fallbacks] that produced last response.
    # 0 = primary, 1+ = fallback index. -1 means no successful call yet.
    last_used_model_idx: int = -1

    # Retryable error patterns. Match against ``str(exc).lower()``.
    # These errors are worth retrying on the same model when max_api_retry > 1.
    # Keep the list conservative: hard outages such as connection failures,
    # service unavailable, internal server error and bad gateway should switch
    # to fallback immediately instead of burning time on same-model retries.
    RETRYABLE_SUBSTRINGS: tuple = field(
        default=(
            "rate_limit", "rate limit", "429",
            "504", "gateway timeout",
            "timeout", "overloaded",
            "remote disconnected", "remotedisconnected",
            "incomplete chunked read", "chunked encoding", "premature",
        ),
        repr=False,
    )
    # Fallback-only errors: do not retry the same model; try the next fallback
    # model immediately when a fallback chain is configured.
    FALLBACK_ONLY_SUBSTRINGS: tuple = field(
        default=(
            "connection",
            "502", "503",
            "internal server error", "bad gateway", "service unavailable",
            "temporarily unavailable",
        ),
        repr=False,
    )
    PROMPT_TOO_LONG_HINTS: tuple = field(
        default=(
            "prompt_too_long", "context_length_exceeded",
            "maximum context", "too many tokens", "413",
            "exceeds the context", "exceeds the maximum number of tokens",
        ),
        repr=False,
    )
    # Structured error codes for the same condition. The OpenAI SDK raises a
    # stream ``error`` event as ``APIError(message, body=error)``: ``str(exc)``
    # is only the human message ("Your input exceeds the context window of
    # this model..."), while the code sits on ``exc.code``. Production lost
    # 3.5 hours to that gap — the overflow never reached reactive compact.
    PROMPT_TOO_LONG_CODES: tuple = field(
        default=("context_length_exceeded",),
        repr=False,
    )

    def is_prompt_too_long(self, exc: BaseException) -> bool:
        """Provider says the request is larger than the context window."""
        # Read from sys.modules: an APIError can only exist if the SDK that
        # raises it is already loaded, and an Anthropic-only process must not
        # pay for importing it here.
        openai = sys.modules.get("openai")
        if openai is not None and isinstance(exc, openai.APIError):
            if exc.code in self.PROMPT_TOO_LONG_CODES:
                return True
        err = str(exc).lower()
        return any(h in err for h in self.PROMPT_TOO_LONG_HINTS)
    # Provider-side content moderation. Detected as either:
    #   - normal-return finish_reason (OpenAI / Azure / OpenAI-compat providers)
    #   - exception text from providers that raise instead of returning a flag
    # When hit, skip same-model retry and switch to the next fallback candidate.
    CONTENT_FILTER_FINISH_REASONS: tuple = field(
        default=("content_filter", "content-filter", "content_filtered"),
        repr=False,
    )
    CONTENT_FILTER_HINTS: tuple = field(
        default=(
            "content_filter", "content filter", "content-filter",
            "content_policy", "content policy", "responsibleaipolicyviolation",
        ),
        repr=False,
    )
    # Cross-provider tool-call/tool-result format mismatch, typically hit when
    # a session's history was recorded under a different model provider (e.g.
    # Claude) and is then resumed on an OpenAI-compatible provider (e.g.
    # DeepSeek) that rejects the resulting 'tool' role messages. Recovered by
    # stripping tool_calls/tool messages from history and retrying once (see
    # Runner._sanitize_tool_history_after_error).
    TOOL_HISTORY_HINTS: tuple = field(
        default=(
            "must be a response to a preceding message",
            "tool_call_ids found in tool_calls",
            "unexpected tool_use_id",
            # Anthropic: an assistant tool_use whose tool_result is missing.
            # Recovered by the tool-history sanitize path, NOT by a blind
            # re-send: this is a deterministic transcript-shape rejection, so
            # retrying the same array 400s identically.
            "ids were found without",
            "must have a corresponding `tool_result`",
            # OpenAI chat completions / Responses wording for the same shape.
            "must be followed by tool messages responding",
            "no tool output found for function call",
        ),
        repr=False,
    )
