# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: RunConfig - Per-run configuration that overrides Agent defaults.

Separates "each run may differ" parameters from Agent construction.
Agent fields are defaults; RunConfig overrides them for a specific run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    TYPE_CHECKING,
    Type,
    Union,
)

from agentica.run.context import RunSource
from agentica.run.state import resolve_model_spec

if TYPE_CHECKING:
    from agentica.agent.hooks import RunHooks
    from agentica.model.base import Model


@dataclass
class RunConfig:
    """Per-run configuration. Overrides Agent defaults when provided.

    Packs run-level parameters that would otherwise be repeated across
    run()/run_stream()/run_sync()/run_stream_sync() signatures.

    Example:
        >>> response = await agent.run("Analyze data", config=RunConfig(
        ...     run_timeout=30,
        ...     response_model=AnalysisReport,
        ...     enabled_tools=["web_search", "read_file"],
        ... ))
    """
    response_model: Optional[Type[Any]] = None
    use_structured_outputs: Optional[bool] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    run_timeout: Optional[float] = None
    first_token_timeout: Optional[float] = None
    # Max seconds between consecutive streaming tokens before cancelling.
    # Detects "silent hang" (connection alive but no data flowing).
    # Mirrors CC's stream idle watchdog in claude.ts.
    idle_timeout: Optional[float] = None
    save_response_to_file: Optional[str] = None
    stream_intermediate_steps: bool = False
    hooks: Optional[RunHooks] = None
    # Query-level whitelist: None = keep agent defaults, list = only these tools/skills
    enabled_tools: Optional[List[str]] = None
    enabled_skills: Optional[List[str]] = None
    # Cost budget: stop the run when total cost exceeds this amount (USD).
    # None = no limit. Works with CostTracker (always active).
    max_cost_usd: Optional[float] = None
    # Maximum agentic loop turns for this run. None = inherit Agent default.
    max_turns: Optional[int] = None
    # Runner-level API call attempts per model for this run. None keeps the
    # Agent default. 1 means no same-model retry; fallback can still switch
    # models immediately when configured.
    max_api_retry: Optional[int] = None
    # Explicit provenance for this run. Product entry points should set this.
    source: RunSource = RunSource.sdk
    # The concrete client the turn came in through when ``source`` is too
    # coarse to tell (a gateway turn may come from the web page or an IM
    # channel such as "wechat"). Recorded as the session's latest entry point;
    # None means ``source`` itself.
    channel: Optional[str] = None
    # The message was written by software, not a person (another agent
    # session, a background job's report). Recorded on the user turn so
    # human-facing transcripts can leave it out.
    automated_input: bool = False
    # Extra fields recorded on this turn's ``user`` entry in the session log,
    # for a structured provenance a transcript reader can act on (e.g. the
    # scheduled job a turn was delivered by). Not sent to the model.
    input_meta: Optional[Dict[str, Any]] = None
    # Dispatch identity for this turn (``agentica.ticket``). None means "inherit
    # whatever this context already has, else mint one" — a subagent or a
    # child process picks up its parent's value without naming it. Set it
    # explicitly only when a caller knows which dispatch this turn belongs to
    # and the ambient value would be wrong (a cron job delivering into a
    # session, a worker re-used across dispatches). Never affects behaviour.
    ticket_id: Optional[str] = None
    # Fallback model chain (cross-provider). Triggered per-call by:
    #   - finish_reason == "content_filter" (provider-side content moderation)
    #   - fallback-only API errors (connection / 502 / 503 / bad gateway)
    #   - retryable API errors that exhausted local backoff (timeout / 429)
    # Each call starts from the primary agent.model; fallbacks are tried in order.
    # Primary model is always retried on the next call (per-call switch, not per-run).
    # Use cross-provider models — same provider often shares the moderation layer.
    fallback_models: List["Model"] = field(default_factory=list)
    # Break recovery: when the agentic loop is aborted by a safety check
    # (death spiral / max turns / cost budget) the assistant content may be empty
    # or partial. If True AND `fallback_models` is non-empty, the Runner does one
    # final tool-free inference with the fallback chain, replaying the full
    # history (including the failed tool calls — so the model sees what went
    # wrong), and uses that as the answer. The run still reports break_reason;
    # `RunResponse.fallback_used` flips True and `RunResponse.model` reflects the
    # fallback that answered. Only loop-breaks trigger this — a raised exception
    # is left to the caller. Defaults to False (opt-in, no behavior change).
    fallback_on_break: bool = False
    # Invoked once on the event loop as soon as this run's ``user`` entry is
    # written to ``SessionLog``. Used by gateway background report delivery to
    # mark a job delivered right after the report lands on disk without polling
    # the transcript or waiting for the full model turn.
    on_user_logged: Optional[Callable[[], None]] = None


@dataclass
class RunMetadata:
    """Product-surface provenance and dispatch metadata for a single run.

    Keeps Gateway/CLI/IM/Cron plumbing out of the general-purpose ``RunOptions``
    surface so SDK users see only clean execution controls.
    """

    source: RunSource = RunSource.sdk
    channel: Optional[str] = None
    automated_input: bool = False
    input_meta: Optional[Dict[str, Any]] = None
    ticket_id: Optional[str] = None
    on_user_logged: Optional[Callable[[], None]] = None


@dataclass
class RunOptions:
    """Compact per-run execution overrides for SDK v2 (<=10 focused fields).

    Converts cleanly into ``RunConfig`` via ``to_run_config()`` so existing
    Runner internals work seamlessly during the v1 -> v2 transition.
    """

    max_turns: Optional[int] = None
    max_cost_usd: Optional[float] = None
    timeout: Optional[float] = None
    first_token_timeout: Optional[float] = None
    idle_timeout: Optional[float] = None
    output_type: Optional[Type[Any]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    enabled_tools: Optional[List[str]] = None
    fallback_models: List[Union["Model", str]] = field(default_factory=list)
    metadata: Optional[RunMetadata] = None

    def to_run_config(self) -> RunConfig:
        """Convert ``RunOptions`` into a legacy ``RunConfig``."""
        meta = self.metadata
        resolved_fallbacks: List[Any] = [
            resolve_model_spec(m) for m in (self.fallback_models or [])
        ]
        return RunConfig(
            response_model=self.output_type,
            use_structured_outputs=True if self.output_type is not None else None,
            tool_choice=self.tool_choice,
            run_timeout=self.timeout,
            first_token_timeout=self.first_token_timeout,
            idle_timeout=self.idle_timeout,
            enabled_tools=list(self.enabled_tools) if self.enabled_tools is not None else None,
            max_cost_usd=self.max_cost_usd,
            max_turns=self.max_turns,
            fallback_models=resolved_fallbacks,
            source=meta.source if meta is not None else RunSource.sdk,
            channel=meta.channel if meta is not None else None,
            automated_input=meta.automated_input if meta is not None else False,
            input_meta=dict(meta.input_meta) if (meta is not None and meta.input_meta is not None) else None,
            ticket_id=meta.ticket_id if meta is not None else None,
            on_user_logged=meta.on_user_logged if meta is not None else None,
        )


__all__ = [
    "RunConfig",
    "RunMetadata",
    "RunOptions",
]
