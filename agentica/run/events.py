# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Internal RunEvent surface (Phase 3 of arch_v5.md).

The legacy `RunEvent` enum in `run_response.py` was streaming-content-centric
(RunStarted / RunResponse / ToolCallStarted ...). Phase 3 introduces a *flat,
typed* event record that hooks, tracing exporters and the gateway can all
consume without re-parsing free-text content.

`RunEventType` is the flat lifecycle surface the Runner emits explicitly.
Legacy streaming events remain in `RunEvent`; values are added here only with
a real Runner emission site.

This module is intentionally dependency-free so it can be imported by any
layer (Runner / Workspace / Gateway / tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
from time import time
from typing import Any, Dict, Literal, Optional, Union

_logger = logging.getLogger(__name__)


class RunEventType(str, Enum):
    """Canonical, dot-namespaced event types emitted by the Runner.

    Legacy `RunEvent.*` values from run_response.py remain valid for the
    streaming-content path; this enum is for the *internal* lifecycle bus
    consumed by hooks, langfuse exporter, learning_report and gateway.

    Scope discipline (YAGNI): every value listed here MUST have a real
    `_emit_event` call somewhere in the codebase. Adding a new value without
    wiring its emission turns this enum into a stale interface promise that
    external hook consumers will start depending on. Add the emit site first,
    then add the enum value in the same change.
    """

    # Run lifecycle (Phase 3 — wired in Runner._run_impl)
    run_started = "run.started"
    run_completed = "run.completed"
    run_failed = "run.failed"
    run_cancelled = "run.cancelled"

    # Tool lifecycle (wired at the shared streaming/non-streaming executor).
    tool_started = "tool.started"
    tool_completed = "tool.completed"

    # Standing goal loop (emitted from agentica.agent.goals.GoalManager via
    # an optional event_callback wired by the CLI / SDK consumer).
    goal_set = "goal.set"
    goal_continuing = "goal.continuing"
    goal_completed = "goal.completed"
    goal_paused = "goal.paused"


@dataclass
class RunEventRecord:
    """A single event emitted from a Runner execution.

    Hooks receive `RunEventRecord` instances via `agent._event_callback`
    (see `Runner._emit_event`). Existing dict-based callback consumers
    continue to work because `to_dict()` produces the same flat shape.
    """

    run_id: str
    event_type: RunEventType
    timestamp: float = field(default_factory=time)
    agent_id: Optional[str] = None
    parent_run_id: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.event_type.value,
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "parent_run_id": self.parent_run_id,
            "timestamp": self.timestamp,
            **self.payload,
        }


# ============================================================================
# Unified v2 discriminated-union Event hierarchy (SDK v2 Phase 1A)
# ============================================================================


@dataclass(frozen=True)
class RunStartedEvent:
    """Emitted when an agent run begins."""

    run_id: str = ""
    agent_id: Optional[str] = None
    session_id: Optional[str] = None
    timestamp: float = field(default_factory=time)
    type: Literal["run.started"] = "run.started"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class TextDeltaEvent:
    """Incremental assistant text token/chunk."""

    delta: str = ""
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["text.delta"] = "text.delta"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "delta": self.delta,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ReasoningDeltaEvent:
    """Incremental model reasoning/thinking delta."""

    delta: str = ""
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["reasoning.delta"] = "reasoning.delta"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "delta": self.delta,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ToolCallStartEvent:
    """Emitted when a tool invocation starts."""

    call_id: Optional[str] = None
    name: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["tool.start"] = "tool.start"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "call_id": self.call_id,
            "name": self.name,
            "args": dict(self.args),
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ToolCallEndEvent:
    """Emitted when a tool invocation completes (success or error)."""

    call_id: Optional[str] = None
    name: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Any] = None
    is_error: bool = False
    elapsed_s: float = 0.0
    exit_code: Optional[int] = None
    display_meta: Optional[Dict[str, Any]] = None
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["tool.end"] = "tool.end"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "call_id": self.call_id,
            "name": self.name,
            "args": dict(self.args),
            "result": self.result,
            "is_error": self.is_error,
            "elapsed_s": self.elapsed_s,
            "exit_code": self.exit_code,
            "display_meta": self.display_meta,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class CompactionStartEvent:
    """Emitted when context compaction starts."""

    reason: str = ""
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["compaction.start"] = "compaction.start"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "reason": self.reason,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class CompactionEndEvent:
    """Emitted when context compaction finishes."""

    summary: str = ""
    tokens_before: Optional[int] = None
    tokens_after: Optional[int] = None
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["compaction.end"] = "compaction.end"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "summary": self.summary,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class ApprovalRequestedEvent:
    """Emitted when a tool call requires external approval."""

    call_id: Optional[str] = None
    tool_name: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["approval.requested"] = "approval.requested"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "args": dict(self.args),
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class SteerInjectedEvent:
    """Emitted when mid-run steering guidance is injected."""

    text: str = ""
    automated: bool = False
    source: Optional[str] = None
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["steer.injected"] = "steer.injected"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "text": self.text,
            "automated": self.automated,
            "source": self.source,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class SubagentEvent:
    """Emitted for subagent lifecycle and progress updates."""

    subagent_run_id: str = ""
    kind: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["subagent.event"] = "subagent.event"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "subagent_run_id": self.subagent_run_id,
            "kind": self.kind,
            "payload": dict(self.payload),
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class GoalEvent:
    """Emitted for standing-goal lifecycle transitions."""

    kind: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["goal.event"] = "goal.event"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "kind": self.kind,
            "payload": dict(self.payload),
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class RetryEvent:
    """Emitted when an LLM call retries or recovers via a fallback model."""

    attempt: int = 1
    reason: str = ""
    fallback_model: Optional[str] = None
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["retry"] = "retry"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "attempt": self.attempt,
            "reason": self.reason,
            "fallback_model": self.fallback_model,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class RunFailedEvent:
    """Terminal event emitted when a run fails with an error."""

    error: str = ""
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["run.failed"] = "run.failed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "error": self.error,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class RunCancelledEvent:
    """Terminal event emitted when a run is cancelled."""

    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["run.cancelled"] = "run.cancelled"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class RunFinishedEvent:
    """Terminal event emitted when a run finishes (normally or via loop break)."""

    result: Optional[Any] = None
    break_reason: Optional[str] = None
    run_id: str = ""
    timestamp: float = field(default_factory=time)
    type: Literal["run.finished"] = "run.finished"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "result": self.result,
            "break_reason": self.break_reason,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
        }


Event = Union[
    RunStartedEvent,
    TextDeltaEvent,
    ReasoningDeltaEvent,
    ToolCallStartEvent,
    ToolCallEndEvent,
    CompactionStartEvent,
    CompactionEndEvent,
    ApprovalRequestedEvent,
    SteerInjectedEvent,
    SubagentEvent,
    GoalEvent,
    RetryEvent,
    RunFailedEvent,
    RunCancelledEvent,
    RunFinishedEvent,
]


def _extract_timestamp(payload: Dict[str, Any]) -> float:
    raw = payload.get("timestamp")
    if isinstance(raw, (int, float)):
        return float(raw)
    return time()


def _as_dict(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def event_from_dict(payload: Dict[str, Any], *, run_id: str = "") -> Optional[Event]:
    """Bridge a flat dict bus event (v2 or legacy Runner/Subagent/Goal shape) into a typed ``Event``.

    Returns ``None`` for unrecognized or telemetry-only payloads (e.g. ``context.usage``).
    """
    if not isinstance(payload, dict):
        return None
    kind = payload.get("type")
    if not isinstance(kind, str) or not kind:
        return None

    rid = _safe_str(payload.get("run_id") or run_id, "")
    ts = _extract_timestamp(payload)

    if kind == "run.started":
        return RunStartedEvent(
            run_id=rid,
            agent_id=payload.get("agent_id"),
            session_id=payload.get("session_id"),
            timestamp=ts,
        )
    if kind == "text.delta":
        return TextDeltaEvent(
            delta=_safe_str(payload.get("delta"), ""),
            run_id=rid,
            timestamp=ts,
        )
    if kind == "reasoning.delta":
        return ReasoningDeltaEvent(
            delta=_safe_str(payload.get("delta"), ""),
            run_id=rid,
            timestamp=ts,
        )
    if kind in ("tool.start", "tool.started"):
        return ToolCallStartEvent(
            call_id=payload.get("call_id") or payload.get("tool_call_id"),
            name=_safe_str(payload.get("name") or payload.get("tool_name"), ""),
            args=_as_dict(payload.get("args") if "args" in payload else payload.get("tool_args")),
            run_id=rid,
            timestamp=ts,
        )
    if kind in ("tool.end", "tool.completed"):
        elapsed = payload.get("elapsed_s")
        if elapsed is None:
            elapsed = payload.get("elapsed", 0.0)
        return ToolCallEndEvent(
            call_id=payload.get("call_id") or payload.get("tool_call_id"),
            name=_safe_str(payload.get("name") or payload.get("tool_name"), ""),
            args=_as_dict(payload.get("args") if "args" in payload else payload.get("tool_args")),
            result=payload.get("result") if "result" in payload else payload.get("content"),
            is_error=bool(payload.get("is_error", False)),
            elapsed_s=_safe_float(elapsed, 0.0),
            exit_code=_safe_int(payload.get("exit_code"), None),
            display_meta=payload.get("display_meta") or payload.get("tool_display_meta"),
            run_id=rid,
            timestamp=ts,
        )
    if kind in ("compaction.start", "compact.start"):
        return CompactionStartEvent(
            reason=_safe_str(payload.get("reason") or ("auto" if kind == "compact.start" else ""), ""),
            run_id=rid,
            timestamp=ts,
        )
    if kind in (
        "compaction.end",
        "compact.end",
        "compact.auto",
        "compact.reactive",
        "compact.prune",
        "compact.fallback_portable",
    ):
        tokens_before = payload.get("tokens_before")
        if tokens_before is None and "before" in payload:
            tokens_before = payload.get("before")
        tokens_after = payload.get("tokens_after")
        if tokens_after is None and "after" in payload:
            tokens_after = payload.get("after")
        summary = payload.get("summary")
        if summary is None:
            summary = "" if kind in ("compaction.end", "compact.end") else kind
        return CompactionEndEvent(
            summary=_safe_str(summary, ""),
            tokens_before=_safe_int(tokens_before, None),
            tokens_after=_safe_int(tokens_after, None),
            run_id=rid,
            timestamp=ts,
        )
    if kind == "approval.requested":
        return ApprovalRequestedEvent(
            call_id=payload.get("call_id") or payload.get("tool_call_id"),
            tool_name=_safe_str(payload.get("tool_name") or payload.get("name"), ""),
            args=_as_dict(payload.get("args") if "args" in payload else payload.get("tool_args")),
            run_id=rid,
            timestamp=ts,
        )
    if kind in ("steer.injected", "steer.subagent"):
        is_subagent = kind == "steer.subagent"
        return SteerInjectedEvent(
            text=_safe_str(payload.get("text"), ""),
            automated=bool(payload.get("automated", is_subagent)),
            source=payload.get("source") if "source" in payload else ("subagent" if is_subagent else None),
            run_id=rid,
            timestamp=ts,
        )
    if kind == "subagent.event":
        return SubagentEvent(
            subagent_run_id=_safe_str(payload.get("subagent_run_id"), ""),
            kind=_safe_str(payload.get("kind"), ""),
            payload=_as_dict(payload.get("payload")),
            run_id=rid,
            timestamp=ts,
        )
    if kind.startswith("subagent."):
        return SubagentEvent(
            subagent_run_id=_safe_str(payload.get("run_id") or payload.get("subagent_run_id"), ""),
            kind=kind.split(".", 1)[1],
            payload=dict(payload),
            run_id=_safe_str(run_id or payload.get("parent_run_id"), ""),
            timestamp=ts,
        )
    if kind == "goal.event":
        return GoalEvent(
            kind=_safe_str(payload.get("kind"), ""),
            payload=_as_dict(payload.get("payload")),
            run_id=rid,
            timestamp=ts,
        )
    if kind.startswith("goal."):
        return GoalEvent(
            kind=kind.split(".", 1)[1],
            payload=dict(payload),
            run_id=rid,
            timestamp=ts,
        )
    if kind in ("retry", "fallback.recovered", "fallback.on_break"):
        if kind == "retry":
            attempt = _safe_int(payload.get("attempt"), 1)
            reason = _safe_str(payload.get("reason"), "")
            fallback_model = payload.get("fallback_model")
        elif kind == "fallback.recovered":
            attempt = _safe_int(payload.get("fallback_index"), 1)
            reason = _safe_str(payload.get("trigger"), "fallback")
            fallback_model = payload.get("used_model")
        else:
            attempt = 1
            reason = _safe_str(payload.get("break_reason"), "fallback_on_break")
            fallback_model = payload.get("used_model")
        return RetryEvent(
            attempt=attempt if attempt is not None else 1,
            reason=reason,
            fallback_model=fallback_model,
            run_id=rid,
            timestamp=ts,
        )
    if kind == "run.failed":
        return RunFailedEvent(
            error=_safe_str(payload.get("error"), ""),
            run_id=rid,
            timestamp=ts,
        )
    if kind == "run.cancelled":
        return RunCancelledEvent(
            run_id=rid,
            timestamp=ts,
        )
    if kind in ("run.finished", "run.completed"):
        return RunFinishedEvent(
            result=payload.get("result"),
            break_reason=payload.get("break_reason"),
            run_id=rid,
            timestamp=ts,
        )
    return None


def has_agent_event_listeners(agent: Any, *, channel: str = "main") -> bool:
    """Return True if ``agent`` has any bus subscriber or legacy callback on ``channel``."""
    if agent is None:
        return False
    checker = getattr(agent, "_has_bus_listeners", None)
    if callable(checker):
        return bool(checker(channel=channel))
    attr = "_subagent_event_callback" if channel == "subagent" else "_event_callback"
    return getattr(agent, attr, None) is not None


def emit_agent_event(
    agent: Any,
    payload: Dict[str, Any],
    *,
    channel: str = "main",
) -> None:
    """Dispatch a flat dict event through ``agent._emit_bus_event`` with safe fallback
    for lightweight test doubles that only expose ``_event_callback``."""
    if agent is None:
        return
    emitter = getattr(agent, "_emit_bus_event", None)
    if callable(emitter):
        emitter(payload, channel=channel)
        return
    attr = "_subagent_event_callback" if channel == "subagent" else "_event_callback"
    cb = getattr(agent, attr, None)
    if cb is not None:
        try:
            cb(payload)
        except Exception as exc:
            _logger.warning(
                "event callback failed for %s: %s",
                payload.get("type", "unknown") if isinstance(payload, dict) else "unknown",
                exc,
                exc_info=True,
            )


__all__ = [
    "RunEventType",
    "RunEventRecord",
    "RunStartedEvent",
    "TextDeltaEvent",
    "ReasoningDeltaEvent",
    "ToolCallStartEvent",
    "ToolCallEndEvent",
    "CompactionStartEvent",
    "CompactionEndEvent",
    "ApprovalRequestedEvent",
    "SteerInjectedEvent",
    "SubagentEvent",
    "GoalEvent",
    "RetryEvent",
    "RunFailedEvent",
    "RunCancelledEvent",
    "RunFinishedEvent",
    "Event",
    "event_from_dict",
    "emit_agent_event",
    "has_agent_event_listeners",
]
