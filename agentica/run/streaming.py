# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Unified typed run() and stream() entrypoints (SDK v2 Phase 1A).

``stream(agent, message, ...)`` subscribes to the agent's event bus AND iterates
``agent.run_stream(...)``, translating both streaming ``RunResponse`` chunks and
out-of-band bus events (compaction, retry/fallback, steering, subagents, goals,
approvals) into a single ordered async stream of typed ``Event`` instances ending
with ``RunFinishedEvent`` / ``RunFailedEvent`` / ``RunCancelledEvent``.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace as dataclass_replace
import queue
import threading
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    TYPE_CHECKING,
    Union,
    cast,
)

from agentica.run.config import RunConfig, RunOptions
from agentica.run.events import (
    Event,
    ReasoningDeltaEvent,
    RunCancelledEvent,
    RunFailedEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    event_from_dict,
)
from agentica.run.response import (
    AgentCancelledError,
    RunEvent,
    RunResponse,
    RunResult,
    ToolCallInfo,
)
from agentica.run.state import RunState
from agentica.utils.async_utils import run_sync as _run_async_sync
from agentica.utils.log import logger

if TYPE_CHECKING:
    from agentica.agent.base import Agent
    from agentica.agent.hooks import RunHooks
    from agentica.model.message import Message
    from agentica.sessions.session import Session

# Bus event types whose canonical typed Event comes from the chunk stream or
# terminal try/except wrapper (which carries richer ToolCallInfo / RunResponse).
_CHUNK_OWNED_BUS_TYPES = frozenset({
    "tool.started",
    "tool.completed",
    "run.completed",
    "run.failed",
    "run.cancelled",
})

_TIMEOUT_CHUNK_EVENTS = frozenset({
    "FirstTokenTimeout",
    "RunTimeout",
    "StreamIdleTimeout",
})


def _extract_tool_call_info(chunk: RunResponse) -> Optional[ToolCallInfo]:
    if chunk.tool_call is not None:
        return chunk.tool_call
    if chunk.tools:
        last = chunk.tools[-1]
        if isinstance(last, dict):
            return ToolCallInfo.from_dict(last)
    return None


def _stream_config(config: Optional[RunConfig]) -> RunConfig:
    if config is None:
        return RunConfig(stream_intermediate_steps=True)
    if config.stream_intermediate_steps:
        return config
    return dataclass_replace(config, stream_intermediate_steps=True)


def _resolve_config_or_options(
    config: Optional[RunConfig],
    options: Optional[RunOptions],
) -> Optional[RunConfig]:
    if config is not None and options is not None:
        raise ValueError("Pass either 'options' or 'config', not both.")
    if options is not None:
        return options.to_run_config()
    return config


async def run(
    agent: "Agent",
    message: Optional[Union[str, List, Dict, "Message"]] = None,
    *,
    messages: Optional[Sequence[Union[Dict, "Message"]]] = None,
    audio: Optional[Any] = None,
    images: Optional[Sequence[Any]] = None,
    videos: Optional[Sequence[Any]] = None,
    timeout: Optional[float] = None,
    hooks: Optional["RunHooks"] = None,
    config: Optional[RunConfig] = None,
    options: Optional[RunOptions] = None,
    session: Optional["Session"] = None,
    deps: Optional[Any] = None,
    **kwargs: Any,
) -> RunResult:
    """Run ``agent`` to completion and return the final ``RunResult``."""
    effective_config = _resolve_config_or_options(config, options)
    call_kwargs: Dict[str, Any] = dict(
        message=message,
        messages=messages,
        audio=audio,
        images=images,
        videos=videos,
        timeout=timeout,
        hooks=hooks,
        config=effective_config,
        **kwargs,
    )
    if session is not None or deps is not None or hasattr(agent, "_runner"):
        if session is not None:
            call_kwargs["session"] = session
        if deps is not None:
            call_kwargs["deps"] = deps
    return await agent.run(**call_kwargs)


async def stream(
    agent: "Agent",
    message: Optional[Union[str, List, Dict, "Message"]] = None,
    *,
    messages: Optional[Sequence[Union[Dict, "Message"]]] = None,
    audio: Optional[Any] = None,
    images: Optional[Sequence[Any]] = None,
    videos: Optional[Sequence[Any]] = None,
    timeout: Optional[float] = None,
    hooks: Optional["RunHooks"] = None,
    config: Optional[RunConfig] = None,
    options: Optional[RunOptions] = None,
    session: Optional["Session"] = None,
    deps: Optional[Any] = None,
    **kwargs: Any,
) -> AsyncIterator[Event]:
    """Run ``agent`` and yield a unified, ordered stream of typed ``Event`` instances.

    Merges incremental streaming chunks (text deltas, reasoning deltas, tool
    start/end) with event-bus lifecycle signals (compaction, retry/fallback,
    steering, subagents, goals, approvals) and terminates with exactly one of
    ``RunFinishedEvent``, ``RunFailedEvent``, or ``RunCancelledEvent``.
    """
    loop = asyncio.get_running_loop()
    owner_thread = threading.current_thread()
    event_queue: "asyncio.Queue[object]" = asyncio.Queue()
    sentinel = object()

    resolved_config = _resolve_config_or_options(config, options)
    has_runner = hasattr(agent, "_runner")
    run_state: Optional[RunState] = (
        RunState(deps=deps, session=session) if has_runner else None
    )

    state: Dict[str, Any] = {
        "run_id": run_state.run_id if run_state is not None else "",
        "started_emitted": False,
        "terminal_emitted": False,
        "closed": False,
    }

    def _enqueue(item: object) -> None:
        if state["closed"]:
            return
        if threading.current_thread() is owner_thread:
            event_queue.put_nowait(item)
        else:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(event_queue.put_nowait, item)
            except RuntimeError:
                pass

    def _emit_started(
        run_id: str = "",
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        if state["started_emitted"]:
            return
        state["started_emitted"] = True
        if run_id:
            state["run_id"] = run_id
        _enqueue(
            RunStartedEvent(
                run_id=state["run_id"] or str(getattr(agent, "run_id", None) or ""),
                agent_id=agent_id if agent_id is not None else getattr(agent, "agent_id", None),
                session_id=session_id if session_id is not None else getattr(agent, "session_id", None),
            )
        )

    def _on_bus_event(payload: Any) -> None:
        if state["closed"]:
            return
        if isinstance(payload, dict):
            kind = payload.get("type")
            if not isinstance(kind, str) or not kind:
                return
            # Ignore events belonging to a sibling concurrent run on the same Agent.
            # Subagent events carry the child's own run_id, so allow them through.
            payload_run_id = payload.get("run_id")
            if (
                state["run_id"]
                and payload_run_id
                and not kind.startswith("subagent.")
                and str(payload_run_id) != state["run_id"]
            ):
                return
            if kind in _CHUNK_OWNED_BUS_TYPES:
                if not state["run_id"] and payload.get("run_id"):
                    state["run_id"] = str(payload["run_id"])
                return
            if kind == "run.started":
                _emit_started(
                    run_id=str(payload.get("run_id") or ""),
                    agent_id=payload.get("agent_id"),
                    session_id=payload.get("session_id"),
                )
                return
            ev = event_from_dict(payload, run_id=state["run_id"])
            if ev is not None:
                _enqueue(ev)
        elif hasattr(payload, "type") and hasattr(payload, "to_dict"):
            payload_run_id = getattr(payload, "run_id", None)
            if (
                state["run_id"]
                and payload_run_id
                and getattr(payload, "type", "") != "subagent.event"
                and str(payload_run_id) != state["run_id"]
            ):
                return
            if isinstance(payload, RunStartedEvent):
                if state["started_emitted"]:
                    return
                state["started_emitted"] = True
            _enqueue(payload)

    unsub: Optional[Callable[[], None]] = None
    subscribe = getattr(agent, "subscribe", None)
    if callable(subscribe):
        unsub = subscribe(_on_bus_event, channel="all")

    effective_config = _stream_config(resolved_config)

    async def _pump() -> None:
        last_completed_chunk: Optional[RunResponse] = None
        try:
            stream_kwargs: Dict[str, Any] = dict(
                message=message,
                messages=messages,
                audio=audio,
                images=images,
                videos=videos,
                timeout=timeout,
                hooks=hooks,
                config=effective_config,
                **kwargs,
            )
            if run_state is not None:
                stream_kwargs["_run_state"] = run_state
            if session is not None:
                stream_kwargs["session"] = session
            if deps is not None:
                stream_kwargs["deps"] = deps
            async for chunk in agent.run_stream(**stream_kwargs):
                if chunk is None:
                    continue
                if chunk.run_id and not state["run_id"]:
                    state["run_id"] = str(chunk.run_id)
                rid = state["run_id"] or str(chunk.run_id or getattr(agent, "run_id", None) or "")
                ev_name = chunk.event

                if ev_name == RunEvent.run_started.value:
                    _emit_started(
                        run_id=rid,
                        agent_id=chunk.agent_id,
                        session_id=chunk.session_id,
                    )
                    continue

                if ev_name == RunEvent.tool_call_started.value:
                    tc = _extract_tool_call_info(chunk)
                    _enqueue(
                        ToolCallStartEvent(
                            call_id=tc.tool_call_id if tc else None,
                            name=tc.tool_name if tc else "",
                            args=dict(tc.tool_args) if tc else {},
                            run_id=rid,
                        )
                    )
                    continue

                if ev_name in (RunEvent.tool_call_completed.value, RunEvent.tool_call_failed.value):
                    tc = _extract_tool_call_info(chunk)
                    _enqueue(
                        ToolCallEndEvent(
                            call_id=tc.tool_call_id if tc else None,
                            name=tc.tool_name if tc else "",
                            args=dict(tc.tool_args) if tc else {},
                            result=tc.content if tc else None,
                            is_error=(
                                bool(tc.is_error) if tc else False
                            ) or (ev_name == RunEvent.tool_call_failed.value),
                            elapsed_s=float(tc.elapsed) if tc else 0.0,
                            exit_code=tc.exit_code if tc else None,
                            display_meta=tc.tool_display_meta if tc else None,
                            run_id=rid,
                        )
                    )
                    continue

                if ev_name == RunEvent.reasoning_step.value:
                    delta = chunk.reasoning_content if chunk.reasoning_content is not None else chunk.content
                    if delta:
                        _enqueue(ReasoningDeltaEvent(delta=str(delta), run_id=rid))
                    continue

                if ev_name == RunEvent.run_response.value:
                    if chunk.reasoning_content:
                        _enqueue(ReasoningDeltaEvent(delta=str(chunk.reasoning_content), run_id=rid))
                    if chunk.content is not None and chunk.content != "":
                        _enqueue(TextDeltaEvent(delta=str(chunk.content), run_id=rid))
                    continue

                if ev_name == RunEvent.run_completed.value:
                    last_completed_chunk = chunk
                    continue

                if ev_name == RunEvent.run_failed.value or ev_name in _TIMEOUT_CHUNK_EVENTS:
                    state["terminal_emitted"] = True
                    _enqueue(
                        RunFailedEvent(
                            error=str(chunk.content or ev_name),
                            run_id=rid,
                        )
                    )
                    continue

                if ev_name == RunEvent.run_cancelled.value:
                    state["terminal_emitted"] = True
                    _enqueue(RunCancelledEvent(run_id=rid))
                    continue

            if not state["terminal_emitted"]:
                # Unsubscribe and yield one loop turn so any cross-thread bus
                # events already scheduled via call_soon_threadsafe drain into
                # event_queue before the terminal RunFinishedEvent.
                if unsub is not None:
                    try:
                        unsub()
                    except Exception:
                        pass
                await asyncio.sleep(0)
                state["terminal_emitted"] = True
                final_resp = (
                    (run_state.run_response if run_state is not None else None)
                    or last_completed_chunk
                    or getattr(agent, "run_response", None)
                )
                rid = state["run_id"] or str(
                    getattr(final_resp, "run_id", None) or getattr(agent, "run_id", None) or ""
                )
                break_reason = getattr(final_resp, "break_reason", None)
                _enqueue(
                    RunFinishedEvent(
                        result=final_resp,
                        break_reason=break_reason,
                        run_id=rid,
                    )
                )
        except (AgentCancelledError, asyncio.CancelledError):
            if not state["terminal_emitted"] and not state["closed"]:
                state["terminal_emitted"] = True
                rid = state["run_id"] or str(getattr(agent, "run_id", None) or "")
                _enqueue(RunCancelledEvent(run_id=rid))
        except Exception as exc:
            if not state["terminal_emitted"] and not state["closed"]:
                state["terminal_emitted"] = True
                rid = state["run_id"] or str(getattr(agent, "run_id", None) or "")
                _enqueue(RunFailedEvent(error=str(exc), run_id=rid))
        finally:
            if unsub is not None:
                try:
                    unsub()
                except Exception:
                    pass
            # Schedule the sentinel through call_soon_threadsafe so any
            # cross-thread bus event already queued via call_soon_threadsafe
            # before unsub() is strictly FIFO-ordered ahead of the sentinel.
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(event_queue.put_nowait, sentinel)
                else:
                    event_queue.put_nowait(sentinel)
            except Exception:
                pass

    pump_task = asyncio.create_task(_pump())
    try:
        while True:
            item = await event_queue.get()
            if item is sentinel:
                break
            yield cast(Event, item)
    finally:
        state["closed"] = True
        if unsub is not None:
            try:
                unsub()
            except Exception:
                pass
        if not pump_task.done():
            pump_task.cancel()
            try:
                await pump_task
            except (asyncio.CancelledError, Exception):
                pass


def run_sync(
    agent: "Agent",
    message: Optional[Union[str, List, Dict, "Message"]] = None,
    *,
    messages: Optional[Sequence[Union[Dict, "Message"]]] = None,
    audio: Optional[Any] = None,
    images: Optional[Sequence[Any]] = None,
    videos: Optional[Sequence[Any]] = None,
    timeout: Optional[float] = None,
    hooks: Optional["RunHooks"] = None,
    config: Optional[RunConfig] = None,
    options: Optional[RunOptions] = None,
    session: Optional["Session"] = None,
    deps: Optional[Any] = None,
    **kwargs: Any,
) -> RunResult:
    """Synchronous wrapper for ``run()``."""
    effective_config = _resolve_config_or_options(config, options)
    agent_run_sync = getattr(agent, "run_sync", None)
    if callable(agent_run_sync):
        sync_kwargs: Dict[str, Any] = dict(
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=effective_config,
            **kwargs,
        )
        if session is not None:
            sync_kwargs["session"] = session
        if deps is not None:
            sync_kwargs["deps"] = deps
        return agent_run_sync(**sync_kwargs)
    return _run_async_sync(
        run(
            agent,
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=effective_config,
            session=session,
            deps=deps,
            **kwargs,
        )
    )


def stream_sync(
    agent: "Agent",
    message: Optional[Union[str, List, Dict, "Message"]] = None,
    *,
    messages: Optional[Sequence[Union[Dict, "Message"]]] = None,
    audio: Optional[Any] = None,
    images: Optional[Sequence[Any]] = None,
    videos: Optional[Sequence[Any]] = None,
    timeout: Optional[float] = None,
    hooks: Optional["RunHooks"] = None,
    config: Optional[RunConfig] = None,
    options: Optional[RunOptions] = None,
    session: Optional["Session"] = None,
    deps: Optional[Any] = None,
    **kwargs: Any,
) -> Iterator[Event]:
    """Synchronous wrapper for ``stream()``."""
    effective_config = _resolve_config_or_options(config, options)
    sentinel = object()
    q: "queue.Queue[object]" = queue.Queue()

    def _producer() -> None:
        async def _consume() -> None:
            producer_ref["loop"] = asyncio.get_running_loop()
            producer_ref["task"] = asyncio.current_task()
            ait = stream(
                agent,
                message=message,
                messages=messages,
                audio=audio,
                images=images,
                videos=videos,
                timeout=timeout,
                hooks=hooks,
                config=effective_config,
                session=session,
                deps=deps,
                **kwargs,
            )
            try:
                async for item in ait:
                    q.put(item)
            except BaseException as exc:
                q.put(exc)
            finally:
                try:
                    if hasattr(ait, "aclose"):
                        await ait.aclose()  # type: ignore[attr-defined]
                finally:
                    q.put(sentinel)

        asyncio.run(_consume())

    producer_ref: Dict[str, Any] = {"loop": None, "task": None}
    thread = threading.Thread(target=_producer, daemon=True)
    thread.start()

    completed = False
    try:
        while True:
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is sentinel:
                completed = True
                break
            if isinstance(item, BaseException):
                raise item
            yield cast(Event, item)
    finally:
        if not completed:
            logger.info("stream_sync consumer exited early; cancelling background agent run")
            p_loop = producer_ref.get("loop")
            p_task = producer_ref.get("task")
            if p_loop is not None and p_task is not None and not p_task.done():
                try:
                    p_loop.call_soon_threadsafe(p_task.cancel)
                except RuntimeError:
                    pass
            else:
                cancel = getattr(agent, "cancel", None)
                if callable(cancel):
                    cancel()


__all__ = [
    "run",
    "stream",
    "run_sync",
    "stream_sync",
]
