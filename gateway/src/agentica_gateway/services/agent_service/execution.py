# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Chat, streaming, goal runs, compaction, usage, and steering on AgentService.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from agentica import Event, RunResult, run, stream
from agentica.agent.base import SteerItem
from agentica.compression.manager import (
    apply_idle_compact,
    compact_token_limit_of,
    working_context_window,
)
from agentica.run.context import RunSource
from agentica.run.events import (
    ReasoningDeltaEvent,
    RunCancelledEvent,
    RunFailedEvent,
    RunFinishedEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)
from agentica.run.response import AgentCancelledError, RunEvent, ToolCallInfo
from agentica.utils.log import logger
from agentica.utils.string import replace_invalid_utf8
from agentica.session.rows import audio_marker

from .types import (
    ChatResult,
    _read_compact_notes,
    dispatch_stream_event,
    goal_event_payload,
)

if TYPE_CHECKING:
    from ...channels.base import InboundMedia


def _pkg():
    return sys.modules["agentica_gateway.services.agent_service"]


def _events_from_goal_chunk(chunk: Any) -> List[Event]:
    """Translate a legacy ``agent.run_goal`` ``RunResponse`` chunk into v2 ``Event``s."""
    if chunk is None:
        return []
    ev_name = chunk.event
    tc: Optional[ToolCallInfo] = chunk.tool_call
    if ev_name == RunEvent.tool_call_started.value and tc is not None:
        return [
            ToolCallStartEvent(
                call_id=tc.tool_call_id,
                name=tc.tool_name or "",
                args=dict(tc.tool_args),
            )
        ]
    if ev_name in (RunEvent.tool_call_completed.value, RunEvent.tool_call_failed.value) and tc is not None:
        return [
            ToolCallEndEvent(
                call_id=tc.tool_call_id,
                name=tc.tool_name or "",
                args=dict(tc.tool_args),
                result=tc.content,
                is_error=bool(tc.is_error) or (ev_name == RunEvent.tool_call_failed.value),
                elapsed_s=float(tc.elapsed),
                exit_code=tc.exit_code,
                display_meta=tc.tool_display_meta,
            )
        ]
    if ev_name == RunEvent.reasoning_step.value:
        delta = chunk.reasoning_content if chunk.reasoning_content is not None else chunk.content
        return [ReasoningDeltaEvent(delta=str(delta))] if delta else []
    if ev_name == RunEvent.run_response.value:
        out: List[Event] = []
        if chunk.reasoning_content:
            out.append(ReasoningDeltaEvent(delta=str(chunk.reasoning_content)))
        if chunk.content is not None and chunk.content != "":
            out.append(TextDeltaEvent(delta=str(chunk.content)))
        return out
    return []


class AgentExecutionMixin:
    """chat, chat_stream, run_goal, compact_session, session_usage, cancel, and steer."""

    async def session_usage(
        self,
        session_id: str,
        owner: Optional[str] = None,
    ) -> Dict[str, Any]:
        """CLI ``/usage`` for one web session: occupancy + session billing."""
        await self._ensure_initialized()
        agent = await self._get_agent(session_id, owner)
        payload = await _pkg().usage_payload(agent, model_provider=self._session_provider(session_id, owner))
        log = self.session_log_for(session_id, owner)
        if log.path.exists():
            totals = (await asyncio.to_thread(log.analyze, lite=True))["totals"]
            tokens = totals["tokens"]
            if not payload["api_calls"] and totals["requests"]:
                payload["api_calls"] = totals["requests"]
                payload["input_tokens"] = tokens["prompt"]
                payload["output_tokens"] = tokens["output"]
                payload["cache_read_tokens"] = tokens["cacheRead"]
                payload["cache_write_tokens"] = tokens["cacheWrite"]
                payload["cache_hit_percent"] = tokens["cacheHitPercent"]
                if totals["costUsd"] is not None:
                    payload["cost_usd"] = round(float(totals["costUsd"]), 6)
            if totals.get("subagentUsage") and not payload.get("subagent_usage"):
                payload["subagent_usage"] = totals["subagentUsage"]
                payload["subagent_cost_usd"] = totals.get("subagentCostUsd", 0.0)
            payload["stats"] = {
                "rounds": totals["rounds"],
                "steps": totals["requests"],
                "llm_ms": totals["llmMs"],
                "tool_ms": totals["toolMs"],
                "ttft_ms": totals["ttftMs"],
                "tps": totals["tps"],
                "uncached_input_tokens": tokens["input"],
                "cache_read_tokens": tokens["cacheRead"],
                "cache_write_tokens": tokens["cacheWrite"],
                "output_tokens": tokens["output"],
                "cache_hit_percent": tokens["cacheHitPercent"],
                "cost_usd": totals["costUsd"],
            }
        return payload

    def get_context_window(
        self, session_id: Optional[str] = None, owner: Optional[str] = None,
    ) -> int:
        """Return the context window size for the model used by a session."""
        agent = None
        if session_id is None:
            keys = self._cache.keys()
            agent = self._cache.get(keys[0]) if keys else None
        else:
            agent = self._cache.get(self._sk(session_id, owner))
            if agent is None and owner is None:
                for key in self._map_keys(session_id, None):
                    agent = self._cache.get(key)
                    if agent is not None:
                        break
        if agent and agent.model:
            return working_context_window(
                agent.model.context_window,
                compact_token_limit_of(agent.tool_config) if agent.tool_config else None,
            )
        return 128000

    @staticmethod
    def expand_skill_invocation(message: str) -> str:
        """Turn a ``/skill-trigger [arguments]`` message into the skill prompt."""
        expanded = _pkg().get_skill_registry().expand_invocation(message)
        return expanded if expanded is not None else message

    @staticmethod
    async def _prepare_run_media(agent: Any, message: str, media: Optional[List["InboundMedia"]]):
        """Route inbound images/audio/video the same way IM channels do."""
        if not media:
            return message, None, None, []
        plan = await _pkg().media_understanding.prepare(
            media,
            base_model_id=agent.model.id or "",
            base_supports_images=bool(agent.model.supports_images),
            base_model=agent.model,
            save_media=True,
        )
        if plan.saved_audios:
            message = message + audio_marker(plan.saved_audios)
        if plan.text_parts:
            message = message + "\n\n" + "\n\n".join(plan.text_parts)
        return message, (plan.images or None), plan.audio, plan.notes

    async def chat(
        self,
        message: str,
        session_id: str,
        user_id: str = "default",
        source: RunSource = RunSource.gateway,
        media: Optional[List["InboundMedia"]] = None,
        owner: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> ChatResult:
        """Send a message and return the full response (non-streaming)."""
        await self._ensure_initialized()

        async with self._session_lock_guard(session_id, owner):
            self.reset_report_wakes(session_id, owner)
            agent = await self._get_agent(session_id, owner, for_run=True)
            message = replace_invalid_utf8(message)
            message, run_images, run_audio, media_notes = await self._prepare_run_media(
                agent, message, media,
            )

            try:
                if self._workspace:
                    await asyncio.to_thread(
                        self._workspace.set_user, self._owner(owner or user_id)
                    )

                response = await run(
                    agent,
                    self.expand_skill_invocation(message),
                    options=self._run_options_for_session(session_id, source, channel=channel),
                    images=run_images,
                    audio=run_audio,
                )

                content = (response.content or "").strip()
                break_reason = response.break_reason or ""
                break_message = response.break_message or ""
                err_msg = break_message or break_reason if (not content and break_reason) else ""
                tools_used: List[str] = []
                tool_calls = 0

                if response.tools:
                    tool_calls = len(response.tools)
                    for tool in response.tools:
                        if isinstance(tool, dict):
                            tools_used.append(tool.get("tool_name", tool.get("name", "unknown")))
                        else:
                            tools_used.append(str(tool))

                pkg = _pkg()
                return ChatResult(
                    content=content,
                    tool_calls=tool_calls,
                    session_id=session_id,
                    user_id=user_id,
                    tools_used=tools_used,
                    metrics=pkg.extract_metrics(agent),
                    media_notes=media_notes,
                    usage=await pkg.usage_payload(agent, model_provider=self._session_provider(session_id, owner)),
                    turn_usage=pkg.turn_usage_payload(agent),
                    error=err_msg,
                    break_reason=break_reason,
                    break_message=break_message,
                )

            except Exception as e:
                logger.error(f"AgentService.chat error (session={session_id}): {e}")
                return ChatResult(
                    content=f"Error: {e}",
                    tool_calls=0,
                    session_id=session_id,
                    user_id=user_id,
                    media_notes=media_notes,
                    error=str(e),
                )

    async def run_goal(
        self,
        objective: str,
        session_id: str,
        user_id: str = "default",
        owner: Optional[str] = None,
        token_budget: int = -1,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_content: Optional[Callable[[str], Any]] = None,
        on_tool_call: Optional[Callable[[str, dict], Any]] = None,
        on_tool_result: Optional[Callable[..., Any]] = None,
        on_thinking: Optional[Callable[[str], Any]] = None,
        on_cua_activity: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> Dict[str, Any]:
        """Drive a standing-goal loop (Agent.run_goal) for the web UI's ``/goal``."""
        await self._ensure_initialized()
        resolved_owner = self._owner(owner or user_id)

        def _cb(event, payload: Dict[str, Any]) -> None:
            if on_event is None:
                return
            data = goal_event_payload(payload)
            data["event"] = event.value
            on_event(data)

        async def _on_chunk(chunk) -> None:
            for ev in _events_from_goal_chunk(chunk):
                await dispatch_stream_event(
                    ev, on_content, on_tool_call, on_tool_result, on_thinking,
                    on_cua_activity=on_cua_activity,
                    session_id=session_id,
                    owner=resolved_owner,
                )

        async with self._session_lock_guard(session_id, owner):
            self.reset_report_wakes(session_id, owner)
            agent = await self._get_agent(session_id, owner, for_run=True)
            if self._workspace:
                await asyncio.to_thread(
                    self._workspace.set_user, self._owner(owner or user_id)
                )
            result = await agent.run_goal(
                objective,
                token_budget=token_budget,
                isolate=False,
                event_callback=_cb if on_event else None,
                stream_chunks=_on_chunk,
            )
            return {
                "status": result.status,
                "reason": result.reason,
                "content": result.response_content,
                "turns_used": result.turns_used,
            }

    async def compact_session(
        self,
        session_id: str,
        owner: Optional[str] = None,
        instructions: str = "",
    ) -> Dict[str, Any]:
        """Start a new context window — the web counterpart of CLI ``/compact``."""
        await self._ensure_initialized()
        async with self._session_lock_guard(session_id, owner):
            agent = await self._get_agent(session_id, owner, for_run=True)
            wm = agent.working_memory
            messages = wm.messages
            msg_count = len(messages)
            if msg_count == 0:
                return {"ok": False, "error": "No messages to compact."}

            hooks = agent._default_run_hooks
            if hooks is not None:
                await hooks.on_pre_compact(agent=agent, messages=messages)

            cm = agent.tool_config.compression_manager if agent.tool_config else None
            if cm is None:
                return {"ok": False, "error": "No compression manager on this agent; nothing to compact with."}
            compacted = await apply_idle_compact(agent)
            if not compacted:
                return {"ok": False, "error": "New context window failed; conversation left unchanged."}

            if hooks is not None:
                await hooks.on_post_compact(agent=agent, messages=messages)

            notes, notes_path = _read_compact_notes(agent)
            return {
                "ok": True,
                "native": False,
                "window_id": cm.window_id,
                "messages_before": msg_count,
                "messages_after": len(messages),
                "notes": notes,
                "notes_path": notes_path,
                "usage": await _pkg().usage_payload(agent, model_provider=self._session_provider(session_id, owner)),
            }

    async def chat_stream(
        self,
        message: str,
        session_id: str,
        user_id: str = "default",
        source: RunSource = RunSource.gateway,
        on_content: Optional[Callable[[str], Any]] = None,
        on_tool_call: Optional[Callable[[str, dict], Any]] = None,
        on_tool_result: Optional[Callable[..., Any]] = None,
        on_thinking: Optional[Callable[[str], Any]] = None,
        owner: Optional[str] = None,
        media: Optional[List["InboundMedia"]] = None,
        include_usage: bool = True,
        channel: Optional[str] = None,
        automated: bool = False,
        input_meta: Optional[Dict[str, Any]] = None,
        on_user_logged: Optional[Callable[[], None]] = None,
        on_cua_activity: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> ChatResult:
        """Send a message and stream the response via callbacks."""
        await self._ensure_initialized()
        async with self._session_lock_guard(session_id, owner):
            if not automated:
                self.reset_report_wakes(session_id, owner)
            return await self._chat_stream_impl(
                message, session_id, user_id,
                source, on_content, on_tool_call, on_tool_result, on_thinking,
                owner, media, include_usage=include_usage, channel=channel,
                automated=automated, input_meta=input_meta, on_user_logged=on_user_logged,
                on_cua_activity=on_cua_activity,
            )

    @asynccontextmanager
    async def _session_lock_guard(self, session_id: str, owner: Optional[str]):
        """Acquire the per-session lock and drain any deferred disposed agents on release."""
        lock = self._get_session_lock(session_id, owner)
        if lock.locked():
            raise RuntimeError(
                f"Session '{session_id}' already has an active run. "
                "Wait for it to complete or cancel it first."
            )
        try:
            async with lock:
                try:
                    yield
                finally:
                    key = self._sk(session_id, owner)
                    feed = self._subagent_feeds.get(key)
                    agent = self._cache.peek(key)
                    if feed is not None and agent is not None:
                        feed.collect_late(agent)
                    try:
                        flushed = self.flush_pending_model_switch(session_id, owner)
                    except Exception as exc:
                        logger.warning(f"Failed to flush pending model switch for {session_id}: {exc}")
                        flushed = None
                    if flushed is not None:
                        turn = _pkg().live_turn.active(session_id, self._owner(owner))
                        if turn is not None:
                            turn.publish({"event": "model_switch", "data": flushed})
        finally:
            if self._disposed_agents or self._released_agent_keys:
                await self._drain_released_agents()

    async def _chat_stream_impl(
        self,
        message: str,
        session_id: str,
        user_id: str,
        source: RunSource,
        on_content: Optional[Callable[[str], Any]],
        on_tool_call: Optional[Callable[[str, dict], Any]],
        on_tool_result: Optional[Callable[..., Any]],
        on_thinking: Optional[Callable[[str], Any]],
        owner: Optional[str],
        media: Optional[List["InboundMedia"]],
        *,
        include_usage: bool = True,
        channel: Optional[str] = None,
        automated: bool = False,
        input_meta: Optional[Dict[str, Any]] = None,
        on_user_logged: Optional[Callable[[], None]] = None,
        on_cua_activity: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> ChatResult:
        """Internal stream implementation (called under per-session lock)."""
        agent = await self._get_agent(session_id, owner, for_run=True)
        resolved_owner = self._owner(owner or user_id)
        message = replace_invalid_utf8(message)
        message, run_images, run_audio, media_notes = await self._prepare_run_media(
            agent, message, media,
        )
        if media and not automated:
            active_turn = _pkg().live_turn.active(session_id, owner=resolved_owner)
            if active_turn is not None:
                active_turn.user_message = message

        unsub_events = None
        try:
            if self._workspace:
                await asyncio.to_thread(
                    self._workspace.set_user, self._owner(owner or user_id)
                )

            full_content = ""
            reasoning_content = ""
            tools_used: List[str] = []
            tool_calls = 0
            final_result: Optional[RunResult] = None
            publisher = self._compaction_publisher(agent, session_id, owner)
            unsub_events = agent.subscribe(publisher, channel="main")

            async for ev in stream(
                agent,
                message if automated else self.expand_skill_invocation(message),
                options=self._run_options_for_session(
                    session_id,
                    source,
                    channel=channel,
                    automated=automated,
                    input_meta=input_meta,
                    on_user_logged=on_user_logged,
                ),
                images=run_images,
                audio=run_audio,
            ):
                if isinstance(ev, RunCancelledEvent):
                    raise AgentCancelledError("Run cancelled")
                if isinstance(ev, RunFailedEvent):
                    logger.error(f"AgentService.chat_stream error (session={session_id}): {ev.error}")
                    return ChatResult(
                        content=f"Error: {ev.error}",
                        tool_calls=0,
                        session_id=session_id,
                        user_id=user_id,
                        error=ev.error,
                    )
                if isinstance(ev, RunFinishedEvent):
                    final_result = ev.result
                    continue

                if isinstance(ev, ToolCallStartEvent):
                    tools_used.append(ev.name or "unknown")
                    tool_calls += 1
                elif isinstance(ev, ReasoningDeltaEvent):
                    if ev.delta:
                        reasoning_content += ev.delta
                elif isinstance(ev, TextDeltaEvent):
                    if ev.delta:
                        full_content += ev.delta

                await dispatch_stream_event(
                    ev, on_content, on_tool_call, on_tool_result, on_thinking,
                    on_cua_activity=on_cua_activity,
                    session_id=session_id,
                    owner=resolved_owner,
                )

            if not automated:
                self._schedule_title(session_id, owner, message, full_content)
            pkg = _pkg()
            usage = (
                await pkg.usage_payload(agent, model_provider=self._session_provider(session_id, owner))
                if include_usage
                else None
            )
            content = full_content.strip()
            break_reason = (final_result.break_reason or "") if final_result is not None else ""
            break_message = (final_result.break_message or "") if final_result is not None else ""
            err_msg = break_message or break_reason if (not content and break_reason) else ""
            return ChatResult(
                content=content,
                tool_calls=tool_calls,
                session_id=session_id,
                user_id=user_id,
                tools_used=tools_used,
                reasoning=reasoning_content,
                metrics=pkg.extract_metrics(agent),
                media_notes=media_notes,
                usage=usage,
                turn_usage=pkg.turn_usage_payload(agent),
                error=err_msg,
                break_reason=break_reason,
                break_message=break_message,
            )

        except (asyncio.CancelledError, AgentCancelledError, KeyboardInterrupt):
            logger.info(f"AgentService stream cancelled (session={session_id})")
            raise

        except Exception as e:
            logger.error(f"AgentService.chat_stream error (session={session_id}): {e}")
            return ChatResult(
                content=f"Error: {e}",
                tool_calls=0,
                session_id=session_id,
                user_id=user_id,
                error=str(e),
            )
        finally:
            if unsub_events is not None:
                unsub_events()

    def _compaction_publisher(self, agent: Any, session_id: str, owner: Optional[str]) -> Callable[[Dict[str, Any]], None]:
        """Relay the main agent's in-turn compaction to the live turn as a
        ``compact`` step, so a cut between two requests shows inside the turn
        instead of looking like the turn ended there."""
        owner_id = self._owner(owner)

        def publish(event: Dict[str, Any]) -> None:
            kind = event.get("type")
            if kind == "steer.subagent":
                turn = _pkg().live_turn.active(session_id, owner_id)
                if turn is not None:
                    turn.publish({"event": "subagent_report", "data": {
                        "text": event["text"], "timestamp": event["timestamp"],
                    }})
                return
            if kind and kind.startswith("subagent."):
                # Foreground children use the turn callback; background ones
                # already publish directly through the session's feed.
                feed = self._subagent_feeds.get(self._sk(session_id, owner_id))
                if feed is not None:
                    feed.on_event(event)
                return
            if kind not in ("compact.start", "compact.auto", "compact.end") or event.get("is_main_agent") is not True:
                return
            turn = _pkg().live_turn.active(session_id, owner_id)
            if turn is None:
                return
            data: Dict[str, Any] = {"phase": kind.split(".", 1)[1]}
            if kind == "compact.auto":
                notes, notes_path = _read_compact_notes(agent)
                data.update(before=event.get("before"), after=event.get("after"), notes=notes, notes_path=notes_path)
            turn.publish({"event": "compact", "data": data})

        return publish

    def cancel_session(self, session_id: str, owner: Optional[str] = None) -> bool:
        """Cancel the in-flight run for a specific session."""
        agent = None
        for key in self._map_keys(session_id, owner):
            agent = self._cache.get(key)
            if agent is not None:
                break
        if agent is None:
            return False
        try:
            agent.cancel()
            logger.debug(f"Cancelled agent for session: {session_id}")
            return True
        except Exception as e:
            logger.warning(f"Failed to cancel session {session_id}: {e}")
            return False

    def _cached_agent_for_owner(self, session_id: str, owner: Optional[str] = None):
        """Cached agent for this session, only if it belongs to ``owner``."""
        agent = self._cache.get(self._sk(session_id, owner))
        if agent is None or agent.user_id != self._owner(owner):
            return None
        return agent

    def steer_session(
        self,
        session_id: str,
        guidance: str,
        owner: Optional[str] = None,
        images: Optional[List[Any]] = None,
        steer_id: str = "",
    ) -> bool:
        """Inject mid-run guidance (CLI ``agent.steer``) for a web session.

        ``images`` are already in the shape ``agent.steer`` takes (provider
        image dicts, the same ``plan.images`` an idle turn sends), so a Web
        steer carrying a screenshot reaches the model as vision instead of
        being refused as an empty caption.

        ``steer_id`` is echoed back on the SSE event so the composer can confirm
        the chip it drew optimistically. Without it the browser would have to
        match its echo by text — which fails for a steer carrying a picture
        (the marker is added server-side) and would also swallow a deliberate
        repeat of the same sentence later in the same turn.
        """
        agent = self._cached_agent_for_owner(session_id, owner)
        if agent is None:
            return False
        accepted = bool(agent.steer(self.expand_skill_invocation(guidance), images=images or None))
        if accepted:
            turn = _pkg().live_turn.active(session_id, self._owner(owner))
            if turn is not None:
                turn.publish({
                    "event": "steer",
                    "data": {
                        "text": guidance,
                        "ts": int(time.time() * 1000),
                        **({"steer_id": steer_id} if steer_id else {}),
                    },
                })
        return accepted

    def take_undelivered_steer(self, session_id: str, owner: Optional[str] = None) -> List[SteerItem]:
        """Only a person's late input can be handed back to a client for dispatch."""
        feed = self._subagent_feeds.get(self._sk(session_id, owner))
        if feed is None:
            return []
        late, feed.late_user = feed.late_user, []
        return late

    async def steer_session_media(
        self,
        session_id: str,
        message: str,
        media: Optional[List["InboundMedia"]],
        owner: Optional[str] = None,
        steer_id: str = "",
    ) -> bool:
        """Steer a running turn with attachments, routed like an idle turn.

        A picture a Web user sends mid-run must reach the model the same way
        the idle path does: natively when the base model sees images, otherwise
        through ``settings.media_model`` with the description appended to the
        caption. Steer is text-only at the HTTP level otherwise, and a
        screenshot would arrive as a bare marker.
        """
        if not media:
            return self.steer_session(session_id, message, owner=owner, steer_id=steer_id)
        agent = self._cached_agent_for_owner(session_id, owner)
        if agent is None:
            return False
        message, run_images, _audio, _notes = await self._prepare_run_media(agent, message, media)
        return self.steer_session(
            session_id, message, owner=owner, images=run_images, steer_id=steer_id,
        )
