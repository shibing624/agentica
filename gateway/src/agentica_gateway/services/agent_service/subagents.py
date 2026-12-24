"""Bridge child threads to one gateway session, independently of its current turn."""
from __future__ import annotations

import asyncio
import time
import weakref
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

from agentica.agent.base import Agent, SteerItem
from agentica.agent.config import MAX_CONCURRENT_SUBAGENTS
from agentica.security.redact import redact_sensitive_text
from agentica.utils.log import logger

from .. import live_turn
from .types import _log_report_failure

if TYPE_CHECKING:
    from .core import AgentService

_REPORT_RETRY_DELAY_S = 2.0
_ACTIVITY_LIMIT = 64


def _record_step(row: dict, event: dict) -> dict | None:
    """Pair parallel tool calls in start order. Never mutate a previously published SSE step."""
    kind = event["type"]
    history = row.get("activity", [])
    step: dict[str, Any] = {"seq": row["updated_us"]}
    if kind in ("subagent.tool_started", "subagent.tool_completed"):
        call_id = event.get("tool_call_id")
        step.update(kind="tool", call_id=call_id, name=row["tool_name"], info=row["info"], status="running")
        if kind == "subagent.tool_completed":
            step["status"] = "error" if row["is_error"] else "completed"
            if row["elapsed"] is not None:
                step["elapsed_ms"] = round(row["elapsed"] * 1000)
            for i, prev in enumerate(history):
                if prev.get("status") == "running" and prev["call_id"] == call_id and prev["name"] == step["name"]:
                    step["seq"] = prev["seq"]
                    step["info"] = step["info"] or prev["info"]
                    row["activity"] = [*history[:i], step, *history[i + 1:]]
                    return step
    elif kind in ("subagent.input", "subagent.message") and event.get("message"):
        step.update(kind=kind.split(".")[1], info=row["input_message" if kind == "subagent.input" else "message"])
    else:
        return None
    if len(history) == _ACTIVITY_LIMIT:
        row["omitted"] = row.get("omitted", 0) + 1
    row["activity"] = [*history, step][-_ACTIVITY_LIMIT:]
    return step


class SubagentFeed:
    """Only the gateway loop mutates this feed or publishes into a LiveTurn."""

    def __init__(self, service: AgentService, session_id: str, owner: str):
        self.service = service
        self.session_id = session_id
        self.owner = owner
        self.key = service._sk(session_id, owner)
        self.loop = asyncio.get_running_loop()
        self.runs: dict[str, dict[str, Any]] = {}
        self.late_user: list[SteerItem] = []
        self.final_steers: set[str] = set()
        self.delivery_lock = asyncio.Lock()
        self._last_stamp = 0
        self._event_unsubs: dict[int, Callable[[], None]] = {}

    def bind(self, agent: Agent) -> None:
        agent_key = id(agent)
        prev_unsub = self._event_unsubs.pop(agent_key, None)
        if prev_unsub is not None:
            prev_unsub()
        subscribe = getattr(agent, "subscribe", None)
        if callable(subscribe):
            unsub = subscribe(self.on_event, channel="subagent")
            self._event_unsubs[agent_key] = unsub
            try:
                weakref.finalize(agent, self._event_unsubs.pop, agent_key, None)
            except TypeError:
                pass
        if self.service.background_report_handler is not None:
            agent._subagent_report_callback = self.on_report

    def on_event(self, event: dict) -> None:
        if event.get("type", "").startswith("subagent.") and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._publish, event.copy())

    def _publish(self, event: dict) -> None:
        if self.service._subagent_feeds.get(self.key) is not self:
            return
        kind = event["type"]
        run_id = event["run_id"]
        # Never put raw tool arguments or a child's private transcript in SSE.
        row = self.runs.setdefault(run_id, {
            "agent_id": event["agent_id"], "run_id": run_id,
            "parent_call_id": event.get("parent_call_id"), "label": event.get("label"),
            "parent_run_id": event["parent_run_id"], "background": event["background"],
            "status": "queued", "tool_count": 0,
        })
        row["type"] = kind
        if event.get("subagent_type"):
            row["subagent_type"] = event["subagent_type"]
        stamp = max(time.time_ns() // 1000, self._last_stamp + 1)
        self._last_stamp = stamp
        row["updated_us"] = stamp
        if kind in ("subagent.queued", "subagent.start"):
            for key in ("agent_name", "model_id", "model_tier", "profile", "timeout", "max_turns", "unavailable_tools"):
                if key in event:
                    row[key] = event[key]
            if kind == "subagent.start":
                row.update(status="running", started_ms=stamp // 1000)
            if event.get("task"):
                row["task"] = redact_sensitive_text(str(event["task"])[:4000])
        elif kind in ("subagent.tool_started", "subagent.tool_completed"):
            row.update(tool_name=event["tool_name"], info=redact_sensitive_text((event.get("info") or "")[:300]))
            row.update(elapsed=event.get("elapsed"), is_error=event.get("is_error", False))
            if kind == "subagent.tool_completed":
                row["tool_count"] += 1
        elif kind == "subagent.message":
            row.update(message=redact_sensitive_text(event["message"][:2000]), report_seq=event.get("report_seq"))
        elif kind == "subagent.input":
            row.update(delivery=event.get("delivery"), message_id=event.get("message_id"))
            if event.get("message"):
                row["input_message"] = redact_sensitive_text(event["message"][:2000])
        elif kind == "subagent.end":
            if event.get("preview"):
                row["preview"] = True
            row.update(ended_ms=stamp // 1000, total_tokens=event.get("total_tokens"))
            row.update(status=event["status"], response=(event.get("response") or "")[:4000])
            row["tool_count"] = event.get("tool_count", row["tool_count"])
            # Keep live rows and a small reconnect window, not a second results store.
            finished = sorted(
                (r for r in self.runs.values() if "response" in r), key=lambda r: r["updated_us"],
            )
            for old in finished[:-MAX_CONCURRENT_SUBAGENTS]:
                del self.runs[old["run_id"]]
        step = _record_step(row, event)
        turn = live_turn.active(self.session_id, self.owner)
        if turn is not None:
            # Reconnect polls carry the bounded history; the live turn only needs this change.
            data = row.copy()
            data.pop("activity", None)
            if step:
                data["step"] = step
            turn.publish({"event": "subagent", "data": data})
        else:
            live_turn.bump_pulse(self.owner)
        if kind == "subagent.end" and (self.service._disposed_agents or self.service._released_agent_keys):
            self.service._schedule_drain_released_agents()

    def on_report(self, text: str) -> None:
        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._steer_or_queue, text)

    def _steer_or_queue(self, text: str) -> None:
        if self.service._subagent_feeds.get(self.key) is not self:
            return
        agent = self.service._cache.peek(self.key)
        message_id = uuid4().hex
        if agent is not None and agent.steer(
            text, automated=True, source="subagent", message_id=message_id,
        ):
            self.final_steers.add(message_id)
            return
        self._queue(SteerItem(text, relayed=True, automated=True, source="subagent", message_id=message_id))

    def collect_late(self, agent: Agent) -> None:
        """Run even without a browser. Only human input belongs in a client's composer."""
        final, self.final_steers = self.final_steers, set()
        for item in agent.pop_undelivered_steer():
            if not (item.automated or item.relayed):
                self.late_user.append(item)
            elif item.source == "subagent" and item.message_id not in final:
                # A progress report did not reach the last inference. Keep it
                # for the next turn without opening a turn just for progress.
                self.service.record_quiet_report(
                    self.session_id, self.owner, item.text, source=item.source, message_id=item.message_id, relayed=True,
                )
            else:
                self._queue(item)

    def _queue(self, item: SteerItem) -> None:
        future = asyncio.run_coroutine_threadsafe(self._deliver(item), self.loop)
        future.add_done_callback(_log_report_failure)

    async def _deliver(self, item: SteerItem) -> None:
        try:
            async with self.delivery_lock:
                attempts = 0
                while self.service._subagent_feeds.get(self.key) is self:
                    if not (self.service.is_session_active(self.session_id, self.owner)
                            or live_turn.active(self.session_id, self.owner)):
                        handler = self.service.background_report_handler
                        if handler is None:
                            await asyncio.to_thread(
                                self.service.record_quiet_report,
                                self.session_id, self.owner, item.text, source=item.source,
                                message_id=item.message_id, relayed=True,
                            )
                            return
                        try:
                            await handler(self.session_id, self.owner, item)
                            return
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            attempts += 1
                            logger.warning(
                                f"Subagent report delivery attempt {attempts} failed for {self.session_id}: {exc}"
                            )
                            if attempts >= 2:
                                await asyncio.to_thread(
                                    self.service.record_quiet_report,
                                    self.session_id, self.owner, item.text, source=item.source,
                                    message_id=item.message_id, relayed=True,
                                )
                                return
                            await asyncio.sleep(_REPORT_RETRY_DELAY_S)
                            continue
                    await asyncio.sleep(0.1)
        finally:
            if self.service._disposed_agents or self.service._released_agent_keys:
                self.service._schedule_drain_released_agents()
