"""Bridge child threads to one gateway session, independently of its current turn."""
from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentica.agent.base import Agent, SteerItem
from agentica.utils.log import logger

from .. import live_turn
from .types import _log_report_failure

if TYPE_CHECKING:
    from .core import AgentService

_REPORT_RETRY_DELAY_S = 2.0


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

    def bind(self, agent: Agent) -> None:
        agent._subagent_event_callback = self.on_event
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
            "parent_run_id": event["parent_run_id"], "background": event["background"],
            "status": "queued", "tool_count": 0,
        })
        row["type"] = kind
        stamp = max(time.time_ns() // 1000, self._last_stamp + 1)
        self._last_stamp = stamp
        row["updated_us"] = stamp
        if kind == "subagent.queued":
            row["agent_name"] = event.get("agent_name")
            if event.get("task"):
                row["task"] = str(event["task"])[:4000]
        elif kind == "subagent.start":
            row.update(status="running", agent_name=event.get("agent_name"), model_id=event.get("model_id"))
            if event.get("task"):
                row["task"] = str(event["task"])[:4000]
        elif kind in ("subagent.tool_started", "subagent.tool_completed"):
            row.update(tool_name=event["tool_name"], info=(event.get("info") or "")[:300])
            row.update(elapsed=event.get("elapsed"), is_error=event.get("is_error", False))
            if kind == "subagent.tool_completed":
                row["tool_count"] += 1
        elif kind == "subagent.message":
            row.update(message=event["message"][:2000], report_seq=event.get("report_seq"))
        elif kind == "subagent.input":
            row.update(delivery=event.get("delivery"), message_id=event.get("message_id"))
            if event.get("message"):
                row["input_message"] = str(event["message"])[:2000]
        elif kind == "subagent.end":
            row.update(status=event["status"], response=(event.get("response") or "")[:4000])
            row["tool_count"] = event.get("tool_count", row["tool_count"])
            # Keep live rows and a small reconnect window, not a second results store.
            finished = sorted(
                (r for r in self.runs.values() if "response" in r), key=lambda r: r["updated_us"],
            )
            for old in finished[:-12]:
                del self.runs[old["run_id"]]
        turn = live_turn.active(self.session_id, self.owner)
        if turn is not None:
            turn.publish({"event": "subagent", "data": row.copy()})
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
