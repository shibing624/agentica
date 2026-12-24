# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Mid-run steering and peer-message injection into the tool loop
"""

from typing import (
    List,
    TYPE_CHECKING,
)
from uuid import uuid4


from agentica.utils.log import logger
from agentica.model.message import Message
from agentica.run.events import emit_agent_event, has_agent_event_listeners
from agentica.session.log import iso_timestamp
from agentica.session.rows import STEER_GUIDANCE_PREFIX

if TYPE_CHECKING:
    from agentica.agent import Agent



class SteerMixin:
    """Extracted Runner methods."""

    @staticmethod
    def _inject_steering(messages: List[Message], agent: "Agent") -> None:
        """Flush pending user steering into the message list before an inference.

        Guidance buffered via ``agent.steer()`` (possibly from another thread)
        must reach the model on its very next call. We PREFER to fold it into the
        most recent tool result rather than appending a standalone user message:

        - It keeps a single trailing tool/user turn, so providers that enforce
          strict role alternation (Anthropic treats tool results as user-role)
          never see two consecutive user turns — both on this call and on later
          history replays, since ``messages`` is the persisted run transcript.
        - When there is no trailing tool result to fold into (e.g. the very first
          inference of a run), we fall back to appending a user message.

        Draining here — right before each inference — is what makes delivery
        timely. Guidance that arrives after the LAST inference of a run is
        never shown to this run's model; ``_end_steer_window`` parks it on the
        agent (``pop_undelivered_steer``) so the interactive caller can
        re-queue it as the next turn rather than dropping it.
        """
        drained = agent._drain_steer()
        active_state = getattr(agent, "_active_run_state", None)
        if active_state is not None and active_state.steer_queue:
            from agentica.agent.base import SteerItem

            extra = list(active_state.steer_queue)
            active_state.steer_queue.clear()
            for item in extra:
                if isinstance(item, SteerItem):
                    drained.append(item)
                elif isinstance(item, dict):
                    drained.append(
                        SteerItem(
                            text=str(item.get("text") or ""),
                            relayed=bool(item.get("relayed", False)),
                            images=tuple(item.get("images") or ()),
                            automated=bool(item.get("automated", False)),
                            source=str(item.get("source") or ""),
                            message_id=str(item.get("message_id") or ""),
                        )
                    )
                elif isinstance(item, str) and item.strip():
                    drained.append(SteerItem(text=item.strip()))
        if not drained:
            return
        now_ts = iso_timestamp()
        parts = []
        images: list = []
        steer_records = []
        for item in drained:
            if item.text and item.automated:
                # Carries its own header saying who sent it; it is not the user.
                parts.append(item.text)
            elif item.text:
                parts.append(
                    f"{STEER_GUIDANCE_PREFIX}\n{item.text}"
                )
            elif item.images:
                parts.append("[User attached image(s) while you were working]")
            if item.text:
                steer_records.append({
                    "id": f"steer:{uuid4()}",
                    "text": item.text,
                    "automated": bool(item.automated),
                    "source": item.source,
                    "message_id": item.message_id,
                    "timestamp": now_ts,
                })
            images.extend(item.images)
        marker = "\n\n".join(parts)
        automated = all(item.automated for item in drained)
        last = messages[-1] if messages else None
        if images:
            # Vision cannot ride a tool-result string. A user message after a
            # tool turn is the same shape idle image turns already use.
            injected = Message(role="user", content=marker, images=list(images))
            injected._injected = True
            injected.automated = automated
            injected._steered_items = steer_records
            messages.append(injected)
            target = injected
            logger.debug("Injected steering guidance with %s image(s)", len(images))
        elif last is not None and last.role == "tool":
            existing = last.content.rstrip() if isinstance(last.content, str) else ""
            last.content = f"{existing}\n\n{marker}" if existing else marker
            # A delayed flush may see this request copy instead of the raw
            # tool output. Record the exact span so replay folds it only once.
            steer_records[0]["folded_span"] = (len(existing), len(last.content))
            last._steered_items = [*last._steered_items, *steer_records]
            target = last
            logger.debug("Folded steering guidance into the latest tool result")
        else:
            # Appended, so it lands *after* a round that already ran. Marked so
            # Layer 1 still sees that round as live (``live_tool_round_start``):
            # without the mark, guidance arriving mid-round makes the cutoff
            # include the in-flight call and its results, which would then be
            # pruned before the model has ever read them.
            injected = Message(role="user", content=marker)
            injected._injected = True
            injected.automated = automated
            injected._steered_items = steer_records
            messages.append(injected)
            target = injected
            logger.debug("Injected steering guidance as a user message")

        session_log = agent._session_log
        if session_log is not None and session_log._turn_user_uuid is not None and steer_records:
            can_flush_now = (
                target.role == "tool"
                and bool(target.tool_call_id)
                and target.tool_call_id in session_log._turn_written_tool_call_ids
            ) or (
                target.role != "tool"
                and not any(
                    m.role == "tool"
                    and m.tool_call_id
                    and m.tool_call_id not in session_log._turn_written_tool_call_ids
                    for m in messages
                )
            )
            if can_flush_now:
                for rec in steer_records:
                    session_log.append_steer(rec)

        # A child finishing is not delivery: a waiter may have consumed its
        # result, or it may arrive too late and open a separate turn instead.
        if has_agent_event_listeners(agent, channel="main") and agent._parent_run_id is None:
            for rec in steer_records:
                if rec["automated"] and rec["source"] == "subagent":
                    emit_agent_event(
                        agent,
                        {
                            "type": "steer.subagent", "text": rec["text"], "timestamp": now_ts,
                        },
                        channel="main",
                    )

    @staticmethod
    def _inject_peer_messages(messages: List[Message], agent: "Agent") -> None:
        """Flush messages from the user's other sessions before an inference.

        Same boundary and same folding rules as ``_inject_steering`` (see there
        for why a trailing tool result is preferred over a second user turn):
        draining only between tool batches is what guarantees a running tool is
        never interrupted mid-call.

        The mailbox is a shared directory, so a failure to read it is an I/O
        edge we absorb — a peer message is never worth killing the user's turn.
        """
        peers = agent.peer_session
        if peers is None:
            return
        try:
            # Urgent mail only. ``queue`` stays in the mailbox until this run
            # ends (CLI idle drain) or the next run's first inject claims it.
            drained = peers.drain(delivery="steer")
            if agent._claim_queued_peer_mail is True:
                agent._claim_queued_peer_mail = False
                drained = list(drained) + peers.drain(delivery="queue")
        except OSError:
            logger.warning("draining the peer mailbox failed", exc_info=True)
            return
        if not drained:
            return
        from agentica.live import format_for_model

        marker = format_for_model(drained)
        last = messages[-1] if messages else None
        if last is not None and last.role == "tool":
            existing = last.content.rstrip() if isinstance(last.content, str) else ""
            last.content = f"{existing}\n\n{marker}" if existing else marker
        else:
            # See ``_inject_steering``: an appended message sits after a round
            # that already ran, and the round below it is still live for Layer 1.
            injected = Message(role="user", content=marker)
            injected._injected = True
            # A mailbox message is never the user speaking: no writer can claim
            # user authority any more, so the turn is always automated.
            injected.automated = True
            messages.append(injected)
        logger.debug(f"Injected {len(drained)} peer message(s) into the run")

