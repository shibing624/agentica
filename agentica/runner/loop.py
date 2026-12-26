# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Runner agentic loop (_run_impl) and turn orchestration
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Dict,
    List,
    Optional,
    Sequence,
    Union,
    cast,
)
from uuid import uuid4

from pydantic import BaseModel

from agentica.agent.goals import is_goal_generated_prompt
from agentica.agent.history_filter import _text_from_content_blocks, ensure_history_portable
from agentica.model.cost import CostTracker
from agentica.guardrails.agent import (
    normalize_input_for_guardrails,
    run_input_guardrails,
    run_output_guardrails,
)
from agentica.guardrails.core import GuardrailTriggered
from agentica.agent.hooks import RunHooks, _CompositeAgentHooks, _CompositeRunHooks
from agentica.memory import AgentRun
from agentica.middleware.base import (
    MiddlewareChain,
    ModelCallRequest,
)
from agentica.middleware.guardrail import GuardrailViolation
from agentica.model.base import Model
from agentica.model.loop_state import LoopState
from agentica.model.message import Message
from agentica.model.response import ContentFilterError, ModelResponse, ModelResponseEvent
from agentica.notify.wire import clip_text
from agentica.run.context import RunContext, RunSource, TaskAnchor
from agentica.run.events import (
    ReasoningDeltaEvent,
    RunEventType,
    TextDeltaEvent,
    emit_agent_event,
    event_from_dict,
)
from agentica.run.response import (
    AgentCancelledError,
    RunBreakReason,
    RunEvent,
    RunResponse,
)
from agentica.run.state import (
    RunState,
    reset_current_run_state,
    set_current_run_state,
)
from agentica.security.redact import redact_sensitive_text
from agentica.ticket import enter_ticket, reset_ticket_id
from agentica.tools.base import FunctionCall
from agentica.tools.helpers import files_unified_diff
from agentica.utils.langfuse_integration import (
    bound_langfuse_value,
    langfuse_observation_context,
    langfuse_trace_context,
)
from agentica.utils.log import _parent_run_id_var, _run_id_var, _short, logger
from agentica.utils.string import replace_invalid_utf8
from agentica.utils.tokens import count_tokens

if TYPE_CHECKING:
    from agentica.agent import Agent

from agentica.compression.evict import is_irreducible_prompt_too_long
from agentica.runner.multimodal_fallback import (
    downgrade_multimodal_messages,
    is_multimodal_unsupported_error,
    messages_carry_images,
)
from agentica.runner.retry_fallback import (
    RetryMixin,
    _http_status,
    _is_request_rejected,
    _retry_wait_seconds,
)
from agentica.runner.types import LoopBreak, ModelCallResult, ToolHandlingResult


def _tool_preview(tool_args: Optional[Dict[str, Any]]) -> Optional[str]:
    """Small identifier for an external status row, never a full write payload."""
    if not tool_args:
        return None
    for key in (
        "command",
        "path",
        "file_path",
        "query",
        "url",
        "label",
        "description",
    ):
        value = tool_args.get(key)
        if value not in (None, "", []):
            return clip_text(redact_sensitive_text(str(value), level="strict"))
    return None


def _sanitize_run_input(value: Any) -> Any:
    """Replace lone surrogates in ``run()`` / ``run_stream()`` payloads.

    CLI paste, browser JSON (``\\udce5``), and SDK Python strings can all
    carry U+D800–U+DFFF. UTF-8 encoding then blows up history, session logs,
    HTTP, and OTLP. Neighbors stay intact; each illegal code point becomes
    U+FFFD. Walks str / Message / dict content-or-text / lists, leaves
    everything else alone.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return replace_invalid_utf8(value)
    if isinstance(value, Message):
        value.content = _sanitize_run_input(value.content)
        return value
    if isinstance(value, dict):
        if "content" in value:
            value["content"] = _sanitize_run_input(value["content"])
        if "text" in value and isinstance(value["text"], str):
            value["text"] = replace_invalid_utf8(value["text"])
        return value
    if isinstance(value, list):
        return [_sanitize_run_input(item) for item in value]
    return value


class LoopMixin:
    """Extracted Runner methods."""

    agent: Any
    _build_langfuse_trace_input: Any
    _tool_records_from_messages: Any

    @staticmethod
    def _resolve_middleware_chain(agent: "Agent") -> Optional[MiddlewareChain]:
        chain = getattr(agent, "_middleware_chain", None)
        if chain is not None:
            return chain if chain else None
        mws = getattr(agent, "middleware", None)
        if mws:
            return MiddlewareChain(mws)
        return None

    @staticmethod
    async def _transform_messages_with_middleware(
        middleware_chain: Optional[MiddlewareChain],
        run_state: RunState,
        messages_for_model: List[Message],
    ) -> None:
        if middleware_chain is None or not middleware_chain.has_transform_messages:
            return
        transformed = await middleware_chain.transform_messages(
            run_state, list(messages_for_model)
        )
        if transformed is not None:
            messages_for_model[:] = [
                m if isinstance(m, Message) else Message.model_validate(m)
                for m in transformed
            ]

    async def _call_model_with_middleware(
        self,
        *,
        middleware_chain: Optional[MiddlewareChain],
        run_state: RunState,
        active_model: "Model",
        messages_for_model: List[Message],
        loop_state: "LoopState",
        agent: "Agent",
        stream: bool,
        after_content_filter: bool = False,
    ) -> ModelCallResult:
        if middleware_chain is None or not middleware_chain.has_wrap_model_call:
            if stream or after_content_filter:
                return await self._call_with_retry(
                    active_model,
                    messages_for_model,
                    loop_state,
                    agent,
                    stream=stream,
                    after_content_filter=after_content_filter,
                )
            return await self._call_with_retry(
                active_model,
                messages_for_model,
                loop_state,
                agent,
                stream=False,
            )

        call_start = len(messages_for_model)
        mw_req = ModelCallRequest(
            model=active_model,
            messages=messages_for_model,
            stream=stream,
            tools=getattr(active_model, "tools", None),
        )
        inner_call_box: List[ModelCallResult] = []

        async def _inner(req: ModelCallRequest) -> Any:
            nonlocal call_start
            req_swapped = req.messages is not messages_for_model
            if req_swapped:
                messages_for_model[:] = list(req.messages)
            call_start = len(messages_for_model)
            if req.stream or after_content_filter:
                mc = await self._call_with_retry(
                    req.model,
                    messages_for_model,
                    loop_state,
                    agent,
                    stream=req.stream,
                    after_content_filter=after_content_filter,
                )
            else:
                mc = await self._call_with_retry(
                    req.model,
                    messages_for_model,
                    loop_state,
                    agent,
                    stream=False,
                )
            inner_call_box.append(mc)
            if req_swapped:
                if req.stream and hasattr(mc.response, "__aiter__"):
                    orig_stream = mc.response

                    async def _sync_stream(
                        stream_it: Any = orig_stream,
                        target_req: ModelCallRequest = req,
                        start_idx: int = call_start,
                    ) -> AsyncIterator[Any]:
                        try:
                            async for chunk in stream_it:
                                yield chunk
                        finally:
                            if len(messages_for_model) > start_idx:
                                target_req.messages.extend(messages_for_model[start_idx:])

                    return _sync_stream()
                if len(messages_for_model) > call_start:
                    req.messages.extend(messages_for_model[call_start:])
            return mc.response

        mw_resp = await middleware_chain.wrap_model_call(run_state, mw_req, _inner)
        if inner_call_box:
            base_call = inner_call_box[-1]
            if stream:
                return ModelCallResult(
                    response=mw_resp,
                    used_model=base_call.used_model,
                    used_fallback=base_call.used_fallback,
                )
            final_resp = (
                mw_resp if isinstance(mw_resp, ModelResponse) else base_call.response
            )
            if isinstance(mw_resp, ModelResponse) and mw_resp is not base_call.response:
                last_asst = self._get_last_assistant_message(messages_for_model)
                if last_asst is not None and not last_asst.tool_calls:
                    last_asst.content = mw_resp.content
            return ModelCallResult(
                response=final_resp,
                used_model=base_call.used_model,
                used_fallback=base_call.used_fallback,
            )

        # Short-circuited by middleware without calling the underlying model.
        used_model = mw_req.model
        if stream:
            if isinstance(mw_resp, ModelResponse):
                async def _single_chunk_stream(
                    resp_obj: ModelResponse = mw_resp,
                ) -> AsyncIterator[ModelResponse]:
                    if len(messages_for_model) == call_start:
                        messages_for_model.append(
                            Message(
                                role="assistant",
                                content=resp_obj.content,
                                reasoning_content=resp_obj.reasoning_content,
                                finish_reason=resp_obj.finish_reason,
                            )
                        )
                    yield resp_obj

                return ModelCallResult(
                    response=_single_chunk_stream(),
                    used_model=used_model,
                    used_fallback=False,
                )
            return ModelCallResult(
                response=mw_resp,
                used_model=used_model,
                used_fallback=False,
            )

        final_resp = (
            mw_resp
            if isinstance(mw_resp, ModelResponse)
            else ModelResponse(content="" if mw_resp is None else str(mw_resp))
        )
        if len(messages_for_model) == call_start:
            messages_for_model.append(
                Message(
                    role="assistant",
                    content=final_resp.content,
                    reasoning_content=final_resp.reasoning_content,
                    finish_reason=final_resp.finish_reason,
                )
            )
        return ModelCallResult(
            response=final_resp,
            used_model=used_model,
            used_fallback=False,
        )

    @staticmethod
    def _response_has_tool_calls(messages: List[Message]) -> bool:
        """Check if the latest messages include tool call results.

        After Model.response()/response_stream() runs, any tool calls are
        executed and tool result messages are appended. We detect this by
        looking for tool-role messages after the last assistant message.
        """
        if not messages:
            return False
        # Walk backwards: if we find a tool message before an assistant message,
        # there were tool calls in this turn.
        for m in reversed(messages):
            if m.role == "tool":
                return True
            if m.role == "assistant":
                # Check if this assistant message has stop_after_tool_call
                if m.stop_after_tool_call:
                    return False
                # If assistant has tool_calls, tool results should follow
                if m.tool_calls:
                    return True
                return False
        return False

    @staticmethod
    def _check_death_spiral(messages: List[Message], state: "LoopState") -> bool:
        """Detect consecutive all-error tool turns (death spiral).

        Returns True if the death spiral threshold is reached.
        """
        # Find the latest batch of tool messages (after last assistant)
        tool_messages = []
        for m in reversed(messages):
            if m.role == "tool":
                tool_messages.append(m)
            elif m.role == "assistant":
                break

        if not tool_messages:
            return False

        all_errors = all(m.tool_call_error for m in tool_messages)
        if all_errors:
            state.consecutive_all_error_turns += 1
        else:
            state.consecutive_all_error_turns = 0

        return state.consecutive_all_error_turns >= state.death_spiral_threshold

    @staticmethod
    def _check_cost_budget(
        cost_tracker,
        max_cost_usd: Optional[float],
        subagent_cost_tracker=None,
    ) -> Optional[str]:
        """Check if the cost budget has been exceeded.

        Returns an error message if exceeded, None otherwise.
        """
        if max_cost_usd is None or (cost_tracker is None and subagent_cost_tracker is None):
            return None
        total = (cost_tracker.total_cost_usd if cost_tracker is not None else 0.0) + (
            subagent_cost_tracker.total_cost_usd if subagent_cost_tracker is not None else 0.0
        )
        if total >= max_cost_usd:
            return (
                f"Cost budget exceeded: ${total:.4f} >= ${max_cost_usd:.4f}. Stopping execution."
            )
        return None

    @staticmethod
    def _check_stop_after_tool_call(messages: List[Message]) -> bool:
        """Check if any recent message has stop_after_tool_call flag."""
        for m in reversed(messages):
            if m.stop_after_tool_call:
                return True
            if m.role == "assistant" and not m.tool_calls:
                break
        return False

    @staticmethod
    def _note_cut_off_tool_call(assistant_msg: Message, messages: List[Message]) -> None:
        """Tell the model a tool call was cut off by the output cap, and why.

        A reply that stops at ``length`` mid tool call leaves arguments that do
        not parse; the refusal alone reads as a JSON mistake, and the usual
        retry is the same oversized call. Seen: a 128K-token ``write_file``
        that took 951s and ended in a run of ``}``.
        """
        if assistant_msg.finish_reason != "length":
            return
        ids = {tc.get("id") for tc in assistant_msg.tool_calls or []}
        for m in reversed(messages):
            if m is assistant_msg:
                return
            if m.role == "tool" and m.tool_call_error and m.tool_call_id in ids:
                m.content = (
                    f"{m.content}\n\nThis call was cut off: the reply reached the output "
                    "token limit before its arguments were complete, so nothing ran. Do not "
                    "resend it whole. Split the content: write_file a first part, then add "
                    "the rest with apply_patch in several calls, each well under the limit."
                )
                logger.warning(
                    f"Tool call {m.tool_name} cut off at the output limit "
                    f"({len(str(assistant_msg.tool_calls))} chars of arguments)"
                )

    @staticmethod
    def _get_last_assistant_message(messages: List[Message]) -> Optional[Message]:
        """Get the last assistant message from the message list."""
        for m in reversed(messages):
            if m.role == "assistant":
                return m
        return None

    @staticmethod
    def _is_empty_reply(message: Message) -> bool:
        """True when an assistant turn carries nothing: no text, reasoning, tool call or audio."""
        content = message.content.strip() if isinstance(message.content, str) else message.content
        return not (
            content
            or message.reasoning_content
            or message.thinking
            or message.redacted_thinking
            or message.tool_calls
            or message.audio
        )

    @staticmethod
    def _has_visible_output(message: Message) -> bool:
        """True when the turn left something the user or the loop can act on.

        Reasoning is not that: it is never replayed as an answer, so a turn that
        is all reasoning is indistinguishable from no turn at all for the user.
        """
        return bool(
            _text_from_content_blocks(message.content).strip()
            or message.tool_calls
            or message.audio
        )

    @staticmethod
    def _reasoning_text(message: Message) -> str:
        """The turn's reasoning, whichever field the provider put it in."""
        for value in (message.reasoning_content, message.thinking, message.redacted_thinking):
            if isinstance(value, str) and value:
                return value
        return ""

    @staticmethod
    def _last_visible_continuation(messages: List[Message]) -> Optional[str]:
        """Latest non-empty text in the max_tokens continuation chain that ended the run.

        The chain is the assistant replies after the last tool round. A hop
        that spent its whole budget on reasoning has no text; when the final
        hop is such a hop, the answer would otherwise come back empty although
        an earlier hop wrote one (5056 characters, in one measured run).

        Hops are not joined. Of 11 real continuation boundaries (three
        providers), every one was cut mid-sentence; 3 re-emitted the tail of
        the previous hop verbatim (27-235 chars), 3 opened with meta text
        ("## 7. ... (continued)", "Continuing from where I left off."), and
        one of the overlaps restated a whole list item. A plain join shows the
        seam in 6 of 11; removing it means matching text, and a restatement in
        new words is out of reach even then. One segment never repeats itself.
        """
        for m in reversed(messages):
            if m.role == "tool" or (m.role == "assistant" and m.tool_calls):
                return None
            if m.role == "assistant" and isinstance(m.content, str) and m.content.strip():
                return m.content
        return None

    @staticmethod
    def _mark_output_truncated(agent: "Agent", messages: List[Message], loop_state: "LoopState") -> None:
        """Report a reply cut off at max_tokens instead of returning it as complete."""
        if not loop_state.output_truncated:
            return
        if not agent.run_response.content:
            agent.run_response.content = LoopMixin._last_visible_continuation(messages) or ""
        agent.run_response.break_reason = RunBreakReason.OUTPUT_TRUNCATED.value
        agent.run_response.break_message = (
            "The reply hit the output token limit (max_tokens) after "
            f"{loop_state.max_tokens_recovery_count} continuation attempt(s). `content` holds "
            "the last part that had visible text; earlier parts are in `messages`."
        )
        logger.warning(f"Agent '{agent.identifier}': {agent.run_response.break_message}")

    @staticmethod
    def _mark_empty_response(agent: "Agent", loop_state: "LoopState") -> None:
        """Report a run that ended on an empty provider reply instead of a deliberate stop."""
        if not loop_state.empty_response:
            return
        agent.run_response.break_reason = RunBreakReason.EMPTY_RESPONSE.value
        n = loop_state.empty_response_retry_limit + 1
        if loop_state.silent_reply:
            agent.run_response.break_message = (
                f"No visible reply {n} times (the model thought and then stopped "
                "without any text or tool call). Type continue or 继续."
            )
        else:
            agent.run_response.break_message = f"No reply {n} times. Type continue or 继续."
        logger.warning(f"Agent '{agent.identifier}': {agent.run_response.break_message}")

    @staticmethod
    def _empty_retry_delay_seconds(loop_state: "LoopState") -> float:
        base = loop_state.empty_response_retry_base_delay
        if base <= 0:
            return 0.0
        attempt = max(loop_state.empty_response_retry_count, 1)
        return min(base * (2 ** (attempt - 1)), 10.0) + random.uniform(0.0, 0.5)

    @staticmethod
    async def _try_switch_fallback_on_empty(
        agent: "Agent",
        messages: List[Message],
        loop_state: "LoopState",
        active_model: "Model",
        tried_model_ids: set[int],
    ) -> Optional["Model"]:
        """Switch to the next untried fallback model after exhausting empty-reply retries."""
        tried_model_ids.add(id(active_model))
        for candidate in agent._run_fallback_models or []:
            if id(candidate) in tried_model_ids:
                continue
            tried_model_ids.add(id(candidate))
            await RetryMixin._prepare_fallback_candidate(
                agent,
                candidate,
                agent.model,
                messages,
                loop_state,
                is_fallback=True,
            )
            loop_state.empty_response = False
            loop_state.empty_response_retry_count = 0
            logger.warning(
                f"[fallback] {active_model.id} returned empty reply after "
                f"{loop_state.empty_response_retry_limit + 1} attempts; "
                f"switching to fallback {candidate.id}"
            )
            return candidate
        return None

    @staticmethod
    def _record_empty_fallback_recovery(
        agent: "Agent",
        primary_id: str,
        used_model: "Model",
    ) -> None:
        agent.run_response.fallback_used = True
        agent.run_response.model = used_model.id
        logger.warning(
            f"[fallback.recovered] primary={primary_id} -> used={used_model.id} (trigger=empty_response)"
        )
        emit_agent_event(
            agent,
            {
                "type": "fallback.recovered",
                "agent_name": agent.name or "Agent",
                "primary_model": primary_id,
                "used_model": used_model.id,
                "trigger": "empty_response",
            },
            channel="main",
        )

    def _loop_safety_checks(
        self,
        messages: List[Message],
        loop_state: "LoopState",
        agent: "Agent",
    ) -> Optional["LoopBreak"]:
        """Run all per-turn safety checks.

        Returns a ``LoopBreak`` (structured reason + human message) when the loop
        must abort, or ``None`` to continue. The message is intentionally NOT
        appended to the assistant content — the Runner records it on
        ``RunResponse.break_reason`` / ``break_message`` so it never leaks into
        the user-facing reply.
        """
        if self._check_death_spiral(messages, loop_state):
            return LoopBreak(
                RunBreakReason.DEATH_SPIRAL.value,
                "All tool calls have failed repeatedly. Stopping to prevent infinite loop.",
            )

        if loop_state.max_turns is not None and loop_state.turn_count >= loop_state.max_turns:
            return LoopBreak(
                RunBreakReason.MAX_TURNS.value,
                f"Reached max_turns={loop_state.max_turns} limit. Returning results collected so far.",
            )

        if agent.model is not None:
            _sub_tracker = agent.run_response.subagent_cost_tracker if agent.run_response is not None else None
            _cost_msg = self._check_cost_budget(
                agent.model._cost_tracker,
                agent._run_max_cost_usd,
                subagent_cost_tracker=_sub_tracker,
            )
            if _cost_msg:
                return LoopBreak(RunBreakReason.COST_BUDGET.value, _cost_msg)

        return None

    @staticmethod
    def _maybe_inject_budget_wrapup(messages: List[Message], loop_state: "LoopState") -> bool:
        """Inject a one-shot wrap-up notice before run_timeout or max_turns hits.

        Gives long-horizon runs a runway to stop repetitive retries, finish any
        in-progress deliverables, and emit a complete final answer instead of
        being hard-cancelled mid-tool-loop with an empty reply.
        """
        if loop_state.wrapup_nudged:
            return False

        reason: Optional[str] = None
        if loop_state.run_timeout is not None and loop_state.run_timeout >= 30.0:
            elapsed = time.monotonic() - loop_state.run_start_monotonic
            if elapsed >= loop_state.run_timeout * 0.75:
                remaining = max(1, int(loop_state.run_timeout - elapsed))
                reason = f"~{remaining}s remaining before the run timeout"
        if (
            reason is None
            and loop_state.max_turns is not None
            and loop_state.max_turns >= 3
            and loop_state.turn_count >= loop_state.max_turns - 2
        ):
            turns_left = max(1, loop_state.max_turns - loop_state.turn_count)
            reason = f"only {turns_left} turn(s) remaining before max_turns={loop_state.max_turns}"

        if reason is None:
            return False

        loop_state.wrapup_nudged = True
        notice = Message(
            role="user",
            content=(
                f"[Budget notice: {reason}] Stop further exploratory retries, "
                "scraping loops, or repeated fine-tuning now. Finalize any required "
                "output files using the data you already have, verify they exist, "
                "and return your complete final answer summarizing your results "
                "and listing all created files."
            ),
        )
        notice._injected = True
        notice._runtime_notice = True
        messages.append(notice)
        logger.info(f"[budget_wrapup] Injected wrap-up notice ({reason})")
        return True

    @staticmethod
    def _loop_post_response(
        messages: List[Message],
        model: "Model",
        loop_state: "LoopState",
        had_tool_calls: bool,
    ) -> bool:
        """Check if the agentic loop should continue after a response.

        Returns True to continue looping, False to break.
        """
        reply = LoopMixin._get_last_assistant_message(messages)
        empty_reply = reply is not None and LoopMixin._is_empty_reply(reply)
        if reply is None or LoopMixin._has_visible_output(reply):
            loop_state.empty_response_retry_count = 0

        if not had_tool_calls:
            # Max-tokens recovery.
            _finish = model.last_finish_reason
            if _finish == "length" and loop_state.max_tokens_recovery_count < loop_state.max_tokens_recovery_limit:
                loop_state.max_tokens_recovery_count += 1
                truncated = LoopMixin._get_last_assistant_message(messages)
                if truncated is not None and truncated.content:
                    nudge = Message(role="user", content="Continue from where you left off.")
                    nudge._injected = True
                    nudge._runtime_notice = True
                    messages.append(nudge)
                    recovery = "continue"
                elif (
                    truncated is not None
                    and "output_tokens" in truncated.metrics
                    and model.raise_output_cap(truncated.metrics["output_tokens"])
                ):
                    # The whole budget went to reasoning and the cap can go up:
                    # re-send the same request with more room. The empty turn is
                    # dropped on the wire. Replaying the run that hit this
                    # (a034fa4c, 144K tokens, gateway default cap 20000) with the
                    # cap doubled and no added prompt: 6/6 produced a tool call.
                    recovery = "raised output cap"
                else:
                    # Reasoning-only truncation at a cap that cannot go up (user
                    # configured, or already the model's ceiling). Reasoning is
                    # not replayed, so "Continue" makes the model redo the same
                    # analysis and run out again. This prompt does not stop it
                    # spending the budget; what it buys is visible output inside
                    # it, which the branch above can then continue. It does not
                    # mention reasoning: in that replay, all 8 content_filter
                    # replies came from wording that did (8/30), none from the
                    # other arms (0/38).
                    messages.append(Message(
                        role="user",
                        content=(
                            "Your previous response ran out of output tokens before it "
                            "produced any text or tool call, and none of it was kept. Do "
                            "not start the analysis over. Take the next concrete step now: "
                            "call a tool, or write the answer."
                        ),
                    ))
                    recovery = "next-step prompt"
                logger.debug(
                    f"[loop] max_tokens recovery #{loop_state.max_tokens_recovery_count}: {recovery}"
                )
                return True  # continue
            if _finish == "length":
                loop_state.output_truncated = True
            elif reply is not None and not LoopMixin._has_visible_output(reply) and _finish != "content_filter":
                # Nothing the user can read came back, and no tool call either.
                # Two shapes with one meaning: this turn is not an answer.
                #   - truly empty: HTTP 200 with nothing in it (seen from an LLM
                #     proxy after a long idle: 5 of 494 requests in one session,
                #     no exception, no error status). No retry layer fires on a
                #     clean empty stream, and ending here looks exactly like the
                #     model deciding it was done. Re-send the same request; the
                #     empty turn stays in the history (it holds the call's usage)
                #     and is skipped on the wire, so the retry sends what the
                #     failed call sent.
                #   - thinking only: the provider streamed reasoning and then
                #     stopped with no text and no tool call (one measured turn:
                #     12835 output tokens, 94s, zero text; the run ended as
                #     "<no reply>" and the turn left no trace in the log).
                #     Reasoning is never replayed as an answer, so a naked re-send
                #     asks for the same analysis again and can spend another full
                #     turn on it; ask for the next step instead.
                if loop_state.empty_response_retry_count < loop_state.empty_response_retry_limit:
                    loop_state.empty_response_retry_count += 1
                    if empty_reply:
                        logger.warning(
                            f"[loop] empty response from provider (no content, no tool call, "
                            f"finish_reason={_finish!r}); retry "
                            f"{loop_state.empty_response_retry_count}/{loop_state.empty_response_retry_limit}"
                        )
                    else:
                        nudge = Message(role="user", content=(
                            "Your previous response ended without any text and without a "
                            "tool call, so nothing of it reached me. Do not start the "
                            "analysis over. Take the next concrete step now: call a tool, "
                            "or write the answer."
                        ))
                        nudge._injected = True
                        nudge._runtime_notice = True
                        messages.append(nudge)
                        logger.warning(
                            f"[loop] provider returned a reply with no visible output "
                            f"(no text, no tool call, "
                            f"{len(LoopMixin._reasoning_text(reply))} reasoning chars, "
                            f"finish_reason={_finish!r}); asked for the next step "
                            f"{loop_state.empty_response_retry_count}/"
                            f"{loop_state.empty_response_retry_limit}"
                        )
                    return True  # continue
                loop_state.empty_response = True
                loop_state.silent_reply = not empty_reply
            logger.debug(f"[loop] exit: no tool_calls, finish_reason={_finish!r}, turn={loop_state.turn_count}")
            return False  # break

        # Check stop_after_tool_call
        for m in reversed(messages):
            if m.stop_after_tool_call:
                logger.debug(f"[loop] exit: stop_after_tool_call on {m.tool_name!r}, turn={loop_state.turn_count}")
                return False  # break
            if m.role == "assistant" and not m.tool_calls:
                break
        return True  # continue (tool calls processed, loop again)

    async def _execute_tool_calls(
        self,
        function_calls: List[FunctionCall],
        function_call_results: List[Message],
        agent: "Agent",
        model: "Model",
        tool_role: str = "tool",
        stream: bool = False,
    ) -> AsyncIterator[ModelResponse]:
        """Execute parsed tool calls with hooks, yielding ModelResponse events.

        This is the Runner-owned tool execution method. It wraps Model.run_function_calls()
        with proper hook dispatch using the Agent reference directly (no _agent_ref needed).
        """
        tool_observations: Dict[int, tuple[Any, Any]] = {}

        def _emit_tool_event(
            event: str,
            function_call: FunctionCall,
            ok: Optional[bool],
            duration_seconds: Optional[float],
            error: Optional[str],
        ) -> None:
            payload: Dict[str, Any] = {
                "tool_name": function_call.function.name,
                "tool_call_id": function_call.call_id or "",
            }
            preview = _tool_preview(function_call.arguments)
            if preview:
                payload["preview"] = preview
            if event == "started":
                observation_context = langfuse_observation_context(
                    name=function_call.function.name,
                    as_type="tool",
                    input_data=bound_langfuse_value(function_call.arguments),
                    metadata={"tool_call_id": function_call.call_id or ""},
                )
                observation = observation_context.__enter__()
                tool_observations[id(function_call)] = (
                    observation_context,
                    observation,
                )
                self._emit_event(RunEventType.tool_started, payload)
                return
            payload["ok"] = bool(ok)
            payload["duration_seconds"] = duration_seconds
            if error:
                payload["error"] = clip_text(
                    redact_sensitive_text(error, level="strict")
                )
            active_observation = tool_observations.pop(id(function_call), None)
            if active_observation is not None:
                observation_context, observation = active_observation
                if error:
                    observation.set_output({"error": payload["error"]})
                    observation.update(level="ERROR", status_message=payload["error"])
                else:
                    observation.set_output(bound_langfuse_value(function_call.result))
                observation.set_metadata("tool_call_id", function_call.call_id or "")
                observation.set_metadata("duration_seconds", duration_seconds)
                observation.set_metadata("ok", bool(ok))
                observation_context.__exit__(None, None, None)
            self._emit_event(RunEventType.tool_completed, payload)

        try:
            async for tool_response in model.run_function_calls(
                function_calls=function_calls,
                function_call_results=function_call_results,
                tool_role=tool_role,
                tool_event_callback=_emit_tool_event,
            ):
                yield tool_response
        finally:
            for observation_context, observation in tool_observations.values():
                observation.update(
                    level="ERROR",
                    status_message="Tool execution ended without a completion event",
                )
                observation_context.__exit__(None, None, None)

    def _prepare_runner_tool_calls(
        self,
        messages: List[Message],
        model: "Model",
    ) -> Optional[tuple[bool, List[FunctionCall], Dict[str, Any]]]:
        """Parse the last assistant message's tool calls for runner execution.

        Returns ``None`` when the assistant message has no tool calls, or
        ``(True, function_calls, provider_metadata)`` otherwise.
        """
        assistant_msg = self._get_last_assistant_message(messages)
        if assistant_msg is None or not assistant_msg.tool_calls:
            return None
        function_calls, provider_metadata = model.parse_tool_calls(assistant_msg, messages, tool_role="tool")
        self._note_cut_off_tool_call(assistant_msg, messages)
        return True, function_calls, provider_metadata

    async def _check_safety_and_recover(
        self,
        messages_for_model: List[Message],
        loop_state: LoopState,
        agent: "Agent",
    ) -> Optional[tuple[bool, Optional[ModelResponse]]]:
        """Run loop safety checks; on break, attempt fallback recovery.

        Returns ``None`` if safe to continue, or ``(True, recovery_response)``
        when the loop should abort (possibly with a fallback-generated answer).
        """
        _loop_break = self._loop_safety_checks(messages_for_model, loop_state, agent)
        if not _loop_break:
            return None
        agent.run_response.break_reason = _loop_break.reason
        agent.run_response.break_message = _loop_break.message
        logger.warning(
            f"Agent '{agent.identifier}': loop aborted "
            f"({_loop_break.reason}) — {_loop_break.message}"
        )
        _recovery = await self._recover_with_fallback(
            messages_for_model,
            loop_state,
            agent,
            _loop_break.reason,
        )
        if _recovery is not None:
            agent.run_response.fallback_used = True
            if loop_state.last_used_model_id is not None:
                agent.run_response.model = loop_state.last_used_model_id
        return True, _recovery

    async def _advance_turn_or_break(
        self,
        *,
        agent: "Agent",
        messages_for_model: List[Message],
        active_model: "Model",
        model_response: ModelResponse,
        loop_state: LoopState,
        had_tool_calls: bool,
        tried_empty_models: set[int],
        fallback_transaction_model: Optional["Model"],
        fallback_transaction_marker: Optional[Message],
        empty_fallback_primary_id: Optional[str],
        fallback_compacted_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[bool, Optional["Model"], Optional[Message], Optional[str]]:
        """Evaluate post-response continuation, empty-reply delay/fallback, and budget wrap-up.

        Returns ``(should_break, fallback_transaction_model, fallback_transaction_marker, empty_fallback_primary_id)``.
        """
        should_continue = self._loop_post_response(
            messages_for_model,
            active_model,
            loop_state,
            had_tool_calls,
        )
        if (
            empty_fallback_primary_id is not None
            and loop_state.empty_response_retry_count == 0
            and not loop_state.empty_response
        ):
            self._record_empty_fallback_recovery(agent, empty_fallback_primary_id, active_model)
            empty_fallback_primary_id = None
        if should_continue and not had_tool_calls and loop_state.empty_response_retry_count > 0:
            _delay = self._empty_retry_delay_seconds(loop_state)
            if _delay > 0:
                await asyncio.sleep(_delay)
                agent._check_cancelled()
        if should_continue and had_tool_calls:
            self._maybe_inject_budget_wrapup(messages_for_model, loop_state)
        if not should_continue:
            if loop_state.empty_response:
                _next_fb = await self._try_switch_fallback_on_empty(
                    agent,
                    messages_for_model,
                    loop_state,
                    active_model,
                    tried_empty_models,
                )
                if _next_fb is not None:
                    if empty_fallback_primary_id is None:
                        empty_fallback_primary_id = active_model.id
                    return False, _next_fb, fallback_transaction_marker, empty_fallback_primary_id
            if (
                not loop_state.empty_response
                and fallback_transaction_model is not None
                and fallback_transaction_marker is not None
            ):
                compacted = self._compact_fallback_transaction(
                    messages_for_model,
                    fallback_transaction_marker,
                    model_response,
                    fallback_transaction_model,
                )
                if fallback_compacted_tools is not None:
                    fallback_compacted_tools.extend(compacted)
                fallback_transaction_model = None
                fallback_transaction_marker = None
            return True, fallback_transaction_model, fallback_transaction_marker, empty_fallback_primary_id
        return False, fallback_transaction_model, fallback_transaction_marker, empty_fallback_primary_id

    async def _handle_tool_calls_in_runner(
        self,
        messages: List[Message],
        agent: "Agent",
        model: "Model",
        stream: bool = False,
    ) -> ToolHandlingResult:
        """Check for tool calls in the last assistant message, execute them, format results."""
        prepared = self._prepare_runner_tool_calls(messages, model)
        if prepared is None:
            return ToolHandlingResult(False, [])
        _, function_calls, provider_metadata = prepared
        if not function_calls:
            # All tool calls had errors (already appended to messages by parse_tool_calls)
            return ToolHandlingResult(True, [])

        # Log what the LLM asked for this turn — primary signal when diagnosing
        # "tool loop too many iterations" or "model keeps retrying the same tool".
        if logger.isEnabledFor(10):  # logging.DEBUG == 10
            _names = [fc.function.name for fc in function_calls]
            _first_args = {}
            if function_calls:
                _args = function_calls[0].arguments or {}
                if isinstance(_args, dict):
                    _first_args = {
                        k: (str(v)[:80] + "..." if len(str(v)) > 80 else v) for k, v in list(_args.items())[:3]
                    }
            logger.debug(f"[tool-calls] LLM requested {len(function_calls)} tool(s): {_names} first_args={_first_args}")

        # Execute tool calls
        function_call_results: List[Message] = []
        tool_role = provider_metadata.get("tool_role", "tool")
        try:
            async for _tool_resp in self._execute_tool_calls(
                function_calls=function_calls,
                function_call_results=function_call_results,
                agent=agent,
                model=model,
                tool_role=tool_role,
                stream=stream,
            ):
                pass  # Events consumed by streaming loop if needed
        finally:
            # Format and append results even on abort/cancel so tool_use never orphans.
            model.format_tool_results(function_call_results, messages, provider_metadata)
        return ToolHandlingResult(True, self._tool_records_from_messages(function_call_results))

    async def _handle_tool_calls_in_runner_stream(
        self,
        messages: List[Message],
        agent: "Agent",
        model: "Model",
    ) -> AsyncIterator[ModelResponse]:
        """Streaming version: execute tool calls and yield ModelResponse events.

        Yields tool_call_started / tool_call_completed events for streaming consumers.
        Returns after all tool calls are done.
        """
        prepared = self._prepare_runner_tool_calls(messages, model)
        if prepared is None:
            return
        _, function_calls, provider_metadata = prepared
        if not function_calls:
            return

        function_call_results: List[Message] = []
        tool_role = provider_metadata.get("tool_role", "tool")
        # The assistant(tool_use) message is already in ``messages`` (appended by
        # the model's stream consumer); its tool_result is only appended below,
        # after every tool has run. A cancel/abort inside that window used to
        # leave the tool_use unanswered forever, and every later request in the
        # run re-sent that orphan -- Anthropic 400s with "`tool_use` ids were
        # found without `tool_result` blocks", OpenAI chat and Responses reject
        # it too. The window is provider-independent, so close it here: make
        # "tool_use is in the array" and "its results are in the array" one
        # atomic unit by always formatting results on the way out, including
        # when the caller throws CancelledError into this generator.
        #
        # Results collected so far are still formatted: run_function_calls
        # appends each result to ``function_call_results`` as it completes, and
        # format_tool_results pads any call that never produced one, so the
        # emitted round always answers every id the assistant issued. That
        # padding is implemented on the base Model (and by Claude for its block
        # shape), so it holds on every provider path -- do not narrow it to one
        # provider on the assumption that the per-request sanitize_messages will
        # cover the rest.
        try:
            async for tool_resp in self._execute_tool_calls(
                function_calls=function_calls,
                function_call_results=function_call_results,
                agent=agent,
                model=model,
                tool_role=tool_role,
                stream=True,
            ):
                yield tool_resp
        finally:
            model.format_tool_results(function_call_results, messages, provider_metadata)

    def _persist_and_notify_user_message(
        self,
        agent: "Agent",
        message: Any,
        user_messages: List[Message],
    ) -> None:
        self._persist_turn_user_message(agent, message, user_messages)
        cb = agent._run_on_user_logged
        if (
            cb is not None
            and agent._session_log is not None
            and agent._session_log._turn_user_uuid is not None
            and agent._session_log._last_append_ok
        ):
            agent._run_on_user_logged = None
            cb()

    async def _run_impl(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        stream: bool = False,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        stream_intermediate_steps: bool = False,
        save_response_to_file: Optional[str] = None,
        hooks: Optional[RunHooks] = None,
        enabled_tools: Optional[List[str]] = None,
        enabled_skills: Optional[List[str]] = None,
        source: RunSource = RunSource.sdk,
        _run_state: Optional[RunState] = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunResponse]:
        """Unified execution engine.

        This is the ONLY core runtime for base `Agent`.

        - Non-streaming users should call `run()` (which consumes this generator).
        - Streaming users should call `run_stream()` (which returns this generator).

        All LLM calls within this run are grouped under a single Langfuse trace (if enabled).

        Args:
            message: Primary user input for this turn. In message mode the
                Runner sends ``[system] + [working_memory.history] + [message]``.
            messages: Full transcript for this run. Mutually exclusive with
                ``message``. In messages mode the Runner sends
                ``[system] + [messages]`` and does not append working memory
                history or persist the transcript back into working memory.

        Final message order sent to the model:
            * message mode:  [system_message] + [history] + [message]
            * messages mode: [system_message] + [messages]
        """
        agent = self.agent
        message = _sanitize_run_input(message)
        if messages is not None:
            messages = [_sanitize_run_input(m) for m in messages]

        # Pre-generate this run's id and bind it to the log ContextVar *before*
        # any log records are emitted. Every log line for this run (including
        # the ``[user] -> ...`` chat line, tool calls, and any child asyncio
        # Tasks that inherit our Context) will carry a ``run=<8hex>`` prefix,
        # letting concurrent runs be reconstructed from a shared log file.
        #
        # We deliberately do NOT reset the ContextVar on exit: wrapping the
        # entire async-generator body in try/finally is more surgery than the
        # benefit warrants, and the three public entry points (``run``,
        # ``arun``, ``run_stream``) already give clean isolation for typical
        # usage — ``run`` starts a fresh event loop, and separate ``arun``
        # calls typically run on their own asyncio Tasks. Users who chain
        # multiple ``arun`` calls on the *same* Task and need strict per-run
        # isolation can wrap them in ``agentica.utils.log.bind_run_context``.
        run_state = _run_state if _run_state is not None else RunState()
        run_state._target_agent = agent
        run_state.run_input = message if message is not None else messages
        run_state.run_max_cost_usd = agent._run_max_cost_usd
        run_state.run_timeout = agent._run_timeout
        run_state.run_max_turns = agent._run_max_turns
        run_state.run_fallback_models = list(agent._run_fallback_models)
        run_state.run_fallback_on_break = agent._run_fallback_on_break
        run_state.run_automated_input = agent._run_automated_input
        run_state.run_channel = agent._run_channel
        run_state.run_input_meta = agent._run_input_meta
        run_state.run_ticket_id = agent._run_ticket_id
        run_state.run_on_user_logged = agent._run_on_user_logged
        run_state.run_max_api_retry = agent._run_max_api_retry
        run_state.enabled_tools = enabled_tools
        run_state.enabled_skills = enabled_skills
        agent._active_run_state = run_state

        _pregen_run_id = run_state.run_id
        _run_id_var.set(_short(_pregen_run_id))
        if agent._parent_run_id:
            _parent_run_id_var.set(_short(agent._parent_run_id))

        async def _run_core() -> AsyncIterator[RunResponse]:  # pyright: ignore[reportGeneralTypeIssues] - main agent loop is intentionally centralized.
            # Guard: warn if this agent instance is already running concurrently.
            # Agent is not thread-safe — concurrent runs share mutable state
            # (run_id, run_response, _run_hooks, _enabled_tools, model.functions).
            # Parallel callers use Agent.clone() to get an isolated copy.
            if agent._running:
                logger.warning(
                    f"Agent '{agent.identifier}' is already running. "
                    "Concurrent reuse of the same Agent instance is not safe — "
                    "run_id, run_response, and model state will be overwritten. "
                    "Create a separate Agent instance for concurrent execution."
                )

            # Guard: early return if no input provided
            if message is not None and messages is not None:
                raise ValueError("message and messages are mutually exclusive")
            if messages is not None and (audio is not None or images is not None or videos is not None):
                raise ValueError("audio/images/videos can only be used with message, not messages")

            if message is None and (messages is None or len(messages) == 0):
                logger.warning(
                    f"Agent '{agent.identifier}' called with no message and no messages. Returning empty response."
                )
                yield RunResponse(
                    run_id=str(uuid4()),
                    agent_id=agent.agent_id,
                    content="",
                    event=RunEvent.run_response.value,
                )
                return

            # Open the steering window under _steer_lock (flips _running True
            # and clears any stale guidance from a prior run). Keeps steer()'s
            # accept/reject decision atomic w.r.t. run start/end.
            agent._begin_steer_window()
            run_state.running = True
            # CHAT-level lines are the conversation flow record. Print the
            # full user message — turn boundaries are *the* thing to keep at
            # CHAT level, so truncating them defeats the purpose of the level.
            #
            # messages mode note: when the caller supplies a pre-built transcript
            # via ``messages=[...]`` (message is None), we surface the last
            # user-role entry so CHAT logs still show what the user just said
            # this turn — otherwise every messages-mode run would log
            # ``<no message>`` and mask the real inbound content. dict/Message
            # element shapes are both handled; content may be a plain string or
            # a multimodal list (image_url / audio / video parts) — we render
            # multimodal lists as a compact tag so the transcript stays scannable.
            if message is not None:
                _chat_preview = str(message)
            elif messages:
                _last_user_content = None
                for _m in reversed(messages):
                    _role = _m.role if isinstance(_m, Message) else _m.get("role")
                    if _role != "user":
                        continue
                    _last_user_content = (
                        _m.content if isinstance(_m, Message) else _m.get("content")
                    )
                    break
                if isinstance(_last_user_content, list):
                    _parts = []
                    for _p in _last_user_content:
                        _ptype = _p.get("type") if isinstance(_p, dict) else None
                        if _ptype == "text":
                            _parts.append(_p.get("text", ""))
                        elif _ptype:
                            _parts.append(f"[{_ptype}]")
                        else:
                            _parts.append(str(_p))
                    _chat_preview = " ".join(p for p in _parts if p)
                elif _last_user_content is None:
                    _chat_preview = f"<messages len={len(messages)}, no user role>"
                else:
                    _chat_preview = str(_last_user_content)
            else:
                _chat_preview = "<no message>"
            logger.chat(f"[user] -> {agent.identifier}: {_chat_preview}")
            # Capture asyncio handles so cancel() can hard-cancel from another thread
            try:
                agent._run_loop = asyncio.get_running_loop()
                agent._run_task = asyncio.current_task()
                run_state.run_loop = agent._run_loop
                run_state.run_task = agent._run_task
            except RuntimeError:
                pass
            # SDK-first run lifecycle (arch_v5.md Phase 0/1/3):
            # build RunContext + TaskAnchor BEFORE any try/except so the
            # original goal is anchored from the very first event we emit.
            #
            # TaskAnchor is *session-scoped*, not run-scoped. The first run of
            # a session pins the user's original goal; subsequent runs in the
            # same session reuse it so retrieval and the prompt's "Original
            # Task" block stay stable across multi-turn conversations.
            # When session_id changes, the anchor resets so a brand-new
            # conversation can establish its own original task.
            if agent.task_anchor is None or agent._anchor_session_id != agent.session_id:
                # Standing-goal awareness (P1 S1): if the session has a
                # persisted ACTIVE goal, bind the anchor to it instead of
                # the (possibly transient) current message. This makes goal
                # semantics work for any SDK entry point — gateway, ACP,
                # cron, scripts — not just the CLI.
                _persisted_goal: Optional[Dict[str, Any]] = None
                if agent._session_log is not None:
                    try:
                        _persisted_goal = agent._session_log.load_goal()
                    except Exception as exc:  # pragma: no cover - I/O edge
                        logger.debug("load_goal failed at run start: %s", exc)
                        _persisted_goal = None

                if (
                    _persisted_goal is not None
                    and _persisted_goal.get("status") == "active"
                    and _persisted_goal.get("objective")
                ):
                    objective = str(_persisted_goal["objective"])
                    agent.task_anchor = TaskAnchor(
                        goal=objective,
                        source_query=objective,
                        source="goal",
                    )
                else:
                    # source defaults to "message" — not rendered into the
                    # system prompt, only used as a retrieval query. See
                    # TaskAnchor.to_prompt_block for the gate.
                    anchor_input = message
                    if anchor_input is None and messages:
                        for candidate in reversed(messages):
                            if isinstance(candidate, Message) and candidate.role == "user":
                                anchor_input = candidate
                                break
                            if isinstance(candidate, dict) and candidate.get("role") == "user":
                                anchor_input = candidate
                                break
                    agent.task_anchor = TaskAnchor.from_message(anchor_input)
                agent._anchor_session_id = agent.session_id
            _anchor = agent.task_anchor

            _run_source = RunSource.subagent if agent._parent_run_id else source
            _run_ctx = RunContext(
                run_id=_pregen_run_id,
                session_id=agent.session_id,
                parent_run_id=agent._parent_run_id,
                agent_id=agent.agent_id,
                source=_run_source,
                task_anchor=_anchor,
            )
            agent.run_context = _run_ctx
            agent.run_id = _run_ctx.run_id
            run_state.run_context = _run_ctx
            _restore_guidance_after_run = False
            _saved_tool_policy_prompts: List[str] = []
            _saved_session_guidance_prompts: List[str] = []
            _saved_session_guidance_snapshot: Optional[str] = None
            middleware_chain = self._resolve_middleware_chain(agent)
            _mw_run_end_called = False
            _mw_event_unsub: Optional[Any] = None
            _mw_event_tasks: List[asyncio.Task[Any]] = []
            if middleware_chain is not None and middleware_chain.has_on_event and hasattr(agent, "subscribe"):
                def _on_bus_event_for_middleware(payload: Any) -> None:
                    typed = (
                        event_from_dict(payload, run_id=run_state.run_id)
                        if isinstance(payload, dict)
                        else payload
                    )
                    if typed is None:
                        return
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        return
                    task = loop.create_task(middleware_chain.on_event(run_state, typed))
                    _mw_event_tasks.append(task)

                _mw_event_unsub = agent.subscribe(_on_bus_event_for_middleware, channel="main")
            try:  # R-01 fix: ensure _running is reset on any exception
                agent._is_streaming = stream and agent.is_streamable
                agent.stream_intermediate_steps = stream_intermediate_steps and agent._is_streaming
                run_state.stream = agent._is_streaming
                run_state.stream_intermediate_steps = agent.stream_intermediate_steps
                agent.run_response = RunResponse(
                    run_id=agent.run_id,
                    agent_id=agent.agent_id,
                    session_id=agent.session_id,
                )
                run_state.run_response = agent.run_response
                agent._hook_recorder.reset()
                # Guards the cancel handler: once the success path has persisted
                # this turn to working_memory, a Ctrl+C during the post-completion
                # hooks must NOT re-persist (which would double-add the exchange
                # and wrongly stamp an interruption marker on a finished answer).
                _memory_persisted = False
                # Bound before anything can raise so the cancel / failure
                # handlers below can always read them, however early the run
                # dies. An empty `user_messages` is the signal that the turn
                # never reached message assembly and holds nothing to preserve.
                system_message: Optional[Message] = None
                user_messages: List[Message] = []
                messages_for_model: List[Message] = []
                num_input_messages = 0
                model_response = ModelResponse(content="")
                loop_state = LoopState(
                    max_turns=(
                        agent._run_max_turns
                        if agent._run_max_turns is not None
                        else agent._max_turns
                    ),
                    max_api_retry=agent._run_max_api_retry,
                    run_timeout=agent._run_timeout,
                    run_start_monotonic=time.monotonic(),
                )
                _run_ctx.mark_running()
                _started_payload: Dict[str, Any] = {
                    "agent_name": agent.name or "Agent",
                    "source_query": _anchor.source_query,
                    "session_id": agent.session_id,
                }
                # The user's message **for this turn**, which is NOT
                # ``source_query``: that one is the session anchor, pinned to the
                # first message on purpose so retrieval and the "Original Task"
                # block stay stable across a multi-turn conversation. A consumer
                # showing "what did the user just ask" needs this one — given
                # only the anchor, a desktop card keeps displaying the session's
                # first question while the agent answers the third, and nothing
                # about that looks stale.
                #
                # Extraction is reused from ``from_message`` rather than written
                # again: it already copes with ``message`` being a str, a dict or
                # a Message, and a second coercion is the same thing twice.
                # Empty on a goal-driven turn (there is no user message then),
                # in which case the key is left out and consumers fall back to
                # ``source_query`` themselves.
                _turn_prompt = TaskAnchor.from_message(message).source_query
                if _turn_prompt:
                    _started_payload["prompt"] = _turn_prompt
                # The model this session actually runs, so a desktop can label
                # the card. ``agent.model`` is None on paths that never bound
                # one; omitting it is better than sending "unknown".
                if agent.model is not None:
                    _started_payload["model"] = agent.model.id
                self._emit_event(RunEventType.run_started, _started_payload)

                # --- Session resume (CC-style JSONL) ---
                # On first run, if a session log exists AND working_memory has
                # not already been hydrated (e.g. by `/resume` in the CLI, which
                # eagerly loads history), replay messages from the last compact
                # boundary into working_memory as reconstructed AgentRuns so the
                # prompt builder (get_messages_from_last_n_runs) actually sees
                # them. Just appending to working_memory.messages is not enough
                # — that field is for archive/trim, not prompt assembly.
                if (
                    agent._session_log is not None
                    and agent._session_log.exists()
                    and len(agent.working_memory.runs) == 0
                    and len(agent.working_memory.messages) == 0
                ):
                    # model= lets the log distrust a compact boundary written
                    # under another lineage (model/branch change): it replays
                    # the canonical transcript instead of the stale summary.
                    _m = getattr(agent, "model", None)
                    # A previous process may have been killed mid-turn (in-turn
                    # writes land as they happen). Close that turn before
                    # replaying it, or the resumed history ends on a question
                    # with no answer.
                    agent._session_log.seal_incomplete_turn()
                    resumed_messages = agent._session_log.load(
                        model=getattr(_m, "id", None) if _m is not None else None
                    )
                    if resumed_messages:
                        runs_built = agent.working_memory.hydrate_runs_from_history(resumed_messages)
                        logger.debug(
                            f"Session resumed from JSONL: {len(resumed_messages)} messages, "
                            f"{runs_built} runs reconstructed"
                        )

                # --- Initialise CostTracker for this run ---
                _cost_tracker = CostTracker()
                agent.run_response.cost_tracker = _cost_tracker
                agent.run_response.subagent_cost_tracker = None

                # Set query-level tool/skill filtering before prompt assembly.
                # A per-run enabled_skills whitelist is a semantic contract, so
                # the advertised skill catalogue must match the execution gate.
                # Re-render only for that explicit override; ordinary skill usage
                # ranking remains session-frozen for cache stability.
                agent._enabled_tools = enabled_tools
                agent._enabled_skills = enabled_skills
                if enabled_skills is not None:
                    _restore_guidance_after_run = True
                    _saved_tool_policy_prompts = list(agent._tool_policy_prompts)
                    _saved_session_guidance_prompts = list(agent._session_guidance_prompts)
                    _saved_session_guidance_snapshot = agent._session_guidance_snapshot
                    agent.refresh_tool_system_prompts()
                    agent._session_guidance_snapshot = None

                # --- Freeze prompt snapshots on first run (prompt cache stability) ---
                # Hermes-style: freeze everything the system prompt reads from
                # live state at session start so its bytes stay identical across
                # turns. The skills block is agent-side and has no workspace to
                # depend on, so it is frozen unconditionally.
                agent.freeze_session_guidance()
                if (
                    agent.workspace is not None
                    and agent.workspace.exists()
                    and (
                        agent.workspace.get_frozen_context() is None
                        or agent.workspace.get_frozen_experiences(agent.session_id) is None
                    )
                ):
                    # Use the run's TaskAnchor as the freeze query so memory
                    # retrieval is bound to the *original* goal, not whatever
                    # `message` happens to be on subsequent runs.
                    await agent.workspace.freeze_snapshots(
                        query=_anchor.source_query,
                        experience_limit=agent.experience_config.max_experiences_in_prompt,
                        session_id=agent.session_id,
                    )

                # Merge default run hooks (e.g. auto-archive) with user-provided hooks
                effective_hooks = None
                if hooks is not None and agent._default_run_hooks is not None:
                    effective_hooks = _CompositeRunHooks([agent._default_run_hooks, hooks])
                elif hooks is not None:
                    effective_hooks = hooks
                elif agent._default_run_hooks is not None:
                    effective_hooks = agent._default_run_hooks
                if effective_hooks is not None:
                    agent._run_hooks = effective_hooks
                    run_state.run_hooks = effective_hooks

                # Wire HookRecorder as observer so composites record each leaf
                # invocation without duplicating dispatch logic in Runner/Model.
                if isinstance(agent._run_hooks, _CompositeRunHooks):
                    agent._run_hooks.set_observer(agent._hook_recorder.run)
                if isinstance(agent.hooks, _CompositeAgentHooks):
                    agent.hooks.set_observer(agent._hook_recorder.run)

                # 1. Setup
                agent._restore_prelude_from_session_log()
                agent.update_model()
                agent.run_response.model = agent.model.id if agent.model is not None else None
                if agent.context is not None:
                    agent._resolve_context()

                # v3: Initialise a fresh CostTracker for this run and attach it to the model.
                # The tracker accumulates USD cost across all LLM invoke() calls via
                # Model.update_usage_metrics() / update_stream_metrics().
                # Attach the same CostTracker to the model for accumulating USD cost
                # across all LLM invoke() calls via update_usage_metrics().
                if agent.model is not None:
                    agent.model._cost_tracker = _cost_tracker

                # Add introduction if provided
                if agent.prompt_config.introduction is not None:
                    agent.add_introduction(agent.prompt_config.introduction)

                # --- Lifecycle: agent start ---
                await self._dispatch_agent_hook(
                    "on_start",
                    lambda hook: hook.on_start(agent=agent),
                )
                await self._dispatch_run_hook(
                    "on_agent_start",
                    lambda hook: hook.on_agent_start(agent=agent),
                )

                # --- Agent-level input guardrails ---
                # Run BEFORE message assembly / LLM. A blocked guardrail raises
                # InputGuardrailTripwireTriggered and aborts the run with no
                # model call, no token cost.
                #
                # Inspect the COMPLETE inbound surface — not just `message`.
                # Callers may provide a full transcript via `messages=[...]`
                # and attach multimodal payloads via `audio` / `images` /
                # `videos`. All of these reach the model, so the guardrail must
                # see them before any model call.
                if agent.input_guardrails:
                    _guard_input = normalize_input_for_guardrails(
                        message=message,
                        audio=audio,
                        images=images,
                        videos=videos,
                        messages=messages,
                    )
                    await run_input_guardrails(
                        agent=agent,
                        input_data=_guard_input,
                        guardrails=agent.input_guardrails,
                        context=agent.context,
                    )

                # Only the normal message path replays working_memory. Wait
                # until guardrails pass so a blocked run, or an SDK call with
                # an explicit messages= transcript, cannot irreversibly strip
                # signed history that was never sent to the selected model.
                if messages is None and agent.add_history_to_context:
                    ensure_history_portable(agent)

                # 3. Prepare messages
                system_message, user_messages, messages_for_model = await agent.get_messages_for_run(
                    message=message, audio=audio, images=images, videos=videos, messages=messages, **kwargs
                )
                # The goal loop's own prompts are machine traffic too, whichever
                # driver queued them (CLI /goal, SDK run_goal): keep them out of
                # the human-turn index, intent tracking and transcripts.
                _automated = agent._run_automated_input or (
                    isinstance(message, str) and is_goal_generated_prompt(message)
                )
                if _automated:
                    for _user_message in user_messages:
                        _user_message.automated = True
                num_input_messages = len(messages_for_model)
                agent._run_messages = messages_for_model
                run_state.run_messages = messages_for_model
                loop_state.input_message_ids = {id(m) for m in messages_for_model}
                # Open the turn for incremental writes: everything this turn puts
                # on disk mid-flight is recorded so the end-of-turn write becomes
                # a backfill instead of a duplicate.
                if agent._session_log is not None:
                    agent._session_log.begin_turn()

                if agent.stream_intermediate_steps:
                    yield self.generic_run_response("Run started", RunEvent.run_started)

                # 4. Generate response from the Model
                # The agentic loop (tool call → LLM → ...) is driven here.
                agent.model = cast(Model, agent.model)

                # Disable tool execution in Model layer — Runner owns tool execution now.
                # Model.response() / response_stream() will still parse tool_calls into
                # the assistant message, but won't execute them.
                agent.model.run_tools = False

                # Build hooks from Agent (they live on Agent, not Model).
                _post_tool_hook = agent._build_post_tool_hook()

                if stream and agent.is_streamable:
                    # ============================================================
                    # STREAMING agentic loop
                    # ============================================================
                    model_response = ModelResponse(content="", reasoning_content="")
                    agent._cancelled = False
                    fallback_transaction_marker: Optional[Message] = None
                    fallback_transaction_model: Optional[Model] = None
                    tried_empty_models: set[int] = {id(agent.model)}
                    empty_fallback_primary_id: Optional[str] = None

                    while True:
                        loop_state.turn_count += 1
                        logger.debug(
                            f"[stream] Turn {loop_state.turn_count}: "
                            f"agent={agent.identifier}, messages={len(messages_for_model)}"
                        )

                        _safety = await self._check_safety_and_recover(messages_for_model, loop_state, agent)
                        if _safety is not None:
                            _, _recovery = _safety
                            if _recovery is not None and _recovery.content:
                                model_response.content = _recovery.content
                                yield RunResponse(
                                    event=RunEvent.run_response,
                                    content=_recovery.content,
                                    run_id=agent.run_id,
                                    agent_id=agent.agent_id,
                                )
                            break

                        # Safety: cancellation
                        agent._check_cancelled()

                        # The question goes on disk before the request (or any
                        # mid-run steering) it caused. Idempotent per turn; the
                        # end-of-turn write backfills a turn that never reached
                        # an LLM call.
                        if messages is None:
                            self._persist_and_notify_user_message(agent, message, user_messages)

                        # Mid-run steering: flush any guidance pushed since the last
                        # inference so the model sees it on THIS call.
                        self._inject_steering(messages_for_model, agent)
                        self._inject_peer_messages(messages_for_model, agent)

                        active_model = fallback_transaction_model or agent.model

                        # Compression pipeline (cheapest-first, before LLM call)
                        await self._maybe_compress_messages(
                            messages_for_model, agent, active_model, loop_state
                        )
                        await self._transform_messages_with_middleware(
                            middleware_chain, run_state, messages_for_model
                        )

                        call_start = len(messages_for_model)
                        # Each LLM call is its own reply. Accumulating across
                        # tool rounds concatenates asides (and Claude's
                        # end-of-stream ``\n\n``) into the final answer.
                        # Mid-stream retry still restores THIS call's
                        # baseline so a re-issue does not duplicate the
                        # partial already streamed into model_response.
                        model_response.content = ""
                        model_response.reasoning_content = ""
                        # --- Lifecycle: LLM start (stream) ---
                        await self._dispatch_run_hook(
                            "on_llm_start",
                            lambda hook: hook.on_llm_start(agent=agent, messages=messages_for_model),
                        )
                        content_at_call_start = model_response.content
                        reasoning_at_call_start = model_response.reasoning_content
                        self._trace_session_prelude(agent, messages_for_model)
                        # Same-turn re-issue for mid-stream drops. tool_history /
                        # prompt_too_long still restart the outer turn (they
                        # mutate the transcript and need compression again).
                        _ms_attempt = 0
                        _restart_turn = False
                        _content_filter_advance = False
                        while True:
                            self._trace_event(agent, "request_begin")
                            _trace_status = "failed"
                            # When each phase of this request actually ended. Only
                            # the stream knows: by the time the assistant message is
                            # on disk, thinking and the reply are one blob with one
                            # timestamp. Filled as the last token of each kind
                            # arrives, so the last write wins.
                            phase_ends: dict[str, float] = {}
                            try:
                                model_call = await self._call_model_with_middleware(
                                    middleware_chain=middleware_chain,
                                    run_state=run_state,
                                    active_model=active_model,
                                    messages_for_model=messages_for_model,
                                    loop_state=loop_state,
                                    agent=agent,
                                    stream=True,
                                    after_content_filter=_content_filter_advance,
                                )
                                _content_filter_advance = False
                                model_response_stream = model_call.response
                                active_model = model_call.used_model
                                agent._answered_model = active_model
                                if model_call.used_fallback:
                                    agent.run_response.fallback_used = True
                                if model_call.used_fallback or fallback_transaction_model is not None:
                                    fallback_transaction_model = active_model
                                # Stamp truthful model id onto RunResponse: reflects the
                                # model that actually answered, including any per-call
                                # fallback. Optimistic for streaming (final answer may
                                # still hit content_filter at end-of-stream, but this
                                # call did at least connect to `last_used_model_id`).
                                if loop_state.last_used_model_id is not None:
                                    agent.run_response.model = loop_state.last_used_model_id
                                try:
                                    async for model_response_chunk in model_response_stream:
                                        agent._check_cancelled()
                                        if model_response_chunk.event == ModelResponseEvent.assistant_response.value:
                                            if model_response_chunk.reasoning_content is not None:
                                                if model_response.reasoning_content is None:
                                                    model_response.reasoning_content = ""
                                                model_response.reasoning_content += model_response_chunk.reasoning_content
                                                phase_ends["thinking"] = time.time()
                                                if middleware_chain is not None and middleware_chain.has_on_event:
                                                    await middleware_chain.on_event(
                                                        run_state,
                                                        ReasoningDeltaEvent(
                                                            delta=str(model_response_chunk.reasoning_content),
                                                            run_id=run_state.run_id,
                                                        ),
                                                    )
                                                yield RunResponse(
                                                    event=RunEvent.run_response,
                                                    reasoning_content=model_response_chunk.reasoning_content,
                                                    run_id=agent.run_id,
                                                    agent_id=agent.agent_id,
                                                )
                                            if model_response_chunk.content is not None and model_response.content is not None:
                                                model_response.content += model_response_chunk.content
                                                phase_ends["text"] = time.time()
                                                if middleware_chain is not None and middleware_chain.has_on_event:
                                                    await middleware_chain.on_event(
                                                        run_state,
                                                        TextDeltaEvent(
                                                            delta=str(model_response_chunk.content),
                                                            run_id=run_state.run_id,
                                                        ),
                                                    )
                                                yield RunResponse(
                                                    event=RunEvent.run_response,
                                                    content=model_response_chunk.content,
                                                    run_id=agent.run_id,
                                                    agent_id=agent.agent_id,
                                                )
                                    _finish = (active_model.last_finish_reason or "").lower()
                                    if _finish in loop_state.CONTENT_FILTER_FINISH_REASONS:
                                        del messages_for_model[call_start:]
                                        raise ContentFilterError(
                                            active_model.id,
                                            f"finish_reason={active_model.last_finish_reason!r}",
                                        )
                                except Exception as exc:
                                    if isinstance(exc, GuardrailViolation):
                                        raise
                                    # _call_with_retry's tool-history sanitize-retry never
                                    # fires for streaming: it only wraps generator
                                    # *creation* (lazy, no HTTP call yet), not consumption
                                    # — the actual request/error happens here, on the
                                    # first chunk. Mirror that one-shot recovery at the
                                    # point the error actually surfaces.
                                    err = str(exc).lower()
                                    is_content_filter = isinstance(exc, ContentFilterError) or any(
                                        h in err for h in loop_state.CONTENT_FILTER_HINTS
                                    )
                                    if is_content_filter:
                                        if _content_filter_advance:
                                            raise
                                        del messages_for_model[call_start:]
                                        model_response.content = content_at_call_start
                                        model_response.reasoning_content = reasoning_at_call_start
                                        _content_filter_advance = True
                                        logger.warning(
                                            f"[content_filter] {active_model.id} filtered the stream; "
                                            "trying next fallback"
                                        )
                                        continue
                                    is_tool_history_error = any(h in err for h in loop_state.TOOL_HISTORY_HINTS)
                                    if is_tool_history_error and not loop_state.tool_history_sanitized_done:
                                        loop_state.tool_history_sanitized_done = True
                                        del messages_for_model[call_start:]
                                        # An unanswered tool_call round is a shape
                                        # error the provider reports by index, and
                                        # the orphan may predate this turn, so the
                                        # trim above cannot reach it. Pad the
                                        # missing results first: it fixes the
                                        # rejection while keeping the transcript.
                                        # Only fall back to dropping all tool
                                        # history when there was nothing to pad
                                        # (i.e. a genuine cross-provider format
                                        # mismatch).
                                        _repaired = self.repair_unanswered_tool_calls(messages_for_model)
                                        if _repaired:
                                            logger.warning(
                                                f"[tool_history] {active_model.id} rejected an "
                                                f"unanswered tool-call round mid-stream; padded "
                                                f"{_repaired} missing tool result(s) and retrying once: {exc}"
                                            )
                                            _restart_turn = True
                                            break
                                        logger.warning(
                                            f"[tool_history] {active_model.id} rejected tool-call "
                                            f"history mid-stream (likely cross-model resume); "
                                            f"stripping tool messages and retrying once: {exc}"
                                        )
                                        self._sanitize_tool_history_after_error(
                                            agent, messages_for_model, loop_state
                                        )
                                        _restart_turn = True
                                        break

                                    # Same consumption-site gap for prompt_too_long: a
                                    # context_length_exceeded 400 also surfaces here,
                                    # never through _call_with_retry's classifier, so
                                    # its reactive-compact recovery (the only safety
                                    # net when the catalog window exceeds the
                                    # deployment's real input limit) must be mirrored
                                    # too. Without this, streaming runs (the CLI
                                    # default) die on a context that a compact would
                                    # have rescued.
                                    is_too_long = loop_state.is_prompt_too_long(exc)
                                    if is_too_long:
                                        _window = (
                                            active_model.context_window
                                            if isinstance(active_model.context_window, int)
                                            else 0
                                        )
                                        if is_irreducible_prompt_too_long(
                                            messages_for_model,
                                            context_window=_window,
                                            model_id=active_model.id,
                                        ):
                                            logger.warning(
                                                f"[prompt_too_long] {active_model.id}: trailing user turn "
                                                f"already fills the context window; surfacing provider error"
                                            )
                                            raise
                                        if not loop_state.reactive_compact_done:
                                            loop_state.reactive_compact_done = True
                                            if await self._try_reactive_compact(
                                                messages_for_model, agent, active_model
                                            ):
                                                loop_state.context_collapsed = True
                                                _restart_turn = True
                                                break
                                        # Compact already tried (or refused) and the retry
                                        # still does not fit — surface the provider error.
                                        raise

                                    # Mirror reactive multimodal fallback for mid-stream
                                    # SSE rejections after HTTP 200.
                                    if (
                                        _is_request_rejected(exc)
                                        and messages_carry_images(messages_for_model)
                                        and is_multimodal_unsupported_error(exc)
                                    ):
                                        del messages_for_model[call_start:]
                                        if (
                                            await downgrade_multimodal_messages(
                                                messages_for_model, agent, active_model
                                            )
                                            > 0
                                        ):
                                            loop_state.context_collapsed = True
                                            _restart_turn = True
                                            break

                                    # Mid-stream drop after chunks were already
                                    # yielded. Re-issue on this same turn using
                                    # max_api_retry — do not continue the outer
                                    # loop (that would increment turn_count).
                                    # Already-yielded chunks stay on the wire
                                    # (--print concatenates partial + retry).
                                    # Same classifier as the pre-stream path,
                                    # so an SSE ``error`` event (server_error,
                                    # rate limit), a malformed frame, or a stream
                                    # that ended without a terminal event is not
                                    # fatal just because it arrived after the
                                    # first chunk. There is no fallback switch
                                    # here, so an outage is retried on the same
                                    # model.
                                    _retryable, _outage = self._classify_api_error(
                                        exc,
                                        active_model.get_retryable_substrings(
                                            loop_state.RETRYABLE_SUBSTRINGS
                                        ),
                                        loop_state.FALLBACK_ONLY_SUBSTRINGS,
                                    )
                                    if (
                                        (_retryable or (_outage and _http_status(exc) != 404))
                                        and _ms_attempt < loop_state.max_api_retry - 1
                                    ):
                                        _ms_attempt += 1
                                        del messages_for_model[call_start:]
                                        model_response.content = content_at_call_start
                                        model_response.reasoning_content = reasoning_at_call_start
                                        _wait = _retry_wait_seconds(exc, _ms_attempt - 1)
                                        logger.warning(
                                            f"[midstream-retry] {active_model.id} stream dropped "
                                            f"mid-turn (retry {_ms_attempt}/"
                                            f"{loop_state.max_api_retry} in {_wait:.1f}s); "
                                            f"re-issuing the call: {exc}"
                                        )
                                        await asyncio.sleep(_wait)
                                        continue
                                    raise

                                # Streaming appends the turn's assistant message during
                                # consumption, so capture the transaction-start marker now
                                # (once) — the first message produced at ``call_start``.
                                if (
                                    fallback_transaction_model is not None
                                    and fallback_transaction_marker is None
                                    and call_start < len(messages_for_model)
                                ):
                                    fallback_transaction_marker = messages_for_model[call_start]

                                # --- Lifecycle: LLM end (stream) ---
                                await self._dispatch_run_hook(
                                    "on_llm_end",
                                    lambda hook: hook.on_llm_end(agent=agent, response=model_response),
                                )
                                self._trace_request_segments(agent, messages_for_model, phase_ends)
                                _trace_status = "completed"
                                self._trace_token_usage(agent, messages_for_model, active_model=active_model)
                            finally:
                                _req_end_extra: Dict[str, Any] = {}
                                if (
                                    active_model is not None
                                    and (agent.model is None or active_model.id != agent.model.id)
                                ):
                                    _req_end_extra["model"] = active_model.id
                                    if active_model.provider:
                                        _req_end_extra["provider"] = active_model.provider
                                self._trace_event(agent, "request_end", status=_trace_status, **_req_end_extra)
                            break
                        if _restart_turn:
                            continue

                        # --- Runner-owned tool execution (streaming) ---
                        # Model.response_stream() only parsed tool_calls (run_tools=False).
                        # Runner now executes them, yielding tool events.
                        _had_tool_calls = False
                        assistant_msg = self._get_last_assistant_message(messages_for_model)
                        if assistant_msg is not None and assistant_msg.tool_calls:
                            _had_tool_calls = True
                            async for tool_resp in self._handle_tool_calls_in_runner_stream(
                                messages_for_model,
                                agent,
                                active_model,
                            ):
                                if tool_resp.event == ModelResponseEvent.tool_call_started.value:
                                    tool_call_dict = tool_resp.tool_call
                                    if tool_call_dict is not None:
                                        if agent.run_response.tools is None:
                                            agent.run_response.tools = []
                                        if fallback_transaction_model is not None:
                                            tool_call_dict["fallback_compacted"] = True
                                            tool_call_dict["replay"] = False
                                            tool_call_dict["fallback_model"] = fallback_transaction_model.id
                                        agent.run_response.tools.append(tool_call_dict)
                                    if agent.stream_intermediate_steps:
                                        yield self.generic_run_response(
                                            f"Running tool: {tool_call_dict.get('tool_name') if tool_call_dict else 'Unknown'}",
                                            RunEvent.tool_call_started,
                                            tool_call=tool_call_dict,
                                        )
                                elif tool_resp.event == ModelResponseEvent.tool_call_completed.value:
                                    tool_call_dict = tool_resp.tool_call
                                    if tool_call_dict is not None and agent.run_response.tools:
                                        target_id = tool_call_dict.get("tool_call_id")
                                        persisted_tool_call = {
                                            key: value for key, value in tool_call_dict.items()
                                            if key != "tool_display_meta"
                                        }
                                        # The before/after texts stay out of the record; the
                                        # session log keeps only their diff, for the Web review.
                                        _files = (tool_call_dict.get("tool_display_meta") or {}).get("files")
                                        if _files:
                                            _diff = files_unified_diff(_files)
                                            if _diff:
                                                persisted_tool_call["diff"] = _diff
                                        for tool_call in agent.run_response.tools:
                                            if target_id is not None and tool_call.get("tool_call_id") == target_id:
                                                tool_call.update(persisted_tool_call)
                                                break
                                    if agent.stream_intermediate_steps:
                                        yield self.generic_run_response(
                                            f"Tool completed: {tool_call_dict.get('tool_name') if tool_call_dict else 'Unknown'}",
                                            RunEvent.tool_call_completed,
                                            tool_call=tool_call_dict,
                                        )
                                elif tool_resp.event == ModelResponseEvent.assistant_response.value:
                                    if tool_resp.content is not None:
                                        yield RunResponse(
                                            event=RunEvent.run_response,
                                            content=tool_resp.content,
                                            run_id=agent.run_id,
                                            agent_id=agent.agent_id,
                                        )
                                    if tool_resp.reasoning_content is not None:
                                        yield RunResponse(
                                            event=RunEvent.run_response,
                                            reasoning_content=tool_resp.reasoning_content,
                                            run_id=agent.run_id,
                                            agent_id=agent.agent_id,
                                        )

                        # Persist the rounds finished so far (streaming path), so a
                        # hard kill does not take the whole turn down with it.
                        if self._should_flush_turn_tool_rounds(
                            agent, messages, loop_state, fallback_transaction_model
                        ):
                            self._flush_turn_tool_rounds(
                                agent,
                                message,
                                user_messages,
                                messages_for_model[num_input_messages:],
                            )

                        # Post-tool hook (todo reminder injection)
                        if _post_tool_hook is not None:
                            await _post_tool_hook(messages_for_model, [])

                        (
                            _should_break,
                            fallback_transaction_model,
                            fallback_transaction_marker,
                            empty_fallback_primary_id,
                        ) = await self._advance_turn_or_break(
                            agent=agent,
                            messages_for_model=messages_for_model,
                            active_model=active_model,
                            model_response=model_response,
                            loop_state=loop_state,
                            had_tool_calls=_had_tool_calls,
                            tried_empty_models=tried_empty_models,
                            fallback_transaction_model=fallback_transaction_model,
                            fallback_transaction_marker=fallback_transaction_marker,
                            empty_fallback_primary_id=empty_fallback_primary_id,
                        )
                        if _should_break:
                            break

                else:
                    # ============================================================
                    # NON-STREAMING agentic loop
                    # ============================================================
                    agent._cancelled = False
                    model_response = ModelResponse()
                    fallback_transaction_marker: Optional[Message] = None
                    fallback_transaction_model: Optional[Model] = None
                    fallback_compacted_tools: List[Dict[str, Any]] = []
                    tried_empty_models: set[int] = {id(agent.model)}
                    empty_fallback_primary_id: Optional[str] = None

                    while True:
                        loop_state.turn_count += 1
                        logger.debug(
                            f"[non-stream] Turn {loop_state.turn_count}: "
                            f"agent={agent.identifier}, messages={len(messages_for_model)}"
                        )
                        agent._check_cancelled()

                        _safety = await self._check_safety_and_recover(messages_for_model, loop_state, agent)
                        if _safety is not None:
                            _, _recovery = _safety
                            if _recovery is not None:
                                model_response = _recovery
                            break

                        if messages is None:
                            self._persist_and_notify_user_message(agent, message, user_messages)

                        # Mid-run steering: flush any guidance pushed since the last
                        # inference so the model sees it on THIS call.
                        self._inject_steering(messages_for_model, agent)
                        self._inject_peer_messages(messages_for_model, agent)

                        active_model = fallback_transaction_model or agent.model

                        # Compression pipeline (cheapest-first, before LLM call)
                        await self._maybe_compress_messages(
                            messages_for_model, agent, active_model, loop_state
                        )
                        await self._transform_messages_with_middleware(
                            middleware_chain, run_state, messages_for_model
                        )

                        # --- Lifecycle: LLM start (non-stream) ---
                        await self._dispatch_run_hook(
                            "on_llm_start",
                            lambda hook: hook.on_llm_start(agent=agent, messages=messages_for_model),
                        )

                        call_start = len(messages_for_model)
                        self._trace_session_prelude(agent, messages_for_model)
                        self._trace_event(agent, "request_begin")
                        _trace_status = "failed"
                        try:
                            model_call = await self._call_model_with_middleware(
                                middleware_chain=middleware_chain,
                                run_state=run_state,
                                active_model=active_model,
                                messages_for_model=messages_for_model,
                                loop_state=loop_state,
                                agent=agent,
                                stream=False,
                            )
                            model_response = model_call.response
                            active_model = model_call.used_model
                            agent._answered_model = active_model
                            if model_call.used_fallback:
                                agent.run_response.fallback_used = True
                            if model_call.used_fallback or fallback_transaction_model is not None:
                                if fallback_transaction_marker is None and call_start < len(messages_for_model):
                                    fallback_transaction_marker = messages_for_model[call_start]
                                fallback_transaction_model = active_model
                            # Stamp truthful model id onto RunResponse: reflects the
                            # model that actually answered, including any per-call
                            # fallback. Final turn naturally wins because each turn
                            # overwrites the previous value.
                            if loop_state.last_used_model_id is not None:
                                agent.run_response.model = loop_state.last_used_model_id

                            # --- Lifecycle: LLM end (non-stream) ---
                            await self._dispatch_run_hook(
                                "on_llm_end",
                                lambda hook: hook.on_llm_end(agent=agent, response=model_response),
                            )
                            self._trace_request_segments(agent, messages_for_model)
                            _trace_status = "completed"
                            self._trace_token_usage(agent, messages_for_model, active_model=active_model)
                        finally:
                            _req_end_extra_ns: Dict[str, Any] = {}
                            if (
                                active_model is not None
                                and (agent.model is None or active_model.id != agent.model.id)
                            ):
                                _req_end_extra_ns["model"] = active_model.id
                                if active_model.provider:
                                    _req_end_extra_ns["provider"] = active_model.provider
                            self._trace_event(agent, "request_end", status=_trace_status, **_req_end_extra_ns)

                        # --- Runner-owned tool execution ---
                        tool_result = await self._handle_tool_calls_in_runner(
                            messages_for_model,
                            agent,
                            active_model,
                            stream=False,
                        )
                        _had_tool_calls = tool_result.had_tool_calls
                        if fallback_transaction_model is not None and tool_result.tool_results:
                            for record in tool_result.tool_results:
                                record["fallback_compacted"] = True
                                record["replay"] = False
                                record["fallback_model"] = fallback_transaction_model.id
                            fallback_compacted_tools.extend(tool_result.tool_results)

                        # Persist the rounds finished so far (non-streaming path).
                        if self._should_flush_turn_tool_rounds(
                            agent, messages, loop_state, fallback_transaction_model
                        ):
                            self._flush_turn_tool_rounds(
                                agent,
                                message,
                                user_messages,
                                messages_for_model[num_input_messages:],
                            )

                        # Post-tool hook (todo reminder injection)
                        if _post_tool_hook is not None:
                            await _post_tool_hook(messages_for_model, [])

                        (
                            _should_break,
                            fallback_transaction_model,
                            fallback_transaction_marker,
                            empty_fallback_primary_id,
                        ) = await self._advance_turn_or_break(
                            agent=agent,
                            messages_for_model=messages_for_model,
                            active_model=active_model,
                            model_response=model_response,
                            loop_state=loop_state,
                            had_tool_calls=_had_tool_calls,
                            tried_empty_models=tried_empty_models,
                            fallback_transaction_model=fallback_transaction_model,
                            fallback_transaction_marker=fallback_transaction_marker,
                            empty_fallback_primary_id=empty_fallback_primary_id,
                            fallback_compacted_tools=fallback_compacted_tools,
                        )
                        if _should_break:
                            break

                    # --- Context window usage warning ---
                    _window = agent.model.context_window
                    if _window:
                        _ctx_tokens = count_tokens(messages_for_model, None, agent.model.id, None)
                        _pct = _ctx_tokens / _window
                        agent.run_response.metrics = agent.run_response.metrics or {}
                        agent.run_response.metrics["context_window_pct"] = round(_pct, 3)
                        if _pct >= 0.8:
                            logger.warning(
                                f"Agent '{agent.identifier}': context usage "
                                f"{_ctx_tokens:,}/{_window:,} tokens ({_pct:.0%})"
                            )
                    if (
                        agent.response_model is not None
                        and agent.use_structured_outputs
                        and model_response.parsed is not None
                    ):
                        agent.run_response.content = model_response.parsed
                        agent.run_response.content_type = agent.response_model.__name__
                    else:
                        agent.run_response.content = model_response.content
                    if model_response.audio is not None:
                        agent.run_response.audio = model_response.audio
                    if model_response.reasoning_content is not None:
                        agent.run_response.reasoning_content = model_response.reasoning_content
                    agent.run_response.messages = messages_for_model
                    agent.run_response.created_at = model_response.created_at

                    # Extract tool call info from messages for non-streaming mode
                    tool_calls_data = list(fallback_compacted_tools)
                    for msg in messages_for_model:
                        m = msg if isinstance(msg, Message) else None
                        if m is None:
                            continue
                        if m.role == "tool" and m.tool_name:
                            tool_calls_data.append(
                                {
                                    "tool_call_id": m.tool_call_id,
                                    "tool_name": m.tool_name,
                                    "tool_args": m.tool_args,
                                    "content": m.content,
                                    "tool_call_error": m.tool_call_error or False,
                                    "metrics": m.metrics if m.metrics else {},
                                }
                            )
                    if tool_calls_data:
                        deduped_tool_calls = []
                        seen_tool_keys = set()
                        for tool_call in tool_calls_data:
                            key = (
                                tool_call.get("tool_call_id"),
                                tool_call.get("tool_name"),
                                tool_call.get("content"),
                            )
                            if key in seen_tool_keys:
                                continue
                            seen_tool_keys.add(key)
                            deduped_tool_calls.append(tool_call)
                        agent.run_response.tools = deduped_tool_calls

                # Build run messages. When a compression stage dropped messages
                # the num_input_messages prefix boundary no longer exists, and
                # slicing it would silently discard this turn's own reply. What
                # survived compaction *is* the whole conversation state, so
                # store that; the superseded runs are dropped below.
                if loop_state.context_collapsed:
                    run_messages = [m for m in messages_for_model if m.role != "system"]
                else:
                    run_messages = user_messages + messages_for_model[num_input_messages:]
                if system_message is not None:
                    run_messages.insert(0, system_message)
                agent.run_response.messages = run_messages
                existing_metrics = agent.run_response.metrics or {}
                aggregated_metrics = self._aggregate_metrics_from_run_messages(run_messages)
                if existing_metrics:
                    aggregated_metrics.update(existing_metrics)
                agent.run_response.metrics = aggregated_metrics
                agent.run_response.usage = agent.model.usage if agent.model else None

                # v3: attach CostTracker to RunResponse
                if agent.model is not None and agent.model._cost_tracker is not None:
                    agent.run_response.cost_tracker = agent.model._cost_tracker

                if run_state.stream:
                    agent.run_response.content = model_response.content
                    if model_response.reasoning_content:
                        agent.run_response.reasoning_content = model_response.reasoning_content

                # A reply that never fit in max_tokens is not a finished answer,
                # even though the loop ended normally. Runs after the streaming
                # assignment above so the fallback text can fill an empty reply.
                LoopMixin._mark_output_truncated(agent, messages_for_model, loop_state)
                LoopMixin._mark_empty_response(agent, loop_state)

                # --- Agent-level output guardrails ---
                # MUST run BEFORE memory persistence, summary update, file save,
                # the run_completed yield, and on_end hooks. A blocked guardrail
                # raises OutputGuardrailTripwireTriggered; if we ran this after
                # working_memory.add_run() / update_summary() / save_run_response_to_file()
                # the rejected content would still leak into persisted state and
                # poison subsequent turns. Persistence happens only when the
                # output is allowed.
                _output = agent.run_response.content
                if agent.output_guardrails:
                    await run_output_guardrails(
                        agent=agent,
                        agent_output=_output,
                        guardrails=agent.output_guardrails,
                        context=agent.context,
                    )

                # 5. Update Memory
                if agent.stream_intermediate_steps:
                    yield self.generic_run_response("Updating memory", RunEvent.updating_memory)

                if messages is None:
                    if system_message is not None:
                        agent.working_memory.add_system_message(
                            system_message,
                            system_message_role=agent.prompt_config.system_message_role,
                        )
                    # The flat archive (/history, /export) only ever wants this
                    # turn's additions. Identity is the reliable marker once
                    # compaction has reshuffled the list; the summary messages it
                    # injected are new, and belong in the transcript.
                    if loop_state.context_collapsed:
                        turn_messages = [
                            m for m in messages_for_model
                            if id(m) not in loop_state.input_message_ids and m.role != "system"
                        ]
                    else:
                        turn_messages = messages_for_model[num_input_messages:]
                    agent.working_memory.add_messages(messages=(user_messages + turn_messages))

                    agent_run = AgentRun(response=agent.run_response)
                    if user_messages:
                        agent_run.message = user_messages[0]
                        agent_run.messages = list(user_messages)
                    if loop_state.context_collapsed:
                        # This run carries the post-compaction conversation in
                        # full, so the runs it summarises must go — otherwise the
                        # next turn rebuilds the pre-compaction history from them
                        # and the compaction saves nothing beyond this run.
                        agent.working_memory.runs.clear()
                    agent.working_memory.add_run(agent_run)
                    _memory_persisted = True

                    if (
                        agent.working_memory.create_session_summary
                        and agent.working_memory.update_session_summary_after_run
                    ):
                        await agent.working_memory.update_summary()

                # 6. Save output to file
                self.save_run_response_to_file(message=message, save_response_to_file=save_response_to_file)

                # 7. Set run_input
                if message is not None:
                    if isinstance(message, str):
                        agent.run_input = message
                    elif isinstance(message, Message):
                        agent.run_input = message.to_model_dict()
                    else:
                        agent.run_input = message
                elif messages is not None:
                    agent.run_input = [m.to_model_dict() if isinstance(m, Message) else m for m in messages]

                if agent.stream_intermediate_steps:
                    yield self.generic_run_response(agent.run_response.content, RunEvent.run_completed)

                # --- Lifecycle: agent end ---
                await self._dispatch_agent_hook(
                    "on_end",
                    lambda hook: hook.on_end(agent=agent, output=_output),
                )
                await self._dispatch_run_hook(
                    "on_agent_end",
                    lambda hook: hook.on_agent_end(agent=agent, output=_output),
                )
                if middleware_chain is not None and middleware_chain.has_on_run_end:
                    _mw_run_end_called = True
                    await middleware_chain.on_run_end(run_state, agent.run_response)

                if not run_state.stream:
                    yield agent.run_response

                # Clear query-level tool/skill filtering and per-run hooks after run
                agent._enabled_tools = None
                agent._enabled_skills = None
                agent._run_hooks = None

                # --- Session persist (CC-style JSONL append) ---
                # Log the complete turn: user input + tool results + assistant output
                if agent._session_log is not None and messages is None:
                    # Where this turn's entries start — the trajectory check below
                    # compares only the tail we are about to append.
                    # An in-turn flush may already have written the question and
                    # the finished rounds, so the tail starts at whatever entry
                    # preceded THIS turn's first write.
                    _turn_start_uuid = agent._session_log._turn_start_uuid
                    # 1. Log user input (no-op if an in-turn flush wrote it)
                    self._persist_and_notify_user_message(agent, message, user_messages)

                    # 2. Log assistant tool-call messages AND their tool results in
                    #    the exact interleaved order, so /resume rebuilds a valid
                    #    assistant(tool_calls)->tool sequence instead of orphaned
                    #    (or mis-ordered) tool messages. Rounds already flushed
                    #    mid-turn are skipped.
                    #    Pass ``turn_messages``: when ``context_collapsed`` is
                    #    True, ``run_response.messages`` carries the full
                    #    surviving conversation, so reading it directly would
                    #    re-append earlier turns' tool calls with duplicate ids.
                    self._persist_assistant_tool_calls(agent, messages=turn_messages)

                    # 3. Log assistant output (with model info + usage, mirrors CC).
                    # The last assistant without tool_calls is this turn's
                    # answer. Do not write run_response.content: even after
                    # per-call reset it can still disagree with the message
                    # (Claude list content, lstrip on OpenAI).
                    _final_assistant = next(
                        (
                            item for item in reversed(agent.run_response.messages or [])
                            if isinstance(item, Message) and item.role == "assistant" and not item.tool_calls
                        ),
                        None,
                    )
                    _assistant_text = ""
                    if _final_assistant is not None:
                        _assistant_text = _text_from_content_blocks(_final_assistant.content)
                    if not _assistant_text and isinstance(agent.run_response.content, str):
                        _assistant_text = agent.run_response.content
                    if _assistant_text:
                        _model_meta = {}
                        if agent.run_response.model:
                            _model_meta["model"] = agent.run_response.model
                        elif agent.model:
                            _model_meta["model"] = agent.model.id
                        if model_response.finish_reason:
                            _model_meta["finish_reason"] = model_response.finish_reason
                        if agent.run_response.reasoning_content:
                            _model_meta["reasoning_content"] = agent.run_response.reasoning_content
                        if agent.run_response.metrics:
                            _model_meta["metrics"] = agent.run_response.metrics
                        if agent.model and agent.model.usage and agent.model.usage.request_usage_entries:
                            _last_usage = agent.model.usage.request_usage_entries[-1]
                            _model_meta["usage"] = {
                                "input_tokens": _last_usage.input_tokens,
                                "output_tokens": _last_usage.output_tokens,
                            }
                        if _final_assistant is not None:
                            _model_meta.update(self._provider_replay_meta(_final_assistant))
                        agent._session_log.append("assistant", _assistant_text, **_model_meta)
                    elif agent.run_response.break_reason:
                        _break_reason = agent.run_response.break_reason
                        _break_msg = agent.run_response.break_message or _break_reason
                        _break_marker = f"[Run stopped ({_break_reason}): {_break_msg}]"
                        if _final_assistant is not None:
                            _final_assistant.content = _break_marker
                        else:
                            _synthesized_break = Message(role="assistant", content=_break_marker)
                            if agent.run_response.messages is None:
                                agent.run_response.messages = []
                            agent.run_response.messages.append(_synthesized_break)
                            agent.working_memory.add_message(_synthesized_break)
                        _model_meta = {}
                        if agent.run_response.model:
                            _model_meta["model"] = agent.run_response.model
                        elif agent.model:
                            _model_meta["model"] = agent.model.id
                        if agent.run_response.metrics:
                            _model_meta["metrics"] = agent.run_response.metrics
                        if agent.model and agent.model.usage and agent.model.usage.request_usage_entries:
                            _last_usage = agent.model.usage.request_usage_entries[-1]
                            _model_meta["usage"] = {
                                "input_tokens": _last_usage.input_tokens,
                                "output_tokens": _last_usage.output_tokens,
                            }
                        _model_meta["finish_reason"] = "error"
                        _model_meta["partial_content"] = ""
                        _model_meta["error"] = _break_msg
                        _model_meta["break_reason"] = _break_reason
                        # Keep what the model actually produced on a turn that
                        # ended with nothing visible: without it the log shows an
                        # empty row and the reason the turn died is unknowable
                        # afterwards (a 12835-token thinking-only reply left no
                        # trace at all).
                        _marker_reasoning = (
                            LoopMixin._reasoning_text(_final_assistant)
                            if _final_assistant is not None else ""
                        )
                        if _marker_reasoning:
                            _model_meta["reasoning_content"] = _marker_reasoning
                        agent._session_log.append("assistant", _break_marker, **_model_meta)

                    # 4. Invariant: the entries just written must project back to
                    #    the trajectory this turn actually sent to the provider.
                    #    DEBUG-only and warning-only (see the method docstring).
                    #    Skipped after a context collapse: run_response.messages
                    #    then holds the whole surviving conversation, not this
                    #    turn, so there is no comparable tail.
                    if not loop_state.context_collapsed:
                        self._check_session_log_trajectory(agent, _turn_start_uuid)

                # Turn-end milestone compaction requested by the model
                # (GoalTool.request_compact). Runs after the turn is persisted
                # to memory and SessionLog, reusing the warm prompt cache for
                # notes authoring and opening a fresh window for the next turn.
                if messages is None:
                    _compact_req, _compact_focus = agent.consume_pending_compact_request()
                    if _compact_req:
                        from agentica.compression.manager import apply_idle_compact

                        _compacted = await apply_idle_compact(
                            agent,
                            custom_instructions=_compact_focus,
                            trigger="milestone",
                        )
                        if _compacted:
                            self._note_compaction(agent)

                # Run reached natural completion -- mark + emit terminal event.
                _run_ctx.mark_completed()
                self._emit_event(
                    RunEventType.run_completed,
                    {
                        "duration_seconds": _run_ctx.duration_seconds,
                        "had_response": agent.run_response.content is not None,
                    },
                )
            except (AgentCancelledError, asyncio.CancelledError) as _cancel_exc:
                _run_ctx.mark_cancelled(reason=str(_cancel_exc) or "cancelled")
                if agent._subagent_registry is not None:
                    agent._subagent_registry.cancel_owned(agent, _run_ctx.run_id)
                self._emit_event(
                    RunEventType.run_cancelled,
                    {"reason": _run_ctx.error},
                )
                # Preserve the interrupted turn (question + partial answer) so
                # history doesn't lose the whole exchange on Ctrl+C. Skip if the
                # success path already persisted this turn (cancel struck during
                # post-completion hooks) — otherwise we'd double-add and stamp an
                # interruption marker on a fully-finished answer.
                if not _memory_persisted:
                    self._try_persist_incomplete_turn(
                        agent,
                        message,
                        messages,
                        user_messages,
                        system_message,
                        messages_for_model,
                        num_input_messages,
                        model_response,
                        loop_state,
                        loop_state.input_message_ids,
                        marker="[User interrupted the response]",
                        finish_reason="cancelled",
                    )
                raise
            except Exception as _run_exc:
                _run_ctx.mark_failed(error=f"{type(_run_exc).__name__}: {_run_exc}")
                self._emit_event(
                    RunEventType.run_failed,
                    {
                        "error": _run_ctx.error,
                        "exception_type": type(_run_exc).__name__,
                    },
                )
                # A crashed turn used to be discarded whole, so the instruction
                # it carried vanished from history and the next "continue" was
                # answered from the previous turn's context. Keep it — except
                # for a guardrail block, where dropping the rejected content IS
                # the point.
                if not _memory_persisted and not isinstance(_run_exc, (GuardrailTriggered, GuardrailViolation)):
                    _err = _run_ctx.error or type(_run_exc).__name__
                    if len(_err) > 200:
                        _err = _err[:197] + "..."
                    self._try_persist_incomplete_turn(
                        agent,
                        message,
                        messages,
                        user_messages,
                        system_message,
                        messages_for_model,
                        num_input_messages,
                        model_response,
                        loop_state,
                        loop_state.input_message_ids,
                        marker=f"[Run failed: {_err}]",
                        finish_reason="error",
                        error=_err,
                    )
                raise
            finally:
                if (
                    not _mw_run_end_called
                    and middleware_chain is not None
                    and middleware_chain.has_on_run_end
                ):
                    _mw_run_end_called = True
                    await middleware_chain.on_run_end(
                        run_state, getattr(agent, "run_response", None)
                    )
                if _mw_event_unsub is not None:
                    try:
                        _mw_event_unsub()
                    except Exception:
                        pass
                if _mw_event_tasks:
                    await asyncio.gather(*_mw_event_tasks, return_exceptions=True)
                    _mw_event_tasks.clear()
                # Close the steering window under _steer_lock: flips _running
                # False and parks late-arriving guidance on the agent (see
                # pop_undelivered_steer) so it can't leak into the next run
                # and is never dropped. After this, steer() returns False and
                # the CLI falls back to queuing a fresh turn.
                agent._end_steer_window()
                agent._run_messages = None
                run_state.running = False
                run_state.run_messages = None
                run_state.run_loop = None
                run_state.run_task = None
                if _restore_guidance_after_run:
                    agent._tool_policy_prompts = _saved_tool_policy_prompts
                    agent._session_guidance_prompts = _saved_session_guidance_prompts
                    agent._session_guidance_snapshot = _saved_session_guidance_snapshot
                agent._enabled_tools = None
                agent._enabled_skills = None
                agent._run_loop = None
                agent._run_task = None
                agent._run_max_api_retry = agent.max_api_retry
                agent._active_run_state = None

        trace_input = self._build_langfuse_trace_input(message, messages)
        trace_name = agent.name or "agent-run"

        langfuse_tags = None
        model_for_tags = cast(Any, agent.model)
        if model_for_tags is not None and hasattr(model_for_tags, "langfuse_tags"):
            langfuse_tags = model_for_tags.langfuse_tags

        ctx_run_state_token: Optional[Any] = set_current_run_state(run_state)
        run_state_token = Model.begin_run_state()
        # Bind this dispatch's ticket (see ``agentica/ticket.py``). Unlike the
        # run id above it IS reset on exit: the next turn in this task is a
        # different dispatch, and a leaked value would make a whole terminal
        # session share one ticket. A nested run (a subagent inside this turn)
        # executes in a copied context and still sees this value, which is the
        # inheritance that links a parent turn to the work it started.
        #
        # Resolution order: an explicit ``RunConfig.ticket_id`` (already on the
        # agent), then the session's own ticket, then ambient, then a new one. A
        # session is one dispatch, so every turn of it keeps the ticket its
        # first turn got — a `/resume` a week later still names the work its
        # background records were written under.
        _inherited_ticket = agent._run_ticket_id
        if not _inherited_ticket and agent._session_log is not None:
            _inherited_ticket = agent._session_log.get_ticket_id()
        _ticket_id, _ticket_token = enter_ticket(_inherited_ticket)
        agent._run_ticket_id = _ticket_id
        run_state.run_ticket_id = _ticket_id
        try:
            with langfuse_trace_context(
                name=trace_name,
                session_id=agent.session_id,
                user_id=agent.user_id,
                tags=langfuse_tags,
                input_data=trace_input,
            ) as trace:
                final_response: Optional[RunResponse] = None
                async for response in _run_core():
                    final_response = response
                    # Reset _CURRENT_RUN_STATE across every yield so a caller
                    # breaking out of run_stream() never inherits a leaked RunState.
                    if ctx_run_state_token is not None:
                        reset_current_run_state(ctx_run_state_token)
                        ctx_run_state_token = None
                    yield response
                    ctx_run_state_token = set_current_run_state(run_state)

                if final_response:
                    output_content = final_response.content
                    if isinstance(output_content, BaseModel):
                        output_content = output_content.model_dump()
                    trace.set_output(output_content)
                    trace.set_metadata("run_id", final_response.run_id)
                    trace.set_metadata("model", final_response.model)
                    # Symmetric counterpart of the "[user] -> agent" chat log
                    # at run entry: record the agent's final reply so each
                    # turn has both inbound and outbound lines at CHAT level.
                    # Print the full reply for the same reason the inbound
                    # line is full — CHAT level is the authoritative
                    # conversation transcript.
                    reply_preview = str(output_content) if output_content else "<no reply>"
                    cast(Any, logger).chat(f"[{agent.identifier}] -> user: {reply_preview}")
        finally:
            reset_ticket_id(_ticket_token)
            # Per-run by definition: the next dispatch resolves its own value
            # from its own session, never from whatever this agent ran last.
            agent._run_ticket_id = None
            agent._run_on_user_logged = None
            Model.reset_run_state(run_state_token)
            if ctx_run_state_token is not None:
                reset_current_run_state(ctx_run_state_token)
                ctx_run_state_token = None
            # Release async HTTP clients on the (still-alive) run loop so they
            # are not garbage-collected later on a closed loop — httpx raises
            # "Event loop is closed" during aclose() in that case. The next turn
            # rebuilds a fresh client bound to its own loop. The CLI runs each
            # turn on a fresh asyncio.run loop, so this is what makes /model
            # switches and per-turn churn of Anthropic/OpenAI clients clean.
            for _m in (agent.model, agent.auxiliary_model):
                if _m is not None and hasattr(_m, "close_client"):
                    try:
                        await _m.close_client()
                    except Exception:
                        pass
