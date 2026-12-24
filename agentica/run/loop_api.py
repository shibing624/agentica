# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Public stateless execution primitives: agent_loop() & iter_run() (SDK v2 Phase 2B).

- ``agent_loop()``: Pi-style stateless ReAct loop directly over a ``Model``,
  message list, and tools. Zero Workspace, zero ``~/.agentica`` disk I/O, never
  mutates the caller's ``messages`` or ``Model``, and streams unified typed
  ``Event`` instances ending with ``RunFinishedEvent`` / ``RunFailedEvent`` /
  ``RunCancelledEvent``.
- ``iter_run()``: async context manager yielding an async iterator of
  ``TurnStep`` objects so callers can inspect, steer (``inject_message``), or
  abort (``cancel``) an ``Agent`` run one LLM+tool turn at a time.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import copy
from dataclasses import dataclass, field
import inspect
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    TYPE_CHECKING,
    Union,
)

from agentica.model.cost import CostTracker
from agentica.middleware.base import (
    Middleware,
    MiddlewareChain,
    ModelCallRequest,
)
from agentica.middleware.guardrail import GuardrailViolation
from agentica.model.message import Message
from agentica.model.response import ModelResponse, ModelResponseEvent
from agentica.model.usage import Usage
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
)
from agentica.run.response import (
    AgentCancelledError,
    RunBreakReason,
    RunEvent,
    RunResult,
    ToolCallInfo,
)
from agentica.run.state import (
    RunState,
    reset_current_run_state,
    resolve_model_spec,
    set_current_run_state,
)

if TYPE_CHECKING:
    from agentica.agent.base import Agent
    from agentica.model.base import Model
    from agentica.sessions.session import Session


def _detach_model_for_loop(model: "Model") -> "Model":
    """Return a clean detached copy of ``model`` so the caller's instance is untouched."""
    if hasattr(model, "detached_copy"):
        cloned = model.detached_copy()
    else:
        cloned = copy.copy(model)
        for attr in ("client", "http_client", "async_client"):
            if hasattr(cloned, attr):
                setattr(cloned, attr, None)
    cloned.tools = None
    cloned.functions = None
    cloned.function_call_stack = None
    cloned.tool_choice = None
    cloned.metrics = {}
    cloned.usage = Usage()
    cloned._cost_tracker = CostTracker()
    cloned.run_tools = False
    cloned._agent_ref = None
    return cloned


def _clone_tool_for_loop(tool: Any) -> Any:
    """Clone ``Tool`` / ``Function`` inputs so ``add_tool()`` never mutates caller-owned objects."""
    from agentica.tools.base import Function, Tool

    if isinstance(tool, Function):
        return tool.model_copy()
    if isinstance(tool, Tool):
        cloned_tool = tool.clone()
        if cloned_tool is tool:
            cloned_tool = copy.copy(tool)
        if getattr(cloned_tool, "functions", None):
            cloned_tool.functions = {
                name: (fn.model_copy() if isinstance(fn, Function) else copy.copy(fn))
                for name, fn in cloned_tool.functions.items()
            }
        return cloned_tool
    return tool


def _clone_messages(messages: Sequence[Union[Message, Dict[str, Any]]]) -> List[Message]:
    """Deep-copy input messages so the caller's list and items are never mutated."""
    copied: List[Message] = []
    for item in messages:
        if isinstance(item, Message):
            copied.append(item.model_copy(deep=True))
        elif isinstance(item, dict):
            copied.append(Message.model_validate(dict(item)))
        else:
            raise TypeError(f"Expected Message or dict in messages, got {type(item).__name__}")
    return copied


def _last_assistant_message(messages: List[Message]) -> Optional[Message]:
    for msg in reversed(messages):
        if msg.role == "assistant":
            return msg
    return None


def _has_stop_after_tool_call(messages: List[Message]) -> bool:
    for msg in reversed(messages):
        if msg.stop_after_tool_call:
            return True
        if msg.role == "assistant" and not msg.tool_calls:
            break
    return False


def _message_to_history_dict(msg: Message) -> Dict[str, Any]:
    """Convert a ``Message`` to a clean dict for ``WorkingMemory.hydrate_runs_from_history``."""
    data: Dict[str, Any] = {
        "role": msg.role,
        "content": msg.content if msg.content is not None else "",
    }
    for attr in (
        "tool_calls",
        "tool_call_id",
        "tool_name",
        "tool_args",
        "tool_call_error",
        "reasoning_content",
        "finish_reason",
        "provider_data",
        "provider_checkpoint",
        "automated",
    ):
        val = getattr(msg, attr, None)
        if val is not None:
            data[attr] = val
    if msg.metrics:
        data["metrics"] = dict(msg.metrics)
    return data


async def agent_loop(
    model: Union["Model", str],
    messages: Sequence[Union[Message, Dict[str, Any]]],
    tools: Optional[Sequence[Any]] = None,
    *,
    system: Optional[str] = None,
    transform_messages: Optional[
        Callable[[List[Message]], Union[List[Message], Awaitable[List[Message]]]]
    ] = None,
    max_turns: int = 20,
    max_cost_usd: Optional[float] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    deps: Optional[Any] = None,
    middleware: Optional[Sequence[Middleware]] = None,
) -> AsyncIterator[Event]:
    """Stateless ReAct loop yielding unified typed ``Event`` instances.

    Features:
    - Accepts a ``Model`` or ``"provider:model_id"`` string.
    - Never mutates the caller's ``messages`` list/items or ``model`` instance.
    - Invokes ``transform_messages(messages)`` (sync or async) right before
      every LLM call so callers can prune, filter, or inject context cleanly.
    - Supports the unified ``Middleware`` onion pipeline (``transform_messages``,
      ``wrap_model_call``, ``wrap_tool_call``, ``on_event``, ``on_run_end``).
    - Binds a fresh ``RunState(deps=deps)`` in ``ContextVar`` for the duration
      of the loop so tools can inspect ``get_current_run_state()``.
    - Zero ``Workspace`` or ``~/.agentica`` disk side effects.
    """
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")

    middleware_chain = MiddlewareChain(middleware) if middleware else None
    from agentica.model.base import Model

    resolved_model = resolve_model_spec(model)
    if resolved_model is None:
        raise ValueError("agent_loop() requires a non-None model or 'provider:model_id' spec.")

    work_model = _detach_model_for_loop(resolved_model)
    cost_tracker = work_model._cost_tracker
    assert cost_tracker is not None

    if tools:
        for tool in tools:
            work_model.add_tool(_clone_tool_for_loop(tool))

    if tool_choice is not None:
        work_model.set_tool_choice(tool_choice)

    working_messages = _clone_messages(messages)
    if system is not None:
        working_messages.insert(0, Message(role="system", content=system))

    run_state = RunState(
        deps=deps,
        stream=True,
        running=True,
        run_max_turns=max_turns,
        run_max_cost_usd=max_cost_usd,
    )
    try:
        run_state.run_loop = asyncio.get_running_loop()
        run_state.run_task = asyncio.current_task()
    except RuntimeError:
        pass

    run_id = run_state.run_id
    state_token: Optional[Any] = None
    model_state_token: Optional[Any] = None

    def _enter_state() -> None:
        nonlocal state_token, model_state_token
        if state_token is None:
            state_token = set_current_run_state(run_state)
        if model_state_token is None:
            model_state_token = Model.begin_run_state(tool_choice=tool_choice)

    def _exit_state() -> None:
        nonlocal state_token, model_state_token
        if state_token is not None:
            reset_current_run_state(state_token)
            state_token = None
        if model_state_token is not None:
            try:
                Model.reset_run_state(model_state_token)
            except ValueError:
                pass
            model_state_token = None

    collected_tools: List[Dict[str, Any]] = []
    final_content: str = ""
    final_reasoning: Optional[str] = None
    break_reason: Optional[str] = None
    break_message: Optional[str] = None
    _mw_run_end_called = False

    async def _notify_event(ev: Event) -> Event:
        if middleware_chain is not None and middleware_chain.has_on_event:
            await middleware_chain.on_event(run_state, ev)
        return ev

    try:
        yield await _notify_event(RunStartedEvent(run_id=run_id))

        turn = 0
        while True:
            if run_state.is_cancelled():
                _exit_state()
                yield await _notify_event(RunCancelledEvent(run_id=run_id))
                return

            turn += 1
            if turn > max_turns:
                break_reason = RunBreakReason.MAX_TURNS.value
                break_message = f"Reached max_turns={max_turns}."
                break

            if max_cost_usd is not None and cost_tracker.total_cost_usd >= max_cost_usd:
                break_reason = RunBreakReason.COST_BUDGET.value
                break_message = (
                    f"Cost budget exceeded: ${cost_tracker.total_cost_usd:.4f} >= ${max_cost_usd:.4f}."
                )
                break

            _enter_state()
            if transform_messages is not None:
                transformed = transform_messages(list(working_messages))
                if inspect.isawaitable(transformed):
                    transformed = await transformed
                working_messages = [
                    m if isinstance(m, Message) else Message.model_validate(m)
                    for m in transformed
                ]
            if middleware_chain is not None and middleware_chain.has_transform_messages:
                mw_transformed = await middleware_chain.transform_messages(
                    run_state, list(working_messages)
                )
                if mw_transformed is not None:
                    working_messages = [
                        m if isinstance(m, Message) else Message.model_validate(m)
                        for m in mw_transformed
                    ]

            run_state.run_messages = working_messages
            turn_text_parts: List[str] = []
            turn_reasoning_parts: List[str] = []

            if middleware_chain is not None and middleware_chain.has_wrap_model_call:
                call_start = len(working_messages)
                mw_req = ModelCallRequest(
                    model=work_model,
                    messages=working_messages,
                    stream=True,
                    tools=getattr(work_model, "tools", None),
                )

                async def _inner_model_call(req: ModelCallRequest) -> Any:
                    nonlocal call_start
                    req_swapped = req.messages is not working_messages
                    if req_swapped:
                        working_messages[:] = list(req.messages)
                    call_start = len(working_messages)
                    if req.stream:
                        try:
                            raw_stream = req.model.response_stream(working_messages)
                            try:
                                first_chunk = await raw_stream.__anext__()
                            except StopAsyncIteration:
                                async def _empty_stream() -> AsyncIterator[ModelResponse]:
                                    if False:
                                        yield ModelResponse()

                                if req_swapped and len(working_messages) > call_start:
                                    req.messages.extend(working_messages[call_start:])
                                return _empty_stream()

                            async def _replay(
                                first: Any = first_chunk,
                                stream_it: Any = raw_stream,
                                target_req: ModelCallRequest = req,
                                swapped: bool = req_swapped,
                                start_idx: int = call_start,
                            ) -> AsyncIterator[ModelResponse]:
                                try:
                                    yield first
                                    async for item in stream_it:
                                        yield item
                                finally:
                                    if swapped and len(working_messages) > start_idx:
                                        target_req.messages.extend(working_messages[start_idx:])

                            return _replay()
                        except NotImplementedError:
                            pass
                    resp = await req.model.response(working_messages)
                    if req_swapped and len(working_messages) > call_start:
                        req.messages.extend(working_messages[call_start:])
                    return resp

                mw_resp = await middleware_chain.wrap_model_call(
                    run_state, mw_req, _inner_model_call
                )
                if hasattr(mw_resp, "__aiter__"):
                    async for chunk in mw_resp:
                        if run_state.is_cancelled():
                            _exit_state()
                            yield await _notify_event(RunCancelledEvent(run_id=run_id))
                            return
                        if chunk is None:
                            continue
                        if chunk.reasoning_content:
                            delta = str(chunk.reasoning_content)
                            turn_reasoning_parts.append(delta)
                            _exit_state()
                            yield await _notify_event(
                                ReasoningDeltaEvent(delta=delta, run_id=run_id)
                            )
                            _enter_state()
                        if chunk.content:
                            delta = str(chunk.content)
                            turn_text_parts.append(delta)
                            _exit_state()
                            yield await _notify_event(
                                TextDeltaEvent(delta=delta, run_id=run_id)
                            )
                            _enter_state()
                    if len(working_messages) == call_start and (
                        turn_text_parts or turn_reasoning_parts
                    ):
                        working_messages.append(
                            Message(
                                role="assistant",
                                content="".join(turn_text_parts),
                                reasoning_content=(
                                    "".join(turn_reasoning_parts)
                                    if turn_reasoning_parts
                                    else None
                                ),
                            )
                        )
                else:
                    resp_obj = (
                        mw_resp
                        if isinstance(mw_resp, ModelResponse)
                        else ModelResponse(
                            content="" if mw_resp is None else str(mw_resp)
                        )
                    )
                    if len(working_messages) == call_start:
                        working_messages.append(
                            Message(
                                role="assistant",
                                content=resp_obj.content,
                                reasoning_content=resp_obj.reasoning_content,
                                finish_reason=resp_obj.finish_reason,
                            )
                        )
                    if run_state.is_cancelled():
                        _exit_state()
                        yield await _notify_event(RunCancelledEvent(run_id=run_id))
                        return
                    if resp_obj.reasoning_content:
                        delta = str(resp_obj.reasoning_content)
                        turn_reasoning_parts.append(delta)
                        _exit_state()
                        yield await _notify_event(
                            ReasoningDeltaEvent(delta=delta, run_id=run_id)
                        )
                        _enter_state()
                    if resp_obj.content:
                        delta = str(resp_obj.content)
                        turn_text_parts.append(delta)
                        _exit_state()
                        yield await _notify_event(
                            TextDeltaEvent(delta=delta, run_id=run_id)
                        )
                        _enter_state()
            else:
                used_stream = True
                try:
                    async for chunk in work_model.response_stream(working_messages):
                        if run_state.is_cancelled():
                            _exit_state()
                            yield await _notify_event(RunCancelledEvent(run_id=run_id))
                            return
                        if chunk is None:
                            continue
                        if chunk.reasoning_content:
                            delta = str(chunk.reasoning_content)
                            turn_reasoning_parts.append(delta)
                            _exit_state()
                            yield await _notify_event(
                                ReasoningDeltaEvent(delta=delta, run_id=run_id)
                            )
                            _enter_state()
                        if chunk.content:
                            delta = str(chunk.content)
                            turn_text_parts.append(delta)
                            _exit_state()
                            yield await _notify_event(
                                TextDeltaEvent(delta=delta, run_id=run_id)
                            )
                            _enter_state()
                except NotImplementedError:
                    used_stream = False

                if not used_stream:
                    resp = await work_model.response(working_messages)
                    if run_state.is_cancelled():
                        _exit_state()
                        yield await _notify_event(RunCancelledEvent(run_id=run_id))
                        return
                    if resp.reasoning_content:
                        delta = str(resp.reasoning_content)
                        turn_reasoning_parts.append(delta)
                        _exit_state()
                        yield await _notify_event(
                            ReasoningDeltaEvent(delta=delta, run_id=run_id)
                        )
                        _enter_state()
                    if resp.content:
                        delta = str(resp.content)
                        turn_text_parts.append(delta)
                        _exit_state()
                        yield await _notify_event(
                            TextDeltaEvent(delta=delta, run_id=run_id)
                        )
                        _enter_state()

            assistant_msg = _last_assistant_message(working_messages)
            if turn_text_parts:
                final_content = "".join(turn_text_parts)
            elif assistant_msg is not None and isinstance(assistant_msg.content, str):
                final_content = assistant_msg.content

            if turn_reasoning_parts:
                final_reasoning = "".join(turn_reasoning_parts)
            elif assistant_msg is not None and assistant_msg.reasoning_content:
                final_reasoning = assistant_msg.reasoning_content

            # Check if the model requested tool calls on this turn.
            if assistant_msg is None or not assistant_msg.tool_calls:
                break

            function_calls, provider_metadata = work_model.parse_tool_calls(
                assistant_msg, working_messages, tool_role="tool"
            )
            if not function_calls:
                # Parse errors were appended as tool error messages; let the model react.
                continue

            function_call_results: List[Message] = []
            tool_role = provider_metadata.get("tool_role", "tool")
            try:
                if middleware_chain is not None and middleware_chain.has_wrap_tool_call:
                    from agentica.runner.tool_executor import ToolExecutor

                    tool_exec_iter = ToolExecutor(
                        work_model,
                        middleware_chain=middleware_chain,
                        run_state=run_state,
                    ).run_function_calls(
                        function_calls=function_calls,
                        function_call_results=function_call_results,
                        tool_role=tool_role,
                    )
                else:
                    tool_exec_iter = work_model.run_function_calls(
                        function_calls=function_calls,
                        function_call_results=function_call_results,
                        tool_role=tool_role,
                    )
                async for tool_resp in tool_exec_iter:
                    tc = tool_resp.tool_call or {}
                    if tool_resp.event == ModelResponseEvent.tool_call_started.value:
                        _exit_state()
                        yield await _notify_event(
                            ToolCallStartEvent(
                                call_id=tc.get("tool_call_id"),
                                name=str(tc.get("tool_name") or ""),
                                args=dict(tc.get("tool_args") or {}),
                                run_id=run_id,
                            )
                        )
                        _enter_state()
                    elif tool_resp.event == ModelResponseEvent.tool_call_completed.value:
                        metrics = tc.get("metrics") or {}
                        record = {
                            "tool_call_id": tc.get("tool_call_id"),
                            "tool_name": tc.get("tool_name") or "",
                            "tool_args": dict(tc.get("tool_args") or {}),
                            "content": tc.get("content"),
                            "tool_call_error": bool(tc.get("tool_call_error", False)),
                            "exit_code": tc.get("exit_code"),
                            "metrics": dict(metrics),
                        }
                        collected_tools.append(record)
                        _exit_state()
                        yield await _notify_event(
                            ToolCallEndEvent(
                                call_id=tc.get("tool_call_id"),
                                name=str(tc.get("tool_name") or ""),
                                args=dict(tc.get("tool_args") or {}),
                                result=tc.get("content"),
                                is_error=bool(tc.get("tool_call_error", False)),
                                elapsed_s=float(metrics.get("time", 0.0)),
                                exit_code=tc.get("exit_code"),
                                display_meta=tc.get("tool_display_meta"),
                                run_id=run_id,
                            )
                        )
                        _enter_state()
            finally:
                work_model.format_tool_results(
                    function_call_results, working_messages, provider_metadata
                )

            if _has_stop_after_tool_call(working_messages):
                break

        result = RunResult(
            content=final_content,
            reasoning_content=final_reasoning,
            event=RunEvent.run_completed.value,
            messages=list(working_messages),
            model=work_model.id,
            run_id=run_id,
            tools=collected_tools or None,
            usage=work_model.usage,
            cost_tracker=cost_tracker,
            break_reason=break_reason,
            break_message=break_message,
        )
        run_state.run_response = result
        if middleware_chain is not None and middleware_chain.has_on_run_end:
            _mw_run_end_called = True
            await middleware_chain.on_run_end(run_state, result)
        _exit_state()
        yield await _notify_event(
            RunFinishedEvent(
                result=result,
                break_reason=break_reason,
                run_id=run_id,
            )
        )
    except AgentCancelledError:
        run_state.cancelled = True
        _exit_state()
        yield await _notify_event(RunCancelledEvent(run_id=run_id))
    except asyncio.CancelledError:
        _exit_state()
        if run_state.cancelled:
            yield await _notify_event(RunCancelledEvent(run_id=run_id))
        else:
            # External cancellation (asyncio.timeout, wait_for, TaskGroup, task.cancel)
            # must propagate instead of being swallowed.
            raise
    except GuardrailViolation:
        _exit_state()
        raise
    except Exception as exc:
        _exit_state()
        yield await _notify_event(RunFailedEvent(error=str(exc), run_id=run_id))
    finally:
        if (
            not _mw_run_end_called
            and middleware_chain is not None
            and middleware_chain.has_on_run_end
        ):
            _mw_run_end_called = True
            await middleware_chain.on_run_end(run_state, run_state.run_response)
        run_state.running = False
        run_state.run_messages = None
        run_state.run_loop = None
        run_state.run_task = None
        _exit_state()
        if hasattr(work_model, "close_client"):
            try:
                await work_model.close_client()
            except Exception:
                pass


@dataclass
class TurnStep:
    """One LLM + tool execution cycle yielded by ``iter_run()``."""

    step_index: int
    messages: List[Message]
    response: ModelResponse
    tool_calls: List[ToolCallInfo] = field(default_factory=list)
    is_final: bool = False
    run_id: str = ""
    break_reason: Optional[str] = None
    result: Optional[RunResult] = None

    _run_state: Optional[RunState] = field(default=None, repr=False, compare=False)
    _injected_queue: List[Message] = field(default_factory=list, repr=False, compare=False)
    _cancelled_flag: List[bool] = field(default_factory=list, repr=False, compare=False)

    def cancel(self) -> None:
        """Stop ``iter_run()`` immediately after this step without running another LLM turn."""
        if self._cancelled_flag:
            self._cancelled_flag[0] = True
        if self._run_state is not None:
            self._run_state.cancelled = True

    def inject_message(
        self,
        content: Union[str, Message],
        *,
        role: str = "user",
    ) -> None:
        """Inject a message to be appended before the next LLM turn."""
        if isinstance(content, Message):
            msg = content.model_copy(deep=True)
        else:
            msg = Message(role=role, content=str(content))
        self._injected_queue.append(msg)


@asynccontextmanager
async def iter_run(
    agent: "Agent",
    message: Optional[Union[str, List, Dict, Message]] = None,
    *,
    messages: Optional[Sequence[Union[Dict, Message]]] = None,
    session: Optional["Session"] = None,
    deps: Optional[Any] = None,
    options: Optional[RunOptions] = None,
    config: Optional[RunConfig] = None,
) -> AsyncIterator[AsyncIterator[TurnStep]]:
    """Async context manager for stepping through an ``Agent`` run turn-by-turn.

    Usage::

        async with iter_run(agent, "Debug test failure", session=session, deps=deps) as steps:
            async for step in steps:
                if step.step_index == 1:
                    step.inject_message("Keep the fix minimal.")
                if should_stop(step):
                    step.cancel()
    """
    if options is not None and config is not None:
        raise ValueError("Pass either 'options' or 'config' to iter_run(), not both.")
    effective_config = options.to_run_config() if options is not None else (config or RunConfig())

    # Fail loud if the caller supplied RunOptions / RunConfig fields that iter_run()
    # does not execute, instead of silently ignoring them.
    unsupported_fields: List[str] = []
    if effective_config.hooks is not None:
        unsupported_fields.append("hooks")
    if effective_config.fallback_models:
        unsupported_fields.append("fallback_models")
    if effective_config.fallback_on_break:
        unsupported_fields.append("fallback_on_break")
    if effective_config.save_response_to_file is not None:
        unsupported_fields.append("save_response_to_file")
    if effective_config.run_timeout is not None:
        unsupported_fields.append("timeout" if options is not None else "run_timeout")
    if effective_config.first_token_timeout is not None:
        unsupported_fields.append("first_token_timeout")
    if effective_config.idle_timeout is not None:
        unsupported_fields.append("idle_timeout")
    if effective_config.on_user_logged is not None:
        unsupported_fields.append("on_user_logged")
    if unsupported_fields:
        raise ValueError(
            f"iter_run() does not support RunOptions/RunConfig field(s): "
            f"{', '.join(unsupported_fields)}. Use run() or stream() instead."
        )

    from agentica.model.base import Model

    exec_agent = agent._clone_for_isolated_run(
        session_id=session.session_id if session is not None else agent.session_id,
        preserve_agent_id=True,
        forward_events_to_parent=True,
        share_session_log=False,
    )

    if effective_config.enabled_tools is not None:
        exec_agent._enabled_tools = list(effective_config.enabled_tools)
    if effective_config.enabled_skills is not None:
        exec_agent._enabled_skills = list(effective_config.enabled_skills)
    if effective_config.response_model is not None:
        exec_agent.response_model = effective_config.response_model
        if effective_config.use_structured_outputs is not None:
            exec_agent.use_structured_outputs = effective_config.use_structured_outputs

    if session is not None:
        prior_messages = await session.load()
        if prior_messages:
            exec_agent.add_history_to_context = True
            history_dicts = [
                _message_to_history_dict(m) for m in prior_messages if m.role != "system"
            ]
            exec_agent.working_memory.hydrate_runs_from_history(history_dicts)

    max_turns = (
        effective_config.max_turns
        if effective_config.max_turns is not None
        else (exec_agent._max_turns if exec_agent._max_turns is not None else 20)
    )
    max_cost_usd = effective_config.max_cost_usd

    run_state = RunState(
        deps=deps,
        session=session,
        stream=False,
        running=True,
        run_max_turns=max_turns,
        run_max_cost_usd=max_cost_usd,
        enabled_tools=effective_config.enabled_tools,
        enabled_skills=effective_config.enabled_skills,
        _target_agent=exec_agent,
    )
    exec_agent._active_run_state = run_state
    exec_agent.run_id = run_state.run_id
    if hasattr(agent, "_register_isolated_run"):
        agent._register_isolated_run(run_state)
    if session is not None:
        session._bind_run(run_state)

    injected_queue: List[Message] = []
    cancelled_flag: List[bool] = [False]
    collected_tools: List[Dict[str, Any]] = []
    completed_steps = 0
    work_model: Optional[Any] = None
    user_messages: List[Message] = []
    messages_for_model: List[Message] = []
    num_input_messages = 0
    step_gen: Optional[AsyncIterator[TurnStep]] = None

    try:
        exec_agent.update_model()
        work_model = exec_agent.model
        assert work_model is not None
        cost_tracker = CostTracker()
        work_model._cost_tracker = cost_tracker
        work_model.run_tools = False
        if effective_config.tool_choice is not None:
            work_model.set_tool_choice(effective_config.tool_choice)

        _prep_token = set_current_run_state(run_state)
        try:
            system_message, user_messages, messages_for_model = await exec_agent.get_messages_for_run(
                message=message,
                messages=messages,
            )
        finally:
            reset_current_run_state(_prep_token)
        num_input_messages = len(messages_for_model)

        async def _step_iterator() -> AsyncIterator[TurnStep]:
            nonlocal completed_steps
            step_idx = 0

            while True:
                if cancelled_flag[0] or run_state.is_cancelled():
                    return

                if injected_queue:
                    messages_for_model.extend(injected_queue)
                    injected_queue.clear()

                step_idx += 1
                if max_turns is not None and step_idx > max_turns:
                    return

                run_state.run_messages = messages_for_model
                step_state_token = set_current_run_state(run_state)
                step_model_token = Model.begin_run_state(tool_choice=effective_config.tool_choice)
                try:
                    model_resp = await work_model.response(messages_for_model)
                    completed_steps += 1

                    assistant_msg = _last_assistant_message(messages_for_model)
                    step_tool_infos: List[ToolCallInfo] = []
                    had_tool_calls = False

                    if assistant_msg is not None and assistant_msg.tool_calls:
                        had_tool_calls = True
                        function_calls, provider_metadata = work_model.parse_tool_calls(
                            assistant_msg, messages_for_model, tool_role="tool"
                        )
                        if function_calls:
                            function_call_results: List[Message] = []
                            tool_role = provider_metadata.get("tool_role", "tool")
                            try:
                                async for tool_resp in work_model.run_function_calls(
                                    function_calls=function_calls,
                                    function_call_results=function_call_results,
                                    tool_role=tool_role,
                                ):
                                    if tool_resp.event == ModelResponseEvent.tool_call_completed.value:
                                        tc = tool_resp.tool_call or {}
                                        collected_tools.append(dict(tc))
                                        step_tool_infos.append(ToolCallInfo.from_dict(tc))
                            finally:
                                work_model.format_tool_results(
                                    function_call_results, messages_for_model, provider_metadata
                                )
                finally:
                    reset_current_run_state(step_state_token)
                    try:
                        Model.reset_run_state(step_model_token)
                    except ValueError:
                        pass

                break_reason: Optional[str] = None
                break_message: Optional[str] = None
                stop_after_tool = _has_stop_after_tool_call(messages_for_model)

                if max_cost_usd is not None and cost_tracker.total_cost_usd >= max_cost_usd:
                    break_reason = RunBreakReason.COST_BUDGET.value
                    break_message = (
                        f"Cost budget exceeded: ${cost_tracker.total_cost_usd:.4f} >= ${max_cost_usd:.4f}."
                    )
                elif had_tool_calls and max_turns is not None and step_idx >= max_turns:
                    break_reason = RunBreakReason.MAX_TURNS.value
                    break_message = f"Reached max_turns={max_turns}."

                is_final = (
                    (not had_tool_calls)
                    or stop_after_tool
                    or (break_reason is not None)
                    or cancelled_flag[0]
                    or run_state.is_cancelled()
                )

                step_result: Optional[RunResult] = None
                if is_final:
                    turn_msgs = list(user_messages) + list(messages_for_model[num_input_messages:])
                    if system_message is not None:
                        turn_msgs = [system_message] + turn_msgs
                    step_result = RunResult(
                        content=model_resp.content,
                        reasoning_content=model_resp.reasoning_content,
                        event=RunEvent.run_completed.value,
                        messages=turn_msgs,
                        model=work_model.id,
                        run_id=run_state.run_id,
                        agent_id=exec_agent.agent_id,
                        session_id=exec_agent.session_id,
                        tools=collected_tools or None,
                        usage=work_model.usage,
                        cost_tracker=cost_tracker,
                        break_reason=break_reason,
                        break_message=break_message,
                    )
                    run_state.run_response = step_result

                step = TurnStep(
                    step_index=step_idx,
                    messages=[m.model_copy(deep=True) for m in messages_for_model],
                    response=model_resp,
                    tool_calls=step_tool_infos,
                    is_final=is_final,
                    run_id=run_state.run_id,
                    break_reason=break_reason,
                    result=step_result,
                    _run_state=run_state,
                    _injected_queue=injected_queue,
                    _cancelled_flag=cancelled_flag,
                )
                yield step

                if cancelled_flag[0] or run_state.is_cancelled():
                    return
                if is_final and not injected_queue:
                    return

        step_gen = _step_iterator()
        yield step_gen
    finally:
        if step_gen is not None:
            try:
                await step_gen.aclose()
            except Exception:
                pass
        if session is not None and completed_steps > 0:
            new_turn_messages = [
                m
                for m in (list(user_messages) + list(messages_for_model[num_input_messages:]))
                if m.role != "system"
            ]
            if new_turn_messages:
                await session.append(new_turn_messages)
        if session is not None:
            session._unbind_run(run_state)
        if hasattr(agent, "_unregister_isolated_run"):
            agent._unregister_isolated_run(run_state)
        exec_agent._active_run_state = None
        run_state.running = False
        run_state.run_messages = None
        if work_model is not None and hasattr(work_model, "close_client"):
            try:
                await work_model.close_client()
            except Exception:
                pass


__all__ = [
    "agent_loop",
    "iter_run",
    "TurnStep",
]
