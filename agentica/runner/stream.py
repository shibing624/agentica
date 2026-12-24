# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Runner streaming adapters and idle/run timeout wrappers
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from typing import (
    Any,
    AsyncIterator,
    cast,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    TYPE_CHECKING,
    Union,
)
from uuid import uuid4


from agentica.utils.log import logger
from agentica.utils.async_utils import run_sync
from agentica.agent.hooks import RunHooks
from agentica.model.message import Message
from agentica.run.input import merge_run_config, reject_unknown_run_kwargs
from agentica.run.response import AgentCancelledError, RunResponse
from agentica.run.config import RunConfig, RunOptions
from agentica.run.state import RunState
from agentica.utils.string import parse_structured_output

if TYPE_CHECKING:
    from agentica.sessions.session import Session


def _message_to_history_dict(msg: Message) -> Dict[str, Any]:
    """Serialize a ``Message`` for ``WorkingMemory.hydrate_runs_from_history``."""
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



class StreamMixin:
    """Extracted Runner methods."""

    agent: Any
    _run_impl: Any
    _resolve_max_api_retry: Any
    _isolate_fallback_models: Any

    async def _wrap_stream_with_timeout(
        self,
        stream_iter: AsyncIterator[RunResponse],
        run_timeout: Optional[float] = None,
        first_token_timeout: Optional[float] = None,
        idle_timeout: Optional[float] = None,
    ) -> AsyncIterator[RunResponse]:
        """Wrap an async streaming iterator with timeout control.

        Three independent timeouts (any one can fire):
        - first_token_timeout: max seconds to wait for the first token.
        - idle_timeout:        max seconds between consecutive tokens.
                               Detects "silent hang" where the connection stays
                               open but no data flows (mirrors CC's stream idle
                               watchdog in claude.ts).
        - run_timeout:         max total wall-clock seconds for the entire stream.
        """
        start_time = time.time()
        first_token_received = False
        last_token_time = start_time

        async for item in stream_iter:
            now = time.time()

            if not first_token_received:
                elapsed = now - start_time
                if first_token_timeout is not None and elapsed > first_token_timeout:
                    logger.warning(f"First token timed out after {first_token_timeout} seconds")
                    yield RunResponse(
                        run_id=str(uuid4()),
                        content=f"First token timed out after {first_token_timeout} seconds",
                        event="FirstTokenTimeout",
                    )
                    return
                first_token_received = True

            if run_timeout is not None:
                elapsed = now - start_time
                if elapsed > run_timeout:
                    logger.warning(f"Stream run timed out after {run_timeout} seconds")
                    yield RunResponse(
                        run_id=str(uuid4()),
                        content=f"Stream run timed out after {run_timeout} seconds",
                        event="RunTimeout",
                    )
                    return

            # Idle watchdog: detect "silent hang" between tokens
            if idle_timeout is not None and first_token_received:
                idle_elapsed = now - last_token_time
                if idle_elapsed > idle_timeout:
                    logger.warning(f"Stream idle timeout: no token for {idle_elapsed:.1f}s (limit {idle_timeout}s)")
                    yield RunResponse(
                        run_id=str(uuid4()),
                        content=f"Stream idle timeout: no new token for {idle_timeout} seconds",
                        event="StreamIdleTimeout",
                    )
                    return

            last_token_time = now
            yield item

    async def _run_with_timeout(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        run_timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> RunResponse:
        """Run the Agent with timeout control (non-streaming only)."""
        try:
            coro = self._consume_run(
                message=message,
                audio=audio,
                images=images,
                videos=videos,
                messages=messages,
                **kwargs,
            )
            result = await asyncio.wait_for(coro, timeout=run_timeout)
            return result
        except asyncio.TimeoutError:
            logger.warning(f"Agent run timed out after {run_timeout} seconds")
            return RunResponse(
                run_id=str(uuid4()),
                content=f"Agent run timed out after {run_timeout} seconds",
                event="RunTimeout",
            )

    async def _consume_run(
        self,
        message=None,
        *,
        audio=None,
        images=None,
        videos=None,
        messages=None,
        _run_state: Optional[RunState] = None,
        **kwargs,
    ) -> RunResponse:
        """Consume the _run_impl async generator and return the final response."""
        agent = self.agent
        run_response = None
        async for response in self._run_impl(
            message=message,
            stream=False,
            audio=audio,
            images=images,
            videos=videos,
            messages=messages,
            _run_state=_run_state,
            **kwargs,
        ):
            run_response = response

        if run_response is None:
            raise RuntimeError("Agent run completed without producing a response")

        if agent.response_model is not None:
            if agent.use_structured_outputs:
                if isinstance(run_response.content, agent.response_model):
                    return run_response

            if isinstance(run_response.content, str):
                try:
                    structured_output = parse_structured_output(run_response.content, agent.response_model)
                    if structured_output is not None:
                        run_response.content = structured_output
                        run_response.content_type = agent.response_model.__name__
                        if agent.run_response is not None:
                            agent.run_response.content = structured_output
                            agent.run_response.content_type = agent.response_model.__name__
                except Exception as e:
                    logger.warning(
                        f"Failed to convert response to output model "
                        f"'{agent.response_model.__name__ if agent.response_model else None}': {e} "
                        f"[agent={agent.identifier}, run_id={agent.run_id}]"
                    )

        return run_response

    def _prepare_execution_target(
        self,
        *,
        config: Optional[RunConfig],
        options: Optional[RunOptions],
        session: Optional["Session"],
        deps: Optional[Any],
        run_state: Optional[RunState],
    ) -> tuple[Any, Optional[RunConfig], RunState, bool]:
        """Choose execution target (self vs isolated clone) atomically before any await."""
        if options is not None and config is not None:
            raise ValueError("Pass either 'options' or 'config', not both.")
        effective_config = options.to_run_config() if options is not None else config

        release_slot = False
        if session is not None and hasattr(self.agent, "_clone_for_isolated_run"):
            exec_agent = self.agent._clone_for_isolated_run(
                session_id=session.session_id,
                preserve_agent_id=True,
                forward_events_to_parent=True,
                share_session_log=False,
            )
        elif hasattr(self.agent, "_try_acquire_run_slot"):
            if self.agent._try_acquire_run_slot():
                exec_agent = self.agent
                release_slot = True
            else:
                exec_agent = self.agent._clone_for_isolated_run(
                    preserve_agent_id=True,
                    forward_events_to_parent=True,
                    share_session_log=True,
                )
        else:
            exec_agent = self.agent

        state = run_state if run_state is not None else RunState(deps=deps, session=session)
        if deps is not None:
            state.deps = deps
        if session is not None:
            state.session = session
        state._target_agent = exec_agent
        return exec_agent, effective_config, state, release_slot

    @staticmethod
    async def _hydrate_session_into_agent(exec_agent: Any, session: "Session") -> None:
        prior_messages = await session.load()
        if not prior_messages:
            return
        exec_agent.add_history_to_context = True
        history_dicts = [
            _message_to_history_dict(m) for m in prior_messages if m.role != "system"
        ]
        if history_dicts:
            exec_agent.working_memory.hydrate_runs_from_history(history_dicts)

    @staticmethod
    async def _persist_turn_to_session(
        session: "Session",
        response: Optional[RunResponse],
    ) -> None:
        if response is None or not response.messages:
            return
        turn_messages = [m for m in response.messages if m.role != "system"]
        if turn_messages:
            await session.append(turn_messages)

    @staticmethod
    def _apply_per_run_overrides(agent: Any, config: RunConfig) -> Dict[str, Any]:
        saved: Dict[str, Any] = {}
        if config.response_model is not None:
            saved["response_model"] = agent.response_model
            saved["use_structured_outputs"] = agent.use_structured_outputs
            agent.response_model = config.response_model
            if config.use_structured_outputs is not None:
                agent.use_structured_outputs = config.use_structured_outputs
        if config.tool_choice is not None and hasattr(agent, "tool_config"):
            saved["tool_choice"] = agent.tool_config.tool_choice
            agent.tool_config.tool_choice = config.tool_choice
        return saved

    @staticmethod
    def _restore_per_run_overrides(agent: Any, saved: Dict[str, Any]) -> None:
        if "response_model" in saved:
            agent.response_model = saved["response_model"]
            agent.use_structured_outputs = saved["use_structured_outputs"]
        if "tool_choice" in saved and hasattr(agent, "tool_config"):
            agent.tool_config.tool_choice = saved["tool_choice"]

    async def run(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> RunResponse:
        """Run the Agent and return the final response (non-streaming)."""
        _run_state = kwargs.pop("_run_state", None)
        reject_unknown_run_kwargs(kwargs)
        exec_agent, resolved_config, active_state, release_slot = self._prepare_execution_target(
            config=config,
            options=options,
            session=session,
            deps=deps,
            run_state=_run_state,
        )
        isolated = exec_agent is not self.agent
        if isolated and hasattr(self.agent, "_register_isolated_run"):
            self.agent._register_isolated_run(active_state)
        try:
            if session is not None:
                session._bind_run(active_state)
                await self._hydrate_session_into_agent(exec_agent, session)
            result = await exec_agent._runner._run_on_self(
                message=message,
                messages=messages,
                audio=audio,
                images=images,
                videos=videos,
                timeout=timeout,
                hooks=hooks,
                config=resolved_config,
                _run_state=active_state,
                **kwargs,
            )
            if session is not None:
                await self._persist_turn_to_session(session, result)
            return result
        finally:
            if session is not None:
                session._unbind_run(active_state)
            if isolated and hasattr(self.agent, "_unregister_isolated_run"):
                self.agent._unregister_isolated_run(active_state)
            if release_slot:
                self.agent._release_run_slot()

    async def _run_on_self(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        _run_state: Optional[RunState] = None,
        **kwargs: Any,
    ) -> RunResponse:
        """Execute a non-streaming run directly on ``self.agent``."""
        config = merge_run_config(config, timeout=timeout, hooks=hooks)
        run_timeout = config.run_timeout
        save_response_to_file = config.save_response_to_file
        effective_hooks = config.hooks
        enabled_tools = config.enabled_tools
        enabled_skills = config.enabled_skills
        source = config.source

        saved_overrides = self._apply_per_run_overrides(self.agent, config)
        self.agent._run_max_cost_usd = config.max_cost_usd
        self.agent._run_timeout = config.run_timeout
        self.agent._run_max_turns = config.max_turns
        self.agent._run_automated_input = config.automated_input
        self.agent._run_channel = config.channel
        self.agent._run_input_meta = config.input_meta
        self.agent._run_ticket_id = config.ticket_id
        self.agent._run_on_user_logged = config.on_user_logged
        self.agent._run_max_api_retry = self._resolve_max_api_retry(
            self.agent,
            config,
        )
        self.agent._run_fallback_models = self._isolate_fallback_models(
            list(config.fallback_models or self.agent.fallback_models or [])
        )
        self.agent._run_fallback_on_break = bool(config.fallback_on_break or self.agent.fallback_on_break)

        try:
            if run_timeout is not None:
                return await self._run_with_timeout(
                    message=message,
                    audio=audio,
                    images=images,
                    videos=videos,
                    messages=messages,
                    run_timeout=run_timeout,
                    save_response_to_file=save_response_to_file,
                    hooks=effective_hooks,
                    enabled_tools=enabled_tools,
                    enabled_skills=enabled_skills,
                    source=source,
                    _run_state=_run_state,
                    **kwargs,
                )

            if self.agent.response_model is not None:
                return await self._consume_run(
                    message=message,
                    audio=audio,
                    images=images,
                    videos=videos,
                    messages=messages,
                    save_response_to_file=save_response_to_file,
                    hooks=effective_hooks,
                    enabled_tools=enabled_tools,
                    enabled_skills=enabled_skills,
                    source=source,
                    _run_state=_run_state,
                    **kwargs,
                )

            final_response = None
            try:
                async for response in self._run_impl(
                    message=message,
                    stream=False,
                    audio=audio,
                    images=images,
                    videos=videos,
                    messages=messages,
                    save_response_to_file=save_response_to_file,
                    hooks=effective_hooks,
                    enabled_tools=enabled_tools,
                    enabled_skills=enabled_skills,
                    source=source,
                    _run_state=_run_state,
                    **kwargs,
                ):
                    final_response = response
            except asyncio.CancelledError:
                self.agent._cancelled = False
                raise AgentCancelledError("Agent run cancelled by user") from None
            if final_response is None:
                raise RuntimeError("Agent run completed without producing a response")
            return final_response
        finally:
            self._restore_per_run_overrides(self.agent, saved_overrides)

    async def run_stream(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunResponse]:
        """Run the Agent and stream incremental responses."""
        _run_state = kwargs.pop("_run_state", None)
        reject_unknown_run_kwargs(kwargs)
        exec_agent, resolved_config, active_state, release_slot = self._prepare_execution_target(
            config=config,
            options=options,
            session=session,
            deps=deps,
            run_state=_run_state,
        )
        isolated = exec_agent is not self.agent
        if isolated and hasattr(self.agent, "_register_isolated_run"):
            self.agent._register_isolated_run(active_state)
        last_response: Optional[RunResponse] = None
        try:
            if session is not None:
                session._bind_run(active_state)
                await self._hydrate_session_into_agent(exec_agent, session)
            async for item in exec_agent._runner._run_stream_on_self(
                message=message,
                messages=messages,
                audio=audio,
                images=images,
                videos=videos,
                timeout=timeout,
                hooks=hooks,
                config=resolved_config,
                _run_state=active_state,
                **kwargs,
            ):
                last_response = item
                yield item
            if session is not None:
                final_resp = active_state.run_response or last_response
                await self._persist_turn_to_session(session, final_resp)
        finally:
            if session is not None:
                session._unbind_run(active_state)
            if isolated and hasattr(self.agent, "_unregister_isolated_run"):
                self.agent._unregister_isolated_run(active_state)
            if release_slot:
                self.agent._release_run_slot()

    async def _run_stream_on_self(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        _run_state: Optional[RunState] = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunResponse]:
        """Execute a streaming run directly on ``self.agent``."""
        config = merge_run_config(config, timeout=timeout, hooks=hooks)
        stream_intermediate_steps = config.stream_intermediate_steps
        run_timeout = config.run_timeout
        first_token_timeout = config.first_token_timeout
        idle_timeout = config.idle_timeout
        save_response_to_file = config.save_response_to_file
        effective_hooks = config.hooks
        enabled_tools = config.enabled_tools
        enabled_skills = config.enabled_skills
        source = config.source

        saved_overrides = self._apply_per_run_overrides(self.agent, config)
        self.agent._run_max_cost_usd = config.max_cost_usd
        self.agent._run_timeout = config.run_timeout
        self.agent._run_max_turns = config.max_turns
        self.agent._run_automated_input = config.automated_input
        self.agent._run_channel = config.channel
        self.agent._run_input_meta = config.input_meta
        self.agent._run_ticket_id = config.ticket_id
        self.agent._run_on_user_logged = config.on_user_logged
        self.agent._run_max_api_retry = self._resolve_max_api_retry(
            self.agent,
            config,
        )
        self.agent._run_fallback_models = self._isolate_fallback_models(
            list(config.fallback_models or self.agent.fallback_models or [])
        )
        self.agent._run_fallback_on_break = bool(config.fallback_on_break or self.agent.fallback_on_break)

        try:
            if self.agent.response_model is not None:
                raise ValueError("Structured output does not support streaming. Use run() instead.")

            resp: AsyncIterator[RunResponse] = self._run_impl(
                message=message,
                stream=True,
                audio=audio,
                images=images,
                videos=videos,
                messages=messages,
                stream_intermediate_steps=stream_intermediate_steps,
                save_response_to_file=save_response_to_file,
                hooks=effective_hooks,
                enabled_tools=enabled_tools,
                enabled_skills=enabled_skills,
                source=source,
                _run_state=_run_state,
                **kwargs,
            )
            if run_timeout is not None or first_token_timeout is not None or idle_timeout is not None:
                resp = self._wrap_stream_with_timeout(
                    resp,
                    run_timeout=run_timeout,
                    first_token_timeout=first_token_timeout,
                    idle_timeout=idle_timeout,
                )

            try:
                async for item in resp:
                    yield item
            except asyncio.CancelledError:
                self.agent._cancelled = False
                raise AgentCancelledError("Agent run cancelled by user") from None
        finally:
            self._restore_per_run_overrides(self.agent, saved_overrides)

    def run_sync(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> RunResponse:
        """Synchronous wrapper for `run()` (non-streaming only)."""
        return run_sync(
            self.run(
                message=message,
                messages=messages,
                audio=audio,
                images=images,
                videos=videos,
                timeout=timeout,
                hooks=hooks,
                config=config,
                options=options,
                session=session,
                deps=deps,
                **kwargs,
            )
        )

    def run_stream_sync(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator[RunResponse]:
        """Synchronous wrapper for `run_stream()`."""
        sync_run_state = RunState(deps=deps, session=session)

        def _iter_from_async(ait: AsyncIterator[RunResponse]) -> Iterator[RunResponse]:
            sentinel = object()
            q: "queue.Queue[object]" = queue.Queue()
            producer_ref: Dict[str, Any] = {"loop": None, "task": None}

            def _producer() -> None:
                async def _consume() -> None:
                    producer_ref["loop"] = asyncio.get_running_loop()
                    producer_ref["task"] = asyncio.current_task()
                    try:
                        async for item in ait:
                            q.put(item)
                    except BaseException as e:
                        q.put(e)
                    finally:
                        try:
                            if hasattr(ait, "aclose"):
                                await ait.aclose()  # type: ignore[attr-defined]
                        finally:
                            q.put(sentinel)

                asyncio.run(_consume())

            thread = threading.Thread(target=_producer, daemon=True)
            thread.start()

            completed = False
            try:
                while True:
                    # Use timeout so KeyboardInterrupt can be delivered promptly
                    try:
                        item = q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is sentinel:
                        completed = True
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield cast(RunResponse, item)
            finally:
                # If the caller stopped consuming early (break / exception /
                # GeneratorExit) the producer thread is still driving the agent
                # to completion in the background — burning tokens silently.
                # Cancel it (thread-safe) so an abandoned stream doesn't keep
                # calling tools/LLMs with nobody listening.
                if not completed:
                    logger.info("run_stream_sync consumer exited early; cancelling background agent run")
                    target = sync_run_state._target_agent
                    if target is None or target is self.agent:
                        self.agent.cancel()
                    else:
                        sync_run_state.cancel()
                    p_loop = producer_ref.get("loop")
                    p_task = producer_ref.get("task")
                    if p_loop is not None and p_task is not None and not p_task.done():
                        try:
                            p_loop.call_soon_threadsafe(p_task.cancel)
                        except RuntimeError:
                            pass

        return _iter_from_async(
            self.run_stream(
                message=message,
                messages=messages,
                audio=audio,
                images=images,
                videos=videos,
                timeout=timeout,
                hooks=hooks,
                config=config,
                options=options,
                session=session,
                deps=deps,
                _run_state=sync_run_state,
                **kwargs,
            )
        )

