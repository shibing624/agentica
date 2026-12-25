# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Terminal rendering for Agent results (Async-First)

This module hosts two layers:

1. **Standalone helpers** (preferred, no ``Agent`` subclass required):

   - :func:`print_result` — render a finished ``RunResponse`` to stdout.
   - :func:`print_stream` — consume an ``AsyncIterator[RunResponse]`` and render
     incremental thinking / tool calls / answer to stdout.

   ``print_stream`` is keyed on the *stream* rather than on the ``Agent``, so it
   works with ``agent.run_stream(...)`` and with any other producer of the same
   ``RunResponse`` chunks (tests, custom runners, gateway replays).

2. **``PrinterMixin``** — the legacy in-place API on ``Agent``
   (``print_response*`` / ``cli_app``). Removed from ``Agent``'s base classes
   in SDK v2.0; retained here only as an opt-in helper class delegating to the
   standalone functions above. New code should call :func:`print_result` /
   :func:`print_stream` / :func:`print_stream_sync` directly, or use the full
   CLI (``from agentica.cli import main``).

All core entry points are async. Synchronous wrappers use ``run_sync()``.
"""

import inspect
from typing import (
    Any,
    AsyncIterator,
    Callable,
    cast,
    Dict,
    get_args,
    List,
    Optional,
    Union,
)

from agentica.utils.log import logger
from agentica.utils.async_utils import run_sync
from agentica.model.message import Message
from agentica.run.display import RunDisplayEventKind, classify_run_response
from agentica.run.events import (
    Event,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)
from agentica.run.response import ToolCallInfo
from agentica.utils.message import get_text_from_message

_EVENT_TYPES = get_args(Event)

# Same set as the web row: the call line is enough. CLI still prints a
# one-liner count at completion; SDK stdout matches the web body policy.
_HIDE_RESULT_TOOLS = frozenset({"read_file", "glob", "grep"})
_RESULT_PREVIEW_CHARS = 200

ModelResolver = Optional[Callable[[str, Dict[str, Any]], Optional[str]]]


def _tool_call_line(
    tool_info, work_dir: Optional[str] = None,
    model_resolver: ModelResolver = None,
) -> str:
    """CLI ``format_tool_display`` copy on one stdout line.

    ``model_resolver`` is the owning agent's ``describe_tool_model``, so a
    ``task`` line names the model it will run here too — the
    SDK / ``--print`` path is often the one being piped into a log.
    """
    from pathlib import Path

    from agentica.cli.display.tool_format import HANDOFF_TOOLS, format_tool_display

    name = tool_info.tool_name or "unknown"
    args = tool_info.tool_args or {}
    model_label: Optional[str] = None
    # Only the handoff tools carry the label, and resolving it reads
    # config.yaml — do not pay for it on every other call.
    if model_resolver is not None and name in HANDOFF_TOOLS:
        try:
            model_label = model_resolver(name, args)
        except Exception:
            model_label = None
    # Without work_dir the formatter falls back to os.getcwd(), which is the
    # wrong root whenever the agent runs against another directory
    # (SDK embedding).
    display = format_tool_display(
        name,
        args,
        work_dir=Path(work_dir) if work_dir else None,
        model_label=model_label,
    )
    if display:
        return f"  🔧 {name} {display}"
    return f"  🔧 {name}"


def _tool_result_line(tool_info) -> Optional[str]:
    name = tool_info.tool_name or "unknown"
    if name in _HIDE_RESULT_TOOLS and not tool_info.is_error:
        return None
    result = str(tool_info.content or "")
    if not result:
        return None
    preview = (
        result[:_RESULT_PREVIEW_CHARS] + "..."
        if len(result) > _RESULT_PREVIEW_CHARS
        else result
    )
    return f"     📤 {name}: {preview}"


# ===========================================================================
# Standalone helpers (the v2 surface; no Agent required)
# ===========================================================================


def _print_message_header(message: Union[List, Dict, str, Message]) -> None:
    message_content = get_text_from_message(message)
    print("=" * 80)
    print("📝 MESSAGE")
    print("=" * 80)
    print(message_content)
    print()


def print_result(
    response: Any,
    *,
    show_reasoning: bool = True,
    show_tool_calls: bool = True,
    work_dir: Optional[str] = None,
    model_resolver: ModelResolver = None,
) -> None:
    """Print a finished ``RunResponse`` to stdout.

    The standalone counterpart of ``Agent.print_response_sync()``: it takes the
    *result* rather than the ``Agent``, so callers do not need ``PrinterMixin``.

    Usage::

        from agentica.agent.printer import print_result

        response = await agent.run("Summarise README.md")
        print_result(response, work_dir=agent.work_dir)

    Args:
        response: A ``RunResponse`` (or any object with the same attributes).
        show_reasoning: Print ``reasoning_content`` when present.
        show_tool_calls: Print tool call lines (and results).
        work_dir: Root used to shorten tool display paths; the standalone
            caller's cwd is used when omitted.
        model_resolver: ``DescribeToolModel``-shaped callable so ``task`` lines
            can name the model they run. Optional.
    """
    print("=" * 80)
    print("🤖 RESPONSE")
    print("=" * 80)

    has_reasoning = (
        show_reasoning
        and hasattr(response, "reasoning_content")
        and response.reasoning_content
    )
    if has_reasoning:
        print("💭 THINKING")
        print("-" * 40)
        print(response.reasoning_content)

    tools_shown = False
    tools = getattr(response, "tools", None)
    if show_tool_calls and tools:
        print()
        for tool in tools:
            info = tool if isinstance(tool, ToolCallInfo) else ToolCallInfo.from_dict(tool)
            print(_tool_call_line(info, work_dir, model_resolver=model_resolver))
            result_line = _tool_result_line(info)
            if result_line:
                print(result_line)
            tools_shown = True

    if has_reasoning or tools_shown:
        print()
        print("-" * 40)
        print("💬 ANSWER")
        print("-" * 40)

    content = getattr(response, "content", None)
    if content:
        print(content)


async def print_stream(
    stream_iter: AsyncIterator[Any],
    *,
    show_reasoning: bool = True,
    show_tool_calls: bool = True,
    work_dir: Optional[str] = None,
    model_resolver: ModelResolver = None,
) -> None:
    """Consume an ``Event`` stream or legacy ``RunResponse`` stream and print incrementally.

    The standalone counterpart of ``Agent.print_response_stream()``: it is
    keyed on the *iterator*, so ``agent`` is not part of the signature.

    Chunks are **deltas**: ``content`` / ``reasoning_content`` (or
    ``TextDeltaEvent.delta`` / ``ReasoningDeltaEvent.delta``) carry only the
    text produced since the previous chunk, and two consecutive identical
    deltas are legitimate (``"\\n"`` then ``"\\n"``). Deltas are printed
    verbatim and never deduped.

    Usage::

        from agentica import stream
        from agentica.agent.printer import print_stream

        await print_stream(stream(agent, "Refactor parser.py"),
                           work_dir=agent.work_dir)

    Args:
        stream_iter: An async iterator of SDK v2 typed ``Event`` instances
            (from ``stream(agent, ...)`` / ``agent.stream(...)``) or legacy
            ``RunResponse`` chunks (from ``agent.run_stream(...)``).
        show_reasoning: Stream reasoning deltas as ``THINKING``.
        show_tool_calls: Print tool call lines and results.
        work_dir: Root used to shorten tool display paths.
        model_resolver: Optional ``task`` model label resolver, see
            :func:`print_result`.
    """
    print("=" * 80)
    print("🤖 RESPONSE")
    print("=" * 80)

    _in_thinking = False
    _need_answer_header = False

    async for item in stream_iter:
        if isinstance(item, _EVENT_TYPES):
            if isinstance(item, ToolCallStartEvent):
                _in_thinking = False
                if not show_tool_calls:
                    continue
                tool_info = ToolCallInfo(
                    tool_call_id=item.call_id,
                    tool_name=item.name,
                    tool_args=dict(item.args),
                )
                call_line = _tool_call_line(tool_info, work_dir, model_resolver=model_resolver)
                print(f"\n{call_line}", flush=True)
                _need_answer_header = True
                continue

            if isinstance(item, ToolCallEndEvent):
                _in_thinking = False
                if not show_tool_calls:
                    continue
                tool_info = ToolCallInfo(
                    tool_call_id=item.call_id,
                    tool_name=item.name,
                    tool_args=dict(item.args),
                    content=item.result,
                    is_error=item.is_error,
                    elapsed=item.elapsed_s,
                    exit_code=item.exit_code,
                    tool_display_meta=item.display_meta,
                )
                result_line = _tool_result_line(tool_info)
                if result_line:
                    print(result_line, flush=True)
                _need_answer_header = True
                continue

            if isinstance(item, ReasoningDeltaEvent):
                if show_reasoning and item.delta:
                    if not _in_thinking:
                        print("💭 THINKING")
                        print("-" * 40)
                        _in_thinking = True
                    print(item.delta, end="", flush=True)
                    _need_answer_header = True
                continue

            if isinstance(item, TextDeltaEvent):
                if item.delta:
                    if _need_answer_header:
                        print()
                        print("-" * 40)
                        print("💬 ANSWER")
                        print("-" * 40)
                        _need_answer_header = False
                        _in_thinking = False
                    print(item.delta, end="", flush=True)
                continue

            # Lifecycle / metadata / terminal events are non-rendering.
            continue

        run_response = item
        display_event = classify_run_response(run_response)
        kind = display_event.kind

        if kind in (
            RunDisplayEventKind.METADATA_SKIP,
            RunDisplayEventKind.TELEMETRY_ONLY,
        ):
            continue

        if kind in (
            RunDisplayEventKind.TOOL_STARTED,
            RunDisplayEventKind.TOOL_COMPLETED,
        ):
            _in_thinking = False
            if not show_tool_calls:
                continue
            tool_info = getattr(run_response, "tool_call", None)
            if tool_info is None:
                continue
            if kind == RunDisplayEventKind.TOOL_STARTED:
                call_line = _tool_call_line(tool_info, work_dir, model_resolver=model_resolver)
                print(f"\n{call_line}", flush=True)
                _need_answer_header = True
            else:
                result_line = _tool_result_line(tool_info)
                if result_line:
                    print(result_line, flush=True)
                _need_answer_header = True
            continue

        reasoning = getattr(run_response, "reasoning_content", None)
        if show_reasoning and reasoning:
            if not _in_thinking:
                print("💭 THINKING")
                print("-" * 40)
                _in_thinking = True
            print(reasoning, end="", flush=True)
            _need_answer_header = True

        content = getattr(run_response, "content", None)
        if content:
            if _need_answer_header:
                print()
                print("-" * 40)
                print("💬 ANSWER")
                print("-" * 40)
                _need_answer_header = False
                _in_thinking = False
            print(content, end="", flush=True)

    print()  # final newline


def print_stream_sync(
    stream_iter: Any,
    *,
    show_reasoning: bool = True,
    show_tool_calls: bool = True,
    work_dir: Optional[str] = None,
    model_resolver: ModelResolver = None,
) -> None:
    """Synchronous adapter for :func:`print_stream`.

    Accepts either an async iterator (``stream(agent, ...)`` / ``agent.stream(...)``
    / ``agent.run_stream(...)``) or an already synchronous iterator
    (``stream_sync(agent, ...)`` / ``agent.stream_sync(...)`` /
    ``agent.run_stream_sync(...)``).

    A coroutine object is rejected: ``agent.run()`` / a bare ``await``-able is
    not a stream, and silently iterating it would hang.
    """
    if inspect.iscoroutine(stream_iter):
        # Close it first so Python does not emit "coroutine was never awaited".
        stream_iter.close()
        raise TypeError(
            "print_stream_sync() expects an iterator of Event or RunResponse chunks, "
            "got a coroutine object. Pass stream(agent, ...) / stream_sync(agent, ...) "
            "or agent.stream(...) / agent.run_stream(...) (or any async/sync iterator), "
            "and use print_result(await run(agent, ...)) for a single result."
        )

    async def _drain() -> None:
        await print_stream(
            _as_async_iter(stream_iter),
            show_reasoning=show_reasoning,
            show_tool_calls=show_tool_calls,
            work_dir=work_dir,
            model_resolver=model_resolver,
        )

    run_sync(_drain())


async def _as_async_iter(source: Any) -> AsyncIterator[Any]:
    """Adapt a sync iterator to an async iterator; async ones pass through."""
    if hasattr(source, "__aiter__"):
        async for item in source:
            yield item
        return
    for item in source:
        yield item


def _prepare_stream_kwargs(
    kwargs: Dict[str, Any],
    stream_intermediate_steps: bool,
    show_tool_calls: bool,
) -> Dict[str, Any]:
    """Build ``run_stream`` kwargs so tool/thinking events actually arrive."""
    from agentica.run.config import RunConfig

    params = dict(kwargs)
    _save = params.pop("save_response_to_file", None)
    _cfg = params.pop("config", None) or RunConfig(
        stream_intermediate_steps=stream_intermediate_steps or show_tool_calls,
        save_response_to_file=_save,
    )
    if not _cfg.stream_intermediate_steps and (stream_intermediate_steps or show_tool_calls):
        _cfg.stream_intermediate_steps = True
    params["config"] = _cfg
    return params


class PrinterMixin:
    """Legacy in-place print methods for ``Agent``.

    .. deprecated::
        Terminal rendering is not part of the core ``Agent`` entity in SDK v2.
        Prefer the standalone :func:`print_result` / :func:`print_stream`
        helpers in this module, or the full CLI surface
        (``from agentica.cli import main``). These methods are kept in Phase 1
        and delegate straight to the standalone helpers; they will be removed
        in v2.0 (see ``docs/rfcs/sdk-v2-ai-agent-first-refactor.md``).
    """

    def _tool_model_resolver(self) -> ModelResolver:
        """The host Agent's ``describe_tool_model``, if it has one.

        Looked up rather than called directly so the mixin still works on a
        host that does not mix in Agent (tests, third-party reuse).
        """
        resolver = getattr(self, "describe_tool_model", None)
        return cast(Any, resolver) if callable(resolver) else None

    async def print_response(
        self,
        message: Optional[Union[List, Dict, str, Message]] = None,
        *,
        messages: Optional[List[Union[Dict, Message]]] = None,
        show_message: bool = True,
        show_reasoning: bool = True,
        show_tool_calls: bool = True,
        **kwargs: Any,
    ) -> None:
        """Print the response from the Agent (non-streaming, async).

        Deprecated: delegates to :func:`print_result`. Prefer::

            print_result(await agent.run(message))

        For streaming output, use print_response_stream().
        For synchronous usage, use print_response_sync() / print_response_stream_sync().
        """
        if show_message and message is not None:
            _print_message_header(message)

        run_response = await self.run(message=message, messages=messages, **kwargs)

        print_result(
            run_response,
            show_reasoning=show_reasoning,
            show_tool_calls=show_tool_calls,
            work_dir=getattr(self, "work_dir", None),
            model_resolver=self._tool_model_resolver(),
        )

    async def print_response_stream(
        self,
        message: Optional[Union[List, Dict, str, Message]] = None,
        *,
        messages: Optional[List[Union[Dict, Message]]] = None,
        show_message: bool = True,
        show_reasoning: bool = True,
        show_tool_calls: bool = True,
        stream_intermediate_steps: bool = False,
        **kwargs: Any,
    ) -> None:
        """Print the streaming response from the Agent (async).

        Deprecated: delegates to :func:`print_stream`. Prefer::

            await print_stream(agent.run_stream(message))

        Usage:
            await agent.print_response_stream("...")
        """
        if self.response_model is not None:
            logger.warning("Structured output does not support streaming. Falling back to non-streaming.")
            return await self.print_response(
                message=message,
                messages=messages,
                show_message=show_message,
                show_reasoning=show_reasoning,
                show_tool_calls=show_tool_calls,
                **kwargs,
            )

        if show_message and message is not None:
            _print_message_header(message)

        stream_kwargs = _prepare_stream_kwargs(
            kwargs,
            stream_intermediate_steps=stream_intermediate_steps,
            show_tool_calls=show_tool_calls,
        )

        await print_stream(
            self.run_stream(message=message, messages=messages, **stream_kwargs),
            show_reasoning=show_reasoning,
            show_tool_calls=show_tool_calls,
            work_dir=getattr(self, "work_dir", None),
            model_resolver=self._tool_model_resolver(),
        )

    def print_response_sync(
        self,
        message: Optional[Union[List, Dict, str, Message]] = None,
        *,
        messages: Optional[List[Union[Dict, Message]]] = None,
        show_message: bool = True,
        show_reasoning: bool = True,
        show_tool_calls: bool = True,
        **kwargs: Any,
    ) -> None:
        """Synchronous wrapper for print_response() (non-streaming).

        Deprecated: use :func:`print_result` with ``agent.run_sync()``.
        """
        run_sync(
            self.print_response(
                message=message,
                messages=messages,
                show_message=show_message,
                show_reasoning=show_reasoning,
                show_tool_calls=show_tool_calls,
                **kwargs,
            )
        )

    def print_response_stream_sync(
        self,
        message: Optional[Union[List, Dict, str, Message]] = None,
        *,
        messages: Optional[List[Union[Dict, Message]]] = None,
        show_message: bool = True,
        show_reasoning: bool = True,
        show_tool_calls: bool = True,
        stream_intermediate_steps: bool = False,
        **kwargs: Any,
    ) -> None:
        """Synchronous wrapper for print_response_stream().

        Deprecated: use :func:`print_stream_sync` with
        ``agent.run_stream_sync()``.
        """
        run_sync(
            self.print_response_stream(
                message=message,
                messages=messages,
                show_message=show_message,
                show_reasoning=show_reasoning,
                show_tool_calls=show_tool_calls,
                stream_intermediate_steps=stream_intermediate_steps,
                **kwargs,
            )
        )

    def cli_app(
        self,
        message: Optional[str] = None,
        user: str = "User",
        emoji: str = "😎",
        stream: bool = True,
        show_message: bool = False,
        exit_on: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """Command line interface for the Agent.

        .. deprecated::
            A REPL for quick agent testing only. For the full-featured CLI
            (tools, skills, session management, permissions) use
            ``from agentica.cli import main``.

        Args:
            message: Initial message to send (optional)
            user: User name display
            emoji: Emoji for user prompt
            stream: Whether to use streaming output (default: True for better interactive experience)
            exit_on: List of commands to exit (default: ["exit", "quit", "bye"])
            **kwargs: Additional arguments passed to print methods
        """
        if message:
            if stream:
                self.print_response_stream_sync(message=message, show_message=show_message, **kwargs)
            else:
                self.print_response_sync(message=message, show_message=show_message, **kwargs)

        _exit_on = exit_on or ["exit", "quit", "bye"]
        while True:
            try:
                user_input = input(f"{emoji} {user}: ")
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if user_input.strip() in _exit_on:
                print("Goodbye!")
                break

            if stream:
                self.print_response_stream_sync(message=user_input, show_message=show_message, **kwargs)
            else:
                self.print_response_sync(message=user_input, show_message=show_message, **kwargs)


__all__ = [
    "PrinterMixin",
    "print_result",
    "print_stream",
    "print_stream_sync",
]
