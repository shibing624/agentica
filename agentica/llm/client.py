# -*- encoding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Pure async-first standalone LLM helpers (zero Agent/Runner coupling).

Every call operates on a detached copy of the ``Model`` so a single ``Model``
instance can be safely shared across concurrent requests without mutating its
``tools``, ``response_format``, ``metrics``, ``usage``, or HTTP client state.
"""
from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Union

from agentica.llm.factory import create_model
from agentica.model.base import Model
from agentica.model.message import Message, SystemMessage, UserMessage
from agentica.model.response import ModelResponse
from agentica.utils.async_utils import run_sync


MessageLike = Union[Message, Dict[str, Any], str]


def _normalize_messages(
    messages: Sequence[MessageLike],
    *,
    system: Optional[str] = None,
) -> List[Message]:
    """Convert ``Sequence[Message | dict | str]`` into a fresh ``list[Message]``."""
    if isinstance(messages, (str, bytes)):
        raise TypeError(
            "messages must be a sequence of Message, dict, or str items "
            "(e.g. ['Hello'] or [UserMessage('Hello')]), not a bare string."
        )
    normalized: List[Message] = []
    if system is not None:
        normalized.append(SystemMessage(system))
    for item in messages:
        if isinstance(item, Message):
            normalized.append(item)
        elif isinstance(item, dict):
            normalized.append(Message(**item))
        elif isinstance(item, str):
            normalized.append(UserMessage(item))
        else:
            raise TypeError(
                f"Unsupported message item type {type(item).__name__}; "
                "expected Message, dict, or str."
            )
    return normalized


def _prepare_working_model(
    model: Union[str, Model],
    *,
    tools: Optional[list] = None,
    response_format: Any = None,
    kwargs: Dict[str, Any],
) -> Model:
    """Return an isolated, per-call ``Model`` instance.

    Never mutates a caller-supplied ``Model`` instance.
    """
    explicit_run_tools = "run_tools" in kwargs
    if isinstance(model, str):
        working = create_model(model, **kwargs)
    elif isinstance(model, Model):
        working = model.detached_copy()
        # Isolate mutable tool registries so concurrent calls cannot cross-contaminate.
        working.tools = list(model.tools) if model.tools is not None else None
        working.functions = dict(model.functions) if model.functions is not None else None
        for key, value in kwargs.items():
            if not hasattr(working, key):
                raise ValueError(
                    f"Unknown option {key!r} for model {type(working).__name__}."
                )
            setattr(working, key, value)
    else:
        raise TypeError(
            f"Expected a 'provider:model_id' string or Model instance, got {type(model).__name__}."
        )

    if tools is not None:
        working.tools = []
        working.functions = None
        for tool_item in tools:
            working.add_tool(tool_item)

    if response_format is not None:
        working.response_format = response_format

    if not explicit_run_tools:
        # Pure LLM layer: single-turn model call without automatic tool execution.
        working.run_tools = False

    return working


async def complete(
    model: Union[str, Model],
    messages: Sequence[MessageLike],
    *,
    system: Optional[str] = None,
    tools: Optional[list] = None,
    response_format: Any = None,
    **kwargs: Any,
) -> ModelResponse:
    """Execute a single stateless, non-streaming LLM completion.

    Args:
        model: Either a ``"provider:model_id"`` string (e.g. ``"openai:gpt-4o"``)
            or an existing ``Model`` instance (never mutated).
        messages: Sequence of ``Message``, OpenAI-style ``dict``, or ``str``
            (shorthand for ``UserMessage``).
        system: Optional system prompt prepended to ``messages``.
        tools: Optional list of tool schemas / functions / ``Tool`` objects for
            this call only.
        response_format: Optional structured-output schema / format for this
            call only.
        **kwargs: Extra model options applied only to this call's copy.

    Returns:
        ``ModelResponse`` from the provider.
    """
    msg_list = _normalize_messages(messages, system=system)
    working = _prepare_working_model(
        model,
        tools=tools,
        response_format=response_format,
        kwargs=kwargs,
    )
    try:
        return await working.response(msg_list)
    finally:
        await working.close_client()


async def stream_llm(
    model: Union[str, Model],
    messages: Sequence[MessageLike],
    *,
    system: Optional[str] = None,
    tools: Optional[list] = None,
    **kwargs: Any,
) -> AsyncIterator[ModelResponse]:
    """Execute a single stateless, streaming LLM completion.

    Args:
        model: Either a ``"provider:model_id"`` string or an existing ``Model``
            instance (never mutated).
        messages: Sequence of ``Message``, OpenAI-style ``dict``, or ``str``.
        system: Optional system prompt prepended to ``messages``.
        tools: Optional list of tools attached to this call only.
        **kwargs: Extra model options applied only to this call's copy.

    Yields:
        Incremental ``ModelResponse`` chunks from the provider.
    """
    msg_list = _normalize_messages(messages, system=system)
    working = _prepare_working_model(
        model,
        tools=tools,
        response_format=None,
        kwargs=kwargs,
    )
    try:
        async for chunk in working.response_stream(msg_list):
            yield chunk
    finally:
        await working.close_client()


def complete_sync(
    model: Union[str, Model],
    messages: Sequence[MessageLike],
    *,
    system: Optional[str] = None,
    tools: Optional[list] = None,
    response_format: Any = None,
    **kwargs: Any,
) -> ModelResponse:
    """Thin synchronous adapter over ``complete()``."""
    return run_sync(
        complete(
            model,
            messages,
            system=system,
            tools=tools,
            response_format=response_format,
            **kwargs,
        )
    )


__all__ = [
    "complete",
    "stream_llm",
    "complete_sync",
]
