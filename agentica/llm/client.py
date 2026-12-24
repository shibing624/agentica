# -*- encoding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Pure async-first standalone LLM helpers (zero Agent/Runner coupling).

Every call operates on a detached copy of the ``Model`` so a single ``Model``
instance can be safely shared across concurrent requests without mutating its
``tools``, ``response_format``, ``metrics``, ``usage``, or HTTP client state.
"""
from __future__ import annotations

import copy
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple, Union

from agentica.llm.factory import create_model
from agentica.model.base import Model
from agentica.model.message import Message, SystemMessage, UserMessage
from agentica.model.response import ModelResponse
from agentica.model.usage import Usage
from agentica.tools.base import Function, Tool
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


def _clone_function_for_llm(func: Function) -> Function:
    """Return an isolated copy of a ``Function`` so ``add_tool`` never mutates it."""
    copied = func.model_copy(deep=False)
    if isinstance(func.parameters, dict):
        copied.parameters = copy.deepcopy(func.parameters)
    return copied


def _clone_tool_for_llm(tool_item: Any) -> Any:
    """Clone caller-owned ``Tool`` / ``Function`` objects before binding to a call copy.

    ``Model.add_tool(..., agent=None)`` mutates ``func._agent`` and may rewrite
    ``func.parameters`` via ``process_entrypoint()``. Cloning here guarantees the
    caller's original ``Tool`` / ``Function`` instances stay completely intact.
    """
    if isinstance(tool_item, Function):
        return _clone_function_for_llm(tool_item)
    if isinstance(tool_item, Tool):
        cloned = tool_item.clone()
        if cloned is tool_item:
            # Stateless Tool subclasses return self from clone(); shallow-copy
            # the wrapper before replacing its functions mapping.
            cloned = copy.copy(tool_item)
        cloned.functions = {
            name: _clone_function_for_llm(func)
            for name, func in cloned.functions.items()
        }
        return cloned
    return tool_item


def _prepare_working_model(
    model: Union[str, Model],
    *,
    tools: Optional[list] = None,
    response_format: Any = None,
    kwargs: Dict[str, Any],
) -> Tuple[Model, bool]:
    """Return ``(working_model, owns_http_client)`` for one isolated LLM call.

    Never mutates a caller-supplied ``Model`` instance.
    """
    explicit_run_tools = "run_tools" in kwargs
    owns_http_client = True

    if isinstance(model, str):
        if kwargs.get("http_client") is not None:
            owns_http_client = False
        working = create_model(model, **kwargs)
    elif isinstance(model, Model):
        orig_http_client = getattr(model, "http_client", None)
        working = model.detached_copy()
        # Detached billing & usage state: a standalone complete()/stream_llm()
        # call must never bill into the caller's CostTracker or mutate its usage.
        working._cost_tracker = None
        working.usage = Usage()
        working.metrics = {}
        # Preserve caller-configured http_client (proxy / TLS / mock transport),
        # unless caller explicitly overrode http_client in kwargs.
        if orig_http_client is not None and "http_client" not in kwargs:
            working.http_client = orig_http_client
            owns_http_client = False
        elif kwargs.get("http_client") is not None:
            owns_http_client = False
        # Isolate mutable tool registries so concurrent calls cannot cross-contaminate.
        working.tools = list(model.tools) if model.tools is not None else None
        working.functions = dict(model.functions) if model.functions is not None else None
        for key, value in kwargs.items():
            if not hasattr(working, key):
                raise ValueError(
                    f"Unknown option {key!r} for model {type(working).__name__}."
                )
            attr_desc = getattr(type(working), key, None)
            if isinstance(attr_desc, property) and attr_desc.fset is None:
                raise ValueError(
                    f"Option {key!r} is a read-only property on {type(working).__name__} "
                    "and cannot be overridden."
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
            working.add_tool(_clone_tool_for_llm(tool_item))

    if response_format is not None:
        working.response_format = response_format

    if not explicit_run_tools:
        # Pure LLM layer: single-turn model call without automatic tool execution.
        working.run_tools = False

    return working, owns_http_client


async def _cleanup_working_model(working: Model, *, owns_http_client: bool) -> None:
    """Release internal HTTP resources without closing a caller-owned ``http_client``."""
    if not owns_http_client:
        # AsyncOpenAI.close() / AsyncAnthropic.close() unconditionally call
        # self._client.aclose(), which would close the caller's shared http_client.
        # Detach references instead of closing the caller-owned transport.
        if hasattr(working, "http_client"):
            working.http_client = None
        if hasattr(working, "client"):
            working.client = None
        if hasattr(working, "_client_loop"):
            working._client_loop = None
        return
    await working.close_client()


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
    working, owns_http_client = _prepare_working_model(
        model,
        tools=tools,
        response_format=response_format,
        kwargs=kwargs,
    )
    try:
        return await working.response(msg_list)
    finally:
        await _cleanup_working_model(working, owns_http_client=owns_http_client)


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
    working, owns_http_client = _prepare_working_model(
        model,
        tools=tools,
        response_format=None,
        kwargs=kwargs,
    )
    try:
        async for chunk in working.response_stream(msg_list):
            yield chunk
    finally:
        await _cleanup_working_model(working, owns_http_client=owns_http_client)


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
