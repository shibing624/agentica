import base64
import json
from io import BytesIO
from os import getenv
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Optional, List, AsyncIterator, Dict, Any, Union, Tuple

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

import asyncio

import httpx
from PIL import Image
from pydantic import BaseModel

from agentica.model.base import Model
from agentica.model.cache_routing import resolve_cache_session_id
from agentica.model.message import Message, VOLATILE_SYSTEM_MARKER
from agentica.model.metrics import Metrics
from agentica.model.response import ModelResponse
from agentica.model.anthropic._max_tokens import (
    resolve_anthropic_messages_max_tokens,
    parse_available_output_tokens_from_error,
)
from agentica.tools.base import FunctionCall, get_function_call_for_tool_call, unknown_tool_error
from agentica.utils.log import logger
from agentica.utils.timer import Timer

CLAUDE_OPUS_5_REASONING_EFFORTS = ("off", "low", "medium", "high", "extra-high", "max")


def is_claude_opus_5(model_name: str) -> bool:
    """Return whether *model_name* identifies a Claude Opus 5 model."""
    return model_name.rsplit("/", 1)[-1].lower().startswith("claude-opus-5")


# Safety margin subtracted from the API-reported ``available_tokens`` when
# retrying after a "max_tokens too large given prompt" error. Without this,
# the retry sometimes hits the same boundary again because token counting
# is approximate.
_MAX_TOKENS_RETRY_SAFETY_MARGIN = 64

try:
    from anthropic import AsyncAnthropic as AnthropicClient
    from anthropic.types import (
        Message as AnthropicMessage,
        TextBlock,
        ToolUseBlock,
        Usage,
        TextDelta,
        ThinkingBlock,
        RedactedThinkingBlock,
        ThinkingDelta,
        SignatureDelta,
    )
    from anthropic.lib.streaming._types import (
        MessageStopEvent,
        RawContentBlockDeltaEvent,
        ContentBlockStopEvent,
    )

    # The high-level ``messages.stream()`` helper yields *parsed* event
    # subtypes (ParsedContentBlockStopEvent / ParsedMessageStopEvent) that do
    # NOT inherit from the base ContentBlockStopEvent / MessageStopEvent. If we
    # only isinstance-check the base types, tool_use blocks and stop_reason are
    # silently dropped from the stream (text still flows, but tools never fire).
    # Import the parsed variants and match against both. Guard with try/except
    # so older SDKs without these names still import.
    try:
        from anthropic.lib.streaming._types import (
            ParsedContentBlockStopEvent,
            ParsedMessageStopEvent,
        )
    except ImportError:
        ParsedContentBlockStopEvent = None
        ParsedMessageStopEvent = None
    # Build isinstance tuples that include only the classes that resolved.
    _CONTENT_BLOCK_STOP_TYPES = tuple(t for t in (ContentBlockStopEvent, ParsedContentBlockStopEvent) if t is not None)
    _MESSAGE_STOP_TYPES = tuple(t for t in (MessageStopEvent, ParsedMessageStopEvent) if t is not None)
except (ModuleNotFoundError, ImportError):
    AnthropicClient = None
    AnthropicMessage = None
    TextBlock = None
    ToolUseBlock = None
    Usage = None
    TextDelta = None
    ThinkingBlock = None
    RedactedThinkingBlock = None
    ThinkingDelta = None
    SignatureDelta = None
    MessageStopEvent = None
    RawContentBlockDeltaEvent = None
    ContentBlockStopEvent = None
    ParsedContentBlockStopEvent = None
    ParsedMessageStopEvent = None
    _CONTENT_BLOCK_STOP_TYPES = ()
    _MESSAGE_STOP_TYPES = ()


def _is_empty_text_block(block: Any) -> bool:
    """True for a text block the API would reject (``{"type": "text", "text": ""}``)."""
    if not isinstance(block, dict) or block.get("type") != "text":
        return False
    text = block.get("text")
    return not (isinstance(text, str) and text.strip())


def _tool_use_blocks(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``tool_use`` blocks for an assistant turn stored in the OpenAI shape.

    SessionLog persists every provider's tool rounds as ``tool_calls`` plus
    ``role="tool"`` results, and OpenAI-wire models produce that shape live.
    Arguments are a JSON string there; Claude omits the key for a call with
    no input. An OpenAI model cut off mid-call can leave arguments that are
    not JSON at all — that call already failed, and its tool_result says so,
    so it replays with an empty input instead of failing the whole request.
    """
    blocks: List[Dict[str, Any]] = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        raw = function.get("arguments") or "{}"
        try:
            tool_input = json.loads(raw)
        except json.JSONDecodeError:
            tool_input = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_call["id"],
                "name": function["name"],
                "input": tool_input if isinstance(tool_input, dict) else {},
            }
        )
    return blocks


def _tool_result_block(message: Message) -> Dict[str, Any]:
    """A ``role="tool"`` result as the ``tool_result`` block Claude accepts."""
    content = message.content
    if not isinstance(content, str):
        content = "\n".join(
            b["text"] for b in content or [] if isinstance(b, dict) and b.get("type") == "text"
        )
    block: Dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": message.tool_call_id,
        "content": content,
    }
    if message.tool_call_error:
        block["is_error"] = True
    return block


_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


def _is_unsigned_thinking_block(block: Any) -> bool:
    """True for a thinking block Claude would reject as ``Invalid signature``.

    A GPT (or empty) signature replayed on Claude 400s. Same-model thinking
    always carries a non-empty ``signature`` (or ``data`` when redacted).
    """
    if not isinstance(block, dict):
        return False
    block_type = block.get("type")
    if block_type == "thinking":
        signature = block.get("signature")
        return not (isinstance(signature, str) and signature)
    if block_type == "redacted_thinking":
        data = block.get("data")
        return not (isinstance(data, str) and data)
    return False


def _attach_cache_control(content: Any) -> bool:
    """Tag the last cacheable block. Never mutate a thinking signature."""
    if not isinstance(content, list):
        return False
    for i in range(len(content) - 1, -1, -1):
        block = content[i]
        if not isinstance(block, dict):
            continue
        if block.get("type") in _THINKING_BLOCK_TYPES:
            continue
        block["cache_control"] = {"type": "ephemeral"}
        return True
    return False


@dataclass
class MessageData:
    response_content: str = ""
    response_reasoning_content: str = ""
    response_block: List[Any] = field(default_factory=list)
    response_block_content: Optional[Any] = None
    response_usage: Optional[Usage] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_ids: List[str] = field(default_factory=list)


@dataclass
class Claude(Model):
    """
    A class representing Anthropic Claude model.

    For more information, see: https://docs.anthropic.com/en/api/messages
    """

    id: str = "claude-3-5-sonnet-20241022"
    name: str = "Claude"
    provider: str = "Anthropic"

    # Request parameters
    # max_tokens is Anthropic's OUTPUT cap (not the context window). Required by
    # the SDK on every call; when None, the per-model ceiling from
    # _ANTHROPIC_OUTPUT_LIMITS is used. See _max_tokens.py for the table.
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stop_sequences: Optional[List[str]] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    # Extended thinking. Two shapes are supported:
    #   * Fixed budget (older models): {"type": "enabled", "budget_tokens": N}
    #   * Adaptive (opus-4-7+/sonnet-4-6+): {"type": "adaptive"} paired with
    #     output_config.effort. Set this directly for full control, or use the
    #     ``reasoning_effort`` shortcut below which builds the adaptive form.
    thinking: Optional[Dict[str, Any]] = None
    # Adaptive-thinking effort shortcut: "low"|"medium"|"high"|"extra-high"|"max".
    # When set (and ``thinking`` is not already given), prepare_request_kwargs
    # enables adaptive thinking via thinking={"type":"adaptive"} +
    # output_config={"effort": ...}, and sampling params are not sent.
    # Mirrors the CLI reasoning_effort knob so
    # one setting controls thinking depth across all providers.
    reasoning_effort: Optional[str] = None
    # Adaptive-thinking display: "summarized" (stream a thinking summary) or
    # "omitted" (no thinking text). Sent as ``thinking.display`` whenever
    # ``reasoning_effort`` turns adaptive thinking on. "summarized" by default:
    # opus-4-7 and later otherwise default to "omitted", and the UI then has
    # nothing to show between tool calls. None leaves it to the model.
    thinking_display: Optional[str] = "summarized"
    request_params: Optional[Dict[str, Any]] = None

    # Client parameters
    api_key: Optional[str] = None
    # Custom Anthropic-compatible endpoint (e.g. a corporate proxy that
    # forwards /v1/messages). When set, it is passed to the SDK client and the
    # bearer Authorization header is seeded (some proxies auth by header
    # rather than the x-api-key the SDK sends by default).
    base_url: Optional[str] = None
    timeout: Optional[float] = None
    default_headers: Optional[Dict[str, str]] = None
    client_params: Optional[Dict[str, Any]] = None
    # Optional sticky-routing header name (e.g. "X-Session-Id"): when set,
    # a session id is injected as a client header so consecutive invokes land
    # on the same proxy backend and actually hit the cache written by earlier
    # requests. Mirrors OpenAIChat's knob of the same name — see
    # agentica.model.cache_routing for how the value is resolved.
    #
    # This matters for more than cache hit rate. Aggregating proxies fan out
    # across several upstreams, and requests sent with NO sticky header show a
    # materially higher rate of `invalid_request_error` (some upstream rejects
    # a valid tool schema). Pinning the route avoids that path entirely.
    cache_control_session_header: Optional[str] = None

    # Anthropic client
    client: Optional[AnthropicClient] = None
    # The event loop the cached client is bound to. AsyncAnthropic binds its
    # httpx pool to the loop it was created on; the CLI runs each turn on a
    # fresh loop (run_stream_sync -> asyncio.run), so we rebuild the client when
    # the loop changes/closes instead of reusing a pool bound to a dead loop.
    # A hard reference (not id()) is required: loop id()s get recycled after GC,
    # so a stale-but-same-id loop would be mistaken for the live one.
    _client_loop: Optional[Any] = field(default=None, init=False, repr=False, compare=False)

    # Structured output support
    use_structured_outputs: bool = False
    supports_structured_outputs: bool = True

    # Prompt caching: inject cache_control breakpoints into system message
    # and conversation history to reduce input token costs on multi-turn runs.
    # Anthropic charges 0.1x for cache reads (vs 1.25x write on first request).
    # Default True -- automatic caching with zero user friction.
    enable_cache_control: bool = True

    def _get_structured_output_tool(self) -> Optional[Dict[str, Any]]:
        """Build a synthetic tool from response_format for structured output via tool_use."""
        if (
            self.response_format is not None
            and self.use_structured_outputs
            and isinstance(self.response_format, type)
            and issubclass(self.response_format, BaseModel)
        ):
            schema = self.response_format.model_json_schema()
            # Remove $defs at top level, inline refs not needed for Anthropic tool schema
            schema.pop("$defs", None)
            # Anthropic validates ``input_schema.required`` as a list. Pydantic
            # OMITS the key entirely when every field has a default, so a
            # response_model with no mandatory field would serialise to
            # ``"required": null`` and the API answers
            # ``input_schema.required: Input should be a valid list``.
            declared = schema.get("required")
            schema["required"] = declared if isinstance(declared, list) else []
            if not isinstance(schema.get("properties"), dict):
                schema["properties"] = {}
            schema.setdefault("type", "object")
            return {
                "name": "structured_output",
                "description": f"Return structured output as {self.response_format.__name__}",
                "input_schema": schema,
            }
        return None

    def get_client(self) -> AnthropicClient:
        """
        Returns an instance of the Anthropic client.

        Returns:
            AnthropicClient: An instance of the Anthropic client
        """
        if AnthropicClient is None:
            raise ImportError("`anthropic` not installed. Please install using `pip install anthropic`")

        # Reuse the client only within the SAME event loop. AsyncAnthropic binds
        # its httpx connection pool to the loop it was created on; the CLI's
        # run_stream_sync runs each turn on a fresh loop (asyncio.run), so a
        # client cached across runs would carry a pool bound to a now-closed
        # loop — reuse would crash and, at GC time, the stale pool's aclose()
        # prints "RuntimeError: Event loop is closed". Reuse the client only
        # when the current running loop is the exact same object we built it on
        # (identity, not id(), since loop id()s are recycled after GC).
        # An externally-injected client (tests / manual override) has no
        # associated _client_loop; honour it unconditionally. Otherwise reuse
        # the auto-built client only while the loop it was created on is still
        # the current, open loop.
        if self.client is not None and self._client_loop is None:
            return self.client
        try:
            _loop: Optional[Any] = asyncio.get_running_loop()
        except RuntimeError:
            _loop = None
        if self.client is not None and _loop is not None and self._client_loop is _loop and not _loop.is_closed():
            return self.client

        self.api_key = self.api_key or getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            logger.error("ANTHROPIC_API_KEY not set. Please set the ANTHROPIC_API_KEY environment variable.")

        _client_params: Dict[str, Any] = {}
        # Set client parameters if they are provided
        if self.api_key:
            _client_params["api_key"] = self.api_key
        # Custom endpoint (corporate proxy). Also seed the bearer header —
        # some corporate proxies authenticate via Authorization: Bearer <token>
        # rather than the SDK's default x-api-key, so send both to be safe.
        if self.base_url:
            _client_params["base_url"] = self.base_url
        _headers: Dict[str, str] = {}
        if self.base_url and self.api_key:
            _headers["Authorization"] = f"Bearer {self.api_key}"
        if self.default_headers:
            _headers.update(self.default_headers)
        _lower_header_keys = {k.lower() for k in _headers}
        _session_header = self.cache_control_session_header or None
        if _session_header:
            # Resolved per client build, not memoized: the client may first be
            # built before update_model() assigns session_id, and caching that
            # fallback would hide the real session on every later rebuild.
            _sid: str = resolve_cache_session_id(
                session_id=self.session_id, base_url=self.base_url
            )
            # setdefault, not assignment: an explicit same-named entry in
            # default_headers is the user's deliberate value and wins.
            if _session_header.lower() not in _lower_header_keys:
                _headers[_session_header] = _sid
        if _headers:
            _client_params["default_headers"] = _headers
        if self.timeout is not None:
            _client_params["timeout"] = self.timeout
        if self.client_params:
            _client_params.update(self.client_params)
        self.client = AnthropicClient(**_client_params)
        self._client_loop = _loop
        return self.client

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        """
        Generate keyword arguments for API requests.

        Returns:
            Dict[str, Any]: A dictionary of keyword arguments for API requests.
        """
        _request_params: Dict[str, Any] = {}
        # Resolve the output cap: positive user-passed value, else per-model
        # ceiling, optionally clamped to context_window - 1 for small endpoints.
        _request_params["max_tokens"] = resolve_anthropic_messages_max_tokens(
            self.max_tokens,
            self.id,
            context_length=self.context_window,
        )
        if self.stop_sequences:
            _request_params["stop_sequences"] = self.stop_sequences
        # Sampling params only when the profile sets them, and through
        # extra_body: current SDKs dropped them from ``messages.create`` /
        # ``messages.stream`` (a keyword raises TypeError before any request),
        # and newer Claude models reject non-default values. API version
        # 2026-10-21 (sent by anthropic>=2.0) rejects any value; an explicit
        # value only works where the endpoint and model still accept it.
        _sampling = {
            key: value
            for key, value in (("temperature", self.temperature), ("top_p", self.top_p), ("top_k", self.top_k))
            if value is not None
        }
        # Thinking configuration. Priority: an explicit ``thinking`` dict wins;
        # otherwise ``reasoning_effort`` enables adaptive thinking.
        if self.thinking:
            _request_params["thinking"] = self.thinking
        elif self.reasoning_effort:
            # Adaptive thinking (opus-4-7+/sonnet-4-6+): thinking.type=adaptive
            # plus output_config.effort. output_config is not a native SDK param,
            # so it rides along in extra_body (the SDK forwards it verbatim).
            # Sampling params are dropped: temperature/top_k are incompatible
            # with thinking, top_p is accepted by some models only.
            _request_params["thinking"] = {"type": "adaptive"}
            if self.thinking_display:
                _request_params["thinking"]["display"] = self.thinking_display
            _extra = _request_params.get("extra_body") or {}
            _extra["output_config"] = {"effort": self.reasoning_effort}
            _request_params["extra_body"] = _extra
            _sampling = {}
        if _sampling:
            _request_params["extra_body"] = {**(_request_params.get("extra_body") or {}), **_sampling}
        if self.request_params:
            _request_params.update(self.request_params)
        return _request_params

    def disable_thinking(self) -> None:
        self.thinking = None
        self.reasoning_effort = None

    def set_output_cap(self, max_output_tokens: int) -> None:
        # A fixed thinking budget must stay below max_tokens, or the request
        # is rejected; keep the requested room for visible output on top of it.
        budget = self.thinking.get("budget_tokens") if isinstance(self.thinking, dict) else None
        self.max_tokens = max_output_tokens + budget if isinstance(budget, int) else max_output_tokens

    def describe_thinking_mode(self) -> str:
        """Describe Anthropic extended-thinking configuration.

        ``self.thinking`` is shaped like ``{"type": "enabled", "budget_tokens": N}``
        (fixed budget) or ``{"type": "adaptive"}`` (paired with reasoning_effort).
        """
        if isinstance(self.thinking, dict):
            t = self.thinking.get("type")
            if t == "adaptive":
                return f"adaptive(effort={self.reasoning_effort})" if self.reasoning_effort else "adaptive"
            budget = self.thinking.get("budget_tokens")
            if t == "enabled":
                return f"on(budget={budget})" if budget else "on"
        if self.reasoning_effort:
            return f"adaptive(effort={self.reasoning_effort})"
        return "default"

    async def format_messages(self, messages: List[Message]) -> Tuple[List[Dict[str, str]], str]:
        """
        Process the list of messages and separate them into API messages and system messages.

        Args:
            messages (List[Message]): The list of messages to process.

        Returns:
            Tuple[List[Dict[str, str]], str]: A tuple containing the list of API messages and the concatenated system messages.
        """
        chat_messages: List[Dict[str, str]] = []
        system_messages: List[str] = []
        pending_tool_use_ids: set[str] = set()
        # Index in chat_messages of the user turn collecting role="tool"
        # results for the open tool_use round; Anthropic wants every result of
        # one round in a single user message, right after the tool_use.
        tool_result_turn: Optional[int] = None
        reminder_user_turn: Optional[int] = None
        # In-history system text that arrived inside an open tool round. It
        # joins the round's result message after every tool_result block
        # (Anthropic wants the results first) once the round is closed.
        queued_reminders: List[Dict[str, Any]] = []

        def flush_reminders(turn: Optional[int]) -> None:
            if queued_reminders and turn is not None:
                chat_messages[turn]["content"].extend(queued_reminders)  # type: ignore
                queued_reminders.clear()

        # This path intentionally does NOT round-trip through
        # ``Message.to_model_dict()``: Anthropic needs block-typed content
        # (tool_use/tool_result/thinking) that the flat dict cannot express;
        # OpenAI's chat path can use the allowlist, this one cannot.
        # Local-only message fields (metrics/references/provider_data/
        # compressed_content/created_at/...) never reach the wire through
        # attribute reads below, because none are read here. The one remaining
        # surface is dict-typed ``content`` blocks, which pass through as-is —
        # guarded by tests/model/test_wire_payload_allowlist.py's sentinel test,
        # so a dump-everything regression (model_dump-style) will not be silent.
        for idx, message in enumerate(messages):
            content = message.content or ""
            if not chat_messages and (
                message.role == "system"
                or (
                    message.role != "user"
                    and message.role != "assistant"
                    and idx in [0, 1]
                    and not getattr(message, "tool_call_id", None)
                )
            ):
                system_messages.append(content)  # type: ignore
            elif message.role == "system":
                # In-history system updates stay after cached conversation history
                # instead of rewriting the top-level ``system`` block (which would
                # invalidate every cached token from offset 0).
                text = content if isinstance(content, str) else str(content)
                if not text.strip():
                    continue
                reminder_block = {
                    "type": "text",
                    "text": f"<system-reminder>\n{text.strip()}\n</system-reminder>",
                }
                if pending_tool_use_ids or tool_result_turn is not None:
                    queued_reminders.append(reminder_block)
                    continue
                if chat_messages and chat_messages[-1]["role"] == "user":
                    chat_messages[-1]["content"].append(reminder_block)  # type: ignore
                    reminder_user_turn = len(chat_messages) - 1
                else:
                    chat_messages.append({"role": "user", "content": [reminder_block]})  # type: ignore
                    reminder_user_turn = len(chat_messages) - 1
            elif message.role == "tool":
                # OpenAI-shape result: from a resumed transcript, a history
                # converted on /model, or a placeholder the shared repair code
                # inserted. A live Claude round already answered its ids with a
                # tool_result user message, so an id no longer pending is a
                # duplicate (or an orphan) and must not reach the wire.
                if message.tool_call_id not in pending_tool_use_ids:
                    continue
                pending_tool_use_ids.discard(message.tool_call_id)
                block = _tool_result_block(message)
                if tool_result_turn is None:
                    chat_messages.append({"role": "user", "content": [block]})  # type: ignore
                    tool_result_turn = len(chat_messages) - 1
                else:
                    chat_messages[tool_result_turn]["content"].append(block)  # type: ignore
            else:
                replayed_blocks = None
                origin_ok = True
                if message.role == "assistant" and isinstance(message.provider_data, dict):
                    block_origin = message.provider_data.get("anthropic_model")
                    origin_ok = not isinstance(block_origin, str) or block_origin == self.id
                    if origin_ok:
                        replayed_blocks = message.provider_data.get("anthropic_blocks")
                if isinstance(content, list) and origin_ok:
                    blocks = [
                        b
                        for b in content
                        if not _is_empty_text_block(b) and not _is_unsigned_thinking_block(b)
                    ]
                elif isinstance(content, list):
                    # Signed by another Claude. Drop thinking; tool_use is
                    # rebuilt from tool_calls below.
                    text = "\n".join(
                        b.get("text", "")
                        for b in content
                        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                    )
                    blocks = [{"type": "text", "text": text}] if text.strip() else []
                elif isinstance(replayed_blocks, list):
                    blocks = [
                        b
                        for b in replayed_blocks
                        if not _is_empty_text_block(b) and not _is_unsigned_thinking_block(b)
                    ]
                elif isinstance(content, str):
                    blocks = [{"type": "text", "text": content}] if content.strip() else []
                else:
                    blocks = []
                if (
                    message.role == "assistant"
                    and message.tool_calls
                    and not any(
                        isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks
                    )
                ):
                    blocks.extend(_tool_use_blocks(message.tool_calls))

                has_tool_result = any(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in blocks
                )
                answered: set[str] = set()
                if message.role == "user" and has_tool_result:
                    blocks = [
                        block
                        for block in blocks
                        if not (
                            isinstance(block, dict)
                            and block.get("type") == "tool_result"
                            and block.get("tool_use_id") not in pending_tool_use_ids
                        )
                    ]
                    answered = {
                        block["tool_use_id"]
                        for block in blocks
                        if isinstance(block, dict) and block.get("type") == "tool_result"
                    }

                if message.role == "user" and message.images is not None:
                    self.validate_image_input()
                    for image in message.images:
                        blocks.append(await self.add_image(image))

                if not blocks:
                    # Anthropic rejects empty text blocks outright, and a turn
                    # with nothing left to send carries no information anyway.
                    continue

                if message.role == "assistant":
                    flush_reminders(tool_result_turn)
                    tool_result_turn = None
                    reminder_user_turn = None
                    chat_messages.append({"role": "assistant", "content": blocks})  # type: ignore
                    pending_tool_use_ids = {
                        block.get("id")
                        for block in blocks
                        if isinstance(block, dict)
                        and block.get("type") == "tool_use"
                        and block.get("id")
                    }
                    continue

                # A user turn after a tool round joins the message holding that
                # round's results, whichever shape delivered them (role="tool"
                # rows, native tool_result blocks, or both when a placeholder
                # pads a partial native round): every result lands in the one
                # message right after the tool_use, results first, and the
                # request never carries two consecutive user turns. Plain input
                # closes the round, so queued reminders go in ahead of it.
                if not answered:
                    flush_reminders(tool_result_turn)
                merge_turn = tool_result_turn if tool_result_turn is not None else reminder_user_turn
                if merge_turn is None:
                    chat_messages.append({"role": "user", "content": blocks})  # type: ignore
                    tool_result_turn = len(chat_messages) - 1 if answered else None
                else:
                    chat_messages[merge_turn]["content"].extend(blocks)  # type: ignore
                reminder_user_turn = None
                if answered:
                    pending_tool_use_ids -= answered
                else:
                    # Plain user input closes the round.
                    tool_result_turn = None
                    pending_tool_use_ids = set()

        if queued_reminders:
            if tool_result_turn is not None:
                chat_messages[tool_result_turn]["content"].extend(queued_reminders)  # type: ignore
            elif chat_messages and chat_messages[-1]["role"] == "user":
                chat_messages[-1]["content"].extend(queued_reminders)  # type: ignore
            else:
                chat_messages.append({"role": "user", "content": queued_reminders})  # type: ignore

        # system_and_3 strategy: cache the system prompt (breakpoint added in
        # prepare_request_kwargs) + the last 3 messages for a rolling cache
        # window. Anthropic caps the WHOLE request at 4 cache_control blocks.
        #
        # Two subtleties this must handle to avoid a 400 "max 4 blocks" error:
        #   1. ``messages`` is a mutable list reused across turns; a message may
        #      already carry a cache_control block from a previous request's
        #      formatting. Re-adding one on the same message would double-count.
        #   2. A single message's content list may already end with a block that
        #      has cache_control (e.g. a tool_result). We must not stack a second.
        # So we first STRIP every existing cache_control block, then re-apply at
        # most 3 (system takes the 4th), newest-first.
        system_joined = " ".join(system_messages)
        if self.enable_cache_control and chat_messages:
            self._strip_cache_control(chat_messages)
            has_tools_bp = bool(self._get_structured_output_tool() or (self.tools and self.get_tools()))
            has_sys_bp = bool(system_joined.replace(VOLATILE_SYSTEM_MARKER, "").strip())
            msg_budget = max(0, 4 - (1 if has_tools_bp else 0) - (1 if has_sys_bp else 0))
            applied = 0
            # Newest messages first within the remaining 4-breakpoint budget
            # after tools(0|1) + system(0|1).
            for msg in reversed(chat_messages):
                if applied >= msg_budget:
                    break
                # Tag a text/tool_use/tool_result block, never thinking:
                # adding cache_control to a thinking block invalidates its
                # signature (``Invalid signature in thinking block``).
                if _attach_cache_control(msg["content"]):
                    applied += 1

        return chat_messages, system_joined

    @staticmethod
    def _strip_cache_control(chat_messages: List[Dict[str, Any]]) -> None:
        """Remove any existing cache_control blocks from message content.

        ``messages`` is reused across turns, so a message formatted in a prior
        request may already carry a cache_control breakpoint. Stripping first
        guarantees we re-apply a clean, bounded set (Anthropic caps the request
        at 4 total) instead of accumulating one per turn until the API 400s.
        """
        for msg in chat_messages:
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and "cache_control" in block:
                        block.pop("cache_control", None)

    async def add_image(self, image: Union[str, bytes, Dict[str, Any]]) -> Dict[str, Any]:
        """Convert a URL, data URL, local path, byte payload or dict to an image block."""
        # ``{"url": ...}`` is the OpenAI-shaped item the gateway and the
        # analyze_image tool both produce; unwrap it rather than making every
        # caller keep a second, provider-specific shape.
        if isinstance(image, dict):
            url = image.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError(f"Image dict has no usable 'url': {image!r}")
            image = url

        if isinstance(image, str):
            if image.startswith("data:") and ";base64," in image:
                content = base64.b64decode(image.split(";base64,", 1)[1])
            elif image.startswith(("http://", "https://")):
                async with httpx.AsyncClient() as client:
                    response = await client.get(image)
                    response.raise_for_status()
                    content = response.content
            else:
                path = Path(image)
                if not path.is_file():
                    raise FileNotFoundError(f"Image file not found: {image}")
                loop = asyncio.get_running_loop()
                content = await loop.run_in_executor(None, path.read_bytes)
        elif isinstance(image, bytes):
            content = image
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        with Image.open(BytesIO(content)) as image_data:
            image_format = image_data.format
        if image_format is None:
            raise ValueError("Unable to determine image type")

        type_mapping = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "GIF": "image/gif",
            "WEBP": "image/webp",
        }
        media_type = type_mapping.get(image_format)
        if media_type is None:
            raise ValueError(f"Unsupported image type: {image_format}")

        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64.b64encode(content).decode("utf-8"),
            },
        }

    def prepare_request_kwargs(self, system_message: str) -> Dict[str, Any]:
        """
        Prepare the request keyword arguments for the API call.

        Args:
            system_message (str): The concatenated system messages.

        Returns:
            Dict[str, Any]: The request keyword arguments.
        """
        request_kwargs = self.request_kwargs.copy()

        # Prompt caching: wrap system message as content block(s) with cache_control.
        # Anthropic API accepts system as str OR List[ContentBlock].
        # Split at the volatile marker (if present) so the stable prefix carries
        # the cache breakpoint and per-turn memory/summary churn in the tail never
        # invalidates the big cached prefix. The marker itself is a routing hint
        # and must not be sent to the model.
        if self.enable_cache_control and system_message:
            head, sep, tail = system_message.partition(VOLATILE_SYSTEM_MARKER)
            if sep and head.strip():
                blocks = [
                    {"type": "text", "text": head.rstrip(), "cache_control": {"type": "ephemeral"}}
                ]
                if tail.strip():
                    blocks.append({"type": "text", "text": tail.lstrip("\n")})
                request_kwargs["system"] = blocks
            else:
                text = (tail if sep else system_message).strip()
                if text:
                    request_kwargs["system"] = [
                        {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
                    ]
                else:
                    request_kwargs["system"] = system_message
        else:
            # Caching off: still strip the marker so it never reaches the model.
            if VOLATILE_SYSTEM_MARKER in system_message:
                system_message = system_message.replace(VOLATILE_SYSTEM_MARKER, "")
            request_kwargs["system"] = system_message

        # Structured output via tool_use: inject synthetic tool and force tool_choice
        structured_tool = self._get_structured_output_tool()
        if structured_tool is not None:
            tools = request_kwargs.get("tools") or []
            tools = list(tools) + [structured_tool]
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = {"type": "tool", "name": "structured_output"}
        elif self.tools:
            request_kwargs["tools"] = self.get_tools()

        # Tag the last tool definition so the tools schema forms its own cache
        # prefix block ahead of ``system`` (tools -> system -> messages).
        active_tools = request_kwargs.get("tools")
        if self.enable_cache_control and isinstance(active_tools, list) and active_tools:
            tagged_tools = list(active_tools)
            if isinstance(tagged_tools[-1], dict):
                last_tool = dict(tagged_tools[-1])
                last_tool["cache_control"] = {"type": "ephemeral"}
                tagged_tools[-1] = last_tool
            request_kwargs["tools"] = tagged_tools

        return request_kwargs

    def get_tools(self) -> Optional[List[Dict[str, Any]]]:
        """
        Transforms function definitions into a format accepted by the Anthropic API.

        Returns:
            Optional[List[Dict[str, Any]]]: A list of tools formatted for the API, or None if no functions are defined.
        """
        if not self.functions:
            return None

        tools: List[Dict[str, Any]] = []
        for func_name, func_def in self.functions.items():
            # Deferred tools stay executable but must not reach the provider
            # schema, and an unavailable one must not be advertised. The
            # OpenAI path gets both for free via ``self.tools`` /
            # ``get_tools_for_api``; this path iterates ``functions``, so it
            # has to apply the same two gates itself.
            if getattr(func_def, "deferred", False):
                continue
            if not func_def.is_available():
                continue

            parameters: Dict[str, Any] = func_def.parameters or {}
            properties: Dict[str, Any] = parameters.get("properties", {})
            # ``parameters["required"]`` is already correct — derived from the
            # signature's defaults (Function._parse_parameters), or supplied
            # verbatim via parameters_override. Do NOT recompute it from the
            # presence of a "null" type: get_json_schema deliberately encodes
            # Optional by *omitting* the name from ``required`` rather than as
            # ``["<type>", "null"]`` (many providers reject a type array), so
            # the old "no null => required" rule marked every optional
            # parameter mandatory — read_file demanded offset/limit/tail and
            # execute demanded timeout/parallel_safe.
            declared = parameters.get("required")
            required_params: List[str] = [
                name for name in (declared if isinstance(declared, list) else [])
                if name in properties
            ]

            # Keep each property's own schema (enum/items/nested objects and
            # any real description) instead of flattening it to type+"".
            input_properties: Dict[str, Any] = {
                param_name: (param_info if isinstance(param_info, dict) else {})
                for param_name, param_info in properties.items()
            }

            tool = {
                "name": func_name,
                "description": func_def.description or "",
                "input_schema": {
                    "type": parameters.get("type", "object"),
                    "properties": input_properties,
                    "required": required_params,
                },
            }
            tools.append(tool)
        return tools

    def _maybe_recover_max_tokens(self, error: Exception, request_kwargs: Dict[str, Any]) -> bool:
        """Detect "max_tokens too large given prompt" and adjust in-place.

        Returns True when the caller should retry the request with the
        mutated ``request_kwargs``. The new cap is the API-reported
        ``available_tokens`` minus a small safety margin. Returns False for
        any other error (caller re-raises).
        """
        available = parse_available_output_tokens_from_error(str(error))
        if available is None:
            return False
        safe_out = max(1, available - _MAX_TOKENS_RETRY_SAFETY_MARGIN)
        old_cap = request_kwargs.get("max_tokens")
        request_kwargs["max_tokens"] = safe_out
        logger.warning(
            f"Anthropic max_tokens={old_cap} too large for current prompt; "
            f"retrying with max_tokens={safe_out:,} "
            f"(available_tokens={available:,})."
        )
        return True

    async def _create_message(
        self,
        chat_messages: List[Dict[str, Any]],
        request_kwargs: Dict[str, Any],
    ) -> AnthropicMessage:
        """Call ``messages.create``, falling back to ``messages.stream`` for high caps.

        The Anthropic Python SDK rejects non-streaming ``messages.create``
        locally with ``ValueError("Streaming is required for operations that
        may take longer than 10 minutes...")`` whenever ``max_tokens`` is large
        (e.g. 64k). Aggregating the stream transparently keeps ``agent.run()``
        working with full output caps.
        """
        client = self.get_client()
        try:
            return await client.messages.create(
                model=self.id,
                messages=chat_messages,
                **request_kwargs,
            )
        except ValueError as ve:
            if "Streaming is required" not in str(ve):
                raise
            async with client.messages.stream(
                model=self.id,
                messages=chat_messages,
                **request_kwargs,
            ) as stream:
                return await stream.get_final_message()

    @override
    async def invoke(self, messages: List[Message]) -> AnthropicMessage:
        """
        Send a request to the Anthropic API to generate a response.

        Args:
            messages (List[Message]): A list of messages to send to the model.

        Returns:
            AnthropicMessage: The response from the model.
        """
        chat_messages, system_message = await self.format_messages(messages)
        request_kwargs = self.prepare_request_kwargs(system_message)

        try:
            return await self._create_message(chat_messages, request_kwargs)
        except Exception as e:
            self._learn_context_limit_from_error(str(e))
            if self._maybe_recover_max_tokens(e, request_kwargs):
                return await self._create_message(chat_messages, request_kwargs)
            raise

    @override
    async def invoke_stream(self, messages: List[Message]) -> Any:
        """
        Return a MessageStreamManager for the Anthropic streaming API.

        NOTE: Unlike ``messages.create``, ``messages.stream`` is a synchronous
        constructor that returns an async context manager. The real API call
        (and thus any error) happens inside ``async with response as stream``
        in :py:meth:`response_stream`. A try/except here cannot catch API
        errors — recovery (``_learn_context_limit_from_error`` +
        ``_maybe_recover_max_tokens``) lives in ``response_stream``.

        Args:
            messages (List[Message]): A list of messages to send to the model.

        Returns:
            Any: An ``AsyncMessageStreamManager`` (anthropic SDK).
        """
        chat_messages, system_message = await self.format_messages(messages)
        request_kwargs = self.prepare_request_kwargs(system_message)
        return self.get_client().messages.stream(
            model=self.id,
            messages=chat_messages,
            **request_kwargs,
        )

    async def _open_stream_with_recovery(self, messages: List[Message]) -> Tuple[Any, Any]:
        """Open an Anthropic stream, retrying once on max_tokens-too-large.

        Returns ``(stream_mgr, stream)`` where ``stream_mgr`` is the context
        manager (caller must ``await stream_mgr.__aexit__(...)``) and
        ``stream`` is the entered stream iterator.

        Mirrors :py:meth:`invoke`'s retry path: API errors at ``__aenter__``
        are first run through ``_learn_context_limit_from_error`` (for
        "prompt too long"), then through ``_maybe_recover_max_tokens`` (for
        "max_tokens too large given prompt"). On a successful match, the
        stream is reopened once with the adjusted output cap.
        """
        import asyncio as _asyncio
        import random as _random
        from agentica.model.stream_retry import default_is_parser_error

        chat_messages, system_message = await self.format_messages(messages)
        request_kwargs = self.prepare_request_kwargs(system_message)

        def _open():
            return self.get_client().messages.stream(
                model=self.id,
                messages=chat_messages,
                **request_kwargs,
            )

        async def _try_enter() -> Tuple[Any, Any]:
            mgr = _open()
            stream = await mgr.__aenter__()
            return mgr, stream

        # Retry the open step on transient parser / gateway / 5xx errors.
        # max_tokens recovery is layered on top so both paths compose.
        max_retries = 2
        attempt = 0
        while True:
            try:
                return await _try_enter()
            except Exception as e:
                self._learn_context_limit_from_error(str(e))
                if self._maybe_recover_max_tokens(e, request_kwargs):
                    # max_tokens-too-large: reopen once with adjusted cap;
                    # do not consume retry budget for transient bucket.
                    return await _try_enter()
                if attempt < max_retries and default_is_parser_error(
                    e,
                    extra_substrings=self.extra_retryable_substrings,
                ):
                    wait = 0.5 * (2**attempt) + _random.uniform(0.0, 0.25)
                    logger.warning(
                        "[stream-retry] anthropic/%s open attempt %d/%d failed, retrying in %.2fs: %s",
                        self.id,
                        attempt + 1,
                        max_retries + 1,
                        wait,
                        e,
                    )
                    await _asyncio.sleep(wait)
                    attempt += 1
                    continue
                raise

    def update_usage_metrics(
        self,
        assistant_message: Message,
        usage: Optional[Usage] = None,
        metrics: Metrics = Metrics(),
    ) -> None:
        """
        Update the usage metrics for the assistant message.

        Args:
            assistant_message (Message): The assistant message.
            usage (Optional[Usage]): The usage metrics returned by the model.
            metrics (Metrics): The metrics to update.
        """
        assistant_message.metrics["time"] = metrics.response_timer.elapsed
        self.metrics.setdefault("response_times", []).append(metrics.response_timer.elapsed)
        if usage:
            metrics.input_tokens = usage.input_tokens or 0
            metrics.output_tokens = usage.output_tokens or 0
            metrics.total_tokens = metrics.input_tokens + metrics.output_tokens

            if metrics.input_tokens is not None:
                assistant_message.metrics["input_tokens"] = metrics.input_tokens
                self.metrics["input_tokens"] = self.metrics.get("input_tokens", 0) + metrics.input_tokens
            if metrics.output_tokens is not None:
                assistant_message.metrics["output_tokens"] = metrics.output_tokens
                self.metrics["output_tokens"] = self.metrics.get("output_tokens", 0) + metrics.output_tokens
            if metrics.total_tokens is not None:
                assistant_message.metrics["total_tokens"] = metrics.total_tokens
                self.metrics["total_tokens"] = self.metrics.get("total_tokens", 0) + metrics.total_tokens
            if metrics.time_to_first_token is not None:
                assistant_message.metrics["time_to_first_token"] = metrics.time_to_first_token
                self.metrics.setdefault("time_to_first_token", []).append(metrics.time_to_first_token)

            # Build structured RequestUsage entry
            from agentica.model.usage import RequestUsage, TokenDetails

            entry = RequestUsage(
                input_tokens=metrics.input_tokens,
                output_tokens=metrics.output_tokens,
                total_tokens=metrics.total_tokens,
                response_time=metrics.response_timer.elapsed,
                model_id=self.id or "",
            )
            # Anthropic cache_creation_input_tokens / cache_read_input_tokens
            cache_read = usage.cache_read_input_tokens or 0
            cache_write = usage.cache_creation_input_tokens or 0
            # Native input_tokens excludes both cache counters; the request
            # occupied all three in the window. Record inclusive prompt_tokens
            # and prompt_tokens_details on assistant_message.metrics so
            # SessionLog, PersistMixin._trace_token_usage, and Trace UI see the
            # real cache read/write breakdown instead of only the 2-4 fresh tail tokens.
            prompt_total = metrics.input_tokens + cache_read + cache_write
            assistant_message.metrics["context_tokens"] = prompt_total
            assistant_message.metrics["prompt_tokens"] = prompt_total
            assistant_message.metrics["total_tokens"] = prompt_total + (metrics.output_tokens or 0)
            if cache_read or cache_write:
                assistant_message.metrics["cache_read_tokens"] = cache_read
                assistant_message.metrics["cache_write_tokens"] = cache_write
                assistant_message.metrics["prompt_tokens_details"] = {
                    "cached_tokens": cache_read,
                    "cache_read_tokens": cache_read,
                    "cache_creation_tokens": cache_write,
                }
                entry.input_tokens_details = TokenDetails(
                    cached_tokens=cache_read,
                    cache_read_tokens=cache_read,
                    cache_creation_tokens=cache_write,
                )
            self.usage.add(entry)

            # Cost tracking: pass both cache_read and cache_write for accurate
            # cost calculation. Anthropic already reports input_tokens exclusive
            # of both, which is the disjoint form record() requires — no
            # split_prompt_usage() normalisation needed here.
            if self._cost_tracker is not None:
                self._cost_tracker.record(
                    model_id=self.id,
                    input_tokens=metrics.input_tokens,
                    output_tokens=metrics.output_tokens,
                    cache_read_tokens=cache_read,
                    cache_write_tokens=cache_write,
                )

    def create_assistant_message(self, response: AnthropicMessage, metrics: Metrics) -> Tuple[Message, str, List[str]]:
        """
        Create an assistant message from the response.

        Args:
            response (AnthropicMessage): The response from the model.
            metrics (Metrics): The metrics for the response.

        Returns:
            Tuple[Message, str, List[str]]: A tuple containing the assistant message, the response content, and the tool ids.
        """
        message_data = MessageData()

        if response.content:
            message_data.response_block = response.content
            message_data.response_usage = response.usage

            # Find the first non-thinking content block
            for block in response.content:
                if isinstance(block, ThinkingBlock):
                    message_data.response_reasoning_content += block.thinking
                elif isinstance(block, RedactedThinkingBlock):
                    pass
                elif isinstance(block, TextBlock):
                    if not message_data.response_content:
                        message_data.response_content = block.text
                    else:
                        message_data.response_content += block.text
                elif isinstance(block, ToolUseBlock):
                    if not message_data.response_content:
                        tool_block_input = block.input
                        if tool_block_input and isinstance(tool_block_input, dict):
                            message_data.response_content = tool_block_input.get("query", "")

        # Create assistant message
        assistant_message = Message(
            role=response.role or "assistant",
            content=message_data.response_content,
        )

        # Set reasoning_content from thinking blocks
        if message_data.response_reasoning_content:
            assistant_message.reasoning_content = message_data.response_reasoning_content

        # Extract tool calls from the response
        if response.stop_reason == "tool_use":
            for block in message_data.response_block:
                if isinstance(block, ToolUseBlock):
                    tool_use: ToolUseBlock = block
                    tool_name = tool_use.name
                    tool_input = tool_use.input
                    message_data.tool_ids.append(tool_use.id)

                    function_def = {"name": tool_name}
                    if tool_input:
                        function_def["arguments"] = json.dumps(tool_input, ensure_ascii=False)
                    message_data.tool_calls.append(
                        {
                            "type": "function",
                            "function": function_def,
                            "id": tool_use.id,
                        }
                    )

        # Update assistant message if tool calls are present
        if len(message_data.tool_calls) > 0:
            assistant_message.tool_calls = message_data.tool_calls
            # Store content blocks as plain dicts rather than raw anthropic SDK
            # objects: the SDK models carry internal fields (e.g. __json_buf)
            # that trip pydantic serializer warnings on later model_dump()
            # (session persistence / logging), and the API accepts dicts too.
            assistant_message.content = [
                b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b for b in message_data.response_block
            ]

        # Update usage metrics
        self.update_usage_metrics(assistant_message, message_data.response_usage, metrics)
        self._stamp_block_origin(assistant_message)

        return assistant_message, message_data.response_content, message_data.tool_ids

    def get_function_calls_to_run(self, assistant_message: Message, messages: List[Message]) -> List[FunctionCall]:
        """
        Prepare function calls for the assistant message.

        Args:
            assistant_message (Message): The assistant message.
            messages (List[Message]): The list of conversation messages.

        Returns:
            List[FunctionCall]: A list of function calls to run.
        """
        # A call refused before it runs (unknown tool, undecodable or evicted
        # arguments) still answers its tool_use id. As plain user text it left
        # the tool_use orphaned: Anthropic rejected the next request, and the
        # model never saw why the call failed. ``format_messages`` folds the
        # role="tool" error into the round's tool_result message.
        function_calls_to_run: List[FunctionCall] = []
        if assistant_message.tool_calls is not None:
            for tool_call in assistant_message.tool_calls:
                _function_call = get_function_call_for_tool_call(tool_call, self.functions)
                if _function_call is None:
                    messages.append(self.refused_tool_result(
                        tool_call,
                        unknown_tool_error(tool_call["function"]["name"], self.functions),
                    ))
                    continue
                if _function_call.error is not None:
                    messages.append(self.refused_tool_result(tool_call, _function_call.error))
                    continue
                function_calls_to_run.append(_function_call)
        return function_calls_to_run

    def format_function_call_results(
        self, function_call_results: List[Message], tool_ids: List[str], messages: List[Message]
    ) -> None:
        """
        Handle the results of function calls.

        Args:
            function_call_results (List[Message]): The results of the function calls.
            tool_ids (List[str]): The tool ids.
            messages (List[Message]): The list of conversation messages.
        """
        # Anthropic requires the message right after a tool_use to answer EVERY
        # id it issued. Two failure modes are guarded here:
        #
        #  1. Pair by id, not by position. Zipping ``tool_ids[i]`` to
        #     ``function_call_results[i]`` silently mislabels every result once
        #     the two lists differ in length or order -- which is exactly what a
        #     partial round (interrupted, or parallel tools finishing out of
        #     order) produces. A result whose own ``tool_call_id`` is known wins.
        #  2. Pad the ids that never produced a result, so an interrupted round
        #     still emits a complete, well-formed answer instead of leaving the
        #     tool_use orphaned for the rest of the run.
        if not tool_ids and not function_call_results:
            return

        # Images a tool sent for the model to look at are a real user turn, not
        # a tool result: they carry no tool_use id and must not be paired to one.
        # They follow the tool_result block, matching the order the tools ran in.
        media_messages = [m for m in function_call_results if getattr(m, "_tool_media", False)]
        function_call_results = [
            m for m in function_call_results if not getattr(m, "_tool_media", False)
        ]
        # Calls refused before running already answered their id with a
        # role="tool" error (get_function_calls_to_run); padding them again
        # would replace the real reason with "interrupted".
        refused = {m.tool_call_id for m in messages if m.role == "tool"}

        by_id = {
            m.tool_call_id: m
            for m in function_call_results
            if getattr(m, "tool_call_id", None)
        }
        # Results with no id (older/edge paths) are consumed in arrival order
        # for whichever expected ids remain unmatched.
        unlabelled = [
            m for m in function_call_results if not getattr(m, "tool_call_id", None)
        ]

        expected = [i for i in tool_ids if i not in refused] or list(by_id.keys())
        fc_responses: List = []
        for _tool_use_id in expected:
            result = by_id.pop(_tool_use_id, None)
            if result is None and unlabelled:
                result = unlabelled.pop(0)
            if result is None:
                content = (
                    "Error: tool call did not return a response "
                    "(execution may have been interrupted)."
                )
                is_error = True
            else:
                content = result.content
                is_error = bool(getattr(result, "tool_call_error", False))
            block = {
                "type": "tool_result",
                "tool_use_id": _tool_use_id,
                "content": content,
            }
            if is_error:
                block["is_error"] = True
            fc_responses.append(block)

        # Any result whose id was not in ``tool_ids`` still belongs on the wire.
        for _tool_use_id, result in by_id.items():
            fc_responses.append(
                {
                    "type": "tool_result",
                    "tool_use_id": _tool_use_id,
                    "content": result.content,
                }
            )

        if fc_responses:
            messages.append(Message(role="user", content=fc_responses))
        messages.extend(media_messages)

    def parse_tool_calls(
        self,
        assistant_message: Message,
        messages: List[Message],
        tool_role: str = "tool",
    ) -> tuple:
        """Parse tool calls for Anthropic format.

        Anthropic tool_calls include 'id' (tool_use_id) which is needed for result formatting.
        Calls refused before running are answered with role="tool" errors.
        """
        if assistant_message.tool_calls is None or len(assistant_message.tool_calls) == 0:
            return [], {"tool_ids": []}
        tool_ids = [tool_call["id"] for tool_call in assistant_message.tool_calls]
        return self.get_function_calls_to_run(assistant_message, messages), {"tool_ids": tool_ids}

    def format_tool_results(
        self,
        function_call_results: List[Message],
        messages: List[Message],
        provider_metadata: dict,
    ) -> None:
        """Format tool results for Anthropic (role='user' with tool_result content blocks)."""
        tool_ids = provider_metadata.get("tool_ids", [])
        self.format_function_call_results(function_call_results, tool_ids, messages)

    async def handle_tool_calls(
        self,
        assistant_message: Message,
        messages: List[Message],
        model_response: ModelResponse,
        response_content: str,
        tool_ids: List[str],
    ) -> Optional[ModelResponse]:
        """
        Handle tool calls in the assistant message.

        Args:
            assistant_message (Message): The assistant message.
            messages (List[Message]): A list of messages.
            model_response [ModelResponse]: The model response.
            response_content (str): The response content.
            tool_ids (List[str]): The tool ids.

        Returns:
            Optional[ModelResponse]: The model response.
        """
        if assistant_message.tool_calls is not None and len(assistant_message.tool_calls) > 0 and self.run_tools:
            model_response.content = str(response_content)
            function_calls_to_run = self.get_function_calls_to_run(assistant_message, messages)
            function_call_results: List[Message] = []

            async for _ in self.run_function_calls(
                function_calls=function_calls_to_run,
                function_call_results=function_call_results,
            ):
                pass

            self.format_function_call_results(function_call_results, tool_ids, messages)

            return model_response
        return None

    @override
    async def response(self, messages: List[Message]) -> ModelResponse:
        """
        Send a chat completion request to the Anthropic API.

        Args:
            messages (List[Message]): A list of messages to send to the model.

        Returns:
            ModelResponse: The response from the model.
        """
        self.sanitize_messages(messages)
        self._log_messages(messages)
        model_response = ModelResponse()
        metrics = Metrics()

        metrics.response_timer.start()
        response: AnthropicMessage = await self.invoke(messages=messages)
        metrics.response_timer.stop()

        # Defensive: Anthropic should always return content, but guard against edge cases
        if not response.content:
            raise ValueError(
                f"Anthropic API returned empty content for model '{self.id}'. "
                "This may indicate a content filter or a transient API error."
            )

        # -*- Create assistant message
        assistant_message, response_content, tool_ids = self.create_assistant_message(
            response=response, metrics=metrics
        )

        # -*- Extract structured output from tool_use block if response_format is set
        if (
            self.response_format is not None
            and self.use_structured_outputs
            and isinstance(self.response_format, type)
            and issubclass(self.response_format, BaseModel)
            and response.stop_reason == "tool_use"
        ):
            try:
                for block in response.content:
                    if isinstance(block, ToolUseBlock) and block.name == "structured_output":
                        parsed_object = self.response_format.model_validate(block.input)
                        model_response.parsed = parsed_object
                        # Use the parsed JSON as content
                        model_response.content = parsed_object.model_dump_json()
                        break
            except Exception as e:
                logger.warning(f"Error parsing structured output from Claude tool_use: {e}")

            # Don't treat structured_output tool_use as a real tool call
            # Add assistant message and return
            messages.append(assistant_message)
            assistant_message.log()
            metrics.log()
            if model_response.content is None and assistant_message.content is not None:
                model_response.content = assistant_message.get_content_string()
            return model_response

        # -*- Add assistant message to messages
        messages.append(assistant_message)

        # -*- Log response and metrics
        assistant_message.log()
        metrics.log()

        # -*- Handle tool calls
        # Expose stop_reason so Runner's agentic loop can detect
        # max_tokens truncation (stop_reason == "max_tokens") for recovery.
        model_response.finish_reason = "length" if response.stop_reason == "max_tokens" else response.stop_reason
        self.last_finish_reason = model_response.finish_reason
        assistant_message.finish_reason = model_response.finish_reason

        if await self.handle_tool_calls(assistant_message, messages, model_response, response_content, tool_ids):
            return model_response

        # -*- Update model response
        if assistant_message.content is not None:
            model_response.content = assistant_message.get_content_string()
        if assistant_message.reasoning_content:
            model_response.reasoning_content = assistant_message.reasoning_content

        return model_response

    async def handle_stream_tool_calls(
        self,
        assistant_message: Message,
        messages: List[Message],
        tool_ids: List[str],
    ) -> AsyncIterator[ModelResponse]:
        """
        Parse and run function calls from the assistant message.

        Args:
            assistant_message (Message): The assistant message containing tool calls.
            messages (List[Message]): The list of conversation messages.
            tool_ids (List[str]): The list of tool IDs.

        Yields:
            AsyncIterator[ModelResponse]: Yields model responses during function execution.
        """
        if assistant_message.tool_calls is not None and len(assistant_message.tool_calls) > 0 and self.run_tools:
            function_calls_to_run = self.get_function_calls_to_run(assistant_message, messages)
            function_call_results: List[Message] = []

            async for intermediate_model_response in self.run_function_calls(
                function_calls=function_calls_to_run, function_call_results=function_call_results
            ):
                yield intermediate_model_response

            self.format_function_call_results(function_call_results, tool_ids, messages)

    @override
    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        self.sanitize_messages(messages)
        self._log_messages(messages)
        message_data = MessageData()
        metrics = Metrics()

        # Generate response. Open the stream via _open_stream_with_recovery
        # so "max_tokens too large given prompt" at __aenter__ triggers one
        # retry with a reduced cap; see the helper's docstring.
        metrics.response_timer.start()
        stream_mgr, stream = await self._open_stream_with_recovery(messages)
        try:
            async for delta in stream:
                if isinstance(delta, RawContentBlockDeltaEvent):
                    if isinstance(delta.delta, TextDelta):
                        yield ModelResponse(content=delta.delta.text)
                        message_data.response_content += delta.delta.text
                        metrics.output_tokens += 1
                        if metrics.output_tokens == 1:
                            metrics.time_to_first_token = metrics.response_timer.elapsed
                    elif isinstance(delta.delta, ThinkingDelta):
                        yield ModelResponse(reasoning_content=delta.delta.thinking)
                        message_data.response_reasoning_content += delta.delta.thinking
                    elif isinstance(delta.delta, SignatureDelta):
                        pass

                if isinstance(delta, _CONTENT_BLOCK_STOP_TYPES):
                    if isinstance(delta.content_block, ToolUseBlock):
                        tool_use = delta.content_block
                        tool_name = tool_use.name
                        tool_input = tool_use.input
                        message_data.tool_ids.append(tool_use.id)

                        function_def = {"name": tool_name}
                        if tool_input:
                            function_def["arguments"] = json.dumps(tool_input, ensure_ascii=False)
                        message_data.tool_calls.append(
                            {
                                "type": "function",
                                "function": function_def,
                                "id": tool_use.id,
                            }
                        )
                    # Store the assistant content block as a plain dict, not the
                    # raw anthropic SDK object. The SDK's Parsed*/ToolUseBlock
                    # models carry internal fields (e.g. __json_buf) that trip
                    # pydantic serializer warnings when this Message is later
                    # model_dump()'d for session persistence / logging. A dict is
                    # also what the Anthropic API accepts on the next request.
                    _block = delta.content_block
                    if hasattr(_block, "model_dump"):
                        message_data.response_block.append(_block.model_dump(exclude_none=True))
                    else:
                        message_data.response_block.append(_block)

                if isinstance(delta, _MESSAGE_STOP_TYPES):
                    message_data.response_usage = delta.message.usage
                    # Capture stop_reason: "max_tokens" → "length" for consistency with OpenAI
                    _stop = delta.message.stop_reason
                    self.last_finish_reason = "length" if _stop == "max_tokens" else _stop
        finally:
            await stream_mgr.__aexit__(None, None, None)

        metrics.response_timer.stop()

        # Create assistant message
        assistant_message = Message(
            role="assistant",
            content=message_data.response_content,
        )
        if message_data.response_reasoning_content:
            assistant_message.reasoning_content = message_data.response_reasoning_content

        # Update assistant message if tool calls are present
        if len(message_data.tool_calls) > 0:
            assistant_message.content = message_data.response_block
            assistant_message.tool_calls = message_data.tool_calls

        # Update usage metrics
        self.update_usage_metrics(assistant_message, message_data.response_usage, metrics)
        self._stamp_block_origin(assistant_message)
        assistant_message.finish_reason = self.last_finish_reason

        # Add assistant message to messages
        messages.append(assistant_message)

        # Log response and metrics
        assistant_message.log()
        metrics.log()

        if assistant_message.tool_calls is not None and len(assistant_message.tool_calls) > 0 and self.run_tools:
            async for _resp in self.handle_stream_tool_calls(assistant_message, messages, message_data.tool_ids):
                yield _resp

    def _stamp_block_origin(self, assistant_message: Message) -> None:
        """Record which Claude signed this turn's blocks.

        Replay skips ``anthropic_blocks`` when the next request goes to a
        different model id: thinking signatures do not transfer.
        """
        data = dict(assistant_message.provider_data) if isinstance(assistant_message.provider_data, dict) else {}
        data["anthropic_model"] = self.id
        assistant_message.provider_data = data

    def get_tool_call_prompt(self) -> Optional[str]:
        if self.functions is not None and len(self.functions) > 0:
            tool_call_prompt = "Do not reflect on the quality of the returned search results in your response"
            return tool_call_prompt
        return None

    def get_system_message_for_model(self) -> Optional[str]:
        return self.get_tool_call_prompt()
