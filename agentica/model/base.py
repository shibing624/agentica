# -*- encoding: utf-8 -*-
"""
@author: orange-crow, XuMing(xuming624@qq.com)
@description:
part of the code is from phidata
"""
import asyncio
import copy
import contextvars
import inspect
import io
import base64
import mimetypes
import os
import re
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, AsyncIterator, Optional, Dict, Any, Callable, Tuple, Union, Sequence

from PIL import Image
from PIL.Image import Image as PILImage

from agentica.utils.log import logger
from agentica.model.message import Message
from agentica.model.metrics import Metrics
from agentica.model.response import ModelResponse
from agentica.model.usage import (
    Usage,
    RequestUsage,
    TokenDetails,
    record_context_tokens,
    split_prompt_usage,
)
from agentica.tools.base import (
    ModelTool, Tool, Function, FunctionCall, get_function_call_for_tool_call, unknown_tool_error,
)
from agentica.model.cost import CostTracker, get_model_context_window, get_model_supports_images


def require_first_choice(response: Any, *, context: str) -> Any:
    """Return ``response.choices[0]`` or raise a clear ``ValueError``.

    Providers occasionally return ``choices=[]`` (rate limits, content
    filters, transient API errors). Subclasses MUST funnel every
    ``response.choices[0]`` access through this helper instead of indexing
    directly, so failures surface as a single, actionable exception.
    """
    choices = response.choices
    if not choices:
        raise ValueError(
            f"{context} returned empty choices. "
            "This may indicate a content filter, a quota issue, or a transient API error."
        )
    return choices[0]


# Inline images: token cost is decoded geometry, not the base64 wrapper.
# Cap the long edge locally so a retina screenshot is not re-sent full-size
# every turn (the provider would clamp it before tokenising anyway).
VISION_MAX_IMAGE_EDGE = 2000
# Encoded payload cap. Decoded pixel bombs are Pillow's MAX_IMAGE_PIXELS.
VISION_MAX_IMAGE_BYTES = 100 * 1024 * 1024
_VISION_JPEG_QUALITIES = (85, 70, 55, 40)
# JPEG is lossy: only replace PNG when the lossless encode is genuinely huge.
_VISION_PNG_BUDGET_BYTES = 1024 * 1024


def _has_transparency(img: PILImage) -> bool:
    """True when transparency is used, not merely when an alpha channel exists.

    macOS clipboard screenshots are RGBA even when every pixel is opaque.
    Check before ``resize``: the palette ``transparency`` key does not survive it.
    """
    if img.mode in ("RGBA", "LA"):
        lowest, _highest = img.getchannel("A").getextrema()
        return lowest < 255
    if img.mode == "P":
        return "transparency" in img.info
    return False


def _cap_and_encode(img: PILImage, *, original_len: Optional[int] = None) -> Tuple[bytes, str]:
    """Resize so the long edge is ``VISION_MAX_IMAGE_EDGE`` and encode.

    Prefer PNG (screenshots stay sharp). Opaque images whose PNG exceeds
    ``_VISION_PNG_BUDGET_BYTES`` may fall back to JPEG. Caller already knows
    the image is oversized.
    """
    width, height = img.size
    scale = VISION_MAX_IMAGE_EDGE / max(width, height)
    has_alpha = _has_transparency(img)
    resized = img.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    if not has_alpha and resized.mode in ("RGBA", "LA"):
        resized = resized.convert("RGB")

    png_buf = io.BytesIO()
    resized.save(png_buf, format="PNG", optimize=True)
    png_data = png_buf.getvalue()
    data, out_mime = png_data, "image/png"

    if not has_alpha and len(png_data) > _VISION_PNG_BUDGET_BYTES:
        rgb = resized if resized.mode == "RGB" else resized.convert("RGB")
        for quality in _VISION_JPEG_QUALITIES:
            jpeg_buf = io.BytesIO()
            rgb.save(jpeg_buf, format="JPEG", quality=quality)
            candidate = jpeg_buf.getvalue()
            if len(candidate) < len(png_data) and (
                original_len is None or len(candidate) <= original_len
            ):
                data, out_mime = candidate, "image/jpeg"
                break
    return data, out_mime


def _prepare_image_bytes(raw: bytes, mime_type: str, *, source: str = "") -> Tuple[bytes, str]:
    """Downscale an oversized inline image to the provider-safe edge.

    Inside the cap: original bytes and mime, no re-encode. Past it: PNG, or
    JPEG when a lossless encode would be huge. Tokens follow decoded
    geometry, so an opaque image always takes the capped copy. Keep the
    original only when real transparency blocks JPEG *and* the capped PNG
    is not smaller — otherwise a compact screenshot would stay retina-sized.
    """
    if len(raw) > VISION_MAX_IMAGE_BYTES:
        limit_mb = VISION_MAX_IMAGE_BYTES // 1024 // 1024
        where = f": {source}" if source else ""
        raise ValueError(
            f"Image is too large: {len(raw) / 1024 / 1024:.1f} MB "
            f"(limit {limit_mb} MB){where}"
        )

    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            if max(width, height) <= VISION_MAX_IMAGE_EDGE:
                return raw, mime_type
            has_alpha = _has_transparency(img)
            data, out_mime = _cap_and_encode(img, original_len=len(raw))
            if has_alpha and len(data) >= len(raw):
                return raw, mime_type
    except OSError as e:
        # SVG / corrupt / unknown codec: keep the caller's bytes.
        logger.debug(f"Image downscale skipped ({type(e).__name__}: {e})")
        return raw, mime_type

    logger.debug(
        f"Downscaled image {width}x{height} -> {VISION_MAX_IMAGE_EDGE} long-edge "
        f"({len(raw)} -> {len(data)} bytes, {mime_type} -> {out_mime})"
    )
    return data, out_mime


@dataclass
class ModelRunState:
    """Task-local mutable state for one model run."""

    function_call_stack: List[FunctionCall] = field(default_factory=list)
    failed_call_counts: Dict[str, int] = field(default_factory=dict)
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None


@dataclass
class NativeCompactionResult:
    """Provider-native compacted context plus accounting metadata."""

    checkpoint: Dict[str, Any]
    usage: Dict[str, Any]


_MODEL_RUN_STATE: contextvars.ContextVar[Optional[ModelRunState]] = contextvars.ContextVar(
    "agentica_model_run_state",
    default=None,
)


@dataclass
class Model(ABC):
    """Abstract base class for LLM models. Subclasses must implement invoke/invoke_stream/response/response_stream."""

    # ID of the model to use.
    id: str = "not-provided"
    # Name for this Model. This is not sent to the Model API.
    name: Optional[str] = None
    # Provider for this Model. This is not sent to the Model API.
    provider: Optional[str] = None
    # Endpoint this model is served from, when it has one. Not sent to the API;
    # a model switch compares it, because the same id on another endpoint means
    # another backend and another prompt cache.
    base_url: Optional[str] = None
    # Metrics collected for this Model. This is not sent to the Model API.
    metrics: Dict[str, Any] = field(default_factory=dict)
    # Structured usage tracking (cross-request aggregation).
    usage: Usage = field(default_factory=Usage)
    response_format: Optional[Any] = None

    # -*- Model capability limits (not sent to the API) -*-
    # None resolves from the model catalog (or its fallback) at construction.
    context_window: int | None = None
    max_tokens: Optional[int] = None
    supports_images: Optional[bool] = None
    supports_native_compaction: bool = False
    # Ratio between this provider's own prompt count and the local estimate,
    # learned request by request (agentica/compression/calibration.py). Lives
    # on the model: a /model switch starts from 1.0 rather than inheriting a
    # ratio measured against another tokenizer.
    _context_calibration: Any = field(init=False, repr=False, default=None)

    # Extra retryable error substrings, merged on top of the SDK's default
    # protocol-level transients (see ``LoopState.RETRYABLE_SUBSTRINGS``).
    #
    # Use this for deployment-specific API-gateway / proxy markers that the
    # SDK cannot know about — e.g. a private corp gateway returning
    # ``gateway_error 4001`` or ``aiproxy_busy`` as a 400-bodied transient.
    #
    # Resolution order: this field > env var ``AGENTICA_EXTRA_RETRYABLE_SUBSTRINGS``
    # (comma-separated) > none. Matched case-insensitively via substring.
    extra_retryable_substrings: Optional[List[str]] = None

    # A list of tools provided to the Model.
    tools: Optional[List[Union[ModelTool, Dict]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    run_tools: bool = True
    tool_call_limit: Optional[int] = None
    max_concurrent_tools: int = 10

    # -*- Functions available to the Model to call -*-
    functions: Optional[Dict[str, Function]] = None
    # Legacy mirrors for direct run_function_calls() callers. Agent/Runner paths
    # keep these per-run values in ModelRunState instead of shared Model fields.
    function_call_stack: Optional[List[FunctionCall]] = None
    # Per-run tracker for repeated failed tool calls (soft notice, not blocking).
    # Kept on Model only as a legacy mirror for direct run_function_calls().
    _failed_call_counts: Optional[Dict[str, int]] = None

    # System prompt from the model added to the Agent.
    system_prompt: Optional[str] = None
    # Instructions from the model added to the Agent.
    instructions: Optional[List[str]] = None

    # Session ID of the calling Agent.
    session_id: Optional[str] = None
    # User ID of the calling Agent.
    user_id: Optional[str] = None
    # Agent name for tracing.
    agent_name: Optional[str] = None
    # Whether to use the structured outputs with this Model.
    use_structured_outputs: Optional[bool] = None
    # Whether the Model supports structured outputs.
    supports_structured_outputs: bool = False

    # --- Private fields (not in __init__ signature, used internally) ---
    _agent_ref: Optional[weakref.ref] = field(init=False, repr=False, default=None)

    # Cost tracker (v3): accumulates USD cost across all invoke() calls in a run.
    # Reset to a fresh CostTracker at the start of each Agent.run().
    _cost_tracker: Optional[CostTracker] = field(init=False, repr=False, default=None)

    # Finish reason captured from the most recent response / response_stream() call.
    # Set by provider; consumed by Runner's agentic loop for max_tokens recovery.
    last_finish_reason: Optional[str] = field(init=False, repr=False, default=None)

    def __post_init__(self):
        # Auto-set provider if not provided
        if self.provider is None:
            self.provider = f"{self.name} ({self.id})" if self.name else self.id

        if self.context_window is None:
            self.context_window = get_model_context_window(self.id)

        if self.supports_images is None:
            self.supports_images = get_model_supports_images(self.id)

    def validate_image_input(self) -> None:
        """Reject image input when the selected model has no declared support."""
        if not self.supports_images:
            raise ValueError(
                f"Model '{self.id}' does not support image input. "
                "Use a vision-capable model, set supports_images=True for a custom "
                "compatible endpoint, or analyze the image with an external tool first."
            )

    @staticmethod
    def begin_run_state(tool_choice: Optional[Union[str, Dict[str, Any]]] = None) -> contextvars.Token:
        return _MODEL_RUN_STATE.set(ModelRunState(tool_choice=tool_choice))

    @staticmethod
    def reset_run_state(token: contextvars.Token) -> None:
        _MODEL_RUN_STATE.reset(token)

    @staticmethod
    def current_run_state() -> Optional[ModelRunState]:
        return _MODEL_RUN_STATE.get()

    def detached_copy(self) -> "Model":
        """Shallow clone that owns no HTTP client and starts with fresh metrics.

        For callers that drive this model on another event loop than its owner
        (per-run fallback isolation, background memory/judge flushes that outlive
        the turn): sharing one cached async client across loops lets either side
        close the other's connection pool.
        """
        cloned = copy.copy(self)
        cloned.metrics = {}
        cloned.usage = Usage()
        for attr in ("client", "http_client", "async_client"):
            if hasattr(cloned, attr):
                setattr(cloned, attr, None)
        return cloned

    def side_call_copy(self, max_output_tokens: Optional[int] = None) -> "Model":
        """``detached_copy`` for a one-shot side question asked on this model.

        Drops the agent's tools so the request carries no tool schemas and
        cannot come back as a tool call, and detaches the cost tracker so a
        small side prompt is not read as this session's context watermark.
        ``max_output_tokens`` replaces the turn-sized output cap: the catalog
        ceiling a main turn uses makes the Anthropic SDK refuse a non-streaming
        request outright. Callers own the copy and must ``close_client()`` it.
        """
        cloned = self.detached_copy()
        cloned.tools = None
        cloned.functions = None
        cloned.function_call_stack = None
        cloned.tool_choice = None
        cloned._cost_tracker = None
        if max_output_tokens is not None:
            cloned.set_output_cap(max_output_tokens)
        return cloned

    def get_output_cap(self) -> Optional[int]:
        """Return the currently configured output-token cap, if any."""
        return self.max_tokens

    def set_output_cap(self, max_output_tokens: int) -> None:
        """Set the output-token cap the next request carries."""
        self.max_tokens = max_output_tokens

    def disable_thinking(self) -> None:
        """Disable extended thinking on detached fallback copies where prompt cache is unused."""
        return None

    async def close_client(self) -> None:
        """Release the underlying async HTTP client, if any.

        Called by the Runner at the end of each turn while the event loop is
        still alive. Without this, a cached ``AsyncOpenAI``/``AsyncAnthropic``
        client (and its httpx connection pool) would be garbage-collected later
        on a closed loop — httpx then raises ``RuntimeError: Event loop is
        closed`` during ``aclose()``. Closing here lets the next turn rebuild a
        fresh client bound to its own loop. No-op when there is no async client
        (e.g. sync clients, or subclasses without a cached client).
        """
        client = getattr(self, "client", None)
        # Detach first so a cancelled aclose cannot leave the client cached
        # for __del__ on the next (already closed) loop.
        self.client = None
        if getattr(self, "_client_loop", None) is not None:
            self._client_loop = None
        if client is None:
            return
        # The openai / anthropic async SDK clients expose an async ``close()``;
        # ``aclose()`` only exists on the raw httpx client. Accept either so
        # this teardown actually runs (checking only ``aclose`` made it a
        # silent no-op, which is what surfaced as "Event loop is closed").
        closer = getattr(client, "aclose", None) or getattr(client, "close", None)
        if closer is None:
            return
        try:
            result = closer()
            if inspect.isawaitable(result):
                await result
        except (Exception, asyncio.CancelledError):
            # Best-effort teardown at an I/O boundary — never let a failed
            # close abort the run's cleanup. CancelledError: a second Ctrl+C
            # during aclose used to skip the detach above and dump
            # "Event loop is closed" from httpx __del__.
            pass

    def _get_model_run_state(self) -> ModelRunState:
        state = _MODEL_RUN_STATE.get()
        if state is None:
            state = ModelRunState(
                function_call_stack=self.function_call_stack if self.function_call_stack is not None else [],
                failed_call_counts=self._failed_call_counts if self._failed_call_counts is not None else {},
                tool_choice=self.tool_choice,
            )
            _MODEL_RUN_STATE.set(state)
        return state

    def _get_function_call_stack(self) -> List[FunctionCall]:
        return self._get_model_run_state().function_call_stack

    def _get_failed_call_counts(self) -> Dict[str, int]:
        return self._get_model_run_state().failed_call_counts

    def get_tool_choice(self) -> Optional[Union[str, Dict[str, Any]]]:
        state = _MODEL_RUN_STATE.get()
        if state is not None:
            return state.tool_choice
        return self.tool_choice

    def set_tool_choice(self, tool_choice: Optional[Union[str, Dict[str, Any]]]) -> None:
        state = _MODEL_RUN_STATE.get()
        if state is not None:
            state.tool_choice = tool_choice
            return
        self.tool_choice = tool_choice

    # Two capture groups because the shapes disagree on which side of the
    # keyword the number sits; whichever matched is the learned limit.
    #   "maximum context length is 128000 tokens"      (OpenAI, after keyword)
    #   "context_length_exceeded: limit 200000"        (key-style, after keyword)
    #   "Input tokens exceed the configured limit of   (Taiji/gateway style:
    #    192000 tokens"                                  number BEFORE keyword)
    _CONTEXT_LIMIT_PATTERN = re.compile(
        r"(?:maximum context (?:length|window)|context_length|max_context_length)[^\d]*(\d[\d,]*)"
        r"|(?:input|context|token|prompt)[^\n]{0,60}?limit[^\d]{0,30}(\d[\d,]*)\s*tokens",
        re.IGNORECASE,
    )

    def get_retryable_substrings(self, defaults: tuple) -> tuple:
        """Merge SDK default retry markers with user-extended markers.

        Sources merged (de-duplicated, all lowercased, all matched as substrings):
          1. ``defaults`` — SDK protocol-level transients (passed in by caller,
             usually ``LoopState.RETRYABLE_SUBSTRINGS``).
          2. ``self.extra_retryable_substrings`` — per-model deployment hook.
          3. Env var ``AGENTICA_EXTRA_RETRYABLE_SUBSTRINGS`` — comma-separated
             global override, useful for ops without touching code.

        Example: a private corp gateway that returns
        ``Error code: 400 - {'type': 'gateway_error', ...}`` for transient
        upstream hiccups::

            model = OpenAIChat(id="gpt-5", extra_retryable_substrings=["gateway_error"])

        or, deployment-side without code changes::

            export AGENTICA_EXTRA_RETRYABLE_SUBSTRINGS="gateway_error,aiproxy_busy"
        """
        merged = {s.lower() for s in defaults}
        if self.extra_retryable_substrings:
            merged.update(s.lower() for s in self.extra_retryable_substrings if s)
        env_extra = os.environ.get("AGENTICA_EXTRA_RETRYABLE_SUBSTRINGS", "")
        if env_extra:
            merged.update(s.strip().lower() for s in env_extra.split(",") if s.strip())
        return tuple(merged)

    def _learn_context_limit_from_error(self, error_message: str) -> None:
        """Extract context window size from API error messages and update self.context_window."""
        match = self._CONTEXT_LIMIT_PATTERN.search(error_message)
        raw = next((g for g in match.groups() if g), None) if match else None
        if raw is not None:
            limit = int(raw.replace(",", ""))
            if limit > 1000 and limit != self.context_window:
                old = self.context_window
                self.context_window = limit
                logger.info(f"Learned context_window={limit} from API error (was {old}) for model {self.id}")

    def raise_output_cap(self, used_tokens: int) -> bool:
        """Raise the output cap after a turn spent ``used_tokens`` with nothing visible.

        Returns True when the next request will carry a higher cap. Providers
        whose cap agentica does not choose keep this default.
        """
        return False

    @property
    @abstractmethod
    def request_kwargs(self) -> Dict[str, Any]:
        """Build the API request parameters dict. Subclasses must implement."""
        ...

    def describe_thinking_mode(self) -> str:
        """Return a short, human-readable description of this model's thinking/reasoning
        configuration for logging.

        Default is ``"default"``: we are not sending a thinking-intensity
        override, so the API uses whatever it ships with. ``"off"`` is only for
        an explicit disable. Subclasses (OpenAIChat, Claude, ...) override this
        to introspect their provider-specific knobs (``reasoning_effort``,
        ``extra_body.thinking``, ``extra_body.enable_thinking``, Anthropic
        ``thinking``).
        """
        return "default"

    def native_compaction_token_limit(self) -> int:
        """Largest estimated input that should be sent to native compaction.

        Subclasses that set ``supports_native_compaction = True`` must override
        this. There is deliberately no default: any absolute fallback buffer
        (13_000-style) is wrong somewhere on the 8K-1M window range this
        codebase serves, and the previous ``max(1, window - 13_000)`` silently
        collapsed to 1 on small windows, making ``should_native_compact`` fire
        every single turn. A loud error beats a quietly wrong threshold.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares native compaction but does not "
            "implement native_compaction_token_limit()"
        )

    def estimate_native_compaction_tokens(
        self,
        messages: List[Message],
        tools: Optional[List[Any]] = None,
    ) -> int:
        """Estimate the provider input size used to decide when to compact."""
        from agentica.utils.tokens import count_tokens

        return count_tokens(messages, tools, self.id, self.response_format)

    def has_compatible_native_checkpoint(self, messages: List[Message]) -> bool:
        """Return whether this model can consume a checkpoint in ``messages``."""
        return False

    async def compact_context(
        self,
        messages: List[Message],
        instructions: Optional[str] = None,
    ) -> Optional[NativeCompactionResult]:
        """Return a provider-native checkpoint, or ``None`` when unsupported."""
        return None

    def to_dict(self) -> Dict[str, Any]:
        _dict = {"name": self.name, "id": self.id, "provider": self.provider, "metrics": self.metrics}
        if self.functions:
            _dict["functions"] = {k: v.to_dict() for k, v in self.functions.items()}
            _dict["tool_call_limit"] = self.tool_call_limit
        return _dict

    def __repr__(self) -> str:
        """Concise representation for logging."""
        tools_count = len(self.tools) if self.tools else 0
        # Show first 3 + *** + last 4 chars of api_key for readability
        api_key = getattr(self, 'api_key', None) or ""
        if api_key and len(api_key) >= 8:
            key_hint = f"{api_key[:3]}***{api_key[-4:]}"
        elif api_key and len(api_key) >= 4:
            key_hint = f"***{api_key[-4:]}"
        else:
            key_hint = ""
        # Show base_url
        base_url = getattr(self, 'base_url', None) or ""
        parts = [f"id={self.id!r}"]
        if base_url:
            parts.append(f"base_url={str(base_url)!r}")
        if key_hint:
            parts.append(f"api_key='{key_hint}'")
        parts.append(f"tools={tools_count}")
        return f"{self.name or self.__class__.__name__}({', '.join(parts)})"

    def __str__(self) -> str:
        return self.__repr__()

    # --- Async-only abstract methods (subclasses must implement) ---

    @abstractmethod
    async def invoke(self, messages: List[Message]) -> Any:
        """Invoke the LLM API, returns the raw SDK response."""
        ...

    @abstractmethod
    async def invoke_stream(self, messages: List[Message]) -> Any:
        """Stream-invoke the LLM API, yields raw SDK chunks."""
        ...

    @abstractmethod
    async def response(self, messages: List[Message]) -> ModelResponse:
        """Full response (including tool-call loop). Returns ModelResponse."""
        ...

    @abstractmethod
    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        """Streaming response (including tool-call loop). Yields ModelResponse."""
        ...

    @staticmethod
    def sanitize_messages(messages: List[Message]) -> List[Message]:
        """Make every tool-call round well-formed before a request. In place.

        Each assistant message with ``tool_calls`` must be followed, with
        nothing in between, by the results that answer every id it issued.
        Two transcripts break that:

        - a result is missing (interrupted run, corrupted history): a
          placeholder result is inserted;
        - a non-result message sits between two results. ``analyze_image``
          sends its picture as a user message right after its own result, so
          in a parallel round the picture lands in front of the next result.
          The results are all there, only on the wrong side of the picture;
          Anthropic then rejects the request ("`tool_use` ids were found
          without `tool_result` blocks immediately after"). The results move
          up, ahead of everything else in the round.

        A result is a ``role="tool"`` message for one of the round's ids, or
        a ``role="user"`` message holding ``tool_result`` blocks (the
        Anthropic shape). Counting only the OpenAI shape made every Claude
        result look missing and put "interrupted" ahead of the real output.
        Results, then placeholders, then the rest of the round, each in
        their original order. The next assistant message ends the round.
        """
        i = 0
        while i < len(messages):
            msg = messages[i]
            if msg.role != "assistant" or not msg.tool_calls:
                i += 1
                continue
            calls = {}
            for tc in msg.tool_calls:
                tc_id = tc.get("id") if isinstance(tc, dict) else tc.id
                if tc_id:
                    calls[tc_id] = tc

            end = i + 1
            while end < len(messages) and messages[end].role != "assistant":
                end += 1

            results: List[Message] = []
            rest: List[Message] = []
            answered: set = set()
            for m in messages[i + 1:end]:
                if m.role == "tool" and m.tool_call_id in calls:
                    ids = {m.tool_call_id}
                elif m.role == "user" and isinstance(m.content, list):
                    ids = {
                        block.get("tool_use_id")
                        for block in m.content
                        if isinstance(block, dict)
                        and block.get("type") == "tool_result"
                        and block.get("tool_use_id") in calls
                    }
                else:
                    ids = set()
                (results if ids else rest).append(m)
                answered |= ids

            placeholders: List[Message] = []
            for tc_id, tc in calls.items():
                if tc_id in answered:
                    continue
                func_info = tc.get("function", {}) if isinstance(tc, dict) else {}
                func_name = func_info.get("name", "unknown") if isinstance(func_info, dict) else "unknown"
                logger.debug(
                    f"Missing tool response for tool_call_id={tc_id} "
                    f"(function={func_name}), inserting placeholder."
                )
                placeholders.append(
                    Message(
                        role="tool",
                        tool_call_id=tc_id,
                        content=f"Error: tool call '{func_name}' did not return a response (execution may have been interrupted).",
                    )
                )

            messages[i + 1:end] = results + placeholders + rest
            i = end + len(placeholders)
        return messages

    def _log_messages(self, messages: List[Message]) -> None:
        """
        Log messages for debugging.
        """
        for m in messages:
            m.log()

    def get_tools_for_api(self) -> Optional[List[Dict[str, Any]]]:
        if self.tools is None:
            return None

        tools_for_api = []
        for tool in self.tools:
            if isinstance(tool, ModelTool):
                tools_for_api.append(tool.to_dict())
            elif isinstance(tool, Dict):
                function_name = tool.get("function", {}).get("name")
                if function_name and self.functions is not None:
                    fn = self.functions.get(function_name)
                    if fn is not None and not fn.is_available():
                        continue
                tools_for_api.append(tool)
        return tools_for_api

    def add_tool(
            self, tool: Union[ModelTool, Tool, Callable, Dict, Function], strict: bool = False,
            agent: Optional[Any] = None
    ) -> None:
        if self.tools is None:
            self.tools = []

        # If the tool is a Tool or Dict, add it directly to the Model
        if isinstance(tool, ModelTool) or isinstance(tool, Dict):
            if tool not in self.tools:
                self.tools.append(tool)
                logger.debug(f"Added tool {tool} to model.")

        # If the tool is a Callable or Toolkit, process and add to the Model
        elif callable(tool) or isinstance(tool, Tool) or isinstance(tool, Function):
            if self.functions is None:
                self.functions = {}

            if isinstance(tool, Tool):
                # For each function in the toolkit, process entrypoint and add to self.tools
                for name, func in tool.functions.items():
                    # If the function does not exist in self.functions, add to self.tools
                    if name not in self.functions:
                        func._agent = agent
                        func.process_entrypoint(strict=strict)
                        if strict and self.supports_structured_outputs:
                            func.strict = True
                        self.functions[name] = func
                        # Deferred tools: register in functions (executable) but
                        # don't add schema to tools (invisible to LLM until discovered).
                        if not func.deferred and func.is_available():
                            self.tools.append({"type": "function", "function": func.to_dict()})
                        logger.debug(f"Function {name} from {tool.name} added to model.")

            elif isinstance(tool, Function):
                if tool.name not in self.functions:
                    tool._agent = agent
                    tool.process_entrypoint(strict=strict)
                    if strict and self.supports_structured_outputs:
                        tool.strict = True
                    self.functions[tool.name] = tool
                    if not tool.deferred and tool.is_available():
                        self.tools.append({"type": "function", "function": tool.to_dict()})
                    logger.debug(f"Function {tool.name} added to model.")

            elif callable(tool):
                try:
                    function_name = tool.__name__
                    if function_name not in self.functions:
                        func = Function.from_callable(tool, strict=strict)
                        func._agent = agent
                        if strict and self.supports_structured_outputs:
                            func.strict = True
                        self.functions[func.name] = func
                        if not func.deferred and func.is_available():
                            self.tools.append({"type": "function", "function": func.to_dict()})
                        logger.debug(f"Function {func.name} added to model.")
                except Exception as e:
                    logger.warning(f"Could not add function {tool}: {e}")

    def deactivate_function_calls(self) -> None:
        # Deactivate tool calls by setting future tool calls to "none"
        # This is triggered when the function call limit is reached.
        self.set_tool_choice("none")

    # ── Tool call parsing and result formatting (provider-overridable) ────────
    # Runner calls these to decouple tool execution from the Model layer.
    # Default implementations handle OpenAI-compatible format.
    # Providers with different protocols (Anthropic, Ollama) override.

    @staticmethod
    def refused_tool_result(tool_call: Dict[str, Any], reason: str, role: str = "tool") -> Message:
        """The result that answers a call refused before it ran.

        Unknown tool, undecodable or evicted arguments: the call still answers
        its own id, as an error under the tool's name, so the session log keeps
        ``is_error`` / ``tool_name`` and ``/resume`` replays it as the failure
        it was.
        """
        return Message(
            role=role,
            tool_call_id=tool_call.get("id"),
            tool_name=tool_call["function"]["name"],
            content=reason,
            tool_call_error=True,
        )

    def parse_tool_calls(
        self, assistant_message: Message, messages: List[Message], tool_role: str = "tool",
    ) -> tuple:
        """Parse tool calls from assistant message into FunctionCall objects.

        Returns:
            (function_calls_to_run, provider_metadata)
            - function_calls_to_run: List[FunctionCall] ready for execution
            - provider_metadata: opaque dict for format_tool_results() (e.g. tool_ids for Anthropic)
        """
        function_calls_to_run: List[FunctionCall] = []
        if assistant_message.tool_calls is None or len(assistant_message.tool_calls) == 0:
            return function_calls_to_run, {}

        for tool_call in assistant_message.tool_calls:
            _function_call = get_function_call_for_tool_call(tool_call, self.functions)
            if _function_call is None:
                messages.append(
                    self.refused_tool_result(
                        tool_call,
                        unknown_tool_error(tool_call["function"]["name"], self.functions),
                        tool_role,
                    )
                )
                continue
            if _function_call.error is not None:
                messages.append(self.refused_tool_result(tool_call, _function_call.error, tool_role))
                continue
            function_calls_to_run.append(_function_call)

        return function_calls_to_run, self._tool_round_metadata(assistant_message, tool_role)

    @staticmethod
    def _tool_round_metadata(assistant_message: Message, tool_role: str) -> dict:
        """``provider_metadata`` for ``format_tool_results`` of this round.

        ``tool_ids`` is every id the round issued, so format_tool_results can
        tell "this call produced no result" from "this call was never made".
        Without it the default path cannot pad, and an interrupted round
        leaves an orphan for the provider to reject.
        """
        return {
            "tool_role": tool_role,
            "tool_ids": [
                tc.get("id")
                for tc in assistant_message.tool_calls
                if isinstance(tc, dict) and tc.get("id")
            ],
        }

    def format_tool_results(
        self, function_call_results: List[Message], messages: List[Message], provider_metadata: dict,
    ) -> None:
        """Append tool results to messages in provider-appropriate format.

        Default (OpenAI): extend messages directly (tool results already have role="tool").
        Anthropic overrides to wrap in role="user" with tool_result content blocks.

        Pads any id from ``tool_ids`` that produced no result, so an interrupted
        round still answers every tool call it issued. The Runner relies on this:
        it calls this method from a ``finally`` to keep "tool_use is in the
        array" and "its results are in the array" one atomic unit. Leaving the
        padding to the per-request ``sanitize_messages`` instead would make that
        guarantee depend on a later, separate pass.

        Order: results, pads, then the messages a tool asked to follow its
        result (``analyze_image``'s picture, ``ToolCallException`` messages).
        ``function_call_results`` interleaves those after each result; kept
        that way, a parallel round puts a picture between two results.
        """
        messages.extend(m for m in function_call_results if m.role == "tool")

        answered = {m.tool_call_id for m in messages if m.role == "tool" and m.tool_call_id}
        tool_role = provider_metadata.get("tool_role", "tool")
        messages.extend(
            Message(
                role=tool_role,
                tool_call_id=tc_id,
                content="Error: tool call did not return a response (execution may have been interrupted).",
                tool_call_error=True,
            )
            for tc_id in provider_metadata.get("tool_ids") or []
            if tc_id not in answered
        )

        messages.extend(m for m in function_call_results if m.role != "tool")

    # ── Tool execution delegation shims ──────────────────────────────────────
    # Tool execution lives in agentica.runner.tool_executor.ToolExecutor.
    # Lazy import keeps agentica.model.base / agentica.llm decoupled from Runner.

    def _tool_executor(self):
        from agentica.runner.tool_executor import ToolExecutor

        return ToolExecutor(self)

    async def run_function_calls(
            self,
            function_calls: List[FunctionCall],
            function_call_results: List[Message],
            tool_role: str = "tool",
            tool_event_callback: Optional[Callable[
                [str, FunctionCall, Optional[bool], Optional[float], Optional[str]],
                None,
            ]] = None,
    ) -> AsyncIterator[ModelResponse]:
        async for response in self._tool_executor().run_function_calls(
            function_calls=function_calls,
            function_call_results=function_call_results,
            tool_role=tool_role,
            tool_event_callback=tool_event_callback,
        ):
            yield response

    async def _run_function_calls_impl(
            self,
            function_calls: List[FunctionCall],
            function_call_results: List[Message],
            tool_role: str = "tool",
            tool_event_callback: Optional[Callable[
                [str, FunctionCall, Optional[bool], Optional[float], Optional[str]],
                None,
            ]] = None,
    ) -> AsyncIterator[ModelResponse]:
        async for response in self._tool_executor().execute_impl(
            function_calls=function_calls,
            function_call_results=function_call_results,
            tool_role=tool_role,
            tool_event_callback=tool_event_callback,
        ):
            yield response

    def _prepare_function_calls(
            self,
            assistant_message: Message,
            messages: List[Message],
            tool_role: str = "tool",
    ) -> List[FunctionCall]:
        """Resolve tool calls on ``assistant_message``; append refusals inline."""
        return self._tool_executor().prepare_function_calls(
            assistant_message=assistant_message,
            messages=messages,
            tool_role=tool_role,
        )

    async def handle_tool_calls(
            self,
            assistant_message: Message,
            messages: List[Message],
            model_response: ModelResponse,
            tool_role: str = "tool",
    ) -> Optional[ModelResponse]:
        """Handle tool calls in the assistant message (OpenAI-compatible default).

        Providers with a different tool-call protocol (e.g. Claude) should override.
        """
        if not (assistant_message.tool_calls and self.run_tools):
            return None
        return await self._tool_executor().handle_tool_calls(
            assistant_message=assistant_message,
            messages=messages,
            model_response=model_response,
            tool_role=tool_role,
        )

    async def handle_stream_tool_calls(
            self,
            assistant_message: Message,
            messages: List[Message],
            tool_role: str = "tool",
    ) -> AsyncIterator[ModelResponse]:
        """Handle tool calls for response stream (OpenAI-compatible default).

        Providers with a different tool-call protocol (e.g. Claude, Ollama) should override.
        """
        if not (assistant_message.tool_calls and self.run_tools):
            return
        async for response in self._tool_executor().handle_stream_tool_calls(
            assistant_message=assistant_message,
            messages=messages,
            tool_role=tool_role,
        ):
            yield response

    # ── Default usage metrics update (shared across providers) ───────────────

    @staticmethod
    def _extract_token_details(details_obj: Any) -> Optional[Dict[str, Any]]:
        if details_obj is None:
            return None
        if isinstance(details_obj, dict):
            return details_obj
        from pydantic import BaseModel as PydanticBaseModel

        if isinstance(details_obj, PydanticBaseModel):
            return details_obj.model_dump(exclude_none=True)
        return None

    @staticmethod
    def _int_token_detail(details: Dict[str, Any], *keys: str) -> int:
        for key in keys:
            val = details.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
        return 0

    @classmethod
    def _merge_token_details_bucket(cls, bucket: Dict[str, Any], incoming: Dict[str, Any]) -> None:
        for k, v in incoming.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                prev = bucket.get(k, 0)
                bucket[k] = (prev if isinstance(prev, (int, float)) and not isinstance(prev, bool) else 0) + v
            elif isinstance(v, dict):
                sub = bucket.get(k)
                if not isinstance(sub, dict):
                    sub = {}
                    bucket[k] = sub
                cls._merge_token_details_bucket(sub, v)

    def _record_usage_entry(self, assistant_message: Message, metrics: Metrics) -> None:
        """Commit populated ``metrics`` onto ``assistant_message``, ``self.metrics``, ``self.usage``, and cost tracker."""
        for metric_field in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens"):
            val = getattr(metrics, metric_field, 0)
            if val:
                assistant_message.metrics[metric_field] = val
                self.metrics[metric_field] = self.metrics.get(metric_field, 0) + val

        entry = RequestUsage(
            model_id=self.id or "",
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
            total_tokens=metrics.total_tokens,
            response_time=metrics.response_timer.elapsed,
        )
        if metrics.prompt_tokens_details is not None:
            assistant_message.metrics["prompt_tokens_details"] = metrics.prompt_tokens_details
            entry.input_tokens_details = TokenDetails(
                cached_tokens=self._int_token_detail(metrics.prompt_tokens_details, "cached_tokens"),
                cache_read_tokens=self._int_token_detail(
                    metrics.prompt_tokens_details, "cache_read_tokens", "cached_tokens",
                ),
                cache_creation_tokens=self._int_token_detail(
                    metrics.prompt_tokens_details, "cache_creation_tokens", "cache_write_tokens",
                ),
            )
            bucket = self.metrics.setdefault("prompt_tokens_details", {})
            self._merge_token_details_bucket(bucket, metrics.prompt_tokens_details)
        if metrics.input_tokens:
            record_context_tokens(assistant_message, metrics.input_tokens, metrics.prompt_tokens_details)

        if metrics.completion_tokens_details is not None:
            assistant_message.metrics["completion_tokens_details"] = metrics.completion_tokens_details
            entry.output_tokens_details = TokenDetails(
                reasoning_tokens=self._int_token_detail(metrics.completion_tokens_details, "reasoning_tokens"),
            )
            bucket = self.metrics.setdefault("completion_tokens_details", {})
            self._merge_token_details_bucket(bucket, metrics.completion_tokens_details)

        self.usage.add(entry)
        if self._cost_tracker is not None:
            prompt_details_dict = metrics.prompt_tokens_details
            fresh_input, cache_read, cache_write = split_prompt_usage(
                metrics.input_tokens,
                prompt_details_dict if isinstance(prompt_details_dict, dict) else None,
            )
            self._cost_tracker.record(
                model_id=self.id,
                input_tokens=fresh_input,
                output_tokens=metrics.output_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )

    def update_usage_metrics(
            self, assistant_message: Message, metrics: Metrics, response_usage: Optional[Any]
    ) -> None:
        """Update usage metrics from a non-streaming response.

        Default implementation handles OpenAI-style CompletionUsage.
        Providers with different usage formats (Anthropic, Ollama) override this.
        """
        assistant_message.metrics["time"] = metrics.response_timer.elapsed
        self.metrics.setdefault("response_times", []).append(metrics.response_timer.elapsed)
        if response_usage:
            # Two paths: Ollama returns dict, OpenAI returns CompletionUsage object
            if isinstance(response_usage, dict):
                prompt_tokens = response_usage.get("prompt_eval_count", 0)
                completion_tokens = response_usage.get("eval_count", 0)
                total_tokens = prompt_tokens + completion_tokens
            else:
                prompt_tokens = response_usage.prompt_tokens or 0
                completion_tokens = response_usage.completion_tokens or 0
                total_tokens = response_usage.total_tokens or (prompt_tokens + completion_tokens)

            if prompt_tokens:
                metrics.input_tokens = prompt_tokens
                metrics.prompt_tokens = prompt_tokens
            if completion_tokens:
                metrics.output_tokens = completion_tokens
                metrics.completion_tokens = completion_tokens
            if total_tokens:
                metrics.total_tokens = total_tokens

            if not isinstance(response_usage, dict):
                metrics.prompt_tokens_details = self._extract_token_details(
                    response_usage.prompt_tokens_details
                )
                metrics.completion_tokens_details = self._extract_token_details(
                    response_usage.completion_tokens_details
                )
            self._record_usage_entry(assistant_message, metrics)

    def update_stream_metrics(self, assistant_message: Message, metrics: Metrics) -> None:
        """Update usage metrics from a streaming response.

        Shared across all providers that use streaming.
        """
        assistant_message.metrics["time"] = metrics.response_timer.elapsed
        self.metrics.setdefault("response_times", []).append(metrics.response_timer.elapsed)

        if metrics.time_to_first_token is not None:
            assistant_message.metrics["time_to_first_token"] = metrics.time_to_first_token
            self.metrics.setdefault("time_to_first_token", []).append(metrics.time_to_first_token)

        self._record_usage_entry(assistant_message, metrics)

    def _image_block(self, raw: bytes, mime_type: str) -> Dict[str, Any]:
        encoded = base64.b64encode(raw).decode("utf-8")
        return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}


    def _process_string_image(self, image: str) -> Dict[str, Any]:
        """Process string-based image (base64, URL, or file path)."""
        if image.startswith("data:image") and "," in image:
            header, payload = image.split(",", 1)
            mime_type = header[5:].split(";", 1)[0] or "image/jpeg"
            raw, mime_type = _prepare_image_bytes(base64.b64decode(payload), mime_type)
            return self._image_block(raw, mime_type)

        if image.startswith(("http://", "https://")):
            return {"type": "image_url", "image_url": {"url": image}}

        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {image}")

        mime_type = mimetypes.guess_type(image)[0] or "image/jpeg"
        with open(path, "rb") as image_file:
            raw = image_file.read()
        raw, mime_type = _prepare_image_bytes(raw, mime_type, source=image)
        return self._image_block(raw, mime_type)

    def _process_pil_image(self, image: PILImage) -> Dict[str, Any]:
        """Process PIL Image data."""
        if max(image.size) > VISION_MAX_IMAGE_EDGE:
            raw, mime_type = _cap_and_encode(image)
        else:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            raw, mime_type = buf.getvalue(), "image/png"
        return self._image_block(raw, mime_type)

    def _process_bytes_image(self, image: bytes) -> Dict[str, Any]:
        """Process bytes image data."""
        raw, mime_type = _prepare_image_bytes(image, "image/jpeg")
        return self._image_block(raw, mime_type)

    def process_image(self, image: Any) -> Optional[Dict[str, Any]]:
        """Process an image based on the format."""
        if isinstance(image, dict):
            url = image.get("url")
            if isinstance(url, str) and url.startswith("data:image"):
                processed = self._process_string_image(url)
                payload = dict(image)
                payload["url"] = processed["image_url"]["url"]
                return {"type": "image_url", "image_url": payload}
            return {"type": "image_url", "image_url": image}

        if isinstance(image, str):
            return self._process_string_image(image)

        if isinstance(image, bytes):
            return self._process_bytes_image(image)

        if isinstance(image, PILImage):
            return self._process_pil_image(image)

        logger.warning(f"Unsupported image type: {type(image)}")
        return None

    def add_images_to_message(self, message: Message, images: Optional[Sequence[Any]] = None) -> Message:
        """
        Add images to a message for the model. By default, we use the OpenAI image format but other Models
        can override this method to use a different image format.
        Args:
            message: The message for the Model
            images: Sequence of images in various formats:
                - str: base64 encoded image, URL, or file path
                - Dict: pre-formatted image data
                - bytes: raw image data

        Returns:
            A copy of the message whose content carries the images in the format
            expected by the model. The input message is not modified: it lives in
            the conversation history, and writing the pixels into its content
            would resend them on every later request.
        """
        # If no images are provided, return the message as is
        if images is None or len(images) == 0:
            return message

        self.validate_image_input()

        # Ignore non-string message content
        # because we assume that the images/audio are already added to the message
        if not isinstance(message.content, str):
            return message

        # Create a default message content with text
        message_content_with_image: List[Dict[str, Any]] = [{"type": "text", "text": message.content}]

        # Add images to the message content
        for image in images:
            image_data = self.process_image(image)
            if image_data:
                message_content_with_image.append(image_data)

        return message.model_copy(update={"content": message_content_with_image})

    def add_audio_to_message(self, message: Message, audio: Optional[Any] = None) -> Message:
        """
        Add audio to a message for the model. By default, we use the OpenAI audio format but other Models
        can override this method to use a different audio format.
        Args:
            message: The message for the Model
            audio: Pre-formatted audio data like {
                        "data": encoded_string,
                        "format": "wav"
                    }

        Returns:
            A copy of the message with the audio in the format expected by the
            model; the input message is not modified (see add_images_to_message).
        """
        if audio is None:
            return message

        # If `id` is in the audio, this means the audio is already processed
        # This is used in multi-turn conversations
        if "id" in audio:
            return message.model_copy(update={"content": "", "audio": {"id": audio["id"]}})
        # If `data` is in the audio, this means the audio is raw data
        # And an input audio
        if "data" in audio:
            return message.model_copy(
                update={
                    "content": [
                        {"type": "text", "text": message.content},
                        {"type": "input_audio", "input_audio": audio},
                    ]
                }
            )
        return message

    def get_system_message_for_model(self) -> Optional[str]:
        return self.system_prompt

    def get_instructions_for_model(self) -> Optional[List[str]]:
        return self.instructions

    def clear(self) -> None:
        """Clears the Model's state."""
        self.metrics = {}
        self.usage = Usage()
        self.functions = None
        self.function_call_stack = None
        self._failed_call_counts = None
        state = self.current_run_state()
        if state is not None:
            state.function_call_stack = []
            state.failed_call_counts = {}
            state.tool_choice = None
        self.session_id = None
        self.last_finish_reason = None
