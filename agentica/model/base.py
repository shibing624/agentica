# -*- encoding: utf-8 -*-
"""
@author: orange-crow, XuMing(xuming624@qq.com)
@description:
part of the code is from phidata
"""
import asyncio
import collections.abc
import copy
import contextvars
import inspect
import io
import json
import base64
import mimetypes
import os
import re
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from types import GeneratorType
from typing import List, Iterator, AsyncIterator, Optional, Dict, Any, Callable, Tuple, Union, Sequence

from PIL import Image
from PIL.Image import Image as PILImage

from agentica.run.response import AgentCancelledError
from agentica.utils.log import logger
from agentica.model.media import is_multimodal_tool_result, multimodal_text_summary
from agentica.model.message import Message
from agentica.model.metrics import Metrics
from agentica.model.response import ModelResponse, ModelResponseEvent
from agentica.model.usage import (
    Usage,
    RequestUsage,
    TokenDetails,
    record_context_tokens,
    split_prompt_usage,
)
from agentica.security.redact import (
    redact_sensitive_text,
    redact_streamed_text_enabled,
    redact_tool_outputs_enabled,
)
from agentica.tools.base import (
    ModelTool, Tool, Function, FunctionCall, ToolCallException, get_function_call_for_tool_call, unknown_tool_error,
)
from agentica.tools.helpers import ToolDisplayOutput
from agentica.utils.timer import Timer
from agentica.model.cost import CostTracker, get_model_context_window, get_model_supports_images
from agentica.agent.hooks import RunHooks, _CompositeRunHooks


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


_STREAM_REDACTION_MAX_BUFFER_CHARS = 4096
_STREAM_REDACTION_TAIL_CHARS = 512
_STREAM_PRIVATE_KEY_BEGIN_RE = re.compile(r"-----BEGIN[A-Z ]*PRIVATE KEY-----")
_STREAM_PRIVATE_KEY_END_RE = re.compile(r"-----END[A-Z ]*PRIVATE KEY-----")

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


async def _emit_run_hook(
    agent: Any,
    method_name: str,
    awaitable: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Dispatch a tool-lifecycle hook on behalf of the Model layer.

    Single source of truth lives elsewhere:
    - ``_CompositeRunHooks`` owns fan-out + observer-driven leaf recording.
    - Non-composite single hooks route directly through ``HookRecorder.run``
      so the audit trail is uniform regardless of hook composition.

    The ``metadata`` payload (tool_name / tool_call_id / is_error / elapsed)
    is the audit value for tool events even when the hook itself returns
    None, so it is always recorded.

    Caller MUST gate on ``agent._run_hooks is not None`` before invoking.
    """
    hooks = agent._run_hooks
    if isinstance(hooks, _CompositeRunHooks):
        # Composite fans out to every leaf and applies its observer (the
        # agent's HookRecorder.run) per leaf with metadata.
        return await awaitable
    # Single hook path: record once via the recorder.
    return await agent._hook_recorder.run(
        hooks, "run", method_name, awaitable,
        base_class=RunHooks, metadata=metadata,
    )


def _redact_unterminated_private_key_block(text: str) -> str:
    """Force-redact any unterminated PEM private-key block, plus full secret
    redaction on the surrounding text.

    This is the *unconditional* safety floor — it runs regardless of the
    ``AGENTICA_REDACT_TOOL_OUTPUTS`` toggle so a leaking private key can
    never reach the LLM context, even when the user has disabled general
    redaction to preserve byte-exact tool round-trips.
    """
    key_begin = _STREAM_PRIVATE_KEY_BEGIN_RE.search(text)
    if key_begin and not _STREAM_PRIVATE_KEY_END_RE.search(text, key_begin.end()):
        prefix = redact_sensitive_text(text[:key_begin.start()]) or ""
        return prefix + "***REDACTED_PRIVATE_KEY***"
    return redact_sensitive_text(text) or ""


def _maybe_redact_tool_output(text: str) -> str:
    """Apply the safety floor unconditionally; full redaction only when enabled.

    Without the toggle, we still scan for and mask unterminated private-key
    blocks (a hard floor — those are never legitimate), but ordinary text
    flows through verbatim so ``read_file`` -> ``apply_patch`` round-trips
    keep working.
    """
    key_begin = _STREAM_PRIVATE_KEY_BEGIN_RE.search(text)
    if key_begin and not _STREAM_PRIVATE_KEY_END_RE.search(text, key_begin.end()):
        prefix_text = text[:key_begin.start()]
        if redact_tool_outputs_enabled():
            prefix_text = redact_sensitive_text(prefix_text) or ""
        return prefix_text + "***REDACTED_PRIVATE_KEY***"
    if redact_tool_outputs_enabled():
        return redact_sensitive_text(text) or ""
    return text


def _take_redactable_stream_text(buffer: str, final: bool = False) -> tuple[str, str]:
    """Return text that can be redacted and streamed without splitting secrets."""
    if not buffer:
        return "", ""
    if final:
        return _redact_unterminated_private_key_block(buffer), ""

    key_begin = _STREAM_PRIVATE_KEY_BEGIN_RE.search(buffer)
    if key_begin and not _STREAM_PRIVATE_KEY_END_RE.search(buffer, key_begin.end()):
        prefix = buffer[:key_begin.start()]
        if prefix:
            return redact_sensitive_text(prefix) or "", buffer[key_begin.start():]
        return "", buffer

    newline_idx = max(buffer.rfind("\n"), buffer.rfind("\r"))
    if newline_idx >= 0:
        split_at = newline_idx + 1
        return redact_sensitive_text(buffer[:split_at]) or "", buffer[split_at:]

    if len(buffer) <= _STREAM_REDACTION_MAX_BUFFER_CHARS:
        return "", buffer

    split_limit = max(0, len(buffer) - _STREAM_REDACTION_TAIL_CHARS)
    split_at = -1
    for idx in range(split_limit - 1, -1, -1):
        if buffer[idx].isspace():
            split_at = idx + 1
            break
    if split_at <= 0:
        split_at = split_limit
    return redact_sensitive_text(buffer[:split_at]) or "", buffer[split_at:]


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

    def set_output_cap(self, max_output_tokens: int) -> None:
        """Set the output-token cap the next request carries.

        Providers whose cap agentica does not set keep this no-op default.
        """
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

    @staticmethod
    def _spill_session_id(agent: Optional[Any]) -> str:
        """Directory a spilled tool result belongs to.

        Keyed by session, never by run: a run id is a fresh uuid per turn, so
        it scatters one conversation's spills across as many directories as it
        had turns and leaves nothing that can be found again or cleaned up.
        """
        return (agent.session_id if agent is not None else None) or "default"

    @staticmethod
    def _spill_user_id(agent: Optional[Any]) -> Optional[str]:
        """Tenant partition for spilled results, so two agents sharing a cwd
        cannot read each other's output. None falls back to "default"."""
        if agent is None or agent.workspace is None:
            return None
        return agent.workspace.user_id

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
        token = None
        if self.current_run_state() is None:
            token = self.begin_run_state(tool_choice=self.tool_choice)
        try:
            async for response in self._run_function_calls_impl(
                    function_calls=function_calls,
                    function_call_results=function_call_results,
                    tool_role=tool_role,
                    tool_event_callback=tool_event_callback,
            ):
                yield response
        finally:
            if token is not None:
                state = self._get_model_run_state()
                self.function_call_stack = list(state.function_call_stack)
                self._failed_call_counts = dict(state.failed_call_counts)
                self.tool_choice = state.tool_choice
                self.reset_run_state(token)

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
        """Execute tool calls with concurrency-split execution.

        Strategy (mirrors CC's StreamingToolExecutor):
        - the batch runs in the order the model issued it;
        - consecutive concurrency-safe calls form a segment that runs in
          parallel (``asyncio.gather``); every other call runs alone, after
          everything before it has finished and before anything after it starts.
        - A *bash/execute* error aborts the remaining unsafe calls after it,
          whichever segment the failure happened in.

        Safety is asked of the *call* (``FunctionCall.is_concurrency_safe``),
        not the function: ``execute`` issues both independent and dependent
        work, so it declares safety per call instead of once at registration.

        Phase 1: Emit tool_call_started events (in order)
        Phase 2: Execute segments in order
        Phase 3: Process results in original order
        """
        function_call_stack = self._get_function_call_stack()
        failed_call_counts = self._get_failed_call_counts()

        # Phase 1: Emit started events for all function calls
        _agent = self._agent_ref() if self._agent_ref is not None else None
        for function_call in function_calls:

            # --- Lifecycle: tool start ---
            if _agent is not None and hasattr(_agent, '_run_hooks') and _agent._run_hooks is not None:
                await _emit_run_hook(
                    _agent,
                    "on_tool_start",
                    _agent._run_hooks.on_tool_start(
                        agent=_agent,
                        tool_name=function_call.function.name,
                        tool_call_id=function_call.call_id or "",
                        tool_args=function_call.arguments,
                    ),
                    metadata={
                        "tool_name": function_call.function.name,
                        "tool_call_id": function_call.call_id or "",
                    },
                )

            yield ModelResponse(
                content=function_call.get_call_str(),
                tool_call={
                    "role": tool_role,
                    "tool_call_id": function_call.call_id,
                    "tool_name": function_call.function.name,
                    "tool_args": function_call.arguments,
                },
                event=ModelResponseEvent.tool_call_started.value,
            )

        # Phase 2: Concurrency-split execution
        # -----------------------------------------------------------------
        # Split into safe (read-only, parallel-ok) vs unsafe (write/shell, serial).
        # Maintains original ordering so Phase 3 can index by position.
        # -----------------------------------------------------------------
        _SHELL_TOOL_NAMES = {"execute", "bash", "shell", "run_command"}
        timers = [Timer() for _ in function_calls]
        exceptions: List[Optional[BaseException]] = [None] * len(function_calls)
        results: List[bool] = [False] * len(function_calls)
        started_indices: set[int] = set()

        safe_indices   = [i for i, fc in enumerate(function_calls) if fc.is_concurrency_safe()]
        unsafe_indices = [i for i, fc in enumerate(function_calls) if not fc.is_concurrency_safe()]

        if safe_indices or unsafe_indices:
            logger.debug(
                f"[tool-exec] batch: {len(function_calls)} call(s), "
                f"safe={len(safe_indices)} (parallel), "
                f"unsafe={len(unsafe_indices)} (serial)"
            )

        # Default timeout for tool execution (seconds)
        _DEFAULT_TOOL_TIMEOUT = 120

        # Guardrail facade (lazy import, runs once per call)
        if _agent is not None and (_agent.tool_input_guardrails or _agent.tool_output_guardrails):
            from agentica.guardrails.tool import check_input_guardrails, check_output_guardrails
            _has_guardrails = True
        else:
            _has_guardrails = False

        from agentica.agent.approvals import DENIED_TOOL_RESULT, approved_by_user, approved_file_write

        def _notify_tool_event(event: str, idx: int) -> None:
            if tool_event_callback is None:
                return
            fc = function_calls[idx]
            if event == "started":
                tool_event_callback(event, fc, None, None, None)
                return
            ok = results[idx]
            error: Optional[str] = None
            if ok and isinstance(fc.result, str) and fc.result.lstrip().startswith("Error:"):
                ok = False
                error = fc.result
            elif not ok:
                failure = exceptions[idx] or fc.error or fc.result
                if failure is not None:
                    error = str(failure)
            tool_event_callback(event, fc, ok, timers[idx].elapsed, error)

        async def _call_execute(idx: int, fc: FunctionCall):
            started_indices.add(idx)
            _notify_tool_event("started", idx)
            token = approved_by_user.set(fc.skip_hard_safety)
            file_token = approved_file_write.set(fc.file_write_approval)
            try:
                if fc.function.manages_own_timeout:
                    return await fc.execute()
                _timeout = fc.function.timeout or _DEFAULT_TOOL_TIMEOUT
                return await asyncio.wait_for(fc.execute(), timeout=_timeout)
            finally:
                approved_file_write.reset(file_token)
                approved_by_user.reset(token)

        def _cancelled_before_start(fc: FunctionCall) -> bool:
            """The user cancelled before this call got to start.

            ``interrupt_behavior`` decides what that means: "cancel" tools are
            skipped, "block" tools (which cannot be torn down cleanly once
            running) are still allowed to run. Both branches ask, so a batch of
            reads and a batch of subagents are not treated differently.
            """
            return (
                _agent is not None
                and _agent._cancelled
                and fc.function.interrupt_behavior == "cancel"
            )

        def _mark_cancelled(idx: int) -> None:
            exceptions[idx] = RuntimeError("Tool cancelled by user")
            results[idx] = False
            timers[idx].start()
            timers[idx].stop()

        async def _denied_by_user(idx: int, fc: FunctionCall) -> bool:
            """Park for approval. True means skip execute (deny template applied).

            Must run outside ``timers.start()`` and ``asyncio.wait_for`` so a
            human waiting on a card cannot become a 120s TimeoutError. Deny
            copies the guardrail template: result+error, ``exceptions[idx]``
            stays None, no raise, no sibling abort.
            """
            approve_fn = _agent.approve if _agent is not None else None
            if approve_fn is None:
                return False
            try:
                decision = await approve_fn(fc)
            except Exception:
                decision = "deny"
            if decision not in ("allow", "allow_prefix", "deny", "deny_prefix"):
                decision = "deny"
            session_log = _agent._session_log if _agent is not None else None
            if session_log is not None and (fc.approval_waited or fc.approval_trace):
                payload: Dict[str, Any] = {
                    "tool_call_id": fc.call_id or "",
                    "decision": decision,
                    "tool": fc.function.name,
                }
                if fc.approval_trace:
                    payload.update(
                        {k: v for k, v in fc.approval_trace.items() if v is not None}
                    )
                    payload["decision"] = decision
                session_log.append_event("approval_decision", **payload)
            if decision in ("allow", "allow_prefix"):
                fc.skip_hard_safety = True
                return False
            fc.result = fc.denied_result or DENIED_TOOL_RESULT
            fc.error = fc.result
            results[idx] = False
            exceptions[idx] = None
            return True

        # Phase 2a: run safe tools in parallel
        async def _execute_safe(idx: int, fc: FunctionCall) -> None:
            # Parallel tools all start at once, so this is their only chance to
            # notice a cancel: without it, Ctrl+C still launches every read and
            # every subagent in the batch.
            if _cancelled_before_start(fc):
                _mark_cancelled(idx)
                return
            if await _denied_by_user(idx, fc):
                return
            # Input guardrail check
            if _has_guardrails:
                _fc_args = json.dumps(fc.arguments) if fc.arguments else None
                reject_msg = await check_input_guardrails(
                    _agent, fc.function.name, _fc_args, fc.call_id,
                )
                if reject_msg is not None:
                    fc.result = reject_msg
                    fc.error = reject_msg
                    results[idx] = False
                    timers[idx].start()
                    timers[idx].stop()
                    return
            timers[idx].start()
            try:
                results[idx] = await _call_execute(idx, fc)
                # Output guardrail check
                if _has_guardrails:
                    _fc_args = json.dumps(fc.arguments) if fc.arguments else None
                    reject_msg = await check_output_guardrails(
                        _agent, fc.function.name, _fc_args, fc.call_id, fc.result,
                    )
                    if reject_msg is not None:
                        fc.result = reject_msg
                        fc.error = reject_msg
                        results[idx] = False
            except asyncio.TimeoutError:
                _timeout = fc.function.timeout or _DEFAULT_TOOL_TIMEOUT
                exceptions[idx] = TimeoutError(
                    f"Tool '{fc.function.name}' timed out after {_timeout}s"
                )
                results[idx] = False
            except ToolCallException as tce:
                exceptions[idx] = tce
                results[idx] = False
            except AgentCancelledError as exc:
                exceptions[idx] = exc
                # Hard cancellation must propagate (don't treat as tool failure).
                raise
            except Exception as exc:
                exceptions[idx] = exc
                results[idx] = False
            finally:
                timers[idx].stop()
                if idx in started_indices:
                    _notify_tool_event("completed", idx)

        # Phase 2 runs the batch in the order the model issued it, as
        # segments: each maximal run of consecutive safe calls is gathered,
        # each unsafe call runs alone. Running every safe call before every
        # unsafe one (the previous split) let ``[apply_patch A, read_file A]``
        # read A before the patch.
        #
        # A failed shell call cancels the unsafe calls after it in the batch,
        # whichever segment the failure happened in.
        bash_errored = False

        async def _run_safe_segment(seg: List[int]) -> None:
            nonlocal bash_errored
            gather_results = await asyncio.gather(
                *[_execute_safe(i, function_calls[i]) for i in seg],
                return_exceptions=True,
            )
            # Re-raise CancelledError / AgentCancelledError immediately so
            # user-initiated cancel propagates out of the runner instead of
            # being captured as a tool failure result.
            for r in gather_results:
                if isinstance(r, (asyncio.CancelledError, AgentCancelledError)):
                    raise r
            for gi, idx in enumerate(seg):
                if isinstance(gather_results[gi], BaseException) and exceptions[idx] is None:
                    exceptions[idx] = gather_results[gi]
                    results[idx] = False
            if any(
                function_calls[i].function.name in _SHELL_TOOL_NAMES and exceptions[i] is not None
                for i in seg
            ):
                bash_errored = True

        async def _run_unsafe(idx: int) -> None:
            nonlocal bash_errored
            fc = function_calls[idx]
            if bash_errored:
                # Sibling-error cancellation (mirrors CC's siblingAbortController)
                exceptions[idx] = RuntimeError(
                    f"Cancelled: sibling bash/execute tool errored"
                )
                results[idx] = False
                timers[idx].start()
                timers[idx].stop()
                return
            # Cancellation check before each unsafe tool.
            if _cancelled_before_start(fc):
                _mark_cancelled(idx)
                return
            if await _denied_by_user(idx, fc):
                return
            # Input guardrail check (before execution)
            if _has_guardrails:
                _fc_args = json.dumps(fc.arguments) if fc.arguments else None
                reject_msg = await check_input_guardrails(
                    _agent, fc.function.name, _fc_args, fc.call_id,
                )
                if reject_msg is not None:
                    fc.result = reject_msg
                    fc.error = reject_msg
                    results[idx] = False
                    timers[idx].start()
                    timers[idx].stop()
                    return
            timers[idx].start()
            try:
                results[idx] = await _call_execute(idx, fc)
                # Output guardrail check (after execution)
                if _has_guardrails:
                    _fc_args = json.dumps(fc.arguments) if fc.arguments else None
                    reject_msg = await check_output_guardrails(
                        _agent, fc.function.name, _fc_args, fc.call_id, fc.result,
                    )
                    if reject_msg is not None:
                        fc.result = reject_msg
                        fc.error = reject_msg
                        results[idx] = False
            except asyncio.TimeoutError:
                exceptions[idx] = TimeoutError(
                    f"Tool '{fc.function.name}' timed out after {fc.function.timeout or _DEFAULT_TOOL_TIMEOUT}s"
                )
                results[idx] = False
                if fc.function.name in _SHELL_TOOL_NAMES:
                    bash_errored = True
            except ToolCallException as tce:
                exceptions[idx] = tce
                results[idx] = False
                if fc.function.name in _SHELL_TOOL_NAMES:
                    bash_errored = True
            except AgentCancelledError as exc:
                exceptions[idx] = exc
                raise
            except Exception as exc:
                exceptions[idx] = exc
                results[idx] = False
                if fc.function.name in _SHELL_TOOL_NAMES:
                    bash_errored = True
            finally:
                timers[idx].stop()
                if idx in started_indices:
                    _notify_tool_event("completed", idx)

        safe_set = set(safe_indices)
        segment: List[int] = []
        for idx in range(len(function_calls)):
            if idx in safe_set:
                segment.append(idx)
                continue
            if segment:
                await _run_safe_segment(segment)
                segment = []
            await _run_unsafe(idx)
        if segment:
            await _run_safe_segment(segment)

        # Phase 3: Process results in original order
        for i, function_call in enumerate(function_calls):
            function_call_success = results[i] if not isinstance(results[i], Exception) else False
            stop_execution_after_tool_call = False
            additional_messages_from_function_call = []

            # Handle exceptions captured during execution
            exc = exceptions[i]
            if exc is not None:
                if isinstance(exc, ToolCallException):
                    tce = exc
                    if tce.user_message is not None:
                        if isinstance(tce.user_message, str):
                            additional_messages_from_function_call.append(Message(role="user", content=tce.user_message))
                        else:
                            additional_messages_from_function_call.append(tce.user_message)
                    if tce.agent_message is not None:
                        if isinstance(tce.agent_message, str):
                            additional_messages_from_function_call.append(
                                Message(role="assistant", content=tce.agent_message)
                            )
                        else:
                            additional_messages_from_function_call.append(tce.agent_message)
                    if tce.messages is not None and len(tce.messages) > 0:
                        for m in tce.messages:
                            if isinstance(m, Message):
                                additional_messages_from_function_call.append(m)
                            elif isinstance(m, dict):
                                try:
                                    additional_messages_from_function_call.append(Message(**m))
                                except Exception as e:
                                    logger.warning(f"Failed to convert dict to Message: {e}")
                    if tce.stop_execution:
                        stop_execution_after_tool_call = True
                        if len(additional_messages_from_function_call) > 0:
                            for m in additional_messages_from_function_call:
                                m.stop_after_tool_call = True
                else:
                    # Generic exception — treat as tool failure
                    function_call.error = str(exc)
                    logger.warning(f"Tool {function_call.function.name} failed: {exc}")

            tool_display_meta = (
                function_call.result.display_meta
                if isinstance(function_call.result, ToolDisplayOutput)
                else None
            )
            function_call_output: Optional[Union[List[Any], str]] = ""
            if isinstance(function_call.result, (GeneratorType, collections.abc.Iterator)):
                # Stream redaction is an opt-in safety net (default OFF) because
                # it rewrites byte-exact text the LLM later has to match with
                # apply_patch. When disabled we pass each generator chunk straight
                # through; the unterminated-private-key floor still applies
                # below to the assembled result.
                stream_redact = redact_streamed_text_enabled()
                stream_redaction_buffer = ""
                for item in function_call.result:
                    item_text = str(item)
                    function_call_output += item_text
                    if function_call.function.show_result:
                        if stream_redact:
                            stream_redaction_buffer += item_text
                            redacted_chunk, stream_redaction_buffer = _take_redactable_stream_text(
                                stream_redaction_buffer
                            )
                            if redacted_chunk:
                                yield ModelResponse(content=redacted_chunk)
                        else:
                            yield ModelResponse(content=item_text)
                if (
                    function_call.function.show_result
                    and stream_redact
                    and stream_redaction_buffer
                ):
                    redacted_chunk, stream_redaction_buffer = _take_redactable_stream_text(
                        stream_redaction_buffer,
                        final=True,
                    )
                    if redacted_chunk:
                        yield ModelResponse(content=redacted_chunk)
            else:
                function_call_output = function_call.result
                # Ensure output is always str for tool Message.content — some
                # providers reject list-type tool results (M-02 fix).
                # A tool that needs the model to SEE something returns the
                # multimodal envelope instead: its text goes in the tool result
                # (below) and its images ride a follow-up user message, which is
                # the one shape every vision API accepts. Measured: attaching the
                # image to ``role="tool"`` was rejected outright by one gateway
                # and silently hallucinated over by another, while the follow-up
                # user message worked on all three.
                if is_multimodal_tool_result(function_call_output):
                    envelope: Dict[str, Any] = function_call_output  # type: ignore[assignment]
                    if self.supports_images:
                        media_message = Message(
                            role="user",
                            content=envelope.get("text") or "",
                            images=envelope.get("images") or [],
                        )
                        # Marks it as media riding with this round's results, so
                        # a provider that pairs id-less messages to tool_use ids
                        # does not swallow it as a lost tool result.
                        media_message._tool_media = True
                        # Not a turn the person started and not part of the
                        # conversation: compaction must not read it as the
                        # turn's question, and the log must not keep it.
                        media_message._injected = True
                        media_message._runtime_notice = True
                        additional_messages_from_function_call.append(media_message)
                    function_call_output = multimodal_text_summary(envelope)
                elif function_call_output is not None and not isinstance(function_call_output, str):
                    function_call_output = str(function_call_output)

            if isinstance(function_call_output, str):
                # Always run the safety floor (private-key block detection).
                # Full secret redaction only fires when explicitly enabled.
                function_call_output = _maybe_redact_tool_output(function_call_output)
            if function_call.function.show_result and not isinstance(function_call.result, (GeneratorType, collections.abc.Iterator)):
                yield ModelResponse(content=function_call_output)

            # Soft-error detection: builtin tools return error as prefixed
            # strings ("Error: File not found", "Error: Directory not found", ...)
            # rather than raising. Without this, ExperienceCaptureHooks and the
            # death-spiral detector treat them as successes, and the whole
            # self-evolution pipeline goes blind to "tool ran but failed".
            # We flip the error flag but keep the original output as content so
            # the LLM still sees the error message verbatim.
            soft_error = (
                function_call_success
                and (tool_display_meta is None or "exit_code" not in tool_display_meta)
                and isinstance(function_call_output, str)
                and function_call_output.lstrip().startswith("Error:")
            )
            if soft_error:
                function_call_success = False

            # Track repeated failures and append a notice (not blocking).
            # SECURITY: tool error strings are written back into the LLM context
            # in the next turn. They may carry traceback fragments containing
            # API keys, Authorization headers, env-style assignments, JWTs, or
            # URL tokens (e.g. when a tool wraps an HTTPS client and re-raises
            # the URL on failure). We sanitize the error branch before it ever
            # touches Message.content. Successful outputs are NOT sanitized to
            # preserve structured payloads verbatim.
            if function_call_success or soft_error:
                _result_content = function_call_output
            else:
                _raw_err = function_call.error
                _result_content = (
                    redact_sensitive_text(_raw_err) if isinstance(_raw_err, str) else _raw_err
                )
            if not function_call_success:
                _call_key = f"{function_call.function.name}:{json.dumps(function_call.arguments, sort_keys=True, default=str)}"
                failed_call_counts[_call_key] = failed_call_counts.get(_call_key, 0) + 1
                _n = failed_call_counts[_call_key]
                if _n >= 2 and isinstance(_result_content, str):
                    _result_content += (
                        f"\n\n[Notice: This exact call has failed {_n} times "
                        f"this run with the same error. Consider a different approach.]"
                    )

            # --- Layer 0: per-result size bound ---
            # Spills to ~/.agentica/projects/<user>/<project-hash>/<session-id>/tool-results/
            # when this session can read the file back, otherwise truncates.
            # Runs on the final content — success, soft error, and raised
            # error alike: a failed command's 80k traceback can blow the
            # context just as well as a successful one. Siting it after the
            # error branch also means the spill copy holds the redacted text,
            # and after soft-error detection so a huge "Error: ..." output
            # still gets flagged (a pre-persist swap used to hide the prefix).
            if (
                isinstance(_result_content, str)
                and function_call.function.max_result_size_chars is not None
            ):
                try:
                    from agentica.compression.tool_result_storage import (
                        can_recover_spill, maybe_persist_result,
                    )
                    _agent = self._agent_ref() if self._agent_ref else None
                    _result_content = maybe_persist_result(
                        tool_name=function_call.function.name,
                        tool_use_id=function_call.call_id or f"call_{i}",
                        content=_result_content,
                        session_id=self._spill_session_id(_agent),
                        max_result_size_chars=function_call.function.max_result_size_chars,
                        user_id=self._spill_user_id(_agent),
                        recoverable=can_recover_spill(self.functions or {}),
                    )
                except Exception as persist_err:
                    logger.debug(f"Tool result persistence skipped: {persist_err}")

            function_call_result = Message(
                role=tool_role,
                content=_result_content,
                tool_call_id=function_call.call_id,
                tool_name=function_call.function.name,
                tool_args=function_call.arguments,
                tool_call_error=not function_call_success,
                stop_after_tool_call=function_call.function.stop_after_tool_call or stop_execution_after_tool_call,
                metrics={"time": timers[i].elapsed},
            )

            completed_tool_call = function_call_result.model_dump(
                include={
                    "content",
                    "tool_call_id",
                    "tool_name",
                    "tool_args",
                    "tool_call_error",
                    "metrics",
                    "created_at",
                }
            )
            if tool_display_meta is not None:
                completed_tool_call["tool_display_meta"] = tool_display_meta
                if "exit_code" in tool_display_meta:
                    completed_tool_call["exit_code"] = tool_display_meta["exit_code"]
            yield ModelResponse(
                content=f"{function_call.get_call_str()} completed in {timers[i].elapsed:.4f}s.",
                tool_call=completed_tool_call,
                event=ModelResponseEvent.tool_call_completed.value,
            )

            # --- Lifecycle: tool end ---
            if _agent is not None and hasattr(_agent, '_run_hooks') and _agent._run_hooks is not None:
                # For soft-errors (builtin tools returning "Error: ..." strings
                # without raising), function_call.error is None but the output
                # carries the human-readable error message. Forward the output
                # so ExperienceCaptureHooks records a non-empty error.
                hook_result = (
                    function_call_output
                    if (function_call_success or soft_error)
                    else function_call.error
                )
                await _emit_run_hook(
                    _agent,
                    "on_tool_end",
                    _agent._run_hooks.on_tool_end(
                        agent=_agent,
                        tool_name=function_call.function.name,
                        tool_call_id=function_call.call_id or "",
                        tool_args=function_call.arguments,
                        result=hook_result,
                        is_error=not function_call_success,
                        elapsed=timers[i].elapsed,
                    ),
                    metadata={
                        "tool_name": function_call.function.name,
                        "tool_call_id": function_call.call_id or "",
                        "is_error": not function_call_success,
                        "tool_elapsed": timers[i].elapsed,
                    },
                )

            if "tool_call_times" not in self.metrics:
                self.metrics["tool_call_times"] = {}
            if function_call.function.name not in self.metrics["tool_call_times"]:
                self.metrics["tool_call_times"][function_call.function.name] = []
            self.metrics["tool_call_times"][function_call.function.name].append(timers[i].elapsed)

            function_call_results.append(function_call_result)
            if len(additional_messages_from_function_call) > 0:
                function_call_results.extend(additional_messages_from_function_call)
            function_call_stack.append(function_call)

        # Check tool_call_limit after processing all results in the current batch.
        # Moving this outside the loop ensures every tool_call_id from the assistant
        # message gets a corresponding tool result message (required by OpenAI API).
        if self.tool_call_limit and len(function_call_stack) >= self.tool_call_limit:
            self.deactivate_function_calls()

        # --- Layer 0: per-batch budget ---
        # Layer 1 never prunes the trailing batch (the model has not seen it
        # yet), so a single wide parallel round has nothing else to bound it.
        try:
            from agentica.compression.manager import compact_token_limit_of, working_context_window
            from agentica.compression.tool_result_storage import (
                can_recover_spill, enforce_tool_batch_budget,
            )
            _agent = self._agent_ref() if self._agent_ref else None
            # Same working window compaction measures pressure against, so a
            # small compact_token_limit shrinks the batch budget with it.
            _cap = compact_token_limit_of(_agent.tool_config) if _agent is not None else None
            enforce_tool_batch_budget(
                function_call_results,
                context_window=working_context_window(self.context_window, _cap),
                model_id=self.id,
                session_id=self._spill_session_id(_agent),
                user_id=self._spill_user_id(_agent),
                recoverable=can_recover_spill(self.functions or {}),
            )
        except Exception as budget_err:
            logger.warning(f"Tool result budget enforcement failed: {budget_err}")

    # ── Default tool call handling (OpenAI-compatible protocol) ──────────────
    # Providers using a different protocol (e.g. Anthropic) override these.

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
        if assistant_message.tool_calls is not None and len(assistant_message.tool_calls) > 0 and self.run_tools:
            if model_response.content is None:
                model_response.content = ""
            function_call_results: List[Message] = []
            function_calls_to_run: List[FunctionCall] = []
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

            async for tool_response in self.run_function_calls(
                    function_calls=function_calls_to_run, function_call_results=function_call_results,
                    tool_role=tool_role
            ):
                pass

            if len(function_call_results) > 0:
                self.format_tool_results(
                    function_call_results,
                    messages,
                    self._tool_round_metadata(assistant_message, tool_role),
                )

            return model_response
        return None

    async def handle_stream_tool_calls(
            self,
            assistant_message: Message,
            messages: List[Message],
            tool_role: str = "tool",
    ) -> AsyncIterator[ModelResponse]:
        """Handle tool calls for response stream (OpenAI-compatible default).

        Providers with a different tool-call protocol (e.g. Claude, Ollama) should override.
        """
        if assistant_message.tool_calls is not None and len(assistant_message.tool_calls) > 0 and self.run_tools:
            function_calls_to_run: List[FunctionCall] = []
            function_call_results: List[Message] = []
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

            async for function_call_response in self.run_function_calls(
                    function_calls=function_calls_to_run, function_call_results=function_call_results,
                    tool_role=tool_role
            ):
                yield function_call_response

            if len(function_call_results) > 0:
                self.format_tool_results(
                    function_call_results,
                    messages,
                    self._tool_round_metadata(assistant_message, tool_role),
                )

    # ── Default usage metrics update (shared across providers) ───────────────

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
                assistant_message.metrics["input_tokens"] = prompt_tokens
                assistant_message.metrics["prompt_tokens"] = prompt_tokens
                self.metrics["input_tokens"] = self.metrics.get("input_tokens", 0) + prompt_tokens
                self.metrics["prompt_tokens"] = self.metrics.get("prompt_tokens", 0) + prompt_tokens
            if completion_tokens:
                metrics.output_tokens = completion_tokens
                metrics.completion_tokens = completion_tokens
                assistant_message.metrics["output_tokens"] = completion_tokens
                assistant_message.metrics["completion_tokens"] = completion_tokens
                self.metrics["output_tokens"] = self.metrics.get("output_tokens", 0) + completion_tokens
                self.metrics["completion_tokens"] = self.metrics.get("completion_tokens", 0) + completion_tokens
            if total_tokens:
                metrics.total_tokens = total_tokens
                assistant_message.metrics["total_tokens"] = total_tokens
                self.metrics["total_tokens"] = self.metrics.get("total_tokens", 0) + total_tokens

            entry = RequestUsage(
                input_tokens=metrics.input_tokens,
                output_tokens=metrics.output_tokens,
                total_tokens=metrics.total_tokens,
                response_time=metrics.response_timer.elapsed,
            )

            # Parse prompt_tokens_details (only on CompletionUsage, not dict)
            if not isinstance(response_usage, dict):
                prompt_details = response_usage.prompt_tokens_details
                if prompt_details is not None:
                    from pydantic import BaseModel as PydanticBaseModel
                    if isinstance(prompt_details, dict):
                        metrics.prompt_tokens_details = prompt_details
                    elif isinstance(prompt_details, PydanticBaseModel):
                        metrics.prompt_tokens_details = prompt_details.model_dump(exclude_none=True)
                    assistant_message.metrics["prompt_tokens_details"] = metrics.prompt_tokens_details
                    if metrics.prompt_tokens_details is not None:
                        entry.input_tokens_details = TokenDetails(
                            cached_tokens=metrics.prompt_tokens_details.get("cached_tokens", 0),
                            cache_read_tokens=metrics.prompt_tokens_details.get(
                                "cache_read_tokens",
                                metrics.prompt_tokens_details.get("cached_tokens", 0),
                            ),
                            cache_creation_tokens=metrics.prompt_tokens_details.get(
                                "cache_creation_tokens",
                                metrics.prompt_tokens_details.get("cache_write_tokens", 0),
                            ),
                        )
                        if "prompt_tokens_details" not in self.metrics:
                            self.metrics["prompt_tokens_details"] = {}
                        for k, v in metrics.prompt_tokens_details.items():
                            self.metrics["prompt_tokens_details"][k] = self.metrics["prompt_tokens_details"].get(k, 0) + v
            if prompt_tokens:
                record_context_tokens(assistant_message, prompt_tokens, metrics.prompt_tokens_details)

            # Parse completion_tokens_details (only on CompletionUsage, not dict)
            if not isinstance(response_usage, dict):
                completion_details = response_usage.completion_tokens_details
                if completion_details is not None:
                    from pydantic import BaseModel as PydanticBaseModel
                    if isinstance(completion_details, dict):
                        metrics.completion_tokens_details = completion_details
                    elif isinstance(completion_details, PydanticBaseModel):
                        metrics.completion_tokens_details = completion_details.model_dump(exclude_none=True)
                    assistant_message.metrics["completion_tokens_details"] = metrics.completion_tokens_details
                    if metrics.completion_tokens_details is not None:
                        entry.output_tokens_details = TokenDetails(
                            reasoning_tokens=metrics.completion_tokens_details.get("reasoning_tokens", 0),
                        )
                        if "completion_tokens_details" not in self.metrics:
                            self.metrics["completion_tokens_details"] = {}
                        for k, v in metrics.completion_tokens_details.items():
                            self.metrics["completion_tokens_details"][k] = self.metrics["completion_tokens_details"].get(k, 0) + v

            self.usage.add(entry)

            # Cost tracking (v3): record USD cost for this invoke()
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

    def update_stream_metrics(self, assistant_message: Message, metrics: Metrics) -> None:
        """Update usage metrics from a streaming response.

        Shared across all providers that use streaming.
        """
        assistant_message.metrics["time"] = metrics.response_timer.elapsed
        self.metrics.setdefault("response_times", []).append(metrics.response_timer.elapsed)

        if metrics.time_to_first_token is not None:
            assistant_message.metrics["time_to_first_token"] = metrics.time_to_first_token
            self.metrics.setdefault("time_to_first_token", []).append(metrics.time_to_first_token)

        if metrics.input_tokens:
            assistant_message.metrics["input_tokens"] = metrics.input_tokens
            self.metrics["input_tokens"] = self.metrics.get("input_tokens", 0) + metrics.input_tokens
        if metrics.output_tokens:
            assistant_message.metrics["output_tokens"] = metrics.output_tokens
            self.metrics["output_tokens"] = self.metrics.get("output_tokens", 0) + metrics.output_tokens
        if metrics.prompt_tokens:
            assistant_message.metrics["prompt_tokens"] = metrics.prompt_tokens
            self.metrics["prompt_tokens"] = self.metrics.get("prompt_tokens", 0) + metrics.prompt_tokens
        if metrics.completion_tokens:
            assistant_message.metrics["completion_tokens"] = metrics.completion_tokens
            self.metrics["completion_tokens"] = self.metrics.get("completion_tokens", 0) + metrics.completion_tokens
        if metrics.total_tokens:
            assistant_message.metrics["total_tokens"] = metrics.total_tokens
            self.metrics["total_tokens"] = self.metrics.get("total_tokens", 0) + metrics.total_tokens

        entry = RequestUsage(
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
            total_tokens=metrics.total_tokens,
            response_time=metrics.response_timer.elapsed,
        )
        if metrics.prompt_tokens_details is not None:
            assistant_message.metrics["prompt_tokens_details"] = metrics.prompt_tokens_details
            entry.input_tokens_details = TokenDetails(
                cached_tokens=metrics.prompt_tokens_details.get("cached_tokens", 0),
                cache_read_tokens=metrics.prompt_tokens_details.get(
                    "cache_read_tokens",
                    metrics.prompt_tokens_details.get("cached_tokens", 0),
                ),
                cache_creation_tokens=metrics.prompt_tokens_details.get(
                    "cache_creation_tokens",
                    metrics.prompt_tokens_details.get("cache_write_tokens", 0),
                ),
            )
            if "prompt_tokens_details" not in self.metrics:
                self.metrics["prompt_tokens_details"] = {}
            for k, v in metrics.prompt_tokens_details.items():
                self.metrics["prompt_tokens_details"][k] = self.metrics["prompt_tokens_details"].get(k, 0) + v
        if metrics.input_tokens:
            record_context_tokens(assistant_message, metrics.input_tokens, metrics.prompt_tokens_details)
        if metrics.completion_tokens_details is not None:
            assistant_message.metrics["completion_tokens_details"] = metrics.completion_tokens_details
            entry.output_tokens_details = TokenDetails(
                reasoning_tokens=metrics.completion_tokens_details.get("reasoning_tokens", 0),
            )
            if "completion_tokens_details" not in self.metrics:
                self.metrics["completion_tokens_details"] = {}
            for k, v in metrics.completion_tokens_details.items():
                self.metrics["completion_tokens_details"][k] = self.metrics["completion_tokens_details"].get(k, 0) + v
        self.usage.add(entry)

        # Cost tracking (v3): record USD cost for this streaming invoke()
        if self._cost_tracker is not None:
            fresh_input, cache_read, cache_write = split_prompt_usage(
                metrics.input_tokens, metrics.prompt_tokens_details
            )
            self._cost_tracker.record(
                model_id=self.id,
                input_tokens=fresh_input,
                output_tokens=metrics.output_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )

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
