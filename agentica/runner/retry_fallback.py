# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Runner model-call retry and fallback recovery
"""

import asyncio
import json
import random
import sys

import httpx

from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    List,
    Optional,
    TYPE_CHECKING,
)

from agentica.agent.history_filter import (
    carries_signed_thinking,
    flatten_malformed_tool_rounds,
    has_assistant_tool_calls,
    has_malformed_tool_call_arguments,
    make_history_tool_rounds_flat,
    make_history_portable,
    make_malformed_tool_rounds_flat,
    to_flat_history_with_input_ids,
    to_portable_history_with_input_ids,
)
from agentica.compression.evict import is_irreducible_prompt_too_long
from agentica.utils.log import logger
from agentica.model.base import Model
from agentica.model.loop_state import LoopState
from agentica.model.message import Message
from agentica.model.response import ContentFilterError, ModelResponse, StreamEndedError
from agentica.run.config import RunConfig
from agentica.run.events import emit_agent_event
from agentica.utils.langfuse_integration import langfuse_observation_context

if TYPE_CHECKING:
    from agentica.agent import Agent

from agentica.runner.types import ModelCallResult
from agentica.runner.compress import CompressMixin
from agentica.runner.multimodal_fallback import (
    downgrade_multimodal_messages,
    is_multimodal_unsupported_error,
    messages_carry_images,
)
from agentica.runner.persist import PersistMixin
from agentica.runner.quota_park import (
    ProviderQuotaParkError,
    decide_quota_park,
)


def _http_status(exc: BaseException) -> Optional[int]:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


def _is_request_rejected(exc: BaseException) -> bool:
    """True when the provider rejected the request itself (HTTP 400 semantics).

    A streamed request can be rejected after the HTTP 200 headers: the
    rejection arrives as an SSE ``error`` event, and the SDK raises it with the
    stream's status (200). Its body still carries the structured error type.
    """
    if _http_status(exc) == 400:
        return True
    return _error_body_type(exc) == "invalid_request_error"


def _error_body_type(exc: BaseException) -> Optional[str]:
    """The structured ``error.type`` from the response body, if the SDK parsed one.

    A failure streamed as an SSE ``error`` event has no error status (the SDK
    builds it from the frame, after HTTP 200), so this protocol field is the
    only structured signal it carries. Read from ``sys.modules``: an SDK error
    can only exist if that SDK is already loaded.
    """
    openai = sys.modules.get("openai")
    if openai is not None and isinstance(exc, openai.APIError):
        return exc.type
    anthropic = sys.modules.get("anthropic")
    if anthropic is not None and isinstance(exc, anthropic.APIStatusError):
        return exc.type
    return None


def _error_response(exc: BaseException) -> Optional[httpx.Response]:
    openai = sys.modules.get("openai")
    anthropic = sys.modules.get("anthropic")
    if isinstance(exc, httpx.HTTPStatusError) or (
        openai is not None and isinstance(exc, openai.APIStatusError)
    ) or (anthropic is not None and isinstance(exc, anthropic.APIStatusError)):
        return exc.response
    return None


# Structured ``error.type`` values of a streamed ``error`` event.
_RATE_LIMIT_ERROR_TYPES = frozenset({"rate_limit", "rate_limit_error", "requests", "tokens"})
# ``api_error`` is Anthropic's type for an internal (HTTP 500-class) failure.
# Streamed after HTTP 200 it carries no error status, so the type is the signal.
_OUTAGE_ERROR_TYPES = frozenset({
    "server_error", "internal_server_error", "connection_error", "overloaded_error", "overloaded",
    "api_error",
})

# Upper bound on any retry wait, ``Retry-After`` included: past this a retry is
# a stall the user cannot see.
MAX_RETRY_WAIT_SECONDS = 120
# A rate limit without ``Retry-After`` is a window, not a hiccup: a 1-3s retry
# lands in the same closed window (production failed TPM limits this way).
RATE_LIMIT_BASE_WAIT_SECONDS = 15


def _is_rate_limited(exc: BaseException) -> bool:
    return _http_status(exc) == 429 or _error_body_type(exc) in _RATE_LIMIT_ERROR_TYPES


def _retry_wait_seconds(exc: BaseException, attempt: int) -> float:
    """Seconds to wait before attempt ``attempt + 1``: ``Retry-After`` first."""
    response = _error_response(exc)
    header = response.headers.get("retry-after") if response is not None else None
    if header:
        try:
            return min(max(float(header), 0.0), MAX_RETRY_WAIT_SECONDS)
        except ValueError:
            pass  # HTTP-date form: use the computed backoff below
    base = RATE_LIMIT_BASE_WAIT_SECONDS if _is_rate_limited(exc) else 1
    return min(base * 2**attempt, MAX_RETRY_WAIT_SECONDS) + random.uniform(0.0, 1.0)


async def _open_stream(stream: AsyncGenerator[Any, None]) -> AsyncIterator[Any]:
    """Pull the first chunk now, then hand back an iterator over the whole stream.

    ``response_stream()`` is a lazy async generator: calling it sends nothing,
    and the HTTP request (and its 503 / connection error / 429) happens on the
    first ``__anext__``. Pulling that chunk here makes an open failure raise
    inside ``_call_with_retry``, where it gets the same retry and fallback
    treatment as a non-streaming call. Errors after the first chunk still
    surface to the consumer: output is already on the wire by then.
    """
    try:
        first = await stream.__anext__()
    except StopAsyncIteration:
        return _replay_stream(None, stream, empty=True)
    return _replay_stream(first, stream, empty=False)


async def _replay_stream(first: Any, stream: AsyncGenerator[Any, None], *, empty: bool) -> AsyncIterator[Any]:
    try:
        if empty:
            return
        yield first
        async for chunk in stream:
            yield chunk
    finally:
        await stream.aclose()


def _generation_output(
        messages: List[Message],
        checkpoint: int,
        response: Optional[ModelResponse] = None,
) -> Any:
    new_messages = [message.to_model_dict() for message in messages[checkpoint:]]
    if new_messages:
        return new_messages[-1] if len(new_messages) == 1 else new_messages
    if response is None:
        return None
    return {
        key: value
        for key, value in {
            "content": response.content,
            "reasoning_content": response.reasoning_content,
            "tool_call": response.tool_call,
            "finish_reason": response.finish_reason,
        }.items()
        if value is not None
    }


def _finalize_generation(
        observation: Any,
        messages: List[Message],
        checkpoint: int,
        response: Optional[ModelResponse] = None,
) -> None:
    observation.set_output(_generation_output(messages, checkpoint, response))
    new_messages = messages[checkpoint:]
    if new_messages:
        metrics = new_messages[-1].metrics
        finish_reason = new_messages[-1].finish_reason
    else:
        metrics = {}
        finish_reason = response.finish_reason if response is not None else None
    input_tokens = metrics.get("input_tokens", metrics.get("prompt_tokens"))
    output_tokens = metrics.get("output_tokens", metrics.get("completion_tokens"))
    total_tokens = metrics.get("total_tokens")
    if (
        total_tokens is None
        and isinstance(input_tokens, int)
        and isinstance(output_tokens, int)
    ):
        total_tokens = input_tokens + output_tokens
    usage_details = {
        key: value
        for key, value in {
            "input": input_tokens,
            "output": output_tokens,
            "total": total_tokens,
        }.items()
        if isinstance(value, int)
    }
    if usage_details:
        observation.update(usage_details=usage_details)
    if finish_reason:
        observation.set_metadata("finish_reason", finish_reason)


async def _trace_model_stream(
        stream: AsyncIterator[ModelResponse],
        *,
        observation_context: Any,
        observation: Any,
        messages: List[Message],
        checkpoint: int,
) -> AsyncIterator[ModelResponse]:
    error: Optional[BaseException] = None
    try:
        async for chunk in stream:
            yield chunk
    except BaseException as stream_error:
        error = stream_error
        observation.update(level="ERROR", status_message=str(stream_error)[:1000])
        raise
    finally:
        _finalize_generation(observation, messages, checkpoint)
        observation_context.__exit__(
            type(error) if error is not None else None,
            error,
            error.__traceback__ if error is not None else None,
        )


class RetryMixin:
    """Extracted Runner methods."""

    async def _recover_with_fallback(
        self,
        messages: List[Message],
        loop_state: "LoopState",
        agent: "Agent",
        break_reason: str,
    ) -> Optional[ModelResponse]:
        """After a loop break, do ONE tool-free inference with the fallback chain.

        Opt-in via ``Agent.fallback_on_break`` / ``RunConfig.fallback_on_break``.
        The full message history (including the failed tool calls) is replayed so
        the fallback model can see what went wrong — no synthetic hint is injected.
        Fallback models carry no bound tools (``update_model`` only binds tools to
        the primary), so the reply is naturally tool-free.

        Returns the recovery ModelResponse (its assistant message is appended to
        ``messages``), or None when break-recovery is disabled, no fallback is
        configured, or every fallback failed.
        """
        if not agent._run_fallback_on_break or not agent._run_fallback_models:
            return None

        fb_chain = list(agent._run_fallback_models)
        primary_id = agent.model.id if agent.model else "?"

        # Reuse the retry/fallback machinery: treat the first fallback as the
        # "primary" of this recovery call and the rest as its own fallbacks.
        saved_chain = agent._run_fallback_models
        agent._run_fallback_models = fb_chain[1:]
        try:
            recovery_call = await self._call_with_retry(
                fb_chain[0],
                messages,
                loop_state,
                agent,
                stream=False,
                trace_trigger=f"fallback_on_break:{break_reason}",
                trace_is_fallback=True,
            )
            recovery = recovery_call.response
            agent._answered_model = recovery_call.used_model
        except Exception as exc:
            logger.error(
                f"[fallback.on_break] recovery inference failed (reason={break_reason}, primary={primary_id}): {exc}"
            )
            return None
        finally:
            agent._run_fallback_models = saved_chain

        used_id = loop_state.last_used_model_id or fb_chain[0].id
        logger.warning(f"[fallback.on_break] recovered: primary={primary_id} -> used={used_id} (reason={break_reason})")
        emit_agent_event(
            agent,
            {
                "type": "fallback.on_break",
                "agent_name": agent.name or "Agent",
                "primary_model": primary_id,
                "used_model": used_id,
                "break_reason": break_reason,
            },
            channel="main",
        )
        return recovery

    @staticmethod
    def _prepare_model_for_runner_call(current: "Model", primary: "Model") -> None:
        """Bind runner-owned tool context to the concrete model used for this call."""
        current.run_tools = False
        if current is primary:
            return
        current.tools = primary.tools
        current.functions = primary.functions
        current.tool_choice = primary.tool_choice
        current.tool_call_limit = primary.tool_call_limit
        current.max_concurrent_tools = primary.max_concurrent_tools
        current._cost_tracker = primary._cost_tracker

    @staticmethod
    async def _prepare_fallback_candidate(
        agent: "Agent",
        current: "Model",
        primary: "Model",
        messages: List[Message],
        state: "LoopState",
        *,
        is_fallback: bool,
    ) -> None:
        """Prepare ``current`` (and portable history if switching providers) before inference."""
        RetryMixin._prepare_model_for_runner_call(current, primary)
        if (
            is_fallback
            and not state.portable_fallback_compacted
            and any(message.provider_checkpoint is not None for message in messages)
            and not current.has_compatible_native_checkpoint(messages)
        ):
            state.portable_fallback_compacted = True
            cm = agent.tool_config.compression_manager
            if cm is not None:
                compacted = await cm.auto_compact(messages, model=current, force=True)
                if compacted:
                    state.context_collapsed = True
                    logger.info(
                        f"Compacted portable transcript before cross-provider fallback to {current.id}"
                    )
                    emit_agent_event(
                        agent,
                        {
                            "type": "compact.fallback_portable",
                            "agent_name": agent.name or "Agent",
                            "is_main_agent": agent._parent_run_id is None,
                            "model": current.id,
                        },
                        channel="main",
                    )
        if not current.supports_images and messages_carry_images(messages):
            if await downgrade_multimodal_messages(messages, agent, current) > 0:
                state.context_collapsed = True

    @staticmethod
    def _isolate_fallback_models(models: List["Model"]) -> List["Model"]:
        """Give this run its own fallback model instances.

        A fallback model is commonly shared across agents/runs (one backup model
        handed to many agents). Since ``_prepare_model_for_runner_call`` rebinds
        tools/cost_tracker onto the concrete model used for a call, two concurrent
        runs sharing the same fallback object would stomp on each other. Shallow-
        clone per run (the canonical Model clone), reset runtime state, and drop
        client refs so each run owns an isolated instance bound to its own loop.
        """
        isolated: List["Model"] = []
        for source in models:
            # Only real Model instances are clonable. Anything else (e.g. test
            # doubles) is passed through untouched so it keeps its identity.
            if not isinstance(source, Model):
                isolated.append(source)
                continue
            isolated.append(source.detached_copy())
        return isolated

    @staticmethod
    def _resolve_max_api_retry(agent: "Agent", config: RunConfig) -> int:
        """Resolve and validate Runner-level API call attempts for one run."""
        value = config.max_api_retry if config.max_api_retry is not None else agent.max_api_retry
        if value < 1:
            raise ValueError("max_api_retry must be >= 1; use 1 to disable Runner-level same-model retry")
        return value

    @staticmethod
    def _classify_api_error(
        exc: BaseException, retryable_substrings: tuple, fallback_only_substrings: tuple,
    ) -> tuple[bool, bool]:
        """Return (retryable, fallback_only): status, then exception/body type, then prose."""
        # openai is a core dependency, but importing it here keeps `import agentica`
        # and CLI startup from loading the provider SDK.
        from openai import APIConnectionError, APITimeoutError

        status = _http_status(exc)
        if status is not None:
            if status in (408, 409, 429, 504):
                return True, False
            if status == 404 or 500 <= status < 600:
                return False, True
            if 400 <= status < 500:
                return False, False
        if isinstance(exc, (APITimeoutError, httpx.TimeoutException, TimeoutError)):
            return True, False
        if isinstance(exc, StreamEndedError):
            return True, False
        # A payload the decoder cannot parse is a framing failure (a malformed
        # SSE frame reads "Extra data: line 1 column N", naming no transport
        # condition), so the request is worth re-issuing.
        if isinstance(exc, json.JSONDecodeError):
            return True, False
        error_type = _error_body_type(exc)
        if error_type in _RATE_LIMIT_ERROR_TYPES:
            return True, False
        if error_type in _OUTAGE_ERROR_TYPES:
            return False, True

        err = str(exc).lower()
        retryable = any(marker in err for marker in retryable_substrings)
        fallback_only = not retryable and (
            isinstance(exc, (APIConnectionError, httpx.TransportError, ConnectionError))
            or any(marker in err for marker in fallback_only_substrings)
        )
        return retryable, fallback_only

    @staticmethod
    async def _call_with_retry(
        model: "Model",
        messages: List[Message],
        state: "LoopState",
        agent: "Agent",
        *,
        stream: bool = False,
        after_content_filter: bool = False,
        trace_trigger: Optional[str] = None,
        trace_is_fallback: bool = False,
    ):
        """Call model.response()/response_stream() with retry, reactive compact,
        and cross-provider fallback chain.

        Returns:
            ModelCallResult(response=ModelResponse, used_model=...) for non-stream.
            ModelCallResult(response=async iterator, used_model=...) for stream.

        Per-call fallback (not per-run): each invocation starts from the primary
        ``model`` argument; ``agent._run_fallback_models`` are tried in order
        when triggered by:

          1. Provider content filtering, without retrying the same model.
          2. Fallback-only API error (``FALLBACK_ONLY_SUBSTRINGS``), such as
             connection failure / 502 / 503 / bad gateway.
          3. Retryable API error (``RETRYABLE_SUBSTRINGS``) that exhausted local
             exponential backoff on the current model.

        ``after_content_filter`` is the streaming continuation path: the
        consumer has already exhausted the current model's lazy generator and
        observed a filtered finish_reason, so this call starts at the next
        fallback candidate instead of re-sending to the filtered model.

        Reactive compact (``prompt_too_long``) is NOT a fallback trigger —
        switching providers does not solve a too-long context.
        """
        # Dedup by object identity, not ``model.id``: two distinct instances may
        # share an id but differ in api_key/base_url (a legitimate second
        # fallback). Identity only drops the same object listed twice (e.g. the
        # primary also present in the fallback chain).
        candidates: List["Model"] = []
        seen_candidate_objs: set[int] = set()
        for candidate in [model, *(agent._run_fallback_models or [])]:
            if id(candidate) in seen_candidate_objs:
                continue
            candidates.append(candidate)
            seen_candidate_objs.add(id(candidate))
        if after_content_filter:
            candidates = candidates[1:]
            if not candidates:
                raise ContentFilterError(model.id, "no fallback model remains")
        last_exc: Optional[BaseException] = None
        # Reset per-call bookkeeping. last_used_* reflects the model that
        # actually produced the response returned by THIS call invocation.
        state.last_used_model_id = None
        state.last_used_model_idx = -1
        primary_id = model.id
        trigger: Optional[str] = "content_filter" if after_content_filter else None

        def _emit_fallback_recovery(used_model_id: str, used_idx: int) -> None:
            """Audit-log + event-bus a successful fallback recovery.

            Only fires when the answer came from a fallback (idx > 0). Gives
            ops a single grep-able marker for "this run was rescued by a
            fallback model" without scraping retry/switch warnings.
            """
            logger.warning(
                f"[fallback.recovered] primary={primary_id} -> used={used_model_id} (idx={used_idx}, trigger={trigger})"
            )
            emit_agent_event(
                agent,
                {
                    "type": "fallback.recovered",
                    "agent_name": agent.name or "Agent",
                    "primary_model": primary_id,
                    "used_model": used_model_id,
                    "fallback_index": used_idx,
                    "trigger": trigger,
                },
                channel="main",
            )

        candidate_offset = 1 if after_content_filter else 0
        quota_policy = agent.tool_config.quota_park_policy if agent.tool_config else None
        park_candidate: Optional[ProviderQuotaParkError] = None
        # Set when a speculative 400 recovery rewrites the wire list; the
        # stores are committed only once a retry actually goes through, and a
        # failure restores the caller's ``messages`` and ``state`` snapshot so
        # incomplete-turn persistence does not overwrite ``working_memory.runs``.
        flat_pending = False
        portable_pending = False
        malformed_pending = False
        speculative_snapshot: Optional[tuple[List[Message], bool, set[int]]] = None

        def _begin_speculative_rewrite() -> None:
            nonlocal speculative_snapshot
            if speculative_snapshot is None:
                speculative_snapshot = (
                    list(messages),
                    state.context_collapsed,
                    set(state.input_message_ids),
                )

        def _commit_pending_rewrites() -> None:
            nonlocal flat_pending, portable_pending, malformed_pending
            if flat_pending:
                flat_pending = False
                portable_pending = False
                malformed_pending = False
                make_history_tool_rounds_flat(agent.working_memory)
                return
            if portable_pending:
                portable_pending = False
                make_history_portable(agent.working_memory)
            if malformed_pending:
                malformed_pending = False
                make_malformed_tool_rounds_flat(agent.working_memory)

        try:
            for local_idx, current in enumerate(candidates):
                model_idx = local_idx + candidate_offset
                is_fallback = model_idx > 0
                if is_fallback:
                    logger.warning(
                        f"[fallback] switching to {current.id} "
                        f"({model_idx}/{candidate_offset + len(candidates) - 1}) trigger={trigger}"
                    )

                # A reactive-compact resend is a structural fix (one-shot via
                # reactive_compact_done), not a retry: it does not spend an attempt.
                attempt = 0
                while attempt < state.max_api_retry:
                    await RetryMixin._prepare_fallback_candidate(
                        agent, current, model, messages, state, is_fallback=is_fallback
                    )

                    message_checkpoint = len(messages)

                    async def _call_current_model() -> Any:
                        observation_context = langfuse_observation_context(
                            name=current.id,
                            as_type="generation",
                            input_data=[message.to_model_dict() for message in messages],
                            model=current.id,
                            metadata={
                                "provider": current.provider or "",
                                "attempt": attempt + 1,
                                "fallback_index": model_idx + (1 if trace_is_fallback else 0),
                                "is_fallback": is_fallback or trace_is_fallback,
                                "trigger": trace_trigger or trigger or "primary",
                            },
                        )
                        observation = observation_context.__enter__()
                        try:
                            CompressMixin._emit_context_usage(agent, current, messages)
                            if stream:
                                opened_stream = await _open_stream(
                                    current.response_stream(messages=messages)
                                )
                                return _trace_model_stream(
                                    opened_stream,
                                    observation_context=observation_context,
                                    observation=observation,
                                    messages=messages,
                                    checkpoint=message_checkpoint,
                                )
                            response = await current.response(messages=messages)
                            _finalize_generation(
                                observation,
                                messages,
                                message_checkpoint,
                                response,
                            )
                            observation_context.__exit__(None, None, None)
                            return response
                        except BaseException as error:
                            observation.update(
                                level="ERROR",
                                status_message=str(error)[:1000],
                            )
                            observation_context.__exit__(
                                type(error),
                                error,
                                error.__traceback__,
                            )
                            raise

                    try:
                        if stream:
                            # Stream finish_reason is available only after the
                            # consumer exhausts the generator. The Runner checks it
                            # there before accepting the call as complete.
                            opened = await _call_current_model()
                            state.last_used_model_id = current.id
                            state.last_used_model_idx = model_idx
                            _commit_pending_rewrites()
                            if is_fallback:
                                _emit_fallback_recovery(current.id, model_idx)
                            return ModelCallResult(
                                response=opened,
                                used_model=current,
                                used_fallback=is_fallback,
                            )

                        resp = await _call_current_model()

                        # Content filtering is deterministic for this model: switch
                        # candidates immediately without same-model retry.
                        _fr = (resp.finish_reason or "").lower()
                        if _fr in state.CONTENT_FILTER_FINISH_REASONS:
                            logger.warning(
                                f"[content_filter] {current.id} returned "
                                f"finish_reason={resp.finish_reason!r}; trying next fallback"
                            )
                            del messages[message_checkpoint:]
                            trigger = "content_filter"
                            last_exc = ContentFilterError(
                                current.id,
                                f"finish_reason={resp.finish_reason!r}",
                            )
                            break

                        # Success: stamp who actually answered.
                        state.last_used_model_id = current.id
                        state.last_used_model_idx = model_idx
                        _commit_pending_rewrites()
                        if is_fallback:
                            _emit_fallback_recovery(current.id, model_idx)
                        return ModelCallResult(
                            response=resp,
                            used_model=current,
                            used_fallback=is_fallback,
                        )

                    except Exception as exc:
                        del messages[message_checkpoint:]
                        last_exc = exc
                        err = str(exc).lower()

                        if isinstance(exc, ContentFilterError):
                            trigger = "content_filter"
                            break

                        # One-shot recovery: cross-provider tool-call/tool-result
                        # format mismatch (e.g. resuming a session recorded under
                        # a different model provider). Strip tool artifacts and
                        # retry immediately — independent of max_api_retry /
                        # fallback-candidate bookkeeping, since this is a
                        # guaranteed-safe structural fix, not a flaky transient.
                        is_tool_history_error = any(h in err for h in state.TOOL_HISTORY_HINTS)
                        if is_tool_history_error and not state.tool_history_sanitized_done:
                            state.tool_history_sanitized_done = True
                            logger.warning(
                                f"[tool_history] {current.id} rejected tool-call "
                                f"history (likely cross-model resume); stripping "
                                f"tool messages and retrying once: {exc}"
                            )
                            PersistMixin._sanitize_tool_history_after_error(agent, messages, state)
                            # The list shrank; a failed retry must be trimmed back
                            # to the stripped end, not to the pre-strip length.
                            message_checkpoint = len(messages)
                            try:
                                if stream:
                                    opened = await _call_current_model()
                                    state.last_used_model_id = current.id
                                    state.last_used_model_idx = model_idx
                                    if is_fallback:
                                        _emit_fallback_recovery(current.id, model_idx)
                                    return ModelCallResult(
                                        response=opened,
                                        used_model=current,
                                        used_fallback=is_fallback,
                                    )
                                resp = await _call_current_model()
                                state.last_used_model_id = current.id
                                state.last_used_model_idx = model_idx
                                if is_fallback:
                                    _emit_fallback_recovery(current.id, model_idx)
                                return ModelCallResult(response=resp, used_model=current, used_fallback=is_fallback)
                            except Exception as exc2:
                                del messages[message_checkpoint:]
                                last_exc = exc2
                                err = str(exc2).lower()
                                # Fall through to the normal classification below
                                # with the post-sanitize exception.

                        # Reactive compact: prompt_too_long -> emergency compress.
                        # Only attempted on the primary model; fallbacks inherit the
                        # already-compacted message list. An oversized *trailing*
                        # user turn cannot be rescued (Layer 2 keeps it), so surface
                        # the provider error immediately instead of hiding it behind
                        # a summary that preserves the same text.
                        is_too_long = state.is_prompt_too_long(last_exc)
                        if is_too_long:
                            _window = current.context_window if isinstance(current.context_window, int) else 0
                            if is_irreducible_prompt_too_long(
                                messages, context_window=_window, model_id=current.id,
                            ):
                                logger.warning(
                                    f"[prompt_too_long] {current.id}: trailing user turn "
                                    f"already fills the context window; surfacing provider error"
                                )
                                raise
                            if not state.reactive_compact_done and not is_fallback:
                                state.reactive_compact_done = True
                                if await CompressMixin._try_reactive_compact(messages, agent, current):
                                    state.context_collapsed = True
                                    continue
                            # Compact already tried (or refused) and the retry still
                            # does not fit — do not wrap/fallback; raise the original
                            # BadRequest so the CLI shows the model's limit text.
                            raise

                        # Reactive multimodal fallback: catalog/config claimed
                        # supports_images=True, but this deployment rejected image
                        # input (HTTP 400). Disable supports_images on this model
                        # instance, transcribe images via vision_model/OCR (or omit
                        # cleanly), and retry once. Because the rewritten messages
                        # carry no images, this is naturally one-shot.
                        if (
                            _is_request_rejected(last_exc)
                            and messages_carry_images(messages)
                            and is_multimodal_unsupported_error(last_exc)
                        ):
                            if await downgrade_multimodal_messages(messages, agent, current) > 0:
                                state.context_collapsed = True
                                message_checkpoint = len(messages)
                                continue

                        # Some providers raise instead of returning a finish_reason.
                        # Switch candidates immediately; do not retry this model.
                        is_content_filter = any(h in err for h in state.CONTENT_FILTER_HINTS)
                        if is_content_filter:
                            logger.warning(f"[content_filter] {current.id} raised content_filter exception: {exc}")
                            last_exc = ContentFilterError(current.id, str(exc))
                            trigger = "content_filter"
                            break

                        # Retryable transient errors: backoff within current model.
                        # Merge SDK defaults with model-level + env-level user
                        # extensions, so deployment-specific proxy markers
                        # (e.g. a private "gateway_error") become retryable
                        # without touching SDK source.
                        _retryable = current.get_retryable_substrings(state.RETRYABLE_SUBSTRINGS)
                        is_retryable, is_fallback_only = RetryMixin._classify_api_error(
                            last_exc, _retryable, state.FALLBACK_ONLY_SUBSTRINGS,
                        )
                        if is_fallback_only and local_idx < len(candidates) - 1:
                            logger.warning(f"[fallback] {current.id} hit non-retry outage: {exc}; trying next fallback")
                            trigger = "fallback_only"
                            break

                        # An outage on the last candidate is retried like a
                        # transient error: there is nothing left to switch to, and
                        # giving up ends the run on a connection blip. HTTP 404 is
                        # excluded because re-sending to the same missing model or
                        # lost stateful proxy handle will not self-heal.
                        is_retryable = is_retryable or (
                            is_fallback_only and _http_status(last_exc) != 404
                        )
                        park_err = decide_quota_park(
                            last_exc, quota_policy, model_id=current.id,
                        )
                        if park_err is not None:
                            if park_candidate is None or park_err.resume_at_ts < park_candidate.resume_at_ts:
                                park_candidate = park_err
                            logger.warning(
                                f"[quota_park] {current.id} reported long quota reset "
                                f"({int(park_err.retry_after_seconds)}s via {park_err.header_source}); "
                                "skipping same-model retries"
                            )
                            trigger = "quota_exhausted"
                            break

                        if is_retryable and attempt < state.max_api_retry - 1:
                            wait = _retry_wait_seconds(last_exc, attempt)
                            logger.warning(
                                f"[APIRetry] {current.id} attempt "
                                f"{attempt + 1}/{state.max_api_retry}, "
                                f"retrying same model in {wait:.1f}s: {exc}"
                            )
                            await asyncio.sleep(wait)
                            attempt += 1
                            continue

                        if is_retryable:
                            # Exhausted local attempts → fall through to next model.
                            logger.warning(
                                f"[APIRetry] {current.id} exhausted {state.max_api_retry} attempts; trying next fallback"
                            )
                            trigger = "exhausted_retry"
                            break

                        # Truly non-retryable (auth, malformed request, etc.).
                        # First check for a concrete structural defect: tool_calls
                        # whose ``function.arguments`` are not valid JSON objects
                        # (e.g. concatenated fragments). Fold only those offending
                        # rounds so unrelated signed history is left intact; if the
                        # endpoint still rejects the rebuilt request, the next pass
                        # falls through to the signature recovery chain below.
                        if _is_request_rejected(last_exc) and has_malformed_tool_call_arguments(messages):
                            repaired, repaired_input_ids = flatten_malformed_tool_rounds(
                                messages,
                                state.input_message_ids,
                            )
                            if not has_malformed_tool_call_arguments(repaired):
                                logger.warning(
                                    f"[tool_round_arguments] {current.id} rejected history carrying "
                                    f"tool_calls with invalid JSON arguments; folding only those "
                                    f"rounds into text and retrying once: {last_exc}"
                                )
                                _begin_speculative_rewrite()
                                messages[:] = repaired
                                state.context_collapsed = True
                                state.input_message_ids = repaired_input_ids
                                message_checkpoint = len(messages)
                                malformed_pending = True
                                continue

                        # Fallback would not help — propagate immediately, except
                        # for one case: a 400 on a request that replays signed
                        # thinking blocks. A signature can stop verifying on the
                        # next request, and every upstream or proxy words that
                        # rejection differently, so it is decided by request shape,
                        # not error text. Re-sending the same payload fails the
                        # same way, while dropping the tool rounds loses completed
                        # work. Rewrite both stores to the portable shape (thinking
                        # and replay state go, tool_calls and results stay) and
                        # re-send. The rewritten request has no thinking blocks, so
                        # this runs at most once per call and a second 400 is
                        # raised as is; a 400 caused by something else costs one
                        # extra request and leaves the stores intact if it fails.
                        if _is_request_rejected(last_exc) and carries_signed_thinking(messages):
                            logger.warning(
                                f"[thinking_signature] {current.id} rejected a request replaying "
                                f"signed thinking; removing it and retrying once: {last_exc}"
                            )
                            _begin_speculative_rewrite()
                            portable, portable_input_ids = to_portable_history_with_input_ids(
                                messages,
                                state.input_message_ids,
                            )
                            messages[:] = portable
                            state.context_collapsed = True
                            state.input_message_ids = portable_input_ids
                            # A second failure must trim against the rebuilt list.
                            message_checkpoint = len(messages)
                            portable_pending = True
                            continue

                        # An endpoint that wants its own thought signature on every
                        # assistant tool round (some Gemini-compatible proxies do,
                        # and a placeholder does not satisfy them) rejects history
                        # whose tool rounds were written by another model: those
                        # rounds have no signature to send and never will. Fold the
                        # tool rounds into text — calls and results stay readable,
                        # no ``tool_calls`` remain to validate — and retry once.
                        # The stores are rewritten only if this request succeeds,
                        # so a 400 about something else costs one request and
                        # leaves the transcript alone.
                        if _is_request_rejected(last_exc) and has_assistant_tool_calls(messages):
                            flat, flat_input_ids = to_flat_history_with_input_ids(
                                messages,
                                state.input_message_ids,
                            )
                            if not has_assistant_tool_calls(flat):
                                logger.warning(
                                    f"[tool_round_signature] {current.id} rejected history carrying "
                                    f"tool rounds without its thought signature; folding them "
                                    f"into text and retrying once: {last_exc}"
                                )
                                _begin_speculative_rewrite()
                                messages[:] = flat
                                state.context_collapsed = True
                                state.input_message_ids = flat_input_ids
                                message_checkpoint = len(messages)
                                flat_pending = True
                                continue
                        raise

            # All models in the chain failed.
            logger.error(f"[fallback] All {len(candidates)} models exhausted. Last error: {last_exc}")
            if park_candidate is not None:
                raise park_candidate from park_candidate.original_error
            if isinstance(last_exc, ContentFilterError):
                raise last_exc
            raise RuntimeError(
                f"LLM call failed across {len(candidates)} model(s) "
                f"(primary + {len(candidates) - 1} fallback). Last error: {last_exc}"
            ) from last_exc
        except BaseException:
            if speculative_snapshot is not None:
                orig_messages, orig_collapsed, orig_input_ids = speculative_snapshot
                messages[:] = orig_messages
                state.context_collapsed = orig_collapsed
                state.input_message_ids = orig_input_ids
            raise

