# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Layer 2 compaction — start a fresh context window (no LLM summary).

Both layers share one trigger, ``auto_compact_threshold``. At it, Layer 1
(``agentica.compression.evict``) first tries to prune old tool results to
their head and tail; when that cannot bring the request well under the line,
the activity window is replaced by initial context + session-notes pointer. Prior turns stay in the
session JSONL and are retrieved with ``search_session``.

This is Codex TokenBudget compact (#29743): same lifecycle name, no summarizer.
"""
import hashlib
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from agentica.agent.history_filter import ensure_history_portable, model_identity
from agentica.compression.evict import trailing_user_turn_start
from agentica.compression.new_window import notes_path_for, start_new_context_window
from agentica.compression.notes import rollover_handover
from agentica.compression.notes_author import author_session_notes
from agentica.compression.recent_context import (
    DEFAULT_KEEP_TOKENS,
    build_active_work_snapshot,
    build_recent_context,
    recent_keep_budget,
)
from agentica.model.message import Message
from agentica.utils.log import logger
from agentica.utils.tokens import count_tokens


# Fraction of the context window at which auto-compact fires. A ratio, not an
# absolute buffer: the codebase serves windows from 8K (gpt-4) to 1M, and any
# absolute value is wrong at both ends. 0.95 also buys time for tool results
# to land in prompt cache before the window reset.
AUTO_COMPACT_THRESHOLD_RATIO = 0.95
LARGE_CONTEXT_WINDOW_THRESHOLD = 900_000
DEFAULT_LARGE_CONTEXT_COMPACT_LIMIT = 400_000
UNLIMITED_COMPACT_LIMIT = -1
_COMPACT_OFF_STRINGS = frozenset({"off", "max", "unlimited"})


def parse_compact_token_limit(raw: Any) -> Optional[int]:
    """Positive token cap, or None when unset / non-positive / unparseable."""
    if raw is None or raw == "":
        return None
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def is_compact_limit_disabled(raw: Any) -> bool:
    """Return True when the user explicitly disabled the default 1M soft cap."""
    if raw == UNLIMITED_COMPACT_LIMIT:
        return True
    if isinstance(raw, str) and raw.strip().lower() in _COMPACT_OFF_STRINGS:
        return True
    return False


def parse_compact_token_limit_setting(raw: Any) -> Optional[int]:
    """Parse a configured ``compact_token_limit`` including explicit off sentinels."""
    if is_compact_limit_disabled(raw):
        return UNLIMITED_COMPACT_LIMIT
    return parse_compact_token_limit(raw)


def default_compact_token_limit(context_window: int) -> Optional[int]:
    """Default working soft cap for very large (e.g. 1M) context windows.

    Unset on a 1M window used to wait until 950K tokens before Layer 1/2 ran,
    incurring high cost, latency, and long-context degradation.
    """
    if context_window >= LARGE_CONTEXT_WINDOW_THRESHOLD:
        return DEFAULT_LARGE_CONTEXT_COMPACT_LIMIT
    return None


def effective_compact_token_limit(
    context_window: int,
    compact_token_limit: Optional[Union[int, str]] = None,
) -> Optional[int]:
    """Resolve the active working cap for ``context_window``.

    - Explicit ``"off"`` / ``"max"`` / ``"unlimited"`` / ``UNLIMITED_COMPACT_LIMIT``:
      returns ``None`` (use the full provider window).
    - Positive integer: returns that cap.
    - Unset (``None`` / ``""`` / ``0``): applies ``default_compact_token_limit``.
    """
    if is_compact_limit_disabled(compact_token_limit):
        return None
    cap = parse_compact_token_limit(compact_token_limit)
    if cap is not None:
        return cap
    return default_compact_token_limit(context_window)


def working_context_window(
    context_window: int,
    compact_token_limit: Optional[Union[int, str]] = None,
) -> int:
    """The budget compaction and the occupancy bar treat as full.

    ``min(compact_token_limit, provider window)``.
    """
    if context_window <= 0:
        return 0
    cap = effective_compact_token_limit(context_window, compact_token_limit)
    if cap is None:
        return context_window
    return min(cap, context_window)


def compact_token_limit_of(tool_config: Any) -> Optional[int]:
    """The working cap a runner would act on for this config, or None.

    ``ToolConfig.compact_token_limit`` is the single stored field — the Agent
    mirrors it onto its CompressionManager at construction (``agent/base.py``),
    so reading either agrees. Callers that measure or display the budget use
    this rather than each re-deriving it from ``agent_config``, which is how a
    status bar and a runner came to disagree about one session.
    """
    return parse_compact_token_limit_setting(tool_config.compact_token_limit)


def auto_compact_threshold(
    context_window: int,
    compact_token_limit: Optional[Union[int, str]] = None,
) -> int:
    """Layer 2 trigger: min(compact_token_limit or ∞, int(window × 0.95)).

    A user cap is an absolute working budget (Codex-style 300k on a 1M
    model), not 95% of that budget. Unset on >=900k → default 400k soft cap
    (pass ``"off"`` to disable); unset on <=200k → 95% of the window.
    A cap above the window is ignored; the ratio still leaves headroom.
    """
    if context_window <= 0:
        return 0
    ratio = int(context_window * AUTO_COMPACT_THRESHOLD_RATIO)
    cap = effective_compact_token_limit(context_window, compact_token_limit)
    if cap is None:
        return ratio
    return min(cap, ratio)


def _covered_prefix_hash(msgs: List["Message"]) -> str:
    """Stable hash over the messages a window cut replaces (role + content)."""
    h = hashlib.sha256()
    for m in msgs:
        try:
            content = m.get_content_string() or ""
        except Exception:
            content = str(m.content or "")
        h.update((m.role or "").encode("utf-8", "replace"))
        h.update(b"\x00")
        h.update(content.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _derive_window_topic(notes_text: Optional[str], covered: Sequence["Message"]) -> str:
    """Derive a concise <=100-char topic line for the Window TOC with zero extra LLM calls."""
    if notes_text:
        for raw_line in notes_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("- ", "* ")):
                line = line[2:].strip()
            if line:
                return " ".join(line.split())[:100]
    for msg in covered:
        if msg.role == "user":
            content = msg.content if isinstance(msg.content, str) else str(msg.content or "")
            flat = " ".join(content.split())
            if flat and not flat.startswith("<context_window>"):
                return flat[:100]
    return ""


@dataclass
class CompressionManager:
    """Open a fresh context window when the activity window is full.

    Args:
        model: Unused. Kept so existing ``CompressionManager(model=...)``
            construction does not break. Layer 2 no longer calls an LLM.
        compact_token_limit: Optional user working cap (absolute tokens).

    Example:
        ```python
        from agentica.compression import CompressionManager

        cm = CompressionManager()
        await cm.auto_compact(messages, model=model)
        ```
    """
    model: Optional[Any] = None
    compact_token_limit: Optional[Union[int, str]] = None
    keep_recent_tokens: int = DEFAULT_KEEP_TOKENS

    stats: Dict[str, Any] = field(default_factory=dict)
    window_id: int = 0
    reminder_claimed: bool = False
    # Whether the last cut's notes were written by the model (False: digest only).
    last_notes_authored: bool = False
    _window_toc: List[Tuple[int, str]] = field(default_factory=list)

    def should_native_compact(
        self,
        messages: List["Message"],
        model: Any,
        tools: Optional[List] = None,
    ) -> bool:
        """Always False. Native summarizer compact is no longer a Layer 2 path."""
        return False

    def should_auto_compact(
        self,
        messages: List["Message"],
        model: Optional[Any] = None,
        context_tokens: Optional[int] = None,
    ) -> bool:
        """Return True once token count reaches the Layer 2 threshold."""
        context_window = model.context_window if model is not None else None
        if context_window is None:
            return False
        threshold = auto_compact_threshold(context_window, self.compact_token_limit)
        model_id = model.id if model else "gpt-4o"
        tokens = context_tokens if context_tokens is not None else count_tokens(messages, None, model_id, None)
        if tokens < threshold:
            return False
        logger.debug(
            f"Auto-compact threshold hit: {tokens:,} tokens "
            f">= {threshold:,} (window={context_window:,}"
            f"{f', cap={self.compact_token_limit:,}' if isinstance(self.compact_token_limit, int) and self.compact_token_limit > 0 else ''})"
        )
        return True

    async def auto_compact(
        self,
        messages: List["Message"],
        model: Optional[Any] = None,
        force: bool = False,
        working_memory: Optional[Any] = None,
        custom_instructions: Optional[str] = None,
        keep_trailing_turn: bool = True,
        notes_request: Optional[List["Message"]] = None,
        trigger: str = "auto",
        notes_model: Optional[Any] = None,
        degraded_notes_only: bool = False,
    ) -> bool:
        """Layer 2: install a fresh context window. No LLM summary.

        ``working_memory`` is accepted for legacy compatibility.
        ``custom_instructions``, when provided (e.g. from ``request_compact``
        milestone focus), is forwarded to ``author_session_notes`` so the
        handover preserves requested details. ``keep_trailing_turn`` is True
        for auto-compact / ``/compact`` so the pending question survives.

        ``notes_request`` is the window as the model last saw it (system
        prompt included, so the request reads the prompt cache). When given,
        ``notes_model`` (default ``model``) first rewrites the session notes
        file from it
        (``author_session_notes``). None for the cuts where that request
        cannot work: after a ``prompt_too_long`` rejection the same prompt
        would be rejected again, and before a cross-provider fallback the
        window still carries the failed provider's checkpoint.

        ``model`` sizes the new window; ``notes_model`` is the one that
        answered the request ``notes_request`` replays. They differ after a
        fallback answered or ``/model`` switched: the window is about to be
        served by ``model``, but only the answering model has the prefix cached.

        ``trigger`` goes onto the ``compact_boundary`` row: ``"manual"`` from
        ``apply_idle_compact`` (the user's ``/compact``), ``"milestone"`` from
        model-requested turn-end compaction, else ``"auto"``.
        """
        if not force and not self.should_auto_compact(messages, model):
            return False

        logger.info("Auto-compact triggered: starting a new context window")

        agent = self._agent_of(model)
        slog = agent._session_log if agent is not None else None
        notes_path = notes_path_for(slog)
        self.last_notes_authored = False
        writer = notes_model if notes_model is not None else model
        context_window = 0
        if model is not None and isinstance(model.context_window, int):
            context_window = model.context_window
        working = working_context_window(context_window, self.compact_token_limit)

        async def _write_notes(target_model: Any) -> bool:
            kwargs: Dict[str, Any] = {}
            if custom_instructions:
                kwargs["custom_instructions"] = custom_instructions
            if degraded_notes_only:
                kwargs["degraded_only"] = True
            if working > 0:
                kwargs["working_window"] = working
            return (
                await author_session_notes(notes_request, target_model, notes_path, **kwargs)
                is not None
            )

        if notes_request is not None and writer is not None:
            if writer is model:
                self.last_notes_authored = await _write_notes(writer)
            else:
                # Its HTTP client can belong to an earlier turn's event loop
                # (a fallback copy is never closed, and the CLI runs each turn
                # on a fresh loop), so the request goes through a copy with none.
                side = writer.detached_copy()
                try:
                    self.last_notes_authored = await _write_notes(side)
                finally:
                    await side.close_client()
            if (
                not self.last_notes_authored
                and not degraded_notes_only
                and writer is not model
                and model is not None
            ):
                # The answering model can be gone (credentials, quota, a
                # fallback that only stood in for one call). A cold request on
                # the model that serves next still beats a digest-only cut.
                logger.warning(
                    f"Session notes on {writer.id} failed; retrying on {model.id} without the cached prefix"
                )
                self.last_notes_authored = await _write_notes(model)

        toc_entries: List[Tuple[int, str]] = []
        if slog is not None:
            toc_entries = slog.window_toc(limit=20)
        elif self._window_toc:
            toc_entries = list(self._window_toc[-20:])

        # Resume creates a fresh CompressionManager starting at 0; advance past
        # every prior compact_boundary (including untitled ones) so window_id is
        # monotonic across resumes.
        max_log_wid = slog.last_window_id() if slog is not None else 0
        self.window_id = max(self.window_id, max_log_wid) + 1
        self.reminder_claimed = False

        tokens_left = working if working else context_window
        model_id = model.id if model is not None else "gpt-4o"

        if keep_trailing_turn:
            tail_start = trailing_user_turn_start(messages)
            covered = [m for m in messages[:tail_start] if m.role != "system"]
        else:
            covered = [m for m in messages if m.role != "system"]
        covered_hash = _covered_prefix_hash(covered)
        keep_budget = recent_keep_budget(working or context_window, self.keep_recent_tokens)
        recent_text, _recent_cut = build_recent_context(
            covered, budget_tokens=keep_budget, model_id=model_id,
        )
        active_work = build_active_work_snapshot(agent)
        # Keep every covered turn indexed in <dropped_span> (bounded by _DIGEST_BUDGET)
        # so turns carried verbatim in <recent_context> still survive in carried_rows
        # across subsequent window cuts after they age out of <recent_context>.
        notes_text, dropped_span = rollover_handover(covered, notes_path)
        window_topic = _derive_window_topic(notes_text, covered)
        if window_topic:
            self._window_toc.append((self.window_id, window_topic))
            if len(self._window_toc) > 20:
                self._window_toc = self._window_toc[-20:]
            toc_entries = [*toc_entries, (self.window_id, window_topic)][-20:]

        start_new_context_window(
            messages,
            window_id=self.window_id,
            tokens_left=tokens_left,
            notes_path=notes_path,
            notes_text=notes_text,
            recent_context=recent_text,
            active_work=active_work,
            dropped_span=dropped_span,
            keep_trailing_turn=keep_trailing_turn,
            window_toc=toc_entries,
        )

        self.stats["auto_compact_count"] = self.stats.get("auto_compact_count", 0) + 1
        logger.info(
            f"New context window {self.window_id} installed, "
            f"{len(messages)} messages remain"
        )

        try:
            if slog is not None:
                slog.append_compact_boundary(
                    "",
                    model=model.id if model is not None else None,
                    covered_prefix_hash=covered_hash,
                    window_id=self.window_id,
                    trigger=trigger,
                    notes_path=notes_path,
                    window_topic=window_topic,
                )
                tail = [m for m in messages if m.role != "system"]
                slog.append_post_compact_messages(tail)
                logger.debug("Empty compact boundary + new-window tail written")
        except Exception as cb_err:
            logger.warning(f"Failed to write compact boundary: {cb_err}")

        from agentica.agent.base import Agent
        if isinstance(agent, Agent):
            agent.reset_window_pins()

        return True

    @staticmethod
    def _agent_of(model: Optional[Any]) -> Optional[Any]:
        """Resolve the Agent behind a Model, or None if it's gone."""
        ref = model._agent_ref if model is not None else None
        return ref() if ref is not None else None

    def get_stats(self) -> Dict[str, Any]:
        """Get compression statistics."""
        return dict(self.stats)


async def apply_idle_compact(
    agent: Any,
    *,
    custom_instructions: Optional[str] = None,
    trigger: str = "manual",
) -> bool:
    """CLI / Web ``/compact``: empty window; preamble waits for the next turn.

    Mid-turn auto / reactive compact keeps the pending question
    (``keep_trailing_turn=True``). An idle slash/Web compact has no pending
    question — keeping the last answered turn would leave the oil-gauge on
    yesterday's user message, not on the next request.
    """
    wm = agent.working_memory
    if wm is None:
        return False
    if not wm.messages:
        return False
    cm = agent.tool_config.compression_manager if agent.tool_config else None
    if cm is None:
        return False
    # After /model the window was last answered by the previous model, and
    # only that model has its prefix cached. The notes go there, on the
    # history as it last sent it: rewriting it for the new model first (signed
    # thinking dropped, tool rounds reshaped) would change the very bytes the
    # cache holds. The rewrite still happens at the next run on the new model.
    answered = agent._answered_model
    notes_model = None
    if (
        answered is not None
        and agent.model is not None
        and model_identity(answered) != model_identity(agent.model)
    ):
        notes_model = answered
    # auto_compact resolves the session log (and so the notes path) through
    # model._agent_ref, which run() binds. An idle /compact can come before
    # any run on this model: right after /resume, or after /model swapped in
    # a fresh Model object.
    if agent.model is not None:
        agent.model._agent_ref = weakref.ref(agent)
        # Without an answering model to send it to, the notes request goes to
        # agent.model like a run would; after /model the history may still be
        # the previous model's, signed thinking included. Rebinds wm.messages,
        # so it is read only after this.
        if agent.add_history_to_context and notes_model is None:
            ensure_history_portable(agent)
        agent._restore_prelude_from_session_log()
        agent.update_model()
    messages = wm.messages
    # ``wm.messages`` holds no system prompt; the notes request is built the
    # way the next turn's prefix is, so it matches what the last request sent
    # and reads its prompt cache.
    notes_request = await agent.get_messages_for_notes()
    compacted = await cm.auto_compact(
        messages,
        model=agent.model,
        force=True,
        custom_instructions=custom_instructions,
        keep_trailing_turn=False,
        notes_request=notes_request,
        trigger=trigger,
        notes_model=notes_model,
    )
    if compacted:
        wm.collapse_runs(messages)
    return compacted
