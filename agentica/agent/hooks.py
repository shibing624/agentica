# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Lifecycle hooks for Agent runs.

Two levels of hooks:
- AgentHooks: per-agent hooks (on_start, on_end), set on Agent instance
- RunHooks: global run-level hooks (on_agent_start, on_agent_end, on_llm_start,
  on_llm_end, on_tool_start, on_tool_end, on_agent_transfer), passed to run()
- ConversationArchiveHooks: auto-archives conversations to workspace after each run

These are **in-process Python observers**. Do not confuse them with the other
thing called "hooks": the *executable* kind the user declares in
``settings.hooks`` and we run as a subprocess with JSON on stdin
(``agentica/shell_hooks``, ``docs/getting-started/shell-hooks.md``). Different
mechanism, different config key, different failure modes.
"""
import asyncio
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Optional, List, Dict, Tuple

from agentica.experience import extract_state
from agentica.experience.compiler import truncate_error_text
from agentica.experience.conflicts import check_rule_conflicts
from agentica.experience.skill_upgrade import SkillEvolutionManager
from agentica.experience.learning_report import (
    LearningReport,
    LearningStatus,
    write_learning_report,
)
from agentica.compression.new_window import notes_path_for
from agentica.session.index import clip_both_ends
from agentica.model.message import Message
from agentica.prompts.memory import (
    BATCH_JUDGE_PROMPT,
    FEEDBACK_CLASSIFY_PROMPT,
    MEMORY_EXTRACT_PROMPT,
)
from agentica.tools.skill_tool import SkillTool
from agentica.utils import background_loop
from agentica.utils.log import logger


class AgentHooks:
    """Per-agent lifecycle hooks.

    Subclass and override the methods you need. Attach to an Agent via
    ``Agent(hooks=MyHooks())``.

    Example::

        class LoggingHooks(AgentHooks):
            async def on_start(self, agent, **kwargs):
                print(f"{agent.name} starting")

            async def on_end(self, agent, output, **kwargs):
                print(f"{agent.name} produced: {output}")
    """

    async def on_start(self, agent: Any, **kwargs) -> None:
        """Called when this agent begins a run."""
        pass

    async def on_end(self, agent: Any, output: Any, **kwargs) -> None:
        """Called when this agent finishes a run."""
        pass


class RunHooks:
    """Global run-level lifecycle hooks.

    These hooks observe the entire run, including LLM calls, tool calls,
    and agent transfers. Pass to ``agent.run(hooks=MyRunHooks())``.

    Example::

        class MetricsHooks(RunHooks):
            def __init__(self):
                self.event_counter = 0

            async def on_agent_start(self, agent, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: Agent {agent.name} started")

            async def on_llm_start(self, agent, messages, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: LLM call started")

            async def on_llm_end(self, agent, response, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: LLM call ended")

            async def on_tool_start(self, agent, tool_name, tool_call_id, tool_args, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: Tool {tool_name} started")

            async def on_tool_end(self, agent, tool_name, tool_call_id, tool_args, result, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: Tool {tool_name} ended")

            async def on_agent_transfer(self, from_agent, to_agent, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: Transfer from {from_agent.name} to {to_agent.name}")

            async def on_agent_end(self, agent, output, **kwargs):
                self.event_counter += 1
                print(f"#{self.event_counter}: Agent {agent.name} ended")
    """

    # Hooks with parallelizable=True can run concurrently via asyncio.gather
    # in _CompositeRunHooks.on_agent_end. Set to False for hooks that must
    # run after all parallel hooks complete (e.g. skill spawning).
    parallelizable: bool = True

    async def on_agent_start(self, agent: Any, **kwargs) -> None:
        """Called when any agent begins execution within this run."""
        pass

    async def on_agent_end(self, agent: Any, output: Any, **kwargs) -> None:
        """Called when any agent finishes execution within this run."""
        pass

    async def on_llm_start(
        self,
        agent: Any,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> None:
        """Called before each LLM API call."""
        pass

    async def on_llm_end(
        self,
        agent: Any,
        response: Any = None,
        **kwargs,
    ) -> None:
        """Called after each LLM API call returns."""
        pass

    async def on_tool_start(
        self,
        agent: Any,
        tool_name: str = "",
        tool_call_id: str = "",
        tool_args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Called before a tool begins execution."""
        pass

    async def on_tool_end(
        self,
        agent: Any,
        tool_name: str = "",
        tool_call_id: str = "",
        tool_args: Optional[Dict[str, Any]] = None,
        result: Any = None,
        is_error: bool = False,
        elapsed: float = 0.0,
        **kwargs,
    ) -> None:
        """Called after a tool finishes execution."""
        pass

    async def on_agent_transfer(
        self,
        from_agent: Any,
        to_agent: Any,
        **kwargs,
    ) -> None:
        """Called when a task is transferred from one agent to another."""
        pass

    async def on_user_prompt(
        self,
        agent: Any,
        message: str,
        **kwargs,
    ) -> Optional[str]:
        """Context to add to this turn's user message, or None.

        The in-process form of the ``UserPromptSubmit`` hook: an external memory
        store, a RAG index or a policy note returns text, and it is placed before
        the user's question next to agentica's own recall. The message itself is
        never rewritten; to refuse a prompt, use an input guardrail.
        """
        return None

    async def on_pre_compact(
        self,
        agent: Any,
        messages: Optional[List] = None,
        **kwargs,
    ) -> None:
        """Called just before context compression is triggered.

        Use for: saving state, logging, custom archival before messages are
        compressed/dropped.  Mirrors CC's PreCompact hook.
        """
        pass

    async def on_post_compact(
        self,
        agent: Any,
        messages: Optional[List] = None,
        **kwargs,
    ) -> None:
        """Called right after context compression completes.

        ``messages`` is the compressed result (may be much shorter than before).
        Use for: post-compression analytics, re-injecting critical context.
        Mirrors CC's PostCompact hook.
        """
        pass

    async def flush_pending(self, agent: Any, **kwargs) -> None:
        """Drain any pending buffered work for this hook.

        Called by ``Agent.flush_pending()`` so SDK integrators can guarantee
        that boundary-triggered work (memory extraction, batched correction
        judge, etc.) runs before the process exits — instead of losing
        whatever is still sitting in an in-memory buffer.

        Default is a no-op; override in hooks that maintain cross-run
        buffers (``MemoryExtractHooks``, ``ExperienceCaptureHooks``).
        """
        pass


class ConversationArchiveHooks(RunHooks):
    """RunHooks that auto-archives conversations to workspace after each agent run.

    Captures user input and agent output from each run and appends them to
    the daily conversation archive in the workspace.

    Usage::

        from agentica.agent.hooks import ConversationArchiveHooks

        hooks = ConversationArchiveHooks()
        response = await agent.run("Hello", config=RunConfig(hooks=hooks))
    """

    def __init__(self):
        pass

    async def on_agent_end(self, agent: Any, output: Any, **kwargs) -> None:
        """Archive conversation after agent completes.

        Reads agent.run_input directly (set by Runner before on_agent_end).
        """
        workspace = agent.workspace
        if workspace is None:
            return

        messages_to_archive = []

        # Read run_input directly — Runner sets it before calling on_agent_end
        run_input = agent.run_input
        if run_input and isinstance(run_input, str):
            messages_to_archive.append({"role": "user", "content": run_input})

        # Collect agent output
        if output and isinstance(output, str):
            messages_to_archive.append({"role": "assistant", "content": output})

        if not messages_to_archive:
            return

        try:
            session_id = agent.run_id
            filepath = await workspace.archive_conversation(messages_to_archive, session_id=session_id)
            logger.debug(f"Conversation saved to {filepath}")
        except Exception as e:
            logger.warning(f"Failed to archive conversation: {e}")


class MemoryExtractHooks(RunHooks):
    """Boundary-triggered memory extraction.

    Per-turn behavior is zero-cost: completed turns are appended to a
    per-session in-memory buffer. The LLM extraction runs only when the
    buffer is flushed, which happens on two boundaries:

      1. Every ``every_n_turns`` turns (default 10).
      2. ``on_pre_compact`` — context is about to be summarized/dropped,
         so we extract whatever is buffered before it's lost.

    Plus a cross-process frequency cap (``min_seconds_between``) so two
    parallel agents in the same ``~/.agentica/`` don't both extract at the
    same wall-clock second.

    If the LLM already called ``save_memory`` during the buffered window,
    the extraction is skipped — the model has already self-curated.

    Usage::

        hooks = MemoryExtractHooks(every_n_turns=10, min_seconds_between=60)
        response = await agent.run("Hello", config=RunConfig(hooks=hooks))
    """

    # Prompt for the memory extraction sub-call. See
    # ``agentica.prompts.memory`` for the markdown source.
    _EXTRACT_PROMPT = MEMORY_EXTRACT_PROMPT

    _STATE_SLOT = "memory_extract"

    # Hard cap on per-session buffer size. With the idle gate, a session
    # that never satisfies `min_seconds_between` would otherwise let the
    # buffer grow unboundedly. We keep the most recent _MAX_BUFFER_TURNS
    # turns and drop older ones (FIFO) — they are the least likely to
    # still be the user's most relevant context.
    _MAX_BUFFER_TURNS = 50

    def __init__(
        self,
        every_n_turns: int = 10,
        min_seconds_between: int = 60,
        background: bool = True,
        timeout: float = 60.0,
    ):
        """
        Args:
            every_n_turns: Flush the buffer through the LLM every N turns.
                0 disables periodic extraction (on_pre_compact still flushes).
            min_seconds_between: Cross-process frequency cap; skip when the
                previous extraction was less than N seconds ago. 0 disables.
            background: Run periodic extraction as a fire-and-forget task so
                the user's turn returns immediately. ``on_pre_compact`` and
                ``flush_pending`` always run synchronously (data-loss
                boundaries). Background flushes run on a process-wide loop,
                so they outlive a ``run_sync`` turn; call ``await
                agent.flush_pending()`` from your shutdown hook to drain.
            timeout: Hard wall-clock cap on a single extraction LLM call so
                a slow/broken model can't pin a background task forever.
                On timeout the buffer is forfeited (retried next boundary).
                0 disables the cap.

        Multi-tenant note: a single ``MemoryExtractHooks`` instance is safe
        to share across users because per-session buffers are keyed by
        ``(workspace.user_id, session_id)``. Even so, every flush stamps the
        per-user idle gate using the *captured* workspace.user_id, so a
        flush only writes into the user whose buffer it is draining.
        """
        self._tool_calls: Dict[str, List[str]] = {}  # agent_id -> list of tool names called
        self._every_n_turns = max(0, int(every_n_turns))
        self._min_seconds_between = max(0, int(min_seconds_between))
        self._background = bool(background)
        self._timeout = max(0.0, float(timeout))
        # Per-session buffer of (user, assistant, save_memory_called) tuples.
        # Drained when a boundary fires; survives across runs in the same
        # (user_id, session_id) so multi-turn batching works without
        # cross-tenant collisions when one hooks instance is shared.
        self._buffers: Dict[Tuple[str, str], List[Tuple[str, str, bool]]] = {}
        # In-flight background flush tasks. Tracked so ``flush_pending``
        # can ``await`` them on SDK shutdown — and so a long-running
        # background task survives Python's task-GC (asyncio only holds a
        # weak ref). Tasks self-discard via ``add_done_callback``.
        self._pending_tasks: set = set()
        # notes path -> the notes text last mined, so a rollover that left the
        # file as it was (reactive compact, notes rewrite failed) costs nothing.
        self._mined_notes: Dict[str, str] = {}

    async def on_agent_start(self, agent: Any, **kwargs) -> None:
        self._tool_calls[agent.agent_id] = []

    async def on_tool_end(self, agent: Any, tool_name: str = "", **kwargs) -> None:
        """Track tool calls to detect if save_memory was already used."""
        agent_id = agent.agent_id
        if agent_id not in self._tool_calls:
            self._tool_calls[agent_id] = []
        self._tool_calls[agent_id].append(tool_name)

    @staticmethod
    def _session_key(workspace: Any, agent: Any) -> Tuple[str, str]:
        """Buffer key: (user_id, session_id_or_agent_id).

        Including user_id prevents cross-tenant collisions when one hooks
        instance is shared and two distinct users happen to mint the same
        session_id.
        """
        return (workspace.user_id, agent.session_id or agent.agent_id)

    async def on_agent_end(self, agent: Any, output: Any, **kwargs) -> None:
        """Buffer the turn; flush through the LLM when boundary policy says so."""
        agent_id = agent.agent_id
        tool_calls = self._tool_calls.pop(agent_id, [])

        workspace = agent.workspace
        if workspace is None:
            return

        run_input = agent.run_input
        user_msg = run_input if isinstance(run_input, str) else ""
        assistant_msg = output if isinstance(output, str) else ""
        if not user_msg and not assistant_msg:
            return

        session_key = self._session_key(workspace, agent)
        save_memory_called = "save_memory" in tool_calls
        buf = self._buffers.setdefault(session_key, [])
        buf.append((user_msg, assistant_msg, save_memory_called))
        # FIFO cap: drop oldest when over the hard limit so a long-idle
        # session can't pin unbounded memory waiting for the next flush.
        if len(buf) > self._MAX_BUFFER_TURNS:
            del buf[: len(buf) - self._MAX_BUFFER_TURNS]

        # Periodic boundary: only flush if we've accumulated N turns AND
        # the per-user frequency cap allows it. Both gates are intentional —
        # every_n_turns bounds work-per-session; min_seconds_between bounds
        # work-per-wallclock for this user_id. The gate is process-local
        # and keyed by workspace.user_id so concurrent tenants never
        # suppress each other.
        if self._every_n_turns == 0 or len(buf) < self._every_n_turns:
            return
        if extract_state.should_skip(workspace.user_id, self._STATE_SLOT, self._min_seconds_between):
            logger.debug(
                "Memory extraction skipped: last run within %ds window",
                self._min_seconds_between,
            )
            return

        await self._dispatch_flush(agent, workspace, session_key)

    async def _dispatch_flush(
        self, agent: Any, workspace: Any, session_key: Tuple[str, str],
    ) -> None:
        """Run the periodic flush either in background or inline.

        Background path hands the flush to another loop so the user's
        turn returns immediately — a slow/broken auxiliary LLM cannot block
        the main dialogue. It runs on the process-wide background loop, not
        the turn's loop: sync callers (the CLI) close the turn's loop right
        after ``on_agent_end``, which used to cancel the extraction before
        its LLM call. ``asyncio.wait_for`` caps a hung HTTP connection.
        """
        # Take the batch now: if the background task popped it once it got
        # scheduled, a ``flush_pending`` arriving first would find it still
        # buffered and extract it a second time on the turn's model.
        buf = self._buffers.pop(session_key, [])
        if not self._background:
            await self._flush_with_timeout(agent, workspace, session_key, buf)
            return
        future = background_loop.submit(
            self._flush_with_timeout(agent, workspace, session_key, buf, detach_model=True)
        )
        self._pending_tasks.add(future)
        future.add_done_callback(self._pending_tasks.discard)

    async def _flush_with_timeout(
        self, agent: Any, workspace: Any, session_key: Tuple[str, str],
        buf: List[Tuple[str, str, bool]], detach_model: bool = False,
    ) -> None:
        """Wrap ``_flush`` with a hard wall-clock cap. Errors are swallowed
        with a warning — this is a background best-effort path."""
        try:
            if self._timeout > 0:
                await asyncio.wait_for(
                    self._flush(agent, workspace, session_key, buf, detach_model=detach_model),
                    timeout=self._timeout,
                )
            else:
                await self._flush(agent, workspace, session_key, buf, detach_model=detach_model)
        except asyncio.TimeoutError:
            logger.warning(
                "Memory extraction timed out after %.1fs (session=%s); buffer forfeited",
                self._timeout, session_key,
            )
        except asyncio.CancelledError:
            # Don't swallow cancellation — sync wrapper loop close needs to propagate.
            raise
        except Exception as e:
            logger.warning(f"Memory extraction background task failed: {e}")

    async def on_pre_compact(self, agent: Any, messages=None, **kwargs) -> None:
        """Context is about to be compressed — extract anything we have buffered first."""
        await self.flush_pending(agent)

    async def flush_pending(self, agent: Any, **kwargs) -> None:
        """Drain THIS agent's buffer + await any background extractions still in flight.

        Two callers: ``on_pre_compact`` (last chance before context
        compression drops data) and ``Agent.flush_pending`` (SDK shutdown
        hook). Both want "force flush regardless of cooldown" — the
        ``min_seconds_between`` cap is for periodic noise reduction, not
        for data-loss prevention.

        Buffer drain is scoped to a single (user_id, session_id) — other
        tenants' buffers are untouched. But pending background tasks are
        process-global (we don't track which user spawned which task), so
        ``await``ing them on shutdown drains everyone's in-flight work
        before the process exits, which is what SDK callers want.
        """
        workspace = agent.workspace
        if workspace is None:
            return
        session_key = self._session_key(workspace, agent)
        buf = self._buffers.pop(session_key, [])
        if buf:
            # Force-flush this session's buffer SYNCHRONOUSLY (don't race
            # with a background task on the same buffer — we just popped it).
            await self._flush_with_timeout(agent, workspace, session_key, buf)
        # Snapshot — futures self-remove from the set via done_callback.
        await background_loop.wait_all(list(self._pending_tasks))

    async def _flush(
        self, agent: Any, workspace: Any, session_key: Tuple[str, str],
        buf: List[Tuple[str, str, bool]], detach_model: bool = False,
    ) -> None:
        """Run one LLM extraction over ``buf``, a batch already taken from ``session_key``.

        ``detach_model``: the flush runs on the background loop, so it uses its
        own copy of the model — the agent's copy holds a client bound to the
        turn's loop, which the Runner closes when the turn ends.
        """
        if not buf:
            return

        if not agent.long_term_memory_config.auto_extract_memory:
            return

        parts: List[str] = []
        archive_messages: List[Dict[str, str]] = []
        for user_msg, assistant_msg, _ in buf:
            if user_msg:
                parts.append(f"User: {user_msg}")
                archive_messages.append({"role": "user", "content": user_msg})
            if assistant_msg:
                parts.append(f"Assistant: {assistant_msg}")
                archive_messages.append({"role": "assistant", "content": assistant_msg})
        conversation_text = "\n\n".join(parts)

        # Cheap floor: a single trivial turn ("hi" / "ok") still rolls up to
        # a tiny conversation_text; not worth a sub-LLM round trip.
        if len(conversation_text) < 200:
            return

        evidence_refs = await self._archive_extract_evidence(
            workspace, archive_messages, session_key[1],
        )

        # If any turn in the window already called save_memory, the model
        # self-curated — skip the LLM extraction call, while keeping the raw
        # conversation archive written above so search_memory can still find it.
        if any(save_called for _, _, save_called in buf):
            logger.debug(
                "Skipping memory extraction: save_memory called within batch (session=%s, turns=%d)",
                session_key, len(buf),
            )
            return

        await self._extract_with_aux_model(
            agent, workspace, conversation_text, evidence_refs, detach_model,
        )

    async def _extract_with_aux_model(
        self,
        agent: Any,
        workspace: Any,
        text: str,
        evidence_refs: List[str],
        detach_model: bool,
    ) -> None:
        model = agent.resolve_auxiliary_model("memory_extract")
        if model is None:
            return

        # Aux models are often much smaller than the main context window
        # (e.g. main 1M, aux 128k). Cap the transcript to the aux window so
        # extraction fails closed with a truncated recent slice instead of a
        # silent context_length_exceeded on the side call.
        text = self._fit_text_to_model(model, text)
        origin = agent.work_dir or os.getcwd()
        if not detach_model:
            await self._extract_and_save(
                model, workspace, text, evidence_refs=evidence_refs, origin_work_dir=origin,
            )
            return
        model = model.detached_copy()
        try:
            await self._extract_and_save(
                model, workspace, text, evidence_refs=evidence_refs, origin_work_dir=origin,
            )
        finally:
            await model.close_client()

    async def on_post_compact(self, agent: Any, messages=None, **kwargs) -> None:
        """Mine the session notes the window rollover just rewrote.

        In long sessions the model keeps its working facts (service ports,
        shared paths, measured results) in ``<session>.notes.md`` instead of
        calling ``save_memory``, and that file belongs to one session:
        nothing else ever reads it. Each rollover is when it is freshest.
        The buffered turns were already flushed by ``on_pre_compact``.
        """
        workspace = agent.workspace
        if workspace is None or not agent.long_term_memory_config.auto_extract_memory:
            return
        notes_path = notes_path_for(agent._session_log)
        if notes_path is None or not Path(notes_path).is_file():
            return
        notes = Path(notes_path).read_text(encoding="utf-8").strip()
        if not notes or self._mined_notes.get(notes_path) == notes:
            return
        self._mined_notes[notes_path] = notes
        text = f"Session notes the assistant kept during a long task:\n\n{notes}"
        if not self._background:
            await self._extract_with_aux_model(agent, workspace, text, [notes_path], False)
            return
        future = background_loop.submit(
            self._extract_notes_with_timeout(agent, workspace, text, notes_path)
        )
        self._pending_tasks.add(future)
        future.add_done_callback(self._pending_tasks.discard)

    async def _extract_notes_with_timeout(
        self, agent: Any, workspace: Any, text: str, notes_path: str,
    ) -> None:
        try:
            await asyncio.wait_for(
                self._extract_with_aux_model(agent, workspace, text, [notes_path], True),
                timeout=self._timeout or None,
            )
        except asyncio.TimeoutError:
            logger.warning("Memory extraction from session notes timed out after %.1fs", self._timeout)
        except Exception as e:
            logger.warning(f"Memory extraction from session notes failed: {e}")

    async def _archive_extract_evidence(
        self,
        workspace: Any,
        archive_messages: List[Dict[str, str]],
        session_id: str,
    ) -> List[str]:
        """Persist the extraction window so auto_extract candidates keep a trail.

        ``Workspace.archive_conversation`` is always defined; tests that pass a
        MagicMock workspace skip this because that mock is not a coroutine.
        """
        if not archive_messages:
            return []
        if not inspect.iscoroutinefunction(workspace.archive_conversation):
            return []
        try:
            archive_path = await workspace.archive_conversation(
                archive_messages,
                session_id=f"{session_id}:memory_extract",
            )
            return [str(Path(archive_path).relative_to(workspace.path))]
        except (OSError, ValueError) as e:
            logger.warning("Memory extraction evidence archive failed: %s", e)
            return []

    # Rough chars/token, and the share of the aux window the transcript may
    # occupy (the rest pays for the extract prompt and the reply).
    _CHARS_PER_TOKEN = 4
    _EXTRACT_INPUT_SHARE = 0.4
    # Ceiling independent of the window: a million-token aux model would
    # otherwise be handed millions of characters to mine a handful of facts.
    _EXTRACT_MAX_CHARS = 200_000

    @classmethod
    def _fit_text_to_model(cls, model: Any, text: str) -> str:
        """Keep the most recent characters that fit the model's context window.

        Prefer the tail — recent turns are what extraction should capture.
        """
        max_chars = min(
            int(model.context_window * cls._CHARS_PER_TOKEN * cls._EXTRACT_INPUT_SHARE),
            cls._EXTRACT_MAX_CHARS,
        )
        if len(text) <= max_chars:
            return text
        # Indexed from the front: text[-0:] would return the whole string.
        return text[len(text) - max_chars:]

    async def _extract_and_save(
        self,
        model: Any,
        workspace: Any,
        conversation_text: str,
        evidence_refs: Optional[List[str]] = None,
        origin_work_dir: Optional[str] = None,
    ) -> None:
        """Run the LLM extraction call and persist results.

        Stamps the idle gate only after the LLM call returns successfully.
        A failed call (LLM down, JSON error) does not consume the
        ``min_seconds_between`` window, so the next boundary may retry
        immediately instead of forfeiting a whole cooldown period.
        """
        extract_messages = [
            Message(role="user", content=self._EXTRACT_PROMPT + conversation_text),
        ]

        try:
            model_response = await model.response(extract_messages)
            if not model_response or not model_response.content:
                return
            extract_state.stamp(workspace.user_id, self._STATE_SLOT)

            # Parse JSON array from response
            text = model_response.content.strip()
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            memories = json.loads(text)
            if not isinstance(memories, list) or not memories:
                return

            for mem in memories:
                if not isinstance(mem, dict):
                    continue
                title = mem.get("title", "").strip()
                content = mem.get("content", "").strip()
                mem_type = mem.get("type", "project").strip()
                if not title or not content:
                    continue
                if mem_type not in ("user", "project", "reference"):
                    mem_type = "project"

                await workspace.write_memory_entry(
                    title=title,
                    content=content,
                    memory_type=mem_type,
                    source="auto_extract",
                    evidence_refs=evidence_refs or None,
                    origin_work_dir=origin_work_dir,
                )
                logger.debug(f"Auto-extracted memory: {title} (type: {mem_type})")

        except json.JSONDecodeError as e:
            logger.debug(f"Memory extraction: LLM returned invalid JSON: {e}")
        except Exception as e:
            logger.warning(f"Memory extraction failed: {e}")


class IntentTrackHooks(RunHooks):
    """Queue finished turns for the intent tracker; run it every N turns.

    The queue lives in the cross-session index (SQLite), not in this object:
    a session that exits before its batch runs leaves the turns there, and
    the next session in the same project processes them on its first turn
    (``session_recall.drain_stale_pending``). ``on_pre_compact`` and
    ``flush_pending`` process this session's queue synchronously.
    """

    # Reply text kept per queued turn; the outcome is usually at the end.
    _ASSISTANT_MAX_CHARS = 3_000

    def __init__(self, every_n_turns: int = 3, timeout: float = 60.0):
        self._every_n_turns = max(1, int(every_n_turns))
        self._timeout = max(0.0, float(timeout))
        self._pending_tasks: set = set()

    async def on_agent_end(self, agent: Any, output: Any, **kwargs) -> None:
        slog = agent._session_log
        index = slog.search_index if slog is not None else None
        if index is None or not isinstance(agent.run_input, str) or not agent.run_input.strip():
            return
        users = [m for m in agent.run_response.messages or [] if m.role == "user"]
        if users and users[-1].automated:
            return
        reply = output if isinstance(output, str) else ""
        queued = index.add_pending(
            slog.session_id, slog.cwd, agent.run_input,
            clip_both_ends(reply, self._ASSISTANT_MAX_CHARS),
        )
        if queued < self._every_n_turns:
            return
        from agentica.memory.intents import process_pending_intents

        future = background_loop.submit(
            process_pending_intents(
                index, agent.resolve_auxiliary_model("intent_track"), slog.session_id, self._timeout,
            )
        )
        self._pending_tasks.add(future)
        future.add_done_callback(self._pending_tasks.discard)

    async def on_pre_compact(self, agent: Any, messages=None, **kwargs) -> None:
        await self.flush_pending(agent)

    async def flush_pending(self, agent: Any, **kwargs) -> None:
        await background_loop.wait_all(list(self._pending_tasks))
        slog = agent._session_log
        index = slog.search_index if slog is not None else None
        if index is None:
            return
        from agentica.memory.intents import process_pending_intents

        await process_pending_intents(
            index, agent.resolve_auxiliary_model("intent_track"), slog.session_id, self._timeout,
        )


class ExperienceCaptureHooks(RunHooks):
    """Capture tool failures, user corrections, and success patterns.

    Tool errors and success patterns are captured deterministically (zero LLM cost).
    User corrections are classified by an auxiliary LLM model for accuracy —
    keyword matching is too fragile for nuanced human feedback.

    Persists experiences to workspace at on_agent_end for cross-session learning.

    Delegates to three experience-layer classes:
    - ExperienceEventStore: append-only raw event persistence
    - ExperienceCompiler: pure/stateless compilation (errors/successes -> cards)
    - CompiledExperienceStore: card CRUD, lifecycle, sync

    Usage::

        from agentica.agent.hooks import ExperienceCaptureHooks
        from agentica.agent.config import ExperienceConfig

        hooks = ExperienceCaptureHooks(ExperienceConfig())
        response = await agent.run("Hello", config=RunConfig(hooks=hooks))
    """

    parallelizable = False

    # Hard cap on the per-session judge buffer. With idle-gate throttling
    # the buffer may keep growing while we wait for the cooldown to clear;
    # the cap drops the oldest turns (FIFO) so a long-running session
    # cannot pin unbounded memory or feed a giant prompt to the LLM once
    # it finally flushes.
    _MAX_JUDGE_BUFFER_TURNS = 50

    # LLM prompt for feedback classification (markdown in
    # ``agentica.prompts.memory``).
    _FEEDBACK_CLASSIFY_PROMPT = FEEDBACK_CLASSIFY_PROMPT

    _RULE_PREFIX_PATTERNS = (
        re.compile(
            r"(?is)(?:^|[。.!?\n]\s*)(?:the\s+rule\s+is|remember(?:\s+this)?|remember|记住|规则(?:是)?)[：:\s]+"
            r"[\"'“”‘’]?(?P<rule>.+?)[\"'“”‘’]?\s*$"
        ),
        re.compile(r"(?is)(?P<rule>(?:下次|以后)请先.+)$"),
        re.compile(r"(?is)(?P<rule>不要再.+)$"),
        re.compile(r"(?is)(?P<rule>必须先.+再.+)$"),
        re.compile(r"(?is)(?P<rule>always\s+.+\s+before\s+.+)$"),
        re.compile(r"(?is)(?P<rule>never\s+.+)$"),
    )
    _STRONG_NEGATIVE_PATTERNS = (
        re.compile(r"(?i)\byou made a mistake\b"),
        re.compile(r"(?i)\byou are wrong\b"),
        re.compile(r"(?i)\bthat(?:'s| is) incorrect\b"),
        re.compile(r"(?i)\bwrong\b"),
        re.compile(r"你犯错了"),
        re.compile(r"你又错了"),
        re.compile(r"这不对"),
        re.compile(r"不对"),
        re.compile(r"太蠢了"),
    )

    def __init__(self, config: Any):
        self._config = config
        # Per-agent state (keyed by agent_id)
        self._tool_errors: Dict[str, List[Dict]] = {}
        self._tool_successes: Dict[str, List[Dict]] = {}
        self._last_assistant_output: Dict[str, Optional[str]] = {}
        self._skills_used: Dict[str, set] = {}  # agent_id -> set of skill names loaded via get_skill_info
        self._correction_detected: Dict[str, bool] = {}  # agent_id -> True if correction persisted this run
        # Cache for the tool_recovery gate. Keyed by workspace events.jsonl
        # path; value is (last_seen_size, set_of_failed_tool_names). Avoids
        # rescanning the entire jsonl on every on_agent_end. Refreshed when
        # the file has grown since last lookup.
        self._failed_tools_cache: Dict[str, Tuple[int, set]] = {}
        # Per-session buffer of (user_msg, previous_assistant, original_task)
        # tuples for the batched judge LLM call. Keyed by
        # (workspace.user_id, session_or_agent_id) so a hooks instance shared
        # across users cannot leak turns into the wrong tenant's batch.
        # The cheap prefilter (explicit rule prefix + strong negation) still
        # fires per-turn so explicit corrections aren't delayed; only the
        # LLM fall-through is batched.
        self._judge_buffers: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {}
        # In-flight background judge tasks — same semantics as
        # MemoryExtractHooks._pending_tasks. Drained by flush_pending().
        self._pending_judge_tasks: set = set()

    async def on_agent_start(self, agent: Any, **kwargs) -> None:
        """Initialize per-agent capture state."""
        aid = agent.agent_id
        self._tool_errors[aid] = []
        self._tool_successes[aid] = []
        self._last_assistant_output[aid] = None
        self._skills_used[aid] = set()
        self._correction_detected[aid] = False

    @staticmethod
    def _extract_original_task(agent: Any) -> str:
        """Best-effort extraction of the user-facing task for this run.

        Read at ``on_agent_end`` time because the Runner sets
        ``agent.run_input`` only just before invoking ``on_agent_end`` —
        it is None during ``on_agent_start``. Multi-task aggregation
        (one card touched by N runs) happens in CompiledExperienceStore,
        so per-run capture here is enough.

        Order of preference:
            1. ``agent.run_input`` if it is a non-empty string
            2. ``agent.run_input["content"]`` if it is a Message-dict
            3. First user-role message in ``agent.working_memory.messages``
            4. Empty string (caller treats it as "unknown")
        """
        run_input = getattr(agent, "run_input", None)
        if isinstance(run_input, str) and run_input.strip():
            return run_input.strip()[:500]
        if isinstance(run_input, dict):
            content = run_input.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()[:500]
        wm = getattr(agent, "working_memory", None)
        messages = getattr(wm, "messages", None) or []
        for msg in messages:
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
            content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
            if role == "user" and isinstance(content, str) and content.strip():
                return content.strip()[:500]
        return ""

    async def on_user_prompt(self, agent: Any, message: str, **kwargs) -> Optional[str]:
        """No-op: classification uses agent.run_input at on_agent_end time."""
        return None  # Never modify the message

    async def on_tool_end(
        self,
        agent: Any,
        tool_name: str = "",
        tool_call_id: str = "",
        tool_args: Optional[Dict[str, Any]] = None,
        result: Any = None,
        is_error: bool = False,
        elapsed: float = 0.0,
        **kwargs,
    ) -> None:
        """Record tool errors and successes."""
        aid = agent.agent_id

        if is_error and self._config.capture_tool_errors:
            result_str = truncate_error_text(str(result)) if result else ""
            self._tool_errors.setdefault(aid, []).append({
                "tool": tool_name,
                "args": tool_args or {},
                "error": result_str,
                "elapsed": elapsed,
            })
        elif not is_error and self._config.capture_success_patterns:
            self._tool_successes.setdefault(aid, []).append({
                "tool": tool_name,
                "elapsed": elapsed,
            })

        # Track generated skills only when get_skill_info returned real content.
        # After方案A: skill_tool raises on missing/disabled skills, so is_error=True
        # filters out those cases. No need to inspect the result text.
        if tool_name == "get_skill_info" and tool_args and not is_error:
            skill_name = tool_args.get("skill_name") or tool_args.get("name", "")
            if skill_name:
                self._skills_used.setdefault(aid, set()).add(skill_name)

    async def _get_past_failed_tools(self, event_store: Any) -> set:
        """Set of tool names with at least one prior ``tool_error`` event.

        Cheap path: if events.jsonl size is unchanged since the last call,
        return the cached set. Otherwise re-read the file and refresh the
        cache (size + set). Detects peer writers because any append from
        another process / hook instance grows the file.

        Note: ``tool_error`` events written earlier in the current
        ``on_agent_end`` (step 1, before step 1b runs) are visible here
        because they were already appended via ``event_store.append`` —
        which is why a tool that fails AND succeeds in the same turn
        correctly counts as a recovery.
        """
        path = event_store.events_path
        cache_key = str(path)
        try:
            current_size = path.stat().st_size
        except FileNotFoundError:
            return self._failed_tools_cache.setdefault(cache_key, (0, set()))[1]

        cached = self._failed_tools_cache.get(cache_key)
        if cached is not None and cached[0] == current_size:
            return cached[1]

        failed = {
            e.get("tool")
            for e in await event_store.read_all()
            if e.get("event_type") == "tool_error" and e.get("tool")
        }
        self._failed_tools_cache[cache_key] = (current_size, failed)
        return failed

    async def on_agent_end(self, agent: Any, output: Any, **kwargs) -> None:
        """Persist captured experiences to workspace.

        Flow: write raw events -> compile cards -> persist -> lifecycle -> sync.
        Delegates compilation to ExperienceCompiler (pure, no I/O).
        Delegates persistence to ExperienceEventStore / CompiledExperienceStore.

        Also emits a structured LearningReport (arch_v5.md Phase 2) so the
        operator can answer "did this run actually learn anything?" without
        grepping logs.
        """
        from agentica.experience.compiler import ExperienceCompiler

        # Always drain accumulated state first — even when workspace is None.
        # Without this, state leaks into the next run that DOES have a workspace.
        aid = agent.agent_id
        errors = self._tool_errors.pop(aid, [])
        successes = self._tool_successes.pop(aid, [])
        self._last_assistant_output.pop(aid, None)
        skills_used = self._skills_used.pop(aid, set())
        correction_this_run = self._correction_detected.pop(aid, False)

        workspace = agent.workspace
        if workspace is None:
            return

        # Build the LearningReport scaffold up-front so each branch below can
        # mutate counters / status as it goes. Persistence happens at the end.
        report = LearningReport(
            run_id=agent.run_id or aid,
            agent_id=aid,
            session_id=agent.session_id,
            tool_errors_captured=len(errors),
        )

        # Read run_input directly — Runner sets it before calling on_agent_end
        run_input = agent.run_input
        user_msg = run_input if isinstance(run_input, str) else None

        # Extract previous assistant message from working_memory for correction context.
        previous_assistant_text = self._get_previous_assistant_text(agent)

        # Get stores from workspace
        event_store = workspace.get_experience_event_store()
        compiled_store = workspace.get_compiled_experience_store()

        # Stamp the run's original_task on every error / success dict so the
        # downstream pure compilers (compile_tool_errors / _success_pattern)
        # can read it and embed it into CompiledCard.source_task without
        # needing extra arguments. Captured lazily here because Runner sets
        # agent.run_input only just before on_agent_end.
        original_task = self._extract_original_task(agent)
        session_id = agent.session_id or ""
        if original_task or session_id:
            for err in errors:
                if original_task:
                    err.setdefault("original_task", original_task)
                if session_id:
                    err.setdefault("session_id", session_id)
            for s in successes:
                if original_task:
                    s.setdefault("original_task", original_task)
                if session_id:
                    s.setdefault("session_id", session_id)

        # ── 1. Write raw events (pure builder + store) ──
        raw_events = ExperienceCompiler.build_raw_events(
            errors=errors,
            user_msg=user_msg,
            previous_assistant=previous_assistant_text,
            successes=successes,
            capture_corrections=self._config.capture_user_corrections,
        )
        for event in raw_events:
            if original_task:
                event["original_task"] = original_task
            await event_store.append(event)
        if raw_events:
            logger.debug(
                f"[experience] appended {len(raw_events)} raw event(s): "
                f"types={[e.get('event_type') for e in raw_events]}"
            )

        # ── 1b. Emit tool_recovery events (decoupled from skill installation) ──
        # Semantic: emit one ``tool_recovery`` per (run, tool) when a tool
        # invocation succeeds in this run AND the same tool has any prior
        # ``tool_error`` event in the workspace's events.jsonl (including
        # earlier in the very same run — failures from raw_events written
        # in step 1 above are visible here because they were already
        # appended). This is the bootstrap signal that drives
        # ``min_success_applications``; it is independent of whether any
        # skill is installed (solves the chicken-and-egg problem).
        #
        # Concurrent writers: each agent run is independent evidence of
        # recovery — two parallel agents that both succeed at write_file
        # legitimately contribute two recovery events. No lock is needed;
        # events.jsonl is append-only and the in-process cache only gates
        # the cheap path (a stat+size delta forces a refresh whenever a
        # peer has written).
        if successes and self._config.capture_success_patterns:
            failed_tools = await self._get_past_failed_tools(event_store)
            emitted_tools: set = set()
            for s in successes:
                tool = s.get("tool")
                if not tool or tool not in failed_tools or tool in emitted_tools:
                    continue
                emitted_tools.add(tool)
                recovery_event: Dict[str, Any] = {
                    "event_type": "tool_recovery",
                    "tool": tool,
                    "elapsed": s.get("elapsed", 0.0),
                }
                if original_task:
                    recovery_event["original_task"] = original_task
                await event_store.append(recovery_event)

        # ── 2. Compile and persist experience cards ──

        # 2a. Tool errors (deterministic, zero LLM cost)
        # Dedup by title: same run may produce duplicate error titles (e.g. two
        # PermissionErrors from the same tool), which would inflate repeat_count.
        error_cards = ExperienceCompiler.compile_tool_errors(errors)
        seen_titles: set = set()
        for card in error_cards:
            if card.title in seen_titles:
                continue
            seen_titles.add(card.title)
            try:
                await compiled_store.write(card)
                report.cards_written += 1
            except Exception as e:
                logger.warning(f"Failed to write tool error experience: {e}")

        # 2b. LLM-based correction classification.
        # Structural pre-filter (no keyword heuristics): a correction requires
        # a previous assistant turn to correct. First-turn messages cannot be
        # corrections by definition, so skip entirely.
        if (
            self._config.capture_user_corrections
            and user_msg
            and previous_assistant_text
        ):
            # Cheap deterministic prefilter still runs per-turn — explicit
            # rules ("下次请先…", "the rule is …") and strong negations
            # ("你错了") shouldn't wait for a batch boundary to take effect.
            prefiltered = self._prefilter_feedback_classification(user_msg)
            if prefiltered is not None:
                prefiltered["user_message"] = user_msg
                if session_id:
                    prefiltered["session_id"] = session_id
                was_correction = await self._persist_feedback_classification(
                    event_store=event_store,
                    compiled_store=compiled_store,
                    result=prefiltered,
                    threshold=self._config.feedback_confidence_threshold,
                    original_task=original_task,
                    conflict_model=self._get_classification_model(agent),
                )
                if was_correction:
                    correction_this_run = True
                    report.corrections_persisted += 1
                    report.cards_written += 1
                    rule_text = str(prefiltered.get("rule") or "").strip()
                    if rule_text:
                        agent.queue_refinement_notice(
                            f"Recorded user correction rule: {rule_text}"
                        )
            else:
                # Fall-through goes to the LLM judge — batch it. Buffer this
                # turn for a future flush (boundary policy: every_n_turns or
                # on_pre_compact). One LLM call later scans the whole window
                # for corrections, replacing N per-turn calls with 1.
                user_id = workspace.user_id
                session_key = (user_id, agent.session_id or agent.agent_id)
                jbuf = self._judge_buffers.setdefault(session_key, [])
                jbuf.append((user_msg, previous_assistant_text, original_task))
                # FIFO cap: drop oldest when over the hard limit.
                if len(jbuf) > self._MAX_JUDGE_BUFFER_TURNS:
                    del jbuf[: len(jbuf) - self._MAX_JUDGE_BUFFER_TURNS]
                model = self._get_classification_model(agent)
                if model is not None and self._should_flush_judge(user_id, session_key):
                    await self._dispatch_flush_judge(
                        model, event_store, compiled_store, session_key, user_id,
                    )

        # 2c. Success pattern
        success_card = ExperienceCompiler.compile_success_pattern(successes)
        if success_card and not errors:
            try:
                await compiled_store.write(success_card)
                report.cards_written += 1
            except Exception as e:
                logger.warning(f"Failed to write success pattern experience: {e}")

        # ── 3. Lifecycle sweep ──
        try:
            await compiled_store.run_lifecycle(
                promotion_count=self._config.promotion_count,
                promotion_window_days=self._config.promotion_window_days,
                demotion_days=self._config.demotion_days,
                archive_days=self._config.archive_days,
            )
        except Exception as e:
            logger.debug(f"Experience lifecycle sweep failed: {e}")

        # ── 3.5 Skill upgrade (after lifecycle, before sync) ──
        skill_cfg = self._config.skill_upgrade
        if skill_cfg is not None and skill_cfg.mode != "off":
            try:
                manager = SkillEvolutionManager()
                upgrade_model = self._get_classification_model(agent)
                if upgrade_model is not None:
                    gen_dir = workspace._get_user_generated_skills_dir()
                    exp_dir = workspace._get_user_experience_dir()
                    skill_tool = None
                    for tool in agent.tools or []:
                        if isinstance(tool, SkillTool):
                            skill_tool = tool
                            break
                    should_reload_generated_skills = False

                    # Phase A: try to spawn new skill from experience
                    # (draft mode only generates, shadow mode generates + installs)
                    candidates = manager.get_candidate_cards(
                        exp_dir=exp_dir,
                        min_repeat_count=skill_cfg.min_repeat_count,
                        min_tier=skill_cfg.min_tier,
                        min_distinct_sessions=skill_cfg.min_distinct_sessions,
                    )
                    logger.debug(
                        f"[skill-upgrade] scanned {exp_dir.name}/: "
                        f"{len(candidates)} candidate(s) "
                        f"(min_repeat={skill_cfg.min_repeat_count}, "
                        f"min_tier={skill_cfg.min_tier!r})"
                    )
                    if candidates:
                        existing = set(
                            [
                                d.name for d in gen_dir.iterdir()
                                if d.is_dir() and (d / "SKILL.md").exists()
                            ]
                            if gen_dir.exists() else []
                        )
                        if skill_tool is not None:
                            existing.update(skill.name for skill in skill_tool.registry.list_all())
                        spawned = await manager.maybe_spawn_skill(
                            model=upgrade_model,
                            candidates=candidates,
                            existing_skills=sorted(existing),
                            generated_skills_dir=gen_dir,
                            event_store=event_store,
                            min_success_applications=skill_cfg.min_success_applications,
                            hooks=skill_cfg.lifecycle_hooks,
                        )
                        logger.debug(
                            f"[skill-upgrade] maybe_spawn_skill → {spawned!r} "
                            f"(mode={skill_cfg.mode}, "
                            f"min_success_applications={skill_cfg.min_success_applications})"
                        )
                        # In draft mode, mark as draft instead of shadow
                        if spawned and skill_cfg.mode == "draft":
                            meta_path = gen_dir / spawned / "meta.json"
                            meta = manager.read_meta(meta_path)
                            if meta:
                                meta["status"] = "draft"
                                manager.write_meta(meta_path, meta)

                        if spawned and skill_cfg.mode == "shadow":
                            should_reload_generated_skills = True
                        if spawned:
                            report.skill_candidate = spawned
                            report.skill_state_change = (
                                "spawned_draft" if skill_cfg.mode == "draft"
                                else "spawned_shadow"
                            )
                            report.upgrade_decision = "spawned"
                            if skill_cfg.mode == "shadow":
                                agent.queue_refinement_notice(
                                    f"New generated skill `{spawned}` is now available (shadow); load it with `get_skill_info` when relevant."
                                )

                    # Phase B: record episode only for skills actually used this run
                    if skill_cfg.mode == "shadow" and skills_used and gen_dir.exists():
                        outcome = "failure" if errors or correction_this_run else "success"
                        query_text = user_msg or ""
                        for skill_dir in gen_dir.iterdir():
                            if not skill_dir.is_dir():
                                continue
                            meta = manager.read_meta(skill_dir / "meta.json")
                            skill_name = meta.get("skill_name", "")
                            if not skill_name or skill_name not in skills_used:
                                continue
                            if meta.get("status") not in ("shadow", "auto"):
                                continue
                            if skill_tool is not None:
                                loaded_skill = skill_tool.registry.get(skill_name)
                                if loaded_skill is None or loaded_skill.location != "generated":
                                    continue
                            episodes_path = skill_dir / "episodes.jsonl"
                            manager.record_episode(
                                episodes_path=episodes_path,
                                outcome=outcome,
                                query=query_text,
                                tool_errors=len(errors),
                                user_corrected=correction_this_run,
                            )
                            manager.update_meta_after_episode(
                                skill_dir / "meta.json", outcome,
                            )
                            # Phase C: checkpoint judgment
                            decision = await manager.maybe_update_skill_state(
                                model=upgrade_model,
                                skill_dir=skill_dir,
                                checkpoint_interval=skill_cfg.checkpoint_interval,
                                rollback_consecutive_failures=skill_cfg.rollback_consecutive_failures,
                                hooks=skill_cfg.lifecycle_hooks,
                            )
                            if decision is not None:
                                should_reload_generated_skills = True
                                report.skill_state_change = decision
                                report.upgrade_decision = decision
                                if decision in ("revise", "promote", "rollback"):
                                    agent.queue_refinement_notice(
                                        f"Generated skill `{skill_name}` updated (decision={decision})."
                                    )

                    if should_reload_generated_skills and skill_tool is not None:
                        skill_tool.reload_generated_skills()
                        agent.refresh_tool_system_prompts()
            except Exception as e:
                logger.debug(f"Skill upgrade check failed: {e}")
                report.mark_error(f"skill_upgrade_failed: {e}")

        # ── 4. Emit LearningReport (arch_v5.md Phase 2) ──
        if (
            report.cards_written
            or report.corrections_persisted
            or report.skill_state_change
        ):
            report.mark_learned()
        elif errors:
            report.mark_skipped("errors_observed_but_no_card_persisted")
        else:
            report.skip_reason = report.skip_reason or "nothing_actionable"

        # write_learning_report owns its own I/O fault tolerance (logs warnings,
        # returns None on failure). No outer try here -- it would only mask
        # programming bugs as silent debug noise.
        write_learning_report(workspace, report)

    @staticmethod
    def _get_previous_assistant_text(agent: Any) -> Optional[str]:
        """Get the last assistant message text from working_memory.

        At on_agent_end time, the current run's messages haven't been added
        to working_memory yet, so the last assistant message reflects previous
        runs — which is exactly what a user correction refers to.
        """
        messages = agent.working_memory.messages
        for msg in reversed(messages):
            if msg.role == "assistant" and msg.content:
                return msg.content if isinstance(msg.content, str) else str(msg.content)
        return None

    @staticmethod
    def _get_classification_model(agent: Any) -> Any:
        """Get the model for feedback classification.

        Routes via the agent's auxiliary task router ("classification" task):
        task override -> auxiliary_model -> main model.
        """
        return agent.resolve_auxiliary_model("classification")

    @staticmethod
    def _clean_prefilter_rule(text: str) -> str:
        """Trim wrapper punctuation while preserving the user's rule wording."""
        return text.strip().strip(" \t\r\n\"'“”‘’").rstrip("。.!?")

    @classmethod
    def _prefilter_feedback_classification(cls, user_message: str) -> Optional[Dict[str, Any]]:
        """Cheap deterministic prefilter for explicit rules and strong rejection signals."""
        text = user_message.strip()
        if not text:
            return None

        for pattern in cls._RULE_PREFIX_PATTERNS:
            match = pattern.search(text)
            if not match:
                continue
            rule = cls._clean_prefilter_rule(match.group("rule"))
            if not rule:
                continue
            return {
                "is_correction": True,
                "confidence": 1.0,
                "category": "workflow",
                "scope": "cross_session",
                "should_persist": True,
                "persist_target": "experience",
                "rule": rule,
                "why": "User stated an explicit reusable rule.",
                "how_to_apply": "Apply this rule on future runs when the same behavior is relevant.",
            }

        if any(pattern.search(text) for pattern in cls._STRONG_NEGATIVE_PATTERNS):
            return {
                "is_correction": True,
                "confidence": 1.0,
                "category": "rejection",
                "scope": "turn_only",
                "should_persist": False,
                "persist_target": "none",
                "rule": "",
                "why": "User explicitly rejected the assistant's behavior.",
                "how_to_apply": "",
            }

        return None

    _JUDGE_STATE_SLOT = "correction_judge"

    # Prompt for the batched judge: one call scans an entire turn window.
    _BATCH_JUDGE_PROMPT = BATCH_JUDGE_PROMPT

    def _should_flush_judge(
        self,
        user_id: str | None,
        session_key: Tuple[str, str],
    ) -> bool:
        n = self._config.judge_every_n_turns
        if n <= 0:
            return False
        if len(self._judge_buffers.get(session_key, [])) < n:
            return False
        if extract_state.should_skip(user_id, self._JUDGE_STATE_SLOT, self._config.judge_min_seconds_between):
            logger.debug(
                "Correction judge skipped: last run within %ds window",
                self._config.judge_min_seconds_between,
            )
            return False
        return True

    async def _flush_judge(
        self,
        model: Any,
        event_store: Any,
        compiled_store: Any,
        session_key: Tuple[str, str],
        user_id: str | None,
    ) -> None:
        """Drain the judge buffer for ``session_key`` and run one batched LLM scan.

        Stamps the per-user idle gate only on a successful LLM round-trip so
        a transient failure doesn't burn the cooldown window.
        """
        buf = self._judge_buffers.pop(session_key, [])
        if not buf:
            return

        # Build the window as numbered turns so the LLM can refer back by index.
        turn_lines: List[str] = []
        for idx, (user_msg, prev_asst, _) in enumerate(buf):
            turn_lines.append(
                f"--- Turn {idx} ---\n"
                f"Previous assistant: {prev_asst[:800]}\n"
                f"User: {user_msg[:800]}"
            )
        prompt = self._BATCH_JUDGE_PROMPT + "\n\n".join(turn_lines)

        try:
            response = await model.response([Message(role="user", content=prompt)])
            if not response or not response.content:
                return
            extract_state.stamp(user_id, self._JUDGE_STATE_SLOT)
            text = response.content.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            findings = json.loads(text)
            if not isinstance(findings, list):
                return
        except (json.JSONDecodeError, Exception) as e:
            logger.debug(f"Batched correction judge failed: {e}")
            return

        threshold = self._config.feedback_confidence_threshold
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            turn_idx = finding.get("turn_index")
            if not isinstance(turn_idx, int) or not (0 <= turn_idx < len(buf)):
                continue
            user_msg, _, original_task = buf[turn_idx]
            # Promote a few canonical fields so the persistence helper
            # treats this like a single-turn classification.
            finding["is_correction"] = True
            finding["user_message"] = user_msg
            await self._persist_feedback_classification(
                event_store=event_store,
                compiled_store=compiled_store,
                result=finding,
                threshold=threshold,
                original_task=original_task or "",
                conflict_model=model,
            )

    async def _dispatch_flush_judge(
        self,
        model: Any,
        event_store: Any,
        compiled_store: Any,
        session_key: Tuple[str, str],
        user_id: Optional[str],
    ) -> None:
        """Background-or-inline dispatch of the batched correction judge.

        Same design as ``MemoryExtractHooks._dispatch_flush``: the user's
        turn returns immediately under default ``judge_background=True``,
        while ``judge_timeout`` caps a single LLM call so a hung connection
        cannot pin a background task forever.
        """
        background = bool(getattr(self._config, "judge_background", True))
        if not background:
            await self._flush_judge_with_timeout(
                model, event_store, compiled_store, session_key, user_id,
            )
            return
        # Runs on the process-wide background loop with its own model copy;
        # see MemoryExtractHooks._dispatch_flush for why not the turn's loop.
        detached = model.detached_copy()

        async def _run() -> None:
            try:
                await self._flush_judge_with_timeout(
                    detached, event_store, compiled_store, session_key, user_id,
                )
            finally:
                await detached.close_client()

        future = background_loop.submit(_run())
        self._pending_judge_tasks.add(future)
        future.add_done_callback(self._pending_judge_tasks.discard)

    async def _flush_judge_with_timeout(
        self,
        model: Any,
        event_store: Any,
        compiled_store: Any,
        session_key: Tuple[str, str],
        user_id: Optional[str],
    ) -> None:
        timeout = float(getattr(self._config, "judge_timeout", 60.0) or 0.0)
        try:
            if timeout > 0:
                await asyncio.wait_for(
                    self._flush_judge(model, event_store, compiled_store, session_key, user_id),
                    timeout=timeout,
                )
            else:
                await self._flush_judge(model, event_store, compiled_store, session_key, user_id)
        except asyncio.TimeoutError:
            logger.warning(
                "Correction judge timed out after %.1fs (session=%s); buffer forfeited",
                timeout, session_key,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"Correction judge background task failed: {e}")

    async def on_pre_compact(self, agent: Any, messages=None, **kwargs) -> None:
        """Context is about to be compressed — flush the judge buffer first."""
        await self.flush_pending(agent)

    async def flush_pending(self, agent: Any, **kwargs) -> None:
        """Force-flush THIS agent's judge buffer + drain background judge tasks.

        ``on_pre_compact`` and ``Agent.flush_pending`` (SDK shutdown) both
        call this. Buffer drain is scoped to ``(user_id, session_id)``;
        pending judge tasks are drained process-wide so SDK shutdown
        guarantees no in-flight LLM call is left dangling.
        """
        workspace = agent.workspace
        if workspace is None:
            return
        session_key = (workspace.user_id, agent.session_id or agent.agent_id)
        if self._judge_buffers.get(session_key):
            model = self._get_classification_model(agent)
            if model is not None:
                event_store = workspace.get_experience_event_store()
                compiled_store = workspace.get_compiled_experience_store()
                await self._flush_judge_with_timeout(
                    model, event_store, compiled_store, session_key, workspace.user_id,
                )
        await background_loop.wait_all(list(self._pending_judge_tasks))

    @staticmethod
    async def _persist_feedback_classification(
        event_store: Any,
        compiled_store: Any,
        result: Dict[str, Any],
        threshold: float,
        original_task: str = "",
        conflict_model: Any = None,
    ) -> bool:
        """Write the classification event and persist a correction card when warranted.

        With ``conflict_model``, a written card is checked against stored
        corrections that share a term with it; contradicting pairs are marked
        on both cards (see ``agentica.experience.conflicts``).
        """
        from agentica.experience.compiler import ExperienceCompiler

        is_correction = result.get("is_correction", False)
        confidence = result.get("confidence", 0.0)
        rule = (result.get("rule") or "").strip()
        correction_key = (
            ExperienceCompiler.correction_key_from_rule(rule) if rule else ""
        )

        classify_event: Dict[str, Any] = {
            "event_type": "correction_classification",
            "is_correction": is_correction,
            "confidence": confidence,
            "should_persist": result.get("should_persist", False),
            "persist_target": result.get("persist_target", "none"),
            "user_message": result.get("user_message", "")[:300],
            "rule": rule,
            "correction_key": correction_key,
        }
        if original_task:
            classify_event["original_task"] = original_task
        await event_store.append(classify_event)

        if not is_correction or confidence < threshold:
            return False
        if not result.get("should_persist", False) or result.get("persist_target") == "none":
            return False

        if original_task and "original_task" not in result:
            result["original_task"] = original_task
        card = ExperienceCompiler.compile_correction(result)
        if card:
            path = await compiled_store.write(card)
            if conflict_model is not None:
                await check_rule_conflicts(conflict_model, compiled_store, path, rule)
            return True
        return False

    async def _classify_and_persist_feedback(
        self,
        model: Any,
        event_store: Any,
        compiled_store: Any,
        user_message: str,
        previous_assistant_text: str,
        original_task: str = "",
    ) -> bool:
        """Classify user feedback with LLM and persist if appropriate.

        Uses ExperienceCompiler for card building (pure logic).
        Delegates I/O to event_store and compiled_store.

        Returns:
            True if a correction was persisted to the experience store.
        """
        threshold = self._config.feedback_confidence_threshold
        prefetched = self._prefilter_feedback_classification(user_message)
        if prefetched is not None:
            prefetched["user_message"] = user_message
            return await self._persist_feedback_classification(
                event_store=event_store,
                compiled_store=compiled_store,
                result=prefetched,
                threshold=threshold,
                original_task=original_task,
            )

        # Title is derived deterministically from `rule` in compile_correction,
        # so we no longer need to feed existing titles back to the LLM.
        prompt = (
            self._FEEDBACK_CLASSIFY_PROMPT
            + f"Previous assistant message:\n{previous_assistant_text[:1000]}\n\n"
            + f"Current user message:\n{user_message[:1000]}\n"
        )

        try:
            response = await model.response([
                Message(role="user", content=prompt),
            ])
            if not response or not response.content:
                return False

            text = response.content.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            result = json.loads(text)
            if not isinstance(result, dict):
                return False
            result["user_message"] = user_message
            return await self._persist_feedback_classification(
                event_store=event_store,
                compiled_store=compiled_store,
                result=result,
                threshold=threshold,
                original_task=original_task,
            )

        except json.JSONDecodeError:
            logger.debug("Feedback classification: LLM returned invalid JSON")
            return False
        except Exception as e:
            logger.warning(f"Feedback classification failed ({type(e).__name__}): {e}")
            return False


class _CompositeRunHooks(RunHooks):
    """Internal wrapper that dispatches to multiple RunHooks instances.

    Used to combine auto-injected hooks (e.g. ConversationArchiveHooks)
    with user-provided hooks without requiring users to manage composition.

    Owns chain/parallel execution semantics for the lifecycle protocol:
    - on_user_prompt is chained (each hook sees the previous result)
    - on_agent_end fans out parallel-safe hooks via asyncio.gather
    - all other methods fan out sequentially

    Optional ``observer`` callable (set via ``set_observer``) is invoked
    around every leaf-hook awaitable, letting Runner attach a HookRecorder
    without re-implementing the dispatch logic. Observer signature::

        await observer(hook, hook_type, method, awaitable, base_class=..., metadata=...)

    Returns the awaitable's value. Falls back to direct ``await`` when no
    observer is set or when the leaf is itself a nested composite (in which
    case the inner composite is responsible for its own leaf recording).
    """

    def __init__(self, hooks_list: List[RunHooks]):
        self._hooks_list = hooks_list
        self._observer: Optional[Any] = None

    def set_observer(self, observer: Optional[Any]) -> None:
        """Install a per-run observer; propagate transparently to nested composites."""
        self._observer = observer
        for h in self._hooks_list:
            if isinstance(h, _CompositeRunHooks):
                h.set_observer(observer)

    async def _dispatch(
        self,
        hook: RunHooks,
        method: str,
        awaitable: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Any:
        # Nested composite owns its own leaf recording — pass the awaitable
        # straight through so it can dispatch to its own hooks_list.
        if isinstance(hook, _CompositeRunHooks) or self._observer is None:
            return await awaitable
        return await self._observer(
            hook, "run", method, awaitable,
            base_class=RunHooks, metadata=metadata,
        )

    async def on_agent_start(self, agent: Any, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(h, "on_agent_start", h.on_agent_start(agent=agent, **kwargs))

    async def on_agent_end(self, agent: Any, output: Any, **kwargs) -> None:
        parallel = [h for h in self._hooks_list if h.parallelizable]
        serial = [h for h in self._hooks_list if not h.parallelizable]
        if parallel:
            await asyncio.gather(*(
                self._dispatch(h, "on_agent_end", h.on_agent_end(agent=agent, output=output, **kwargs))
                for h in parallel
            ))
        for h in serial:
            await self._dispatch(h, "on_agent_end", h.on_agent_end(agent=agent, output=output, **kwargs))

    async def on_llm_start(self, agent: Any, messages: Optional[List[Dict[str, Any]]] = None, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_llm_start",
                h.on_llm_start(agent=agent, messages=messages, **kwargs),
            )

    async def on_llm_end(self, agent: Any, response: Any = None, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_llm_end",
                h.on_llm_end(agent=agent, response=response, **kwargs),
            )

    async def on_tool_start(self, agent: Any, tool_name: str = "", tool_call_id: str = "",
                            tool_args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        meta = {"tool_name": tool_name, "tool_call_id": tool_call_id}
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_tool_start",
                h.on_tool_start(agent=agent, tool_name=tool_name, tool_call_id=tool_call_id,
                                tool_args=tool_args, **kwargs),
                metadata=meta,
            )

    async def on_tool_end(self, agent: Any, tool_name: str = "", tool_call_id: str = "",
                          tool_args: Optional[Dict[str, Any]] = None, result: Any = None,
                          is_error: bool = False, elapsed: float = 0.0, **kwargs) -> None:
        meta = {
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "is_error": is_error,
            "tool_elapsed": elapsed,
        }
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_tool_end",
                h.on_tool_end(agent=agent, tool_name=tool_name, tool_call_id=tool_call_id,
                              tool_args=tool_args, result=result, is_error=is_error,
                              elapsed=elapsed, **kwargs),
                metadata=meta,
            )

    async def on_agent_transfer(self, from_agent: Any, to_agent: Any, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_agent_transfer",
                h.on_agent_transfer(from_agent=from_agent, to_agent=to_agent, **kwargs),
            )

    async def on_user_prompt(self, agent: Any, message: str, **kwargs) -> Optional[str]:
        parts: List[str] = []
        for h in self._hooks_list:
            r = await self._dispatch(
                h, "on_user_prompt",
                h.on_user_prompt(agent=agent, message=message, **kwargs),
            )
            if isinstance(r, str) and r.strip():
                parts.append(r.strip())
        return "\n\n".join(parts) or None

    async def on_pre_compact(self, agent: Any, messages=None, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_pre_compact",
                h.on_pre_compact(agent=agent, messages=messages, **kwargs),
            )

    async def on_post_compact(self, agent: Any, messages=None, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(
                h, "on_post_compact",
                h.on_post_compact(agent=agent, messages=messages, **kwargs),
            )

    async def flush_pending(self, agent: Any, **kwargs) -> None:
        for h in self._hooks_list:
            await self._dispatch(
                h, "flush_pending",
                h.flush_pending(agent=agent, **kwargs),
            )


class _CompositeAgentHooks(AgentHooks):
    """Internal wrapper that fans out per-agent lifecycle events to several
    ``AgentHooks`` instances.

    Lets ``Agent(hooks=[hook_a, hook_b])`` work without the caller composing
    hooks by hand. To locate a specific hook, use ``agent.find_hook(HookType)``
    rather than reaching into this wrapper's internals.

    See ``_CompositeRunHooks`` for observer semantics.
    """

    def __init__(self, hooks_list: List[AgentHooks]):
        self.hooks: List[AgentHooks] = list(hooks_list)
        self._observer: Optional[Any] = None

    def set_observer(self, observer: Optional[Any]) -> None:
        self._observer = observer
        for h in self.hooks:
            if isinstance(h, _CompositeAgentHooks):
                h.set_observer(observer)

    async def _dispatch(self, hook: AgentHooks, method: str, awaitable: Any) -> Any:
        if isinstance(hook, _CompositeAgentHooks) or self._observer is None:
            return await awaitable
        return await self._observer(
            hook, "agent", method, awaitable,
            base_class=AgentHooks, metadata=None,
        )

    async def on_start(self, agent: Any, **kwargs) -> None:
        for h in self.hooks:
            await self._dispatch(h, "on_start", h.on_start(agent=agent, **kwargs))

    async def on_end(self, agent: Any, output: Any, **kwargs) -> None:
        for h in self.hooks:
            await self._dispatch(h, "on_end", h.on_end(agent=agent, output=output, **kwargs))
