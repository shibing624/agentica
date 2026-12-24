# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Goal loop mixin for Agent — standing-goal drive + per-turn step.

Extracted from Agent so base.py keeps only the public run API surface and
thin delegation. The goal loop (set objective → run turns → evaluate → stop)
lives here, mirroring the existing PromptsMixin / ToolsMixin tradition.
"""

import inspect
import time
from typing import (
    Any,
    Callable,
    Dict,
    Optional,
    Sequence,
    Union,
    TYPE_CHECKING,
)
from agentica.model.message import Message
from agentica.run.response import RunResponse
from agentica.run.context import TaskAnchor
from agentica.session.log import SessionLog
from agentica.utils.log import logger

if TYPE_CHECKING:
    from agentica.agent.goals import GoalRunResult, GoalStepResult


#: The agent's own state that says "a completion is held back". Mirror of
#: ``agentica.notify.sink._DEFERRED_FLAG``; duplicated as a literal so the goal
#: loop can check it without importing the notify package on every run.
_NOTIFY_DEFERRED_FLAG = "_notify_completion_deferred"


def _release_notify_completion(agent: Any) -> None:
    """Tell the notify sink this goal has stopped, if a sink is even installed.

    ``goal_finished`` is imported lazily and every failure is swallowed: the
    sink is an optional observer, and its bookkeeping must never break a goal
    loop. Guarded on the flag first so the common no-sink process pays only an
    attribute read.
    """
    if agent is None or not getattr(agent, _NOTIFY_DEFERRED_FLAG, False):
        return
    try:
        from agentica.notify import goal_finished

        goal_finished(
            agent,
            session_id=getattr(agent, "session_id", None),
            work_dir=getattr(agent, "work_dir", None),
        )
    except Exception as exc:
        logger.debug(f"notify sink: completion release failed: {exc}")


class GoalMixin:
    """Standing-goal loop methods, mixed into :class:`Agent`.

    Provides ``get_goal_manager`` / ``enable_goal_tool`` / ``run_goal`` /
    ``run_goal_step``. All state lives on the host Agent instance
    (``self.goal_manager``, ``self._session_log``, ``self.task_anchor`` …),
    so the mixin needs no constructor of its own.
    """

    def get_goal_manager(
        self,
        *,
        default_turn_budget: Optional[int] = None,
        default_token_budget: Optional[int] = None,
        event_callback: Optional[Callable[..., None]] = None,
        verifier: Optional[Callable[..., Any]] = None,
        auto_judge: bool = False,
    ) -> Any:
        """Return (and lazily create) this agent's ``GoalManager``.

        Creates a ``SessionLog`` on the fly if the agent was built without
        a ``session_id``. Idempotent: subsequent calls return the same
        manager so any persisted GoalState stays consistent.

        Args:
            default_turn_budget: Optional turn cap for newly set goals
                (``None`` = no turn limit). Ignored if a manager already exists.
            default_token_budget: Default token cap for newly set goals
                (``None`` = unlimited, ``agentica.agent.goals.DEFAULT_TOKEN_BUDGET``).
                Ignored if a manager already exists.
            event_callback: ``(RunEventType, dict) -> None`` hook for
                ``goal.set / continuing / completed / paused`` events.

        Returns:
            ``agentica.agent.goals.GoalManager``.
        """
        # Local import keeps module import graph cheap for users that
        # never touch the goal loop.
        from agentica.agent.goals import GoalManager, DEFAULT_TOKEN_BUDGET

        if self._session_log is None:
            if self.session_id is None:
                from agentica.session.ids import new_session_id

                self.session_id = new_session_id()
            self._session_log = SessionLog(
                session_id=self.session_id,
                work_dir=self.work_dir,
                user_id=self.user_id,
            )

        if self.goal_manager is None:
            self.goal_manager = GoalManager(
                self._session_log,
                default_turn_budget=default_turn_budget,
                default_token_budget=(
                    default_token_budget if default_token_budget is not None else DEFAULT_TOKEN_BUDGET
                ),
                judge_model=self.resolve_auxiliary_model("goal_judge"),
                event_callback=event_callback,
                verifier=verifier,
                auto_judge=auto_judge,
            )
            # Load any persisted state from a previous session.
            self.goal_manager.load()
        else:
            # Allow re-binding the callback / verifier on a pre-existing
            # manager (cheap, no-mutation otherwise).
            if event_callback is not None:
                self.goal_manager.event_callback = event_callback
            if verifier is not None:
                self.goal_manager.verifier = verifier

        return self.goal_manager

    def enable_goal_tool(self, *, include_python_repl: bool = True) -> None:
        """Attach goal-mode tools so the model can drive long-horizon work.

        Exposes:
        - ``GoalTool``: ``verify_completion`` (evidence-backed completion check),
          ``update_goal`` (pause/escape hatch), and ``request_compact``
          (turn-end milestone rollover).
        - ``PersistentPythonTool`` (when ``include_python_repl=True``, default):
          stateful Python REPL workbench (``run_python``) built into Goal mode
          only — never mounted on non-goal conversations unless opted in.

        Idempotent: calling repeatedly does not duplicate tools, and an
        already-mounted user ``PersistentPythonTool`` is left untouched.
        """
        from agentica.tools.goal_tool import GoalTool
        from agentica.tools.persistent_python_tool import PersistentPythonTool

        mgr = self.get_goal_manager()
        if self.tools is None:
            self.tools = []

        work_dir = getattr(self, "work_dir", None) or getattr(self, "base_dir", None)

        if not any(isinstance(t, GoalTool) for t in self.tools):
            self.tools.append(
                GoalTool(
                    mgr.session_log,
                    judge_model=mgr.judge_model,
                    work_dir=work_dir,
                    on_request_compact=self.schedule_turn_end_compact,
                )
            )

        if include_python_repl and not any(
            isinstance(t, PersistentPythonTool) for t in self.tools
        ):
            self.tools.append(
                PersistentPythonTool(work_dir=work_dir, _goal_managed=True)
            )

    def detach_goal_tool(self) -> None:
        """Remove ``GoalTool`` and goal-managed ``PersistentPythonTool`` after a
        goal ends so later chat turns keep a clean tool surface and no REPL
        worker subprocess is left running.
        """
        from agentica.tools.goal_tool import GoalTool
        from agentica.tools.persistent_python_tool import PersistentPythonTool

        if not self.tools:
            return
        removed_repls = []
        remaining = []
        for t in self.tools:
            if isinstance(t, GoalTool):
                continue
            if isinstance(t, PersistentPythonTool) and t._goal_managed:
                removed_repls.append(t)
                continue
            remaining.append(t)

        for repl in removed_repls:
            repl.close_sync()

        if len(remaining) == len(self.tools):
            return
        self.tools = remaining
        self._wire_tools_to_self()

    async def run_goal(
        self,
        objective: str,
        *,
        turn_budget: Optional[int] = None,
        token_budget: Optional[int] = None,
        wall_clock_budget_sec: Optional[float] = None,
        gate_commands: Optional[Sequence[str]] = None,
        gate_max_retries: int = 3,
        gate_timeout_sec: float = 300.0,
        attach_goal_tool: bool = True,
        enable_python_repl: bool = True,
        event_callback: Optional[Callable[..., None]] = None,
        stream_chunks: Optional[Callable[[RunResponse], Any]] = None,
        isolate: bool = True,
        verifier: Optional[Callable[..., Any]] = None,
        seed_messages: Optional[Sequence[Union[Message, Dict[str, Any]]]] = None,
        auto_judge: bool = False,
    ) -> "GoalRunResult":
        """Drive the standing-goal loop until completion / pause / budget.

        Budget model: ``token_budget`` is the primary cost gate and defaults
        to unlimited (``None``) for CLI, SDK and Web. Pass a positive int to
        cap spend, or ``-1`` for the same unlimited sentinel. ``turn_budget``
        defaults to ``None`` (no turn cap); pass an int only when you want an
        extra hard turn ceiling. ``wall_clock_budget_sec`` remains optional
        for SLA-style limits.

        Ergonomic entry point: callers do NOT touch ``SessionLog``,
        ``GoalManager``, or ``GoalTool`` directly. The loop:

            1. Sets the objective on the manager (resets turns_used etc).
            2. Binds ``TaskAnchor`` to the objective so retrieval / prompt
               anchoring use it for every turn.
            3. Optionally attaches ``GoalTool`` so the model can short
               circuit the judge.
            4. Runs ``self.run()`` repeatedly, feeding each turn's
               ``token_delta`` and wall-clock seconds into the manager.
            5. Stops when the manager says the goal is complete /
               paused / budget_limited.

        Args:
            objective: The standing goal text. Used as the first prompt.
            turn_budget: Optional max LLM turns. ``None`` = no turn limit.
            token_budget: Max cumulative input+output tokens. ``None`` /
                ``-1`` = unlimited. Pass a positive int to cap spend.
            wall_clock_budget_sec: Max agent wall-clock seconds. ``None`` /
                ``-1`` = unlimited. Recommended ``1800``–``3600``
                for long tasks.

                The three budgets are **independent hard caps — whichever
                hits first stops the loop** (AND/intersection semantics).
                Priority each turn: ``budget > tool short-circuit > judge``.
            attach_goal_tool: Register ``GoalTool`` (``verify_completion`` +
                ``update_goal``) on this agent so the model can drive
                completion itself. This is the DEFAULT completion path.
            auto_judge: When True, restore the legacy per-turn LLM judge as a
                completion fallback (costs a judge call every turn). Default
                False: completion comes only from ``verify_completion`` /
                verifier, and the loop otherwise runs until a budget cap.
            event_callback: ``goal.*`` event hook.
            stream_chunks: Optional per-chunk hook. When set, each turn
                uses ``run_stream`` and this is called with every
                ``RunResponse`` chunk (sync or async). The web ``/goal``
                path uses it so tool calls and tokens appear as they
                happen, matching ordinary chat. Unset keeps ``run()``
                (SDK / tests). The CLI does not use this — its REPL
                already streams via ``run_stream_sync``.
            isolate: When True (SDK default), the loop runs on ``clone()``
                so two concurrent ``run_goal()`` calls on one instance
                cannot share memory or steer buffers. The gateway holds a
                per-session lock and must pass False: Web steer / cancel /
                the next chat turn all address the cached agent, and a
                clone would leave them talking to an idle parent.
            verifier: Optional callable that decides per-turn whether the
                goal is satisfied, WITHOUT an LLM call. Signature:
                ``(VerifierContext) -> Optional[VerifierResult]`` (sync or
                async). Returning ``VerifierResult(done=True, ...)`` stops
                the loop immediately; ``done=False`` continues; ``None``
                falls back to the LLM judge. A bare ``bool`` is accepted
                as shorthand for ``VerifierResult(done=bool_value)``.
                Exceptions raised by the verifier are caught and treated
                as ``None`` — a buggy verifier must not crash the loop.
                Priority: budget > tool short-circuit > tool-stuck >
                verifier > judge.
            seed_messages: Prior conversation to seed into the (cloned) goal
                agent's working memory before the first turn, so the loop
                starts from real context. Used by the Web UI so ``/goal`` sees
                the chat history the user built up — the CLI drives ``/goal`` on
                the live agent and keeps history naturally. Accepts a sequence
                of ``Message`` objects or plain ``{role, content}`` dicts.

        Returns:
            ``agentica.agent.goals.GoalRunResult`` with final status / reason /
            ``RunResponse`` / GoalState snapshot / turns_used.
        """
        from agentica.agent.goals import GoalRunResult

        # SDK default: clone so concurrent run_goal() calls on one instance
        # cannot share memory or steer buffers. The gateway holds a
        # per-session lock and passes isolate=False — Web steer / cancel /
        # the next chat turn all address the cached agent.
        agent = self.clone() if isolate else self

        # Seed only the clone. Hydrating the live agent would duplicate
        # history it already holds.
        if isolate and seed_messages:
            seed_dicts = [
                m.model_dump(exclude_none=True) if isinstance(m, Message) else m
                for m in seed_messages
            ]
            agent.working_memory.hydrate_runs_from_history(seed_dicts)

        effective_verifier = verifier
        cleaned_gates = [c.strip() for c in (gate_commands or []) if c and c.strip()]
        if effective_verifier is None and cleaned_gates:
            from agentica.agent.goal_gates import ShellGateVerifier

            effective_verifier = ShellGateVerifier(
                cleaned_gates,
                work_dir=agent.work_dir,
                max_retries=gate_max_retries,
                timeout_sec=gate_timeout_sec,
            )

        mgr = agent.get_goal_manager(
            event_callback=event_callback, verifier=effective_verifier, auto_judge=auto_judge
        )
        state = mgr.set(
            objective,
            turn_budget=turn_budget,
            token_budget=token_budget,
            wall_clock_budget_sec=wall_clock_budget_sec,
            gate_commands=cleaned_gates,
            gate_max_retries=gate_max_retries,
        )

        # Pin the anchor up front so the first turn already uses it.
        # source="goal" → anchor is rendered into the system prompt every
        # turn for long-task drift defense; this is the whole point of
        # run_goal().
        agent.task_anchor = TaskAnchor(
            goal=state.objective,
            source_query=state.objective,
            source="goal",
        )
        agent._anchor_session_id = agent.session_id

        if attach_goal_tool:
            agent.enable_goal_tool(include_python_repl=enable_python_repl)

        prompt = state.objective
        last_run_response: Optional[RunResponse] = None
        tokens_baseline = 0

        from agentica.runner.quota_park import (
            ProviderQuotaParkError,
            schedule_quota_resume_job,
        )

        try:
            while True:
                try:
                    step = await agent.run_goal_step(
                        prompt, tokens_baseline=tokens_baseline, stream_chunks=stream_chunks,
                    )
                except ProviderQuotaParkError as park_exc:
                    policy = agent.tool_config.quota_park_policy if agent.tool_config else None
                    resume_note = (
                        f"Provider quota exhausted ({park_exc.model_id}); "
                        f"parked until {park_exc.resume_at_iso}"
                    )
                    if (
                        policy is not None
                        and policy.schedule_cron_resume
                        and agent.session_id
                    ):
                        job = schedule_quota_resume_job(
                            session_id=agent.session_id,
                            objective=state.objective,
                            resume_at_ts=park_exc.resume_at_ts,
                            work_dir=agent.work_dir,
                            user_id=agent.user_id or "default",
                        )
                        if job is not None:
                            resume_note += f" (scheduled cron job {job.id})"
                    mgr.pause(reason=resume_note)
                    final_state = mgr.load()
                    _release_notify_completion(agent)
                    return GoalRunResult(
                        status="paused",
                        reason=resume_note,
                        run_response=last_run_response,
                        goal=final_state,
                        turns_used=final_state.turns_used if final_state else 0,
                    )
                last_run_response = step.run_response
                tokens_baseline = step.tokens_baseline

                if not step.decision.should_continue:
                    final_state = mgr.load()
                    _release_notify_completion(agent)
                    return GoalRunResult(
                        status=step.decision.status,
                        reason=step.decision.reason,
                        run_response=last_run_response,
                        goal=final_state,
                        turns_used=final_state.turns_used if final_state else 0,
                    )
                prompt = step.decision.continuation_prompt
        finally:
            # Also on the way out: a loop that raises, or that the caller
            # cancels mid-lap, has still stopped. Without this a SDK process
            # running a goal would leave the desktop app on "working" forever —
            # the goal is over, but nothing said so.
            _release_notify_completion(agent)
            if attach_goal_tool:
                # Always close & detach goal-managed tools (including the REPL
                # subprocess) on both isolate=True clones and in-place agents.
                agent.detach_goal_tool()

    async def run_goal_step(
        self,
        prompt: str,
        *,
        tokens_baseline: int = 0,
        stream_chunks: Optional[Callable[[RunResponse], Any]] = None,
    ) -> "GoalStepResult":
        """Run ONE turn of the standing-goal loop and evaluate it.

        This is the shared, loop-agnostic unit of ``run_goal()``: it runs a
        single ``self.run(prompt)``, computes the turn's token delta and tool
        signals, feeds them to ``GoalManager.evaluate_after_turn()``, and
        returns the resulting :class:`~agentica.agent.goals.GoalStepResult`.

        Both drivers reuse this:

        - ``run_goal()`` calls it in a ``while True`` until
          ``decision.should_continue`` is False (SDK / Gateway path).
        - The CLI ``/goal`` handler calls it once per turn from its REPL
          loop, so it keeps its own outer shell (user-input preemption,
          Ctrl+C pause, continuation queueing) instead of re-implementing the
          per-turn evaluation.

        The agent must already have a goal set (``get_goal_manager().set()``)
        — this method does NOT set the objective, bind the anchor, or attach
        the goal tool; the caller owns that setup once, up front.

        Args:
            prompt: The prompt for this turn (objective on turn 1, then each
                ``decision.continuation_prompt``).
            tokens_baseline: Accumulated input+output tokens across all PRIOR
                turns of this goal. Each turn's per-run token usage is added
                on and returned as ``result.tokens_baseline``; pass it back on
                the next call.
            stream_chunks: When set, this turn uses ``run_stream`` and the
                hook sees every chunk. Unset uses ``run()``.

        Returns:
            ``GoalStepResult`` with the turn's ``run_response``, the
            ``decision`` from the manager, and the updated ``tokens_baseline``.
        """
        from agentica.agent.goals import GoalStepResult

        mgr = self.get_goal_manager()

        t0 = time.monotonic()
        if stream_chunks is None:
            response = await self.run(prompt)
        else:
            from agentica.run.config import RunConfig
            async for chunk in self.run_stream(
                prompt, config=RunConfig(stream_intermediate_steps=True),
            ):
                if chunk is None:
                    continue
                maybe = stream_chunks(chunk)
                if inspect.isawaitable(maybe):
                    await maybe
            response = self.run_response
        elapsed = time.monotonic() - t0

        final_text, token_delta, new_baseline, tool_pairs = mgr.extract_turn_signals(
            response, tokens_baseline
        )

        decision = await mgr.evaluate_after_turn(
            final_text,
            token_delta=token_delta,
            elapsed_sec=elapsed,
            tool_calls=tool_pairs or None,
        )

        return GoalStepResult(
            run_response=response,
            decision=decision,
            tokens_baseline=new_baseline,
        )
