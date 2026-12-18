# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Config dataclasses for Agent V2 architecture.

Provides layered configuration:
- PromptConfig: Prompt engineering details
- ToolConfig: Tool calling behavior
- WorkspaceMemoryConfig: Workspace memory settings
"""

from dataclasses import dataclass, field
from math import isfinite
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Union,
)

# Imported at runtime (not TYPE_CHECKING) so the field annotation
# ``Optional[SkillLifecycleHooks]`` below resolves at class-build time.
# Pydantic 2.12+ eagerly resolves forward refs when a model exposes
# ``Agent`` typed fields; a deferred TYPE_CHECKING import leaves the name
# undefined and raises ``PydanticUserError: ... is not fully defined``.
from agentica.experience.skill_lifecycle_hooks import SkillLifecycleHooks

MAX_CONCURRENT_SUBAGENTS = 16


@dataclass
class PromptConfig:
    """Prompt construction configuration.

    Most users only need Agent.instructions. These parameters are for advanced customization.
    """
    # Custom system prompt (overrides default build logic)
    system_prompt: Optional[Union[str, Callable]] = None
    system_prompt_template: Optional[Any] = None  # PromptTemplate
    system_message_role: str = "system"
    user_message_role: str = "user"
    user_prompt_template: Optional[Any] = None  # PromptTemplate
    use_default_user_message: bool = True

    # System message building details
    task: Optional[str] = None
    role: Optional[str] = None
    guidelines: Optional[List[str]] = None
    expected_output: Optional[str] = None
    additional_context: Optional[str] = None
    introduction: Optional[str] = None

    # Prompt behavior switches
    add_name_to_instructions: bool = False
    # Append clock readings to new user turns, never rewrite the cached prefix.
    # SDK opt-in; DeepAgent enables it for all product surfaces.
    add_datetime_to_instructions: bool = False
    clock_refresh_seconds: float = 1800
    # IANA display zone; None uses the process zone and labels it explicitly.
    time_zone: Optional[str] = None
    # Prefix the first user message of a session with a <git_snapshot> of
    # work_dir (branch, `git status --short`, last 3 commits). Not the system
    # prompt, so the cached prefix is untouched. DeepAgent turns it on.
    add_git_snapshot: bool = False
    prevent_hallucinations: bool = False
    prevent_prompt_leakage: bool = False
    limit_tool_access: bool = False
    enable_agentic_prompt: bool = False
    # Minimal mode: skip all section assembly, use a one-line system prompt.
    # Mirrors CC's CLAUDE_CODE_SIMPLE for minimum token consumption.
    # Useful for testing, lightweight tasks, or cost-sensitive scenarios.
    minimal: bool = False

    # Output formatting
    output_language: Optional[str] = None
    markdown: bool = False

    # Todo reminder: inject a gentle user-role reminder when the LLM hasn't
    # called write_todos for this many assistant turns. 0 = disabled.
    # Mirrors CC's TODO_REMINDER_CONFIG.TURNS_SINCE_WRITE (default 10).
    todo_reminder_interval: int = 10

    def __post_init__(self) -> None:
        if not isfinite(self.clock_refresh_seconds) or self.clock_refresh_seconds < 0:
            raise ValueError("clock_refresh_seconds must be finite and non-negative")
        if self.time_zone is not None:
            try:
                ZoneInfo(self.time_zone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Invalid time_zone: {self.time_zone!r}") from exc


@dataclass
class ToolConfig:
    """Tool calling configuration."""
    support_tool_calls: bool = True
    tool_call_limit: Optional[int] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    auto_load_mcp: bool = False
    # Compression. The manager is always constructed (for /compact and
    # cross-provider fallback); these two flags gate the *automatic* path.
    # Both default on. Layer 0 (tool-result budget) is an output policy,
    # not a switch — per-function max_result_size_chars already exists.
    # Layer 1: at the compaction line, prune old tool results to head + tail
    # before cutting a new window.
    enable_evict: bool = True
    enable_auto_compact: bool = True
    # Optional working cap in tokens. Does not rewrite model.context_window
    # (that is the provider hard limit). Unset → Layer 2 new window at 95%
    # of the window. Set → Layer 2 at min(this, window×0.95). Layer 1 prunes
    # at the same line, never before it.
    compact_token_limit: Optional[Union[int, str]] = None
    compression_manager: Optional[Any] = None

    # Unified 3-tier tool permission mode shared by the SDK, CLI, and Gateway.
    # See agentica.agent.permissions for the exact semantics of each tier.
    # "read-only" | "auto" | "allow-all". Defaults to "allow-all" (today's SDK
    # behavior: no restriction) so existing Agent() callers see no change.
    permission_mode: str = "allow-all"
    # The auto tier asks the agent's own model before it asks a human. On, the
    # model reviews every call the static classifier would park and may allow
    # it unasked; deny or a failed review falls back to the normal approval
    # card. Off restores the static-only behavior. One side call per parked
    # call, never per turn.
    enable_auto_review: bool = True
    # Wall-clock cap on one review. A timeout counts as a failed review, so the
    # call falls back to asking a human; it never runs unreviewed.
    auto_review_timeout: float = 20.0
    # Optional Provider Quota Park policy (agentica.runner.quota_park.QuotaParkPolicy).
    # When enabled, explicit long-window rate-limit/quota resets skip futile
    # in-process retries and surface ProviderQuotaParkError once all fallbacks
    # are exhausted so long-horizon runs can pause and schedule a resume.
    quota_park_policy: Optional[Any] = None
    # Foreground, background and resumed children share one parent-session quota.
    max_concurrent_subagents: int = 8

    def __post_init__(self) -> None:
        from agentica.agent.permissions import validate_permission_mode
        validate_permission_mode(self.permission_mode)
        limit = self.max_concurrent_subagents
        if type(limit) is not int or not 1 <= limit <= MAX_CONCURRENT_SUBAGENTS:
            raise ValueError(
                f"max_concurrent_subagents must be an integer from 1 to {MAX_CONCURRENT_SUBAGENTS}, got {limit!r}"
            )


@dataclass
class WorkspaceMemoryConfig:
    """Workspace memory loading configuration."""
    load_workspace_context: bool = True
    load_workspace_memory: bool = True
    # Per-turn recall: before each human turn, one auxiliary-model call
    # ("memory_recall" task) picks the MEMORY.md entries this message needs,
    # and their bodies are prepended to the user message in <memory_recall>.
    # The system prompt only carries the session-start index (title + hook);
    # recall reads the live index, so memories written by other sessions
    # reach this one. An entry already recalled in the current window is not
    # recalled again. Off by default: it adds one side call per turn.
    recall_memories: bool = False
    # Upper bound on entries one turn's recall may inject.
    max_memory_entries: int = 5
    # Wall-clock cap on the selection call; on expiry the turn proceeds
    # without recall. 0 disables the cap. Measured on the gateway the CLI
    # uses: normal calls finish under 3.2s (p95 1.7s chat, 2.9s Anthropic);
    # about 4.5% are stragglers at 7-11s, which 5s cuts off.
    recall_timeout: float = 5.0
    # Per-turn recall of earlier sessions (<session_recall>): on a session's
    # first turn, the project's open items and the last asks of recent
    # sessions; on every turn, earlier work of any project that the
    # "memory_recall" selector picks for the message (the same call that
    # picks memories, so one side call per turn either way). The first turn
    # may also finish intent batches an exited session left queued (capped by
    # recall_timeout). Needs a session log (session_id).
    recall_sessions: bool = False
    # Keep a cross-session log of what the user asked for and where it ended
    # (open / done / dropped). One auxiliary call ("intent_track" task) per
    # intent_every_n_turns turns, in the background.
    track_intents: bool = False
    intent_every_n_turns: int = 8
    # Auto-archive conversation to workspace after each run() (zero LLM cost,
    # just appends raw messages to conversations/ directory).
    auto_archive: bool = False
    # Auto-extract memories from conversation using an LLM call.
    # Only fires when the LLM didn't call save_memory during the run.
    # Batched at boundaries (not per-turn) so token cost is bounded.
    auto_extract_memory: bool = False
    # Boundary policy: flush the pending turn buffer through the extraction
    # LLM every N turns. 0 disables the periodic trigger; on_pre_compact
    # still flushes whatever has accumulated. Default 10 turns matches the
    # typical CLI session length where users want roughly one extraction
    # per "topic".
    extract_every_n_turns: int = 10
    # Frequency cap (seconds) across processes. Even if every_n_turns says
    # "flush", we skip when the previous extraction ran less than this many
    # seconds ago. Persisted to ~/.agentica/extract_state.json. 0 disables.
    extract_min_seconds_between: int = 60
    # Run periodic extraction as a background task so the user's turn returns
    # immediately even when the LLM is slow. on_pre_compact / flush_pending
    # still run synchronously because those are "data is about to be lost"
    # boundaries. Set to False to force synchronous extraction for tests or
    # when you cannot tolerate fire-and-forget semantics under run_sync
    # (whose temp loop kills pending tasks on close — call
    # ``await agent.flush_pending()`` from your shutdown hook to drain).
    extract_background: bool = True
    # Hard wall-clock cap for a single extraction LLM call. If the model
    # hangs or the network breaks, the task is cancelled and the buffer
    # is forfeited (will retry on the next boundary). 0 disables the cap.
    extract_timeout: float = 60.0


@dataclass
class HistoryConfig:
    """Filter rules applied to multi-turn history before it's injected into the prompt.

    Active only when ``Agent.add_history_to_context=True``. The filter runs on a
    *copy* of the historical messages — the underlying ``working_memory.runs``
    is never mutated, so different filters can be tried across runs without
    losing data.

    Pipeline (in this order):
        working_memory.get_messages_from_last_n_runs(...)   # built-in tool-result truncation
              ↓
        excluded_tools  → drop matching tool messages + paired assistant.tool_calls
              ↓
        assistant_max_chars  → truncate long assistant replies
              ↓
        Agent.history_filter(history)  → user-defined Callable (final say)
              ↓
        consistency fix  → strip orphan assistant.tool_calls (no matching tool result)

    Attributes:
        excluded_tools: Tool name patterns whose results are dropped from history.
            Glob style via ``fnmatch`` (e.g. ``"search_*"``, ``"web_search"``).
            Matched tool messages are removed AND the corresponding ``tool_calls``
            entries on the preceding assistant message are stripped, so the OpenAI
            API contract ("each tool_call must be followed by its tool result")
            is preserved.
        assistant_max_chars: If set, truncate ``assistant`` message content longer
            than this length. ``None`` = no truncation. Tool calls are not affected.
            Only applies when ``content`` is a string — multimodal assistant turns
            (where ``content`` is a list of content blocks) are left untouched to
            avoid accidentally dropping image/audio parts.
    """
    excluded_tools: List[str] = field(default_factory=list)
    assistant_max_chars: Optional[int] = None
    # Strip leaked <think>/<reasoning>/<scratchpad> blocks from replayed assistant
    # turns so the model doesn't treat its prior hidden reasoning as ground truth.
    # No-op when no such tags are present (the common case).
    scrub_reasoning: bool = True


@dataclass
class ToolRuntimeConfig:
    """Runtime configuration for a single tool.

    Controls whether a tool is enabled at Agent level.
    Query-level override via run(enabled_tools=[...]).
    """
    name: str
    enabled: bool = True


@dataclass
class SkillRuntimeConfig:
    """Runtime configuration for a single skill.

    Controls whether a skill is enabled at Agent level.
    Query-level override via run(enabled_skills=[...]).
    """
    name: str
    enabled: bool = True


@dataclass
class ExperienceConfig:
    """Self-evolution experience capture configuration.

    Tool error and success pattern capture is deterministic (zero LLM cost).
    User correction classification uses auxiliary_model.

    **Capturing is not injecting.** These switches decide what lands on disk
    (events.jsonl + experience cards), which is what the skill-upgrade pipeline
    reads. Only ``correction`` cards ever reach the system prompt — see
    ``CompiledExperienceStore.get_relevant``, which filters ``tool_error`` and
    ``success_pattern`` out: a prompt full of "read_file failed" is telemetry
    about our own tools, and it crowds out what the user actually said.

    Lifecycle:
        1. Capture: tool errors, correction classification, success sequences
        2. Promote: repeat_count >= promotion_count within promotion_window_days → tier=hot
        3. Demote: unused > demotion_days → tier=warm
        4. Archive: unused > archive_days → tier=cold
    """
    # Capture switches. Default to False so libraries do not silently persist
    # behavioral data to disk; opt in explicitly when self-evolution is desired.
    capture_tool_errors: bool = False
    capture_user_corrections: bool = False
    capture_success_patterns: bool = False

    # LLM classification confidence threshold for persisting corrections
    feedback_confidence_threshold: float = 0.8

    # Boundary policy for the LLM correction judge. Cheap prefilter (explicit
    # rule prefixes + strong negations) still fires per-turn — only the
    # fall-through LLM scan is batched. Every N turns, the buffered
    # (user, assistant) pairs are passed to one LLM call that scans for
    # corrections across the window. 0 disables the periodic trigger;
    # on_pre_compact still flushes accumulated buffer.
    judge_every_n_turns: int = 10
    # Frequency cap (seconds) across processes. Same idea as
    # extract_min_seconds_between. Persisted to ~/.agentica/extract_state.json.
    judge_min_seconds_between: int = 60
    # Run the batched correction judge as a background task — see
    # WorkspaceMemoryConfig.extract_background for the same semantics &
    # caveats. on_pre_compact / flush_pending always run synchronously.
    judge_background: bool = True
    # Hard wall-clock cap for one batched judge LLM call. 0 disables.
    judge_timeout: float = 60.0

    # Promotion lifecycle
    promotion_count: int = 3
    # Used in lifecycle sweep: repeats must occur within this window to promote
    promotion_window_days: int = 7
    demotion_days: int = 30
    archive_days: int = 90

    # Injection
    max_experiences_in_prompt: int = 3
    # Ablation / debugging switch: when False, experience cards and in-session
    # <refinement_notice> reminders are not injected into prompts, while capture
    # and on-disk files remain untouched.
    inject_experiences: bool = True

    # Skill upgrade pipeline (None = disabled)
    skill_upgrade: Optional["SkillUpgradeConfig"] = None


@dataclass
class SkillUpgradeConfig:
    """Experience → Skill automatic upgrade pipeline configuration.

    When enabled, high-value experiences that cross the threshold are
    automatically compiled into SKILL.md files and installed as shadow skills
    in the workspace. Runtime episodes are recorded, and at checkpoint
    intervals an LLM judges whether to keep, promote, revise, or rollback.

    Modes:
        off: No skill upgrade (same as setting skill_upgrade=None on ExperienceConfig)
        draft: Generate SKILL.md drafts only, do not install
        shadow: Generate + auto-install to workspace-local generated_skills (default)
    """
    mode: str = "shadow"
    min_repeat_count: int = 3
    min_tier: str = "hot"
    checkpoint_interval: int = 5
    rollback_consecutive_failures: int = 2
    notify_user: bool = True
    # Require evidence from at least N distinct sessions before an experience
    # card can spawn a skill. Defaults to 1 for backward compatibility; raise
    # to >= 2 in long-running workspaces to guard against single-session loops
    # or reward hacking inflating repeat_count.
    min_distinct_sessions: int = 1
    # Require at least N ``tool_recovery`` events in the workspace before
    # any candidate is allowed to spawn a skill.
    #
    # A ``tool_recovery`` is emitted by ExperienceCaptureHooks whenever a
    # tool succeeds in a run AND that same tool has previously failed
    # somewhere in this workspace's events.jsonl. It signals "the agent
    # has demonstrated it CAN solve this problem on its own" — without it
    # we'd be capturing skills for things the agent perpetually fails at.
    # The semantic is decoupled from skill installation (no chicken-egg).
    #
    # Defaults to 1 (gate on). Set to 0 for cold-start / demo workspaces
    # where no successful recovery has happened yet.
    min_success_applications: int = 1
    # Optional lifecycle hooks for extensions like multi-critic admission
    # gates, append-only provenance audit logs or LLM-driven repair-or-discard
    # maintenance. ``None`` falls back to a no-op at call sites; research
    # extensions (e.g. ``evaluation/vag/lifecycle/``) implement
    # ``SkillLifecycleHooks`` and pass an instance here.
    lifecycle_hooks: Optional[SkillLifecycleHooks] = None


@dataclass
class SandboxConfig:
    """Sandbox execution isolation configuration (best-effort).

    Controls file system and command execution boundaries for security.
    NOTE: This is a best-effort safety net, NOT a true security sandbox.
    Determined attackers can bypass these checks (e.g. via encoding, symlinks,
    or indirect execution). Use OS-level sandboxing (Docker, seccomp, etc.)
    for untrusted code.

    Attributes:
        enabled: Whether sandbox restrictions are active
        writable_dirs: List of directory paths the agent is allowed to write to.
            When non-empty under ``enabled``, file writes (``write_file`` /
            ``apply_patch``) are limited to these dirs, the session / call
            work_dir, and the platform temp directories — the same temp areas
            ``os_sandbox`` grants, so a scratch file does not need an
            escalation whichever layer writes it.
        blocked_paths: Path components that are always blocked for read/write.
            Access to any path containing these path components is denied.
            Uses path component matching (not substring) to avoid false positives.
        blocked_commands: Shell command literals that are blocked from execution.
            Matched as finished operands (leading and trailing token boundary).
            A trailing ``/`` is the root path, not a prefix of ``/Users/...``.
        allowed_commands: Optional whitelist of allowed command prefixes.
            If set (non-None), ONLY commands whose first token matches one of
            these prefixes are permitted. None means no whitelist restriction
            (all commands allowed, subject to blocked_commands).
            Example: ["python", "pip", "git", "pytest"] restricts the agent to
            only run Python/pip/git/pytest commands.
            NOTE: This is prefix-matched against the first token of the command,
            so "python" allows both "python script.py" and "python3 -c '...'".
        max_execution_time: Maximum seconds for a single command execution
        os_sandbox: Run every ``execute`` command inside the OS sandbox
            (macOS Seatbelt / Linux bubblewrap, see ``agentica.tools.os_sandbox``):
            writes only under ``writable_dirs`` + the session work_dir (and the
            git worktrees they belong to), temp and package caches; reads of
            ``blocked_paths`` denied. Unlike the checks above this is enforced by
            the kernel, and it is independent of ``enabled`` — it holds in every
            permission mode. A command that needs more is re-run with
            ``execute(escalate=True)``, which always asks a human in
            read-only/auto.
        network_access: With ``os_sandbox``, allow outbound network. Off by
            default; loopback stays reachable on macOS.
    """
    enabled: bool = False
    writable_dirs: List[str] = field(default_factory=list)
    blocked_paths: List[str] = field(default_factory=lambda: [
        ".ssh", ".gnupg", ".aws", ".azure", ".config/gcloud",
        ".env", ".netrc", "id_rsa", "id_ed25519",
    ])
    blocked_commands: List[str] = field(default_factory=lambda: [
        "rm -rf /", "rm -rf /*", "mkfs", "dd if=",
        ":(){ :|:& };:", "chmod -R 777 /",
        "> /dev/sda", "curl|sh", "curl |sh", "wget|sh", "wget |sh",
    ])
    allowed_commands: Optional[List[str]] = None
    max_execution_time: int = 300
    os_sandbox: bool = False
    network_access: bool = False
