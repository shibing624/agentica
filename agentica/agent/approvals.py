# -*- coding: utf-8 -*-
"""Tool-call approval: registry, classifier, session grants, ApproveFn factory.

The runner calls ``Agent.approve`` once per ``tool_call_id`` after
``tool_call_started`` and before ``fc.execute()``. A missing registry (no
LiveTurn / no TUI) is an immediate deny — never a hang. See
``agentica.agent.permissions`` for the three-tier product copy.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from agentica.tools.base import Function, FunctionCall
from agentica.tools.os_sandbox import repository_paths, writable_temp_roots
from agentica.tools.safety import (
    check_command_safety,
    command_controls_desktop,
    command_matches_blocked,
    is_read_only_command,
    split_compound_command,
)
from agentica.utils.log import logger

ApprovalDecision = Literal["allow", "allow_file_edit", "allow_prefix", "deny", "deny_prefix"]

_DECISION_ORDER: Tuple[ApprovalDecision, ...] = (
    "allow",
    "allow_prefix",
    "deny",
    "deny_prefix",
)

_LETTER_TO_DECISION: Dict[str, ApprovalDecision] = {
    "y": "allow",
    "yes": "allow",
    "p": "allow_prefix",
    "n": "deny",
    "no": "deny",
    "esc": "deny",
    "escape": "deny",
    "x": "deny_prefix",
}


def visible_approval_decisions(
    options: Optional[Sequence[str]] = None,
) -> Tuple[ApprovalDecision, ...]:
    """Put the turn-scoped option first when offered, otherwise keep the usual order."""
    offered = set(options) if options is not None else set(_DECISION_ORDER)
    order = ("allow_file_edit", *_DECISION_ORDER)
    return tuple(d for d in order if d in offered)


def approval_decision_from_key(
    key: str,
    options: Optional[Sequence[str]] = None,
) -> Optional[ApprovalDecision]:
    """Map y / p / esc / x / 1..N to a decision among the visible options."""
    k = (key or "").strip().lower()
    visible = visible_approval_decisions(options)
    if k.isdigit():
        idx = int(k) - 1
        if 0 <= idx < len(visible):
            return visible[idx]
        return None
    decision = _LETTER_TO_DECISION.get(k)
    if "allow_file_edit" in visible:
        if decision == "allow":
            return "allow_file_edit"
        if decision == "allow_prefix":
            return "allow"
    if decision is None or decision not in visible:
        return None
    return decision

ApprovalRoute = Literal["allow", "ask", "deny"]

# Set around ``fc.execute()`` after a human (or allow-all classify) allowed
# the call, so execute-time ``check_command_safety`` / sandbox
# ``blocked_commands`` do not contradict the card. Standalone
# ``BuiltinExecuteTool.execute`` keeps the default False.
approved_by_user: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "agentica_approved_by_user", default=False,
)
approved_file_write: contextvars.ContextVar[Callable[[str], bool] | None] = contextvars.ContextVar(
    "agentica_approved_file_write", default=None,
)

DENIED_TOOL_RESULT = "Tool call denied by user."
# Not "denied by user": nobody refused, so the model must not read it as a
# verdict on the call, and must not treat it as an obstacle to route around.
APPROVAL_TIMED_OUT_RESULT = (
    "Tool call not run: nobody answered the approval prompt within {seconds}s. "
    "This is neither a refusal nor consent. Do not retry it, and do not get the "
    "same effect another way. Finish the work that does not need it and list "
    "this step in your reply as waiting for the user."
)

FILE_TOOLS = frozenset({"read_file", "write_file", "apply_patch", "glob", "grep"})
WRITE_FILE_TOOLS = frozenset({"write_file", "apply_patch"})
EXECUTE_TOOLS = frozenset({"execute", "bash", "shell", "run_command"})
# Session-local / product builtins no tier prompts on. Never inspect
# ``action``. Read Only still parks ``write_file`` / ``apply_patch`` and
# mutating ``execute``; network tools are never parked in any tier.
BENIGN_ALWAYS_ALLOW = frozenset({
    "write_todos",
    "ask_user_question",
    "save_memory",
    "forget_memory",
    "search_memory",
    "search_session",
    "list_skills",
    "get_skill_info",
    "self_manage",
    "task",
    "wait",
    "cronjob",
    "worktree",
    "use_capability",
})

_BENIGN_REDIRECT = re.compile(r"\d*>&\d*|&>\s*/dev/null|\d*>>?\s*/dev/null")

# ``check_command_safety`` warn hits that are still parked in read-only/auto (the
# block set already covers ``rm -rf /`` / fork bombs). Recursive ``rm`` of a
# normal path stays a warn, not this list.
_HARD_UNSAFE_WARN = frozenset({
    "overwrite system config under /etc",
    "overwrite SSH config",
    "sudoers modification",
    "sudoers edit",
    "SSH authorized_keys modification",
    "SSH key generation in system path",
})
_DEFAULT_BLOCKED_COMMANDS: Optional[List[str]] = None


@dataclass(frozen=True)
class PendingApproval:
    """One parked tool call, keyed by ``tool_call_id``."""

    tool_call_id: str
    name: str
    arguments: Dict[str, Any]
    question: str
    preview: str
    similar_label: str = ""
    options: Tuple[ApprovalDecision, ...] = ("allow", "allow_prefix", "deny", "deny_prefix")
    local_only: bool = False
    subagent: dict[str, str] | None = None


@dataclass
class _PendingEntry:
    pending: PendingApproval
    future: asyncio.Future


class ApprovalRegistry:
    """Pending approvals for one LiveTurn (key = ``tool_call_id``)."""

    def __init__(self) -> None:
        self._pending: Dict[str, _PendingEntry] = {}
        self.file_edit_grants: set[str] = set()
        # Non-empty once the person let this turn operate the desktop.
        self.desktop_grants: set[str] = set()
        # tool_call_id -> seconds waited, for waits that expired unanswered.
        self._expired: Dict[str, float] = {}
        # tool_call_ids resolved automatically when permission_mode changed mid-turn.
        self._mode_resolved: set = set()

    @property
    def size(self) -> int:
        return len(self._pending)

    def is_parked(self, tool_call_id: str) -> bool:
        """Is this id still waiting for someone to decide it?

        The hook path polls this. The terminal's answer is applied through
        ``decide``, so a ``False`` here means the user already answered
        elsewhere and the hook's process should be killed rather than awaited.
        """
        entry = self._pending.get(tool_call_id)
        return entry is not None and not entry.future.done()

    def list(self) -> List[PendingApproval]:
        return [entry.pending for entry in self._pending.values()]

    def wait(self, pending: PendingApproval) -> asyncio.Future[ApprovalDecision]:
        """Register and wait. Re-registering the same id resolves the old wait as deny."""
        existing = self._pending.get(pending.tool_call_id)
        if existing is not None and not existing.future.done():
            existing.future.set_result("deny")
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[pending.tool_call_id] = _PendingEntry(pending=pending, future=future)
        return future

    def decide(self, tool_call_id: str, decision: ApprovalDecision) -> bool:
        """Submit a decision. Returns False if the id is unknown or already decided."""
        entry = self._pending.pop(tool_call_id, None)
        if entry is None or entry.future.done():
            return False
        entry.future.set_result(decision)
        return True

    def deny_all(self) -> None:
        """Resolve every pending wait as deny (interrupt / cancel)."""
        self.revoke_turn_grants()
        for tool_call_id in list(self._pending):
            self.decide(tool_call_id, "deny")

    def revoke_turn_grants(self) -> None:
        # Replace rather than clear so a parked decision cannot add to a new epoch.
        self.file_edit_grants = set()
        self.desktop_grants = set()

    def expire(self, tool_call_id: str, waited_seconds: float) -> bool:
        """Resolve a wait nobody answered: the call does not run, but no one refused it."""
        if not self.decide(tool_call_id, "deny"):
            return False
        self._expired[tool_call_id] = waited_seconds
        return True

    def pop_expired(self, tool_call_id: str) -> Optional[float]:
        """Seconds waited if this id's wait expired, else None."""
        return self._expired.pop(tool_call_id, None)

    def resolve_by_mode(self, tool_call_id: str, decision: ApprovalDecision) -> bool:
        """Resolve a wait superseded by a mid-turn permission-mode switch."""
        if not self.decide(tool_call_id, decision):
            return False
        self._mode_resolved.add(tool_call_id)
        return True

    def pop_mode_resolved(self, tool_call_id: str) -> bool:
        """True once when this id was resolved by a mid-turn mode switch."""
        if tool_call_id not in self._mode_resolved:
            return False
        self._mode_resolved.discard(tool_call_id)
        return True


@dataclass
class SessionGrants:
    """Allow-once (ephemeral) plus allow-similar / deny-similar (project.json).

    ``path_exact`` lasts for this process only. Prefix fields are the project
    approval table: loaded from and saved to ``project.json`` ``approvals``
    (same file as ``work_dir`` / ``active_profile``). Deny prefixes win over
    allow prefixes in ``read-only`` / ``auto``. ``allow-all`` ignores them
    (warn + record, still run).
    """

    path_exact: set = field(default_factory=set)
    path_prefixes: set = field(default_factory=set)
    command_prefixes: List[Tuple[str, ...]] = field(default_factory=list)
    tool_names: set = field(default_factory=set)
    deny_path_prefixes: set = field(default_factory=set)
    deny_command_prefixes: List[Tuple[str, ...]] = field(default_factory=list)
    deny_tool_names: set = field(default_factory=set)

    def durable_payload(self) -> Dict[str, Any]:
        """JSON object for ``project.json`` ``approvals``. Empty keys omitted."""
        payload: Dict[str, Any] = {}
        if self.command_prefixes:
            cmds = [list(t) for t in self.command_prefixes if len(t) >= 2]
            if cmds:
                payload["command_prefixes"] = cmds
        if self.path_prefixes:
            payload["path_prefixes"] = sorted(self.path_prefixes)
        if self.tool_names:
            payload["tool_names"] = sorted(self.tool_names)
        if self.deny_command_prefixes:
            deny_cmds = [list(t) for t in self.deny_command_prefixes if len(t) >= 2]
            if deny_cmds:
                payload["deny_command_prefixes"] = deny_cmds
        if self.deny_path_prefixes:
            payload["deny_path_prefixes"] = sorted(self.deny_path_prefixes)
        if self.deny_tool_names:
            payload["deny_tool_names"] = sorted(self.deny_tool_names)
        return payload

    def absorb_durable(self, data: Any) -> None:
        """Union prefix grants from a ``project.json`` ``approvals`` object."""
        if not isinstance(data, dict):
            return
        raw_cmds = data.get("command_prefixes")
        if isinstance(raw_cmds, list):
            for item in raw_cmds:
                tokens = _coerce_command_prefix(item)
                if tokens and tokens not in self.command_prefixes:
                    self.command_prefixes.append(tokens)
        raw_paths = data.get("path_prefixes")
        if isinstance(raw_paths, list):
            for path in raw_paths:
                if isinstance(path, str) and path:
                    self.path_prefixes.add(path)
        raw_tools = data.get("tool_names")
        if isinstance(raw_tools, list):
            for name in raw_tools:
                if isinstance(name, str) and name:
                    self.tool_names.add(name)
        self._absorb_deny_lists(data)

    def _absorb_deny_lists(self, data: dict) -> None:
        raw_cmds = data.get("deny_command_prefixes")
        if isinstance(raw_cmds, list):
            for item in raw_cmds:
                tokens = _coerce_command_prefix(item)
                if tokens and tokens not in self.deny_command_prefixes:
                    self.deny_command_prefixes.append(tokens)
        raw_paths = data.get("deny_path_prefixes")
        if isinstance(raw_paths, list):
            for path in raw_paths:
                if isinstance(path, str) and path:
                    self.deny_path_prefixes.add(path)
        raw_tools = data.get("deny_tool_names")
        if isinstance(raw_tools, list):
            for name in raw_tools:
                if isinstance(name, str) and name:
                    self.deny_tool_names.add(name)

    def covers(self, fc: FunctionCall, *, work_dir: Optional[str]) -> bool:
        name = fc.function.name
        if name in self.tool_names:
            return True
        if name in FILE_TOOLS:
            paths = call_paths(fc, work_dir=work_dir)
            if not paths:
                return False
            return all(self._path_covered(p) for p in paths)
        if _is_execute_tool(name):
            command = _call_command(fc)
            return bool(command) and self._command_covered(command)
        return False

    def denies(self, fc: FunctionCall, *, work_dir: Optional[str]) -> bool:
        name = fc.function.name
        if name in self.deny_tool_names:
            return True
        if name in FILE_TOOLS:
            paths = call_paths(fc, work_dir=work_dir)
            if not paths:
                return False
            if name in WRITE_FILE_TOOLS:
                # A patch can commit every listed path; one explicit denial stops it.
                return any(self._path_denied(p) for p in paths)
            return all(self._path_denied(p) for p in paths)
        if _is_execute_tool(name):
            command = _call_command(fc)
            return bool(command) and self._command_denied(command)
        return False

    def add_path(self, resolved: str, *, prefix: bool) -> None:
        if prefix:
            self.path_prefixes.add(resolved)
            self.deny_path_prefixes.discard(resolved)
        else:
            self.path_exact.add(resolved)
            self.deny_path_prefixes.discard(resolved)

    def add_command_prefix(self, command: str) -> None:
        tokens = command_class_tokens(command)
        if tokens and tokens not in self.command_prefixes:
            self.command_prefixes.append(tokens)
        if tokens and tokens in self.deny_command_prefixes:
            self.deny_command_prefixes.remove(tokens)

    def add_tool_name(self, name: str) -> None:
        self.tool_names.add(name)
        self.deny_tool_names.discard(name)

    def add_deny_path(self, resolved: str) -> None:
        self.deny_path_prefixes.add(resolved)
        self.path_prefixes.discard(resolved)
        self.path_exact.discard(resolved)

    def add_deny_command_prefix(self, command: str) -> None:
        tokens = command_class_tokens(command)
        if tokens and tokens not in self.deny_command_prefixes:
            self.deny_command_prefixes.append(tokens)
        if tokens and tokens in self.command_prefixes:
            self.command_prefixes.remove(tokens)

    def add_deny_tool_name(self, name: str) -> None:
        self.deny_tool_names.add(name)
        self.tool_names.discard(name)

    def _path_covered(self, resolved: str) -> bool:
        if resolved in self.path_exact:
            return True
        for prefix in self.path_prefixes:
            if _path_is_under(resolved, prefix):
                return True
        return False

    def _command_covered(self, command: str) -> bool:
        tokens = command_class_tokens(command)
        if tokens is None:
            return False
        for prefix in self.command_prefixes:
            if len(prefix) < 2:
                continue
            if len(tokens) >= len(prefix) and tokens[: len(prefix)] == prefix:
                return True
        return False

    def _path_denied(self, resolved: str) -> bool:
        for prefix in self.deny_path_prefixes:
            if _path_is_under(resolved, prefix):
                return True
        return False

    def _command_denied(self, command: str) -> bool:
        tokens = command_class_tokens(command)
        if tokens is None:
            return False
        for prefix in self.deny_command_prefixes:
            if len(prefix) < 2:
                continue
            if len(tokens) >= len(prefix) and tokens[: len(prefix)] == prefix:
                return True
        return False


def sync_grants_from_project(
    grants: SessionGrants,
    *,
    work_dir: Optional[str],
    user_id: Optional[str],
) -> None:
    """Pull this project's durable approval table into ``grants``."""
    if not work_dir:
        return
    from agentica.config.project import project_base_dir, read_project_file

    grants.absorb_durable(read_project_file(project_base_dir(work_dir, user_id)).get("approvals"))


def persist_grants_to_project(
    grants: SessionGrants,
    *,
    work_dir: Optional[str],
    user_id: Optional[str],
) -> None:
    """Union ``grants`` prefix fields into ``project.json`` ``approvals``."""
    if not work_dir:
        return
    from agentica.config.project import (
        ensure_project_work_dir,
        project_base_dir,
        read_project_file,
        write_project_file,
    )

    base = project_base_dir(work_dir, user_id)
    try:
        ensure_project_work_dir(base, work_dir)
        data = read_project_file(base)
        merged = SessionGrants()
        merged.absorb_durable(data.get("approvals"))
        merged.absorb_durable(grants.durable_payload())
        _reconcile_allow_deny(merged, grants)
        payload = merged.durable_payload()
        if payload:
            data["approvals"] = payload
        else:
            data.pop("approvals", None)
        write_project_file(base, data)
    except OSError as e:
        logger.debug(f"Could not persist project approvals: {e}")


def _reconcile_allow_deny(merged: SessionGrants, grants: SessionGrants) -> None:
    """Last write on this session wins when the same class is both allowed and denied."""
    for tokens in grants.command_prefixes:
        if tokens in merged.deny_command_prefixes:
            merged.deny_command_prefixes.remove(tokens)
    for tokens in grants.deny_command_prefixes:
        if tokens in merged.command_prefixes:
            merged.command_prefixes.remove(tokens)
    for path in grants.path_prefixes:
        merged.deny_path_prefixes.discard(path)
    for path in grants.deny_path_prefixes:
        merged.path_prefixes.discard(path)
        merged.path_exact.discard(path)
    for name in grants.tool_names:
        merged.deny_tool_names.discard(name)
    for name in grants.deny_tool_names:
        merged.tool_names.discard(name)


def _coerce_command_prefix(item: Any) -> Optional[Tuple[str, ...]]:
    if not isinstance(item, (list, tuple)) or not item:
        return None
    tokens = tuple(part for part in item if isinstance(part, str) and part)
    if len(tokens) < 2:
        return None
    return tokens


def classify(
    mode: str,
    fc: FunctionCall,
    grants: SessionGrants,
    *,
    work_dir: Optional[str],
) -> ApprovalRoute:
    """Return ``allow`` (run now), ``ask`` (park), or ``deny`` (no card).

    Modes nest: ``auto`` is a superset of ``ask``, ``allow-all`` is root.
    Project deny grants apply only in ``ask`` / ``auto``. ``allow-all``
    never parks.
    """
    if mode == "allow-all":
        return "allow"
    if grants.denies(fc, work_dir=work_dir):
        return "deny"
    # Leaving the OS sandbox is the one execute decision no grant covers: an
    # "allow similar" given to a sandboxed `git push` was not given to running
    # it unconfined. Checked before ``covers`` and before the read-only fast path.
    if is_sandbox_escalation(fc):
        return "ask"
    # Hard-unsafe is checked before any grant: an "allow similar" on
    # ``rm -f a.txt`` stores the class ``rm -f``, and argv-prefix matching
    # would otherwise let it cover ``rm -f -r /``. No grant, session or
    # durable, is a decision about a call this dangerous.
    if _is_hard_unsafe(fc, work_dir=work_dir):
        return "ask"
    if grants.covers(fc, work_dir=work_dir):
        return "allow"

    name = fc.function.name
    if name in BENIGN_ALWAYS_ALLOW:
        return "allow"

    if mode == "auto":
        if _is_desktop_control(fc):
            return "ask"
        if name not in WRITE_FILE_TOOLS:
            return "allow"
        paths = call_paths(fc, work_dir=work_dir)
        if not paths or any(_file_needs_approval(p, work_dir=work_dir) for p in paths):
            return "ask"
        return "allow"

    if name in WRITE_FILE_TOOLS:
        return "ask"
    if name in FILE_TOOLS:
        return "allow"
    if _is_execute_tool(name):
        command = _call_command(fc) or ""
        ok, _reason = is_read_only_command(command)
        return "allow" if ok else "ask"
    return "allow"


def classify_pending(
    mode: str,
    pending: PendingApproval,
    grants: SessionGrants,
    *,
    work_dir: Optional[str],
) -> ApprovalRoute:
    """Re-classify an already-parked approval after a mid-turn mode change."""
    fc = FunctionCall(
        function=Function(name=pending.name),
        arguments=dict(pending.arguments),
        call_id=pending.tool_call_id,
    )
    return classify(mode, fc, grants, work_dir=work_dir)


def is_sandbox_escalation(fc: FunctionCall) -> bool:
    """Does this ``execute`` call ask to run outside the OS sandbox?

    Anything but an absent / false ``escalate`` counts. The entrypoint's
    validation turns more than ``true`` into True (``"yes"``, ``1``), so the
    predicate errs toward asking: a needless card is the cheap mistake here.
    """
    if fc.function.name not in EXECUTE_TOOLS:
        return False
    return (fc.arguments or {}).get("escalate") not in (None, False)


def _is_desktop_control(fc: FunctionCall) -> bool:
    return fc.function.name in EXECUTE_TOOLS and command_controls_desktop(_call_command(fc) or "")


def _default_blocked_commands() -> List[str]:
    global _DEFAULT_BLOCKED_COMMANDS
    if _DEFAULT_BLOCKED_COMMANDS is None:
        from agentica.agent.config import SandboxConfig

        _DEFAULT_BLOCKED_COMMANDS = list(SandboxConfig().blocked_commands)
    return _DEFAULT_BLOCKED_COMMANDS


def _is_hard_unsafe(fc: FunctionCall, *, work_dir: Optional[str]) -> bool:
    name = fc.function.name
    if name in WRITE_FILE_TOOLS or name == "publish_file":
        paths = call_paths(fc, work_dir=work_dir)
        return bool(paths) and any(_is_sensitive_path(p) for p in paths)
    if not _is_execute_tool(name):
        return False
    command = _call_command(fc) or ""
    if not command:
        return False
    safety = check_command_safety(command)
    if safety["action"] == "block":
        return True
    if safety["action"] == "warn" and safety["pattern"] in _HARD_UNSAFE_WARN:
        return True
    return any(
        command_matches_blocked(command, blocked)
        for blocked in _default_blocked_commands()
    )


def command_allows_prefix(command: str) -> bool:
    """Compound commands, redirects, substitutions, and heredocs are allow-once only."""
    segments = split_compound_command(command) or [command]
    if len(segments) != 1:
        return False
    if "$(" in command or "`" in command or "<<" in command:
        return False
    stripped = _BENIGN_REDIRECT.sub("", command)
    if ">" in stripped:
        return False
    return command_class_tokens(command) is not None


def command_class_tokens(command: str) -> Optional[Tuple[str, ...]]:
    """Argv class for allow-similar: command + flags (+ one subcommand), never filenames.

    ``rm -f /tmp/a.ini`` → ``("rm", "-f")``. Returns None (allow-once only) for
    compound commands and for a class shorter than 2 tokens — otherwise
    ``bash deploy.sh`` would grant every later ``bash -c`` / ``python -c`` /
    ``sudo …``. Flags that appear after the first positional (``find . -name``)
    stay in the class; that is a known argv-class blind spot, not a second
    matcher.
    """
    segments = split_compound_command(command) or [command]
    if len(segments) != 1:
        return None
    try:
        tokens = tuple(shlex.split(segments[0]))
    except ValueError:
        return None
    if not tokens:
        return None
    out: List[str] = [tokens[0]]
    saw_positional = False
    for tok in tokens[1:]:
        if _is_flag_token(tok):
            out.append(tok)
            continue
        if _looks_like_path_or_file(tok):
            break
        if saw_positional:
            break
        out.append(tok)
        saw_positional = True
    if len(out) < 2:
        return None
    return tuple(out)


def command_class_display(command: str) -> str:
    tokens = command_class_tokens(command)
    return " ".join(tokens) if tokens else ""


def missing_call_work_dir(fc: FunctionCall, *, work_dir: Optional[str]) -> Optional[str]:
    """The resolved per-call ``work_dir`` of a file write when it is not a directory.

    Same resolution as ``call_paths`` and the check ``FileTool._call_root``
    makes first, so the text matches what the tool would have said. ``None``
    when the call has no ``work_dir``, is not a write, or the directory exists.
    """
    if fc.function.name not in WRITE_FILE_TOOLS:
        return None
    raw = (fc.arguments or {}).get("work_dir")
    if not isinstance(raw, str) or not raw.strip():
        return None
    resolved = _resolve_tool_path(raw.strip(), work_dir)
    return None if Path(resolved).is_dir() else resolved


def patch_context_error(fc: FunctionCall, *, work_dir: Optional[str]) -> Optional[str]:
    """Why an ``apply_patch`` update cannot apply to the file as it is now.

    A card for a patch whose hunks do not match would be approved only to
    fail. ``None`` when every update applies, or the tool decides it
    (other actions, unreadable files, malformed patches).
    """
    if fc.function.name != "apply_patch":
        return None
    from agentica.tools.patch import PatchContextError, apply_diff

    operations = _patch_operations(fc)
    if not operations:
        return None
    call_work_dir = (fc.arguments or {}).get("work_dir")
    if isinstance(call_work_dir, str) and call_work_dir:
        work_dir = _resolve_tool_path(call_work_dir, work_dir)
    for operation in operations:
        if operation.action != "update":
            continue
        path = _resolve_tool_path(operation.path, work_dir)
        try:
            apply_diff(Path(path).read_text(encoding="utf-8"), operation.diff)
        except PatchContextError as exc:
            return (
                "Patch context not found; no files were changed.\n"
                f"- {operation.path}:\n" + "\n".join(f"  {line}" for line in str(exc).splitlines())
            )
        except (OSError, ValueError):
            continue
    return None


def _patch_operations(fc: FunctionCall) -> List[Any]:
    """Parsed ``apply_patch`` operations; empty when the patch is unusable."""
    patch = (fc.arguments or {}).get("patch") or ""
    if not isinstance(patch, str):
        return []
    try:
        from agentica.tools.patch import parse_patch_envelope

        return parse_patch_envelope(patch)
    except (ValueError, TypeError):
        return []


def call_paths(fc: FunctionCall, *, work_dir: Optional[str], edits_only: bool = False) -> List[str]:
    """Resolved filesystem paths this file-tool call would touch. Empty = unknown."""
    args = fc.arguments or {}
    name = fc.function.name
    call_work_dir = args.get("work_dir")
    if isinstance(call_work_dir, str) and call_work_dir:
        work_dir = _resolve_tool_path(call_work_dir, work_dir)
    raw: List[str] = []
    if name in ("read_file", "write_file", "publish_file"):
        path = args.get("file_path")
        if isinstance(path, str) and path:
            raw.append(path)
    elif name in ("glob", "grep"):
        path = args.get("path", ".")
        if isinstance(path, str) and path:
            raw.append(path)
        else:
            raw.append(".")
    elif name == "apply_patch":
        operations = _patch_operations(fc)
        # A move removes its source, so it is not an "edit" for grant purposes.
        if edits_only and any(op.action == "delete" or op.move_path for op in operations):
            return []
        for operation in operations:
            raw.append(operation.path)
            if operation.move_path:
                raw.append(operation.move_path)
    return [_resolve_tool_path(p, work_dir) for p in raw]


def describe_approval(fc: FunctionCall, *, work_dir: Optional[str] = None) -> Tuple[str, str]:
    """``(question, preview)`` for an approval card. No extra LLM call."""
    name = fc.function.name
    args = fc.arguments or {}
    if _is_execute_tool(name):
        preview = str(args.get("command") or "")
        if not preview:
            preview = _cli_tool_command(fc) or ""
        if is_sandbox_escalation(fc):
            return "Allow running this command OUTSIDE the sandbox?", preview
        return "Allow running the following command?", preview
    if name in FILE_TOOLS:
        preview = "; ".join(call_paths(fc, work_dir=work_dir) or [str(args)])
        return f"Allow this {name} call?", preview
    preview = json.dumps(args, ensure_ascii=False, default=str)
    return f"Allow this {name} call?", preview


def apply_path_grant_on_agent(agent: Any, path: str, *, prefix: bool) -> None:
    """Write a session path grant onto every BuiltinFileTool the agent holds."""
    from agentica.tools.builtin.file_tool import BuiltinFileTool

    for tool in agent.tools or []:
        if isinstance(tool, BuiltinFileTool):
            tool.grant_path_access(path, prefix=prefix)


def make_approve(
    *,
    get_mode: Callable[[], str],
    get_grants: Callable[[], SessionGrants],
    get_registry: Callable[[], Optional[ApprovalRegistry]],
    get_work_dir: Callable[[], Optional[str]],
    publish: Callable[[PendingApproval], None],
    apply_path_grant: Callable[[str, bool], None],
    get_user_id: Optional[Callable[[], Optional[str]]] = None,
    review: Optional[Callable[[FunctionCall], Awaitable[Any]]] = None,
    local_file_scopes: Callable[[], bool] | None = None,
    cancel_pending: Callable[[str], None] | None = None,
) -> Callable[[FunctionCall], Awaitable[ApprovalDecision]]:
    """Build the ``Agent.approve`` callback.

    ``get_registry`` returning None is an immediate deny on the manual path
    (no LiveTurn, IM, cron, non-streaming POST, SDK without a TUI).
    Allow-similar grants are stored in this project's ``project.json``.

    ``review`` is the auto tier's LLM reviewer (see
    ``agentica.agent.reviewer``). It is consulted only in ``auto`` mode, only
    for a call the static classifier would park, and never for one that escapes
    the OS sandbox: an allow decision runs the call unasked, while deny or a
    failed review falls through to the normal card. On local file scope cards,
    only a human can grant an edit for the turn; reviewer approval is per-call.
    """

    async def approve(fc: FunctionCall) -> ApprovalDecision:
        fc.file_write_approval = None
        mode = get_mode()
        grants = get_grants()
        work_dir = get_work_dir()
        user_id = get_user_id() if get_user_id is not None else None
        sync_grants_from_project(grants, work_dir=work_dir, user_id=user_id)
        for path in list(grants.path_prefixes):
            apply_path_grant(path, True)
        route = classify(mode, fc, grants, work_dir=work_dir)
        delegated_write = fc.subagent is not None and fc.function.name in WRITE_FILE_TOOLS
        # The file tool belongs to a different Agent. Pin targets before the
        # wait; an approval for one call must not become a parent path grant.
        delegated_paths = frozenset(call_paths(fc, work_dir=work_dir)) if delegated_write else frozenset()

        def approve_delegated_write() -> None:
            fc.file_write_approval = lambda path: path in delegated_paths and not grants._path_denied(path)

        if route == "allow":
            if mode == "allow-all":
                _note_allow_all_passthrough(fc, grants, work_dir=work_dir)
            elif delegated_write and grants.covers(fc, work_dir=work_dir):
                approve_delegated_write()
            return "allow"
        if route == "deny":
            fc.approval_trace = {
                "tool": fc.function.name,
                "arguments": _clip_trace_args(fc.arguments or {}),
                "mode": mode,
                "decision": "deny",
                "reason": "deny_grant",
                "wait_s": 0,
                "grant": None,
            }
            return "deny"
        # Only requests that need a decision are turn-bound. Never let a
        # late worker borrow the next turn's reviewer, grants or human card.
        origin = get_registry() if fc.subagent is not None else None

        def stale_delegation() -> bool:
            return fc.subagent is not None and (
                origin is None or get_registry() is not origin
                or (fc.subagent_turn_active is not None and not fc.subagent_turn_active())
            )

        if stale_delegation():
            return "deny"
        # A write aimed at a ``work_dir`` that does not exist cannot be approved:
        # there is nothing to approve, and parking it held a whole turn for ten
        # minutes over a typo (``Docs`` for ``Documents``). It is not run, so a
        # directory that appears before the tool starts cannot widen what the
        # card never covered; the model gets the tool's own error and fixes it.
        bad_root = missing_call_work_dir(fc, work_dir=work_dir)
        if bad_root is not None:
            raw_wd = (fc.arguments or {}).get("work_dir")
            detail = "" if str(bad_root) == str(raw_wd or "").strip() else f" (checked {bad_root})"
            fc.denied_result = (
                f"work_dir is not a directory: {raw_wd}{detail}"
            )
            fc.approval_trace = {
                "tool": fc.function.name,
                "arguments": _clip_trace_args(fc.arguments or {}),
                "mode": mode,
                "decision": "deny",
                "reason": "bad_work_dir",
                "wait_s": 0,
                "grant": None,
            }
            return "deny"
        # Same for a patch that does not match the file: the person would
        # approve it only to watch it fail. The model gets the tool's error.
        context_error = patch_context_error(fc, work_dir=work_dir)
        if context_error is not None:
            fc.denied_result = context_error
            fc.approval_trace = {
                "tool": fc.function.name,
                "arguments": _clip_trace_args(fc.arguments or {}),
                "mode": mode,
                "decision": "deny",
                "reason": "patch_context",
                "wait_s": 0,
                "grant": None,
            }
            return "deny"
        file_policy = fc.function.file_edit_scope_allowed
        file_registry = get_registry() if (
            mode == "auto" and file_policy is not None and local_file_scopes is not None and local_file_scopes()
        ) else None
        file_grants = file_registry.file_edit_grants if file_registry is not None else None
        file_paths = frozenset(call_paths(fc, work_dir=work_dir)) if file_grants is not None else frozenset()
        edit_paths = call_paths(fc, work_dir=work_dir, edits_only=True) if file_paths else []
        ordinary_files = bool(file_paths) and file_policy is not None and all(map(file_policy, file_paths))
        file_edits = ordinary_files and file_paths == frozenset(edit_paths)

        def file_scope_active() -> bool:
            return (
                file_registry is not None and file_registry.file_edit_grants is file_grants
                and get_mode() == "auto" and local_file_scopes is not None and local_file_scopes()
            )

        def approve_file_write(*, turn: bool = False) -> None:
            fc.file_write_approval = lambda path: (
                path in file_paths and file_scope_active() and not grants._path_denied(path)
                and (not turn or (file_policy is not None and file_policy(path)))
            )

        if file_edits and file_grants is not None and file_paths <= file_grants:
            approve_file_write(turn=True)
            fc.approval_trace = {
                "tool": fc.function.name, "arguments": _clip_trace_args(fc.arguments or {}),
                "mode": mode, "decision": "allow", "reason": "file_edit_grant", "wait_s": 0,
            }
            return "allow"

        # Operating the desktop is asked once per turn. A shell command names
        # its target by snapshot, app or window id, so the grant covers the
        # turn, not one window; a sandbox escape or a hard-unsafe call riding
        # along is still its own question.
        desktop_registry = get_registry() if (
            mode == "auto"
            and _is_desktop_control(fc)
            and not is_sandbox_escalation(fc)
            and not _is_hard_unsafe(fc, work_dir=work_dir)
        ) else None
        desktop_grants = desktop_registry.desktop_grants if desktop_registry is not None else None
        if desktop_grants:
            fc.approval_trace = {
                "tool": fc.function.name, "arguments": _clip_trace_args(fc.arguments or {}),
                "mode": mode, "decision": "allow", "reason": "desktop_grant", "wait_s": 0,
            }
            return "allow"

        reviewer_trace: Optional[Dict[str, Any]] = None
        reviewer_note = ""
        # Neither a sandbox escape, a hard-unsafe call nor desktop control goes
        # to the reviewer: its allow runs the call unasked, and these are the
        # decisions reserved for a person.
        if (
            mode == "auto"
            and review is not None
            and not _is_desktop_control(fc)
            and (file_grants is None or file_edits)
            and not is_sandbox_escalation(fc)
            and not _is_hard_unsafe(fc, work_dir=work_dir)
        ):
            outcome = None
            try:
                outcome = await review(fc)
            except Exception as e:  # a reviewer must never break the call path
                logger.warning(f"Auto reviewer failed: {e}")
            if stale_delegation():
                return "deny"
            if outcome is not None:
                reviewer_trace = outcome.trace()
                reviewer_note = outcome.note()
                if outcome.decision == "allow":
                    sync_grants_from_project(
                        grants, work_dir=work_dir, user_id=user_id,
                    )
                    # The review spends up to ``auto_review_timeout`` seconds,
                    # and the session can change under it: the user switches the
                    # tier, or another card records a deny-similar grant. Only a
                    # change can overturn the verdict — re-running the static
                    # classifier under an unchanged tier would return the very
                    # ``ask`` this reviewer exists to answer.
                    mode_now = get_mode()
                    if grants.denies(fc, work_dir=work_dir):
                        # Deny wins over a verdict made before it existed.
                        route_now = "deny"
                    elif mode_now != mode:
                        # The verdict was made about a tier that no longer
                        # applies; decide again under the current one.
                        route_now = classify(mode_now, fc, grants, work_dir=work_dir)
                    else:
                        route_now = "allow"
                    mode = mode_now
                    if route_now == "allow":
                        if file_grants is not None:
                            if not file_scope_active():
                                return "deny"
                            approve_file_write()
                        elif delegated_write:
                            approve_delegated_write()
                        elif fc.function.name in FILE_TOOLS:
                            for path in call_paths(fc, work_dir=work_dir):
                                apply_path_grant(path, False)
                        fc.approval_waited = False
                        fc.approval_trace = {
                            "tool": fc.function.name,
                            "arguments": _clip_trace_args(fc.arguments or {}),
                            "mode": mode,
                            "decision": "allow",
                            "reason": "reviewer_allow",
                            "wait_s": 0,
                            "grant": None,
                            "reviewer": reviewer_trace,
                        }
                        return "allow"
                    # No longer allowed: the verdict belongs to the old state, so
                    # it is dropped rather than shown on the card or written to
                    # the trace as the reason this call was stopped.
                    reviewer_trace = None
                    reviewer_note = ""
                    if route_now == "deny":
                        fc.approval_trace = {
                            "tool": fc.function.name,
                            "arguments": _clip_trace_args(fc.arguments or {}),
                            "mode": mode,
                            "decision": "deny",
                            "reason": "deny_grant",
                            "wait_s": 0,
                            "grant": None,
                        }
                        return "deny"
        registry = get_registry()
        if registry is None:
            if reviewer_trace is not None:
                fc.denied_result = _reviewer_denied_result(reviewer_trace)
            return "deny"
        question, preview = describe_approval(fc, work_dir=work_dir)
        if reviewer_note:
            preview = f"{preview}\n\n{reviewer_note}"
        similar_label = _similar_label_for(fc)
        if desktop_grants is not None:
            options = ("allow", "deny")
            question = "Allow operating desktop apps until this turn ends?"
            preview += "\n\nAllowing covers desktop actions until this turn ends."
        elif file_edits:
            options = ("allow_file_edit", "allow", "deny")
            preview = "\n".join(sorted(file_paths)) + (f"\n\n{reviewer_note}" if reviewer_note else "")
        elif file_grants is not None:
            options = ("allow", "deny")
            if file_paths and not edit_paths:
                preview += "\nThis patch includes a file deletion."
        else:
            options = _approval_options(fc, work_dir=work_dir)
        pending = PendingApproval(
            tool_call_id=fc.call_id or "",
            name=fc.function.name,
            arguments=dict(fc.arguments or {}),
            question=question,
            preview=preview,
            similar_label=similar_label,
            options=options,
            local_only=file_edits,
            subagent=fc.subagent,
        )
        fc.approval_waited = True
        started = time.monotonic()
        waiter = registry.wait(pending)
        try:
            publish(pending)
            decision = await asyncio.shield(waiter)
        finally:
            # A worker may be stopped while its parent turn stays open.
            if registry.is_parked(pending.tool_call_id) and not waiter.done():
                if cancel_pending is not None:
                    cancel_pending(pending.tool_call_id)
                registry.decide(pending.tool_call_id, "deny")
        wait_s = round(time.monotonic() - started, 2)
        expired_after = registry.pop_expired(pending.tool_call_id)
        mode_resolved = registry.pop_mode_resolved(pending.tool_call_id)
        if stale_delegation():
            decision = "deny"
        if expired_after is not None:
            fc.denied_result = APPROVAL_TIMED_OUT_RESULT.format(
                seconds=round(expired_after)
            )
        allowed_decisions = (
            options
            if (file_grants is not None or desktop_grants is not None or delegated_write)
            else _DECISION_ORDER
        )
        if decision not in allowed_decisions:
            decision = "deny"
        grant: Optional[Dict[str, Any]] = None
        if desktop_grants is not None and not mode_resolved:
            if decision == "allow" and (
                get_mode() != "auto"
                or registry.desktop_grants is not desktop_grants
                or grants.denies(fc, work_dir=work_dir)
            ):
                # The turn ended or the tier changed while the card was open.
                decision = "deny"
            elif decision == "allow":
                desktop_grants.add("desktop")
                grant = {"scope": "turn", "persisted": False, "kind": "desktop"}
        elif file_grants is not None and decision in ("allow_file_edit", "allow"):
            sync_grants_from_project(grants, work_dir=work_dir, user_id=user_id)
            if not file_scope_active() or mode_resolved or grants.denies(fc, work_dir=work_dir):
                decision = "deny"
            else:
                turn = decision == "allow_file_edit"
                if turn:
                    file_grants.update(file_paths)
                approve_file_write(turn=turn)
                grant = {
                    "scope": "turn" if turn else "once", "persisted": False,
                    "kind": "file_edit" if turn else "path", "paths": sorted(file_paths),
                }
                decision = "allow"
        elif delegated_write and decision == "allow" and not mode_resolved:
            approve_delegated_write()
            grant = {"scope": "once", "persisted": False, "kind": "path", "paths": sorted(delegated_paths)}
        elif not mode_resolved:
            if decision == "deny_prefix":
                grant = _record_deny_grant(fc, grants, work_dir=work_dir)
                persist_grants_to_project(grants, work_dir=work_dir, user_id=user_id)
            elif decision != "deny":
                prefix = decision == "allow_prefix"
                grant = _record_grant(fc, grants, work_dir=work_dir, prefix=prefix)
                if prefix:
                    persist_grants_to_project(grants, work_dir=work_dir, user_id=user_id)
                if delegated_write:
                    approve_delegated_write()
                if fc.function.name in FILE_TOOLS:
                    for path in call_paths(fc, work_dir=work_dir):
                        sensitive = _is_sensitive_path(path)
                        apply_path_grant(path, prefix and not sensitive)
        reason: Optional[str] = None
        if expired_after is not None:
            reason = "timeout"
        elif mode_resolved:
            reason = "mode_switch"
        trace: Dict[str, Any] = {
            "tool": fc.function.name,
            "arguments": _clip_trace_args(fc.arguments or {}),
            "question": question,
            "preview": preview,
            "options": list(options),
            "similar_label": similar_label or None,
            "mode": get_mode() if mode_resolved else mode,
            "decision": decision,
            "reason": reason,
            "wait_s": wait_s,
            "grant": grant,
        }
        if reviewer_trace is not None:
            trace["reviewer"] = reviewer_trace
        fc.approval_trace = trace
        return decision

    return approve


def _reviewer_denied_result(reviewer_trace: Dict[str, Any]) -> str:
    """Tool result when the reviewer did not allow and nobody can be asked."""
    if reviewer_trace.get("failed"):
        return (
            "Tool call not run: the auto reviewer could not decide, and no human "
            "is available to answer the approval prompt. This is neither approval "
            "nor a refusal of the work; do not retry it and do not get the same "
            "effect another way."
        )
    risk = reviewer_trace.get("risk") or "unknown"
    reason = (reviewer_trace.get("reason") or "").strip()
    detail = f" Reason: {reason}" if reason else ""
    return (
        f"Tool call denied by the auto reviewer (risk={risk}).{detail} "
        "Do not retry it and do not get the same effect another way."
    )


def _note_allow_all_passthrough(
    fc: FunctionCall,
    grants: SessionGrants,
    work_dir: Optional[str],
) -> None:
    """Warn + record when allow-all runs a call read-only/auto would deny or park."""
    if grants.denies(fc, work_dir=work_dir):
        reason = "allow_all_ignore_deny"
        logger.warning(
            "allow-all: ignoring project deny for %s", fc.function.name,
        )
    elif _is_hard_unsafe(fc, work_dir=work_dir):
        reason = "allow_all_hard_unsafe"
        logger.warning(
            "allow-all: running hard-unsafe %s", fc.function.name,
        )
    else:
        return
    fc.approval_trace = {
        "tool": fc.function.name,
        "arguments": _clip_trace_args(fc.arguments or {}),
        "mode": "allow-all",
        "decision": "allow",
        "reason": reason,
        "wait_s": 0,
        "grant": None,
    }


def _similar_label_for(fc: FunctionCall) -> str:
    if _is_execute_tool(fc.function.name):
        return command_class_display(_call_command(fc) or "")
    return ""


def _approval_options(fc: FunctionCall, *, work_dir: Optional[str]) -> Tuple[ApprovalDecision, ...]:
    # A hard-unsafe call is asked about every time (``classify`` checks it
    # before allow grants), so an "allow similar" would be a promise nothing
    # keeps. "Deny similar" stays: refusing the class for good is still useful.
    # Same ``work_dir`` as ``classify``: a relative path resolves to a
    # sensitive one only against it, and the two must agree on the card.
    if fc.subagent is not None and fc.function.name in WRITE_FILE_TOOLS:
        return ("allow", "deny", "deny_prefix")
    if _is_hard_unsafe(fc, work_dir=work_dir):
        if _is_execute_tool(fc.function.name) and not command_allows_prefix(_call_command(fc) or ""):
            return ("allow", "deny")
        return ("allow", "deny", "deny_prefix")
    if _is_execute_tool(fc.function.name):
        if is_sandbox_escalation(fc):
            return ("allow", "deny")
        command = _call_command(fc) or ""
        if not command_allows_prefix(command) or not command_class_display(command):
            return ("allow", "deny")
    return ("allow", "allow_prefix", "deny", "deny_prefix")


def _record_grant(
    fc: FunctionCall,
    grants: SessionGrants,
    *,
    work_dir: Optional[str],
    prefix: bool,
) -> Dict[str, Any]:
    """Apply the session/project grant and return what was stored for the trace."""
    name = fc.function.name
    if name in FILE_TOOLS:
        paths: List[str] = []
        similar = False
        for path in call_paths(fc, work_dir=work_dir):
            sensitive = _is_sensitive_path(path)
            granted = path
            store_prefix = prefix and not sensitive
            if store_prefix:
                granted = path if Path(path).is_dir() else str(Path(path).parent)
                similar = True
            grants.add_path(granted, prefix=store_prefix)
            paths.append(granted)
        return {
            "scope": "similar" if similar else "once",
            "persisted": similar,
            "kind": "path",
            "paths": paths,
        }
    if _is_execute_tool(name):
        command = _call_command(fc) or ""
        stored = prefix and command_allows_prefix(command)
        if stored:
            grants.add_command_prefix(command)
        return {
            "scope": "similar" if stored else "once",
            "persisted": stored,
            "kind": "command",
            "command_class": command_class_display(command) if stored else "",
            "command": command,
        }
    if prefix:
        grants.add_tool_name(name)
        return {"scope": "similar", "persisted": True, "kind": "tool", "tool": name}
    return {"scope": "once", "persisted": False, "kind": "tool", "tool": name}


def _record_deny_grant(
    fc: FunctionCall,
    grants: SessionGrants,
    *,
    work_dir: Optional[str],
) -> Dict[str, Any]:
    """Persist a similar-deny and return what was stored for the trace."""
    name = fc.function.name
    if name in FILE_TOOLS:
        paths: List[str] = []
        for path in call_paths(fc, work_dir=work_dir):
            stored = path if _is_sensitive_path(path) or Path(path).is_dir() else str(Path(path).parent)
            grants.add_deny_path(stored)
            paths.append(stored)
        return {
            "scope": "similar",
            "persisted": True,
            "kind": "path",
            "paths": paths,
        }
    if _is_execute_tool(name):
        command = _call_command(fc) or ""
        stored = command_allows_prefix(command)
        if stored:
            grants.add_deny_command_prefix(command)
        return {
            "scope": "similar" if stored else "once",
            "persisted": stored,
            "kind": "command",
            "command_class": command_class_display(command) if stored else "",
            "command": command,
        }
    grants.add_deny_tool_name(name)
    return {"scope": "similar", "persisted": True, "kind": "tool", "tool": name}


_TRACE_ARG_CHARS = 2000


def _clip_trace_args(args: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and len(value) > _TRACE_ARG_CHARS:
            out[key] = f"{value[:_TRACE_ARG_CHARS]}… ({len(value)} chars)"
        else:
            out[key] = value
    return out


def _file_needs_approval(resolved: str, *, work_dir: Optional[str]) -> bool:
    """Would the auto tier ask a human about a write to ``resolved``?

    The platform temp directories count as inside: workspace-write keeps them
    silently writable, and asking per scratch file was the mismatch. Sensitive
    paths still ask (and still hit ``_is_hard_unsafe``) wherever they live.

    So does every checkout git registers for the session's repository — a
    worktree beside the repo or further up the tree, not only the default
    ``<repo>/.worktrees/``. That is the set ``write_file``'s sandbox and a
    sandboxed ``execute`` already treat as writable; asking here for what
    both of them allow was the mismatch. Only git can widen it, never a call
    argument, and a plain directory next to the repo still asks.

    The git dir's ``hooks`` and ``config`` always ask, even inside the
    session directory: a hook written there runs as the user, outside every
    sandbox, at the next ``git commit``.
    """
    if _is_sensitive_path(resolved):
        return True
    session = _resolve_tool_path(work_dir, None) if work_dir else None
    writable, read_only = repository_paths(session) if session else ((), ())
    if any(_path_is_under(resolved, path) for path in read_only):
        return True
    for temp_root in writable_temp_roots():
        if _path_is_under(resolved, temp_root):
            return False
    if session is None:
        return True
    if _path_is_under(resolved, session):
        return False
    return not any(_path_is_under(resolved, root) for root in writable)


def _is_sensitive_path(filepath: str) -> bool:
    from agentica.tools.builtin.file_tool import is_sensitive_write_path

    return is_sensitive_write_path(filepath)


def _resolve_tool_path(path: str, work_dir: Optional[str]) -> str:
    expanded = Path(path).expanduser()
    if not expanded.is_absolute():
        root = Path(work_dir).expanduser() if work_dir else Path.cwd()
        expanded = root / expanded
    try:
        return str(expanded.resolve())
    except (OSError, ValueError):
        return str(expanded)


def _path_is_under(resolved: str, root: str) -> bool:
    if resolved == root:
        return True
    prefix = root.rstrip("/\\")
    return resolved.startswith(prefix + "/") or resolved.startswith(prefix + os.sep)


def _is_flag_token(tok: str) -> bool:
    return tok.startswith("-") and tok != "-"


def _looks_like_path_or_file(tok: str) -> bool:
    if tok.startswith(("/", "~", "./", "../")) or "/" in tok or "\\" in tok:
        return True
    name = Path(tok).name
    return "." in name and not name.startswith(".")


def _call_command(fc: FunctionCall) -> Optional[str]:
    command = (fc.arguments or {}).get("command")
    if isinstance(command, str):
        return command
    return _cli_tool_command(fc)


def _cli_tool_command(fc: FunctionCall) -> Optional[str]:
    """The command a user-registered CLI tool call will run, or None.

    CLI tools are arbitrary local commands, so approvals treat them exactly
    like ``execute``: read-only mode parks non-read-only arguments and the
    hard-unsafe check applies.
    """
    try:
        from agentica.tools.cli_tool import cli_tool_base_command
        base = cli_tool_base_command(fc.function.name)
    except Exception:
        return None
    if not base:
        return None
    args = (fc.arguments or {}).get("args")
    return f"{base} {args}".strip() if isinstance(args, str) and args.strip() else base


def _is_execute_tool(name: str) -> bool:
    if name in EXECUTE_TOOLS:
        return True
    try:
        from agentica.tools.cli_tool import cli_tool_base_command
        return cli_tool_base_command(name) is not None
    except Exception:
        return False
