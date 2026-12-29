# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Append-only JSONL session log with UUID chain and compact boundary.

Mirrors CC's sessionStorage.ts:
- Entry types use role as type: "user", "assistant", "system", "tool"
- Each entry has uuid + parent_uuid forming a chain
- compact_boundary sets parent_uuid=null to break the chain
- Conversation rows carry session_id, cwd, version, git_branch; event rows
  omit the three invariants (cwd/version/git_branch) except ``session_meta``
- timestamp uses ISO string format (CC convention)
- Default storage: <AGENTICA_PROJECT_DIR>/<cwd-name>/<session_id>.jsonl
- load() replays from the last compact_boundary
- provider_checkpoint entries attach opaque same-provider state without changing visible history
- Large file optimization: only parse bytes after the last boundary

JSONL format (CC-aligned):
    {"type":"user","uuid":"...","parent_uuid":null,"session_id":"...","cwd":"...","timestamp":"2026-04-02T07:32:26.046Z","version":"1.3.3","git_branch":"main","content":"..."}
    {"type":"assistant","uuid":"...","parent_uuid":"<prev>","timestamp":"...","content":"...","model":"gpt-4o","usage":{...}}
    {"type":"compact_boundary","uuid":"...","parent_uuid":null,"timestamp":"...","summary":"..."}
"""
import glob
import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections import OrderedDict, deque
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Protocol, Tuple, Union, runtime_checkable
from uuid import uuid4

from agentica.agent.history_filter import _text_from_content_blocks, strip_tool_call_provider_state
from agentica.compression.tool_result_storage import get_project_dir, safe_user_segment
from agentica.compression.token_budget import (
    CONTEXT_WINDOW_OPEN,
    WINDOW_CONTINUATION_MARK,
)
from agentica.session.rows import (
    STEER_GUIDANCE_PREFIX,
    classify_user,
    is_window_replay,
    legacy_tool_result_blocks,
    mark_window_replays,
    split_media_markers,
    strip_image_markers,
    tool_error_of,
)
from agentica.utils.log import logger
from agentica.utils.skill_invocation import invocation_label
from agentica.utils.tokens import count_text_tokens
from agentica.utils import fast_json
from agentica.session import read_cache as _read_cache

if TYPE_CHECKING:
    from agentica.model.message import Message


@runtime_checkable
class _ToDict(Protocol):
    """Object exposing a ``to_dict()`` method (e.g. GoalState)."""

    def to_dict(self) -> Dict[str, Any]:  # pragma: no cover - protocol marker
        ...

# Large file optimization threshold (5MB, same as CC's SKIP_PRECOMPACT_THRESHOLD)
_LARGE_FILE_THRESHOLD = 5 * 1024 * 1024

# Full trace analyses (bodies included) of recently read logs, newest last.
# Opening a call, stepping through the list with the arrow keys and searching
# each used to scan the whole file again: ~0.1 s for a 6 MB log, ~0.85 s for an
# 87 MB one, all of it holding the GIL against everything else the gateway
# serves. Keyed by (path, mtime, size), so a log that grows is read afresh.
_ANALYSIS_CACHE_MAX_ENTRIES = 3
_ANALYSIS_CACHE_MAX_BYTES = 192 * 1024 * 1024  # of source logs, a proxy for memory held
_analysis_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_analysis_cache_lock = threading.Lock()

_RAW_ENTRIES_CACHE_MAX = 4
_RAW_ENTRIES_MAX_BYTES = 192 * 1024 * 1024
_raw_entries_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_raw_entries_lock = threading.Lock()

_TAIL_INTERRUPTED_CACHE_MAX = 512
_tail_interrupted_cache: "OrderedDict[str, tuple[int, int, bool]]" = OrderedDict()
_tail_interrupted_lock = threading.Lock()

_WINDOW_TOC_CACHE_MAX = 64
_window_toc_cache: "OrderedDict[str, tuple[int, int, int, List[tuple]]]" = OrderedDict()
_window_toc_lock = threading.Lock()


def _raw_prefix_digest(fh, upto_offset: int) -> str:
    """Fast fingerprint over head (4KB) and pre-tail (512B) to catch in-place rewrites."""
    h = hashlib.sha1()
    fh.seek(0)
    h.update(fh.read(min(4096, upto_offset)))
    if upto_offset > 4096:
        tail_start = max(4096, upto_offset - 512)
        fh.seek(tail_start)
        h.update(fh.read(upto_offset - tail_start))
    return h.hexdigest()


def _drop_consumed_window_preamble(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop an idle-/compact placeholder that the next user turn already folded in.

    JSONL is append-only, so the placeholder stays on disk after the next
    request carries it. Replaying both would be consecutive user roles.
    """
    kept: List[Dict[str, Any]] = []
    n = len(messages)
    for i, msg in enumerate(messages):
        content = msg.get("content") or ""
        nxt = messages[i + 1] if i + 1 < n else None
        if (
            nxt is not None
            and nxt.get("role") == "user"
            and msg.get("role") == "user"
            and isinstance(content, str)
            and content.startswith(CONTEXT_WINDOW_OPEN)
            and WINDOW_CONTINUATION_MARK in content
        ):
            continue
        kept.append(msg)
    return kept

# Marker file written once per project directory. ``sanitize_path`` hashes the
# work_dir into the directory name and cannot be reversed, so without this the
# only way to learn which project a stored session belongs to is to parse a
# transcript. ``project.json`` also holds the project-scoped active profile.
from agentica.config.project import (
    ensure_project_work_dir,
    read_project_file,
)


def _get_default_base_dir(
    work_dir: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Get default session storage directory.

    Sessions are scoped by project (work_dir) AND user, so the same project
    resolves to the same directory regardless of entrypoint (CLI or Web). This
    is what lets both entrypoints list a consistent set of sessions for a given
    project + user.

    Path: <AGENTICA_PROJECTS_DIR>/<user_id>/<work_dir-hash>/

    Args:
        work_dir: Project working directory. Defaults to the process cwd, which
            is correct for the CLI (cwd == project) but must be passed explicitly
            for the Web (per-session work_dir differs from the server cwd).
        user_id: Owner of the sessions. Keeps different users' sessions apart.
    """
    from agentica.config.project import project_base_dir

    return project_base_dir(work_dir or os.getcwd(), user_id=user_id)


def iso_timestamp(epoch: Optional[float] = None) -> str:
    """ISO 8601 with milliseconds (CC convention); now unless ``epoch`` is given.

    ``epoch`` is a ``time.time()`` reading of a moment that has already passed.
    The streaming loop captures one per phase of a request and writes the rows
    when the request ends, so the timeline can show what happened when instead
    of collapsing the whole call into the instant it was persisted.
    """
    moment = (
        datetime.fromtimestamp(epoch, timezone.utc) if epoch is not None
        else datetime.now(timezone.utc)
    )
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _parse_iso_timestamp(value: Any) -> Optional[float]:
    """ISO-8601 string → epoch seconds; None on anything unparseable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def local_turn_stamp(value: Any) -> str:
    """A JSONL ``timestamp`` as the user's wall clock, ``YYYY-MM-DD HH:MM``.

    The log stores UTC and the CLI prints local, so rendering the stored text
    verbatim showed the same turn two ways: ``16:43`` in a tool result or a
    list, ``00:43`` in the transcript. Every user- or model-facing stamp that
    comes from a log row must go through here.

    ``Z`` / epoch values are instants and are converted; a naive string is
    taken as already-local; anything unparseable is returned trimmed rather
    than dropped, so a legacy row is still legible.
    """
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        if value <= 0:
            return ""
        return datetime.fromtimestamp(float(value)).strftime("%Y-%m-%d %H:%M")
    text = str(value).strip()
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:16].replace("T", " ")
    return moment.astimezone().strftime("%Y-%m-%d %H:%M")


def is_session_unread(last_timestamp: Any, last_read_at: Any) -> bool:
    """True when the log has a later event than the last time the user opened it.

    Missing either stamp is *not* unread: older sessions have no ``last_read_at``
    and must not all light up a green dot after upgrade.
    """
    last = _parse_iso_timestamp(last_timestamp)
    read = _parse_iso_timestamp(last_read_at)
    if last is None or read is None:
        return False
    return last > read


def is_session_snoozed(snoozed_until: Any, now: Optional[float] = None) -> bool:
    """True while ``snoozed_until`` is a valid ISO timestamp strictly in the future."""
    until = _parse_iso_timestamp(snoozed_until)
    if until is None:
        return False
    return until > (time.time() if now is None else now)


ORGANIZE_ACTIONS = frozenset({
    "settle", "unsettle",
    "snooze", "unsnooze",
    "mark_unread", "mark_read",
    "pin", "unpin",
    "archive", "unarchive",
})


# ----------------------------------------------------------------------
# Trajectory equivalence (canonical log vs what was really sent)
# ----------------------------------------------------------------------
# The session log is written at the end of a turn by walking
# ``run_response.messages`` (agentica/runner/persist.py). Nothing used to
# guarantee that the rebuilt log projects back to the message sequence the
# provider actually saw: a regression there is invisible until a later
# ``/resume`` gets a provider 400 ("messages with role 'tool' must be a
# response to a preceding message with 'tool_calls'"), which has happened
# once already. These helpers make that an assertable invariant.

_TRAJECTORY_ROLES = ("user", "assistant", "tool")


def _msg_field(message: Any, name: str) -> Any:
    """Read ``name`` off a message dict OR a ``Message`` object."""
    if isinstance(message, dict):
        return message.get(name)
    return getattr(message, name, None)


def _tool_call_ids(tool_calls: Any) -> tuple:
    """Ids of an assistant message's tool_calls, in call order."""
    if not isinstance(tool_calls, (list, tuple)):
        return ()
    ids = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            ids.append(str(tc.get("id") or ""))
        else:
            ids.append(str(getattr(tc, "id", "") or ""))
    return tuple(ids)


def _has_text(message: Any) -> bool:
    content = _msg_field(message, "content")
    if isinstance(content, str):
        return bool(content.strip())
    return content is not None and content != []


def _anthropic_tool_result_ids(message: Any) -> tuple:
    """Ids answered by an Anthropic-shaped tool answer, in block order.

    Anthropic replies to a tool call with ``role="user"`` carrying
    ``tool_result`` blocks. Read as a plain user message it looks like the
    turn simply never answered its ``tool_use``, so the pairing check was
    blind on the one provider that rejects that shape.
    """
    content = _msg_field(message, "content")
    if _msg_field(message, "role") != "user" or not isinstance(content, list):
        return ()
    return tuple(
        str(block.get("tool_use_id"))
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_result"
        and block.get("tool_use_id")
    )


def _anthropic_tool_result_blocks(message: Any) -> List[Dict[str, Any]]:
    """Return the ``tool_result`` blocks of an Anthropic-shaped tool answer."""
    content = _msg_field(message, "content")
    if _msg_field(message, "role") != "user" or not isinstance(content, list):
        return []
    return [
        block
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_result"
        and block.get("tool_use_id")
    ]


def _legacy_anthropic_assistant_blocks(content: Any) -> List[Dict[str, Any]]:
    """Anthropic assistant blocks mistakenly serialized onto ``assistant.content``."""
    if not isinstance(content, str) or not content.lstrip().startswith("["):
        return []
    try:
        parsed = fast_json.loads(content)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list) or not parsed:
        return []
    allowed = {"thinking", "redacted_thinking", "tool_use", "text"}
    if not all(isinstance(block, dict) and block.get("type") in allowed for block in parsed):
        return []
    if not any(block.get("type") in {"thinking", "redacted_thinking", "tool_use"} for block in parsed):
        return []
    return parsed


def trajectory_skeleton(messages: List[Any]) -> List[tuple]:
    """Structure of a message sequence, stripped of everything cosmetic.

    Keeps only what a provider validates and what the historical resume-400
    bug corrupted: the role order, which assistant carried which tool_call
    ids, and which tool result answered which id. Content, metrics and
    timestamps are deliberately ignored — compaction, markers and
    synthesized messages rewrite content legally.

    An Anthropic ``role="user"`` message of ``tool_result`` blocks is the
    same step as the OpenAI ``role="tool"`` messages it stands in for: one
    ``("tool", id)`` per block, so both wire shapes compare equal.

    Two normalisations encode legal log-vs-live differences:
    - messages with neither text nor tool_calls are dropped (the log does not
      write an empty assistant, the live list may hold one)
    - consecutive plain user (or plain assistant) messages collapse into one
      (the log writes a single ``user`` entry per turn and a single final
      ``assistant`` entry, the live list may hold several)
    """
    items: List[tuple] = []
    for message in messages or []:
        role = _msg_field(message, "role")
        if role not in _TRAJECTORY_ROLES:
            continue
        if role == "tool":
            items.append(("tool", str(_msg_field(message, "tool_call_id") or "")))
            continue
        result_ids = _anthropic_tool_result_ids(message)
        if result_ids:
            items.extend(("tool", tc_id) for tc_id in result_ids)
            continue
        tool_calls = _msg_field(message, "tool_calls")
        if role == "assistant" and tool_calls:
            items.append(("assistant_tool_calls", _tool_call_ids(tool_calls)))
            continue
        if not _has_text(message):
            continue
        items.append((role, ()))

    collapsed: List[tuple] = []
    for item in items:
        if collapsed and item == collapsed[-1] and item[0] in ("user", "assistant"):
            continue
        collapsed.append(item)
    return collapsed


def _tool_pairing_error(skeleton: List[tuple]) -> Optional[str]:
    """Describe the first orphaned/mis-ordered tool result, or None."""
    pending: List[str] = []
    for idx, item in enumerate(skeleton):
        kind = item[0]
        if kind == "assistant_tool_calls":
            pending = list(item[1])
        elif kind == "tool":
            if not pending:
                return (
                    f"tool result at index {idx} (tool_call_id={item[1]!r}) is not "
                    f"preceded by an assistant carrying tool_calls"
                )
            if item[1] not in pending:
                return (
                    f"tool result at index {idx} (tool_call_id={item[1]!r}) does not "
                    f"answer the preceding assistant's tool_calls {tuple(pending)!r}"
                )
            pending.remove(item[1])
        else:
            pending = []
    return None


def _format_skeleton(skeleton: List[tuple]) -> str:
    parts = []
    for kind, payload in skeleton:
        parts.append(f"{kind}{list(payload) if payload else ''}" if payload else kind)
    return " -> ".join(parts) if parts else "<empty>"


def assert_trajectory_equivalent(derived: List[Any], actual: List[Any]) -> Optional[str]:
    """Compare a log projection against the trajectory really sent to a provider.

    ``derived`` comes from :meth:`SessionLog.derive_messages`, ``actual`` is
    the live turn (``Message`` objects or dicts). Returns ``None`` when the two
    are structurally equivalent, otherwise a human-readable description of the
    first divergence — suitable for a log warning and for a test assertion.

    Equivalence is structural only: same role order, same tool_call ids in the
    same order, every tool result answering the assistant that requested it.
    Content is never compared.
    """
    derived_skeleton = trajectory_skeleton(derived)
    actual_skeleton = trajectory_skeleton(actual)

    pairing = _tool_pairing_error(derived_skeleton)
    if pairing is not None:
        return (
            f"log projection is not replayable: {pairing} "
            f"(log={_format_skeleton(derived_skeleton)})"
        )

    if derived_skeleton != actual_skeleton:
        for idx in range(max(len(derived_skeleton), len(actual_skeleton))):
            left = derived_skeleton[idx] if idx < len(derived_skeleton) else None
            right = actual_skeleton[idx] if idx < len(actual_skeleton) else None
            if left != right:
                return (
                    f"trajectory diverges at index {idx}: log={left!r} live={right!r} "
                    f"(log={_format_skeleton(derived_skeleton)} | "
                    f"live={_format_skeleton(actual_skeleton)})"
                )
    return None


class ActivePrelude(NamedTuple):
    """Last sent system prompt, tool order, and the facts that must not be re-guessed."""

    system_prompt: Optional[str]
    tools: List[str]
    runtime_state: Optional[Dict[str, str]]
    agents_md_digest: Optional[str]
    # Fingerprints of the tool policy guides that were rendered into
    # ``system_prompt``. A resumed agent marks these as already delivered and
    # sends a reminder for anything else — without them it would mistake the
    # live policy list for what the pinned prompt contains and silently drop
    # the guides of tools that appeared since.
    tool_policy_keys: List[str]


def tool_policy_key(policy: str) -> str:
    """Stable fingerprint for one rendered tool-policy guide."""
    return hashlib.sha1(policy.encode("utf-8", "replace")).hexdigest()


def _runtime_trace_key(
    runtime_state: Optional[Dict[str, str]],
    agents_md_digest: Optional[str],
) -> str:
    return json.dumps(
        {"runtime_state": runtime_state or {}, "agents_md_digest": agents_md_digest or ""},
        sort_keys=True,
        ensure_ascii=False,
    )


def _policy_keys_field(entry: Dict[str, Any]) -> Optional[List[str]]:
    """Read a recorded tool-policy fingerprint list, or None when absent."""
    raw = entry.get("tool_policy_keys")
    if not isinstance(raw, list):
        return None
    return [str(key) for key in raw if key]


def _runtime_fields(entry: Dict[str, Any]) -> tuple[Optional[Dict[str, str]], Optional[str]]:
    raw = entry.get("runtime_state")
    state: Optional[Dict[str, str]] = None
    if isinstance(raw, dict):
        state = {str(key): str(value) for key, value in raw.items()}
    digest = entry.get("agents_md_digest")
    return state, digest if isinstance(digest, str) and digest else None


class SessionLog:
    """Append-only JSONL session log with UUID chain. Enables session resume.

    Mirrors CC's sessionStorage.ts core design:
    - Each entry has uuid + parent_uuid forming a linked list
    - compact_boundary breaks the chain (parent_uuid=null)
    - Conversation rows stamped with session_id, cwd, version, git_branch;
      event rows omit cwd/version/git_branch except ``session_meta``
    - timestamp uses ISO 8601 string format
    - Default path: <AGENTICA_PROJECTS_DIR>/<cwd-name>/<session_id>.jsonl
    - Large files: only read bytes after last compact_boundary
    - load() returns messages ready to inject into WorkingMemory
    """

    def __init__(
        self,
        session_id: str,
        base_dir: Optional[str] = None,
        search_index: Optional[Any] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
    ):
        self.session_id = session_id
        self.user_id = user_id
        # base_dir wins when given (explicit override). Otherwise derive it from
        # the project (work_dir) + user_id so CLI and Web scope sessions the
        # same way for the same project + user.
        if base_dir:
            self.base_dir = Path(base_dir)
            # An explicit base_dir carries no project identity of its own, so
            # only stamp the marker when the caller also named the work_dir.
            project_work_dir = work_dir
        else:
            project_work_dir = work_dir or os.getcwd()
            self.base_dir = Path(
                _get_default_base_dir(work_dir=project_work_dir, user_id=user_id)
            )
        self.path = self.base_dir / f"{session_id}.jsonl"
        self.meta_path = self.base_dir / f"{session_id}.meta.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if project_work_dir:
            ensure_project_work_dir(self.base_dir, project_work_dir)
        self._last_uuid: Optional[str] = None
        # Stamp the session's project, not the process cwd. The gateway serves
        # many sessions from one process whose cwd is the agentica checkout;
        # using getcwd() made every web trace look like git:main …/Codes/agentica.
        self._cwd: str = self._stamp_cwd(project_work_dir, self.base_dir)
        self._version: str = self._get_version()
        self._git_branch: Optional[str] = self._get_git_branch(self._cwd)
        # Optional search index for dual-write (FTS5 acceleration).
        # If set, each append() also writes to the search index.
        self._search_index = search_index
        self._search_index_healthy: bool = True
        # Turn-scoped bookkeeping for in-turn (incremental) persistence: what
        # the CURRENT turn has already put on disk. The end-of-turn write then
        # backfills only what is missing instead of writing a second copy.
        # See ``begin_turn`` and agentica/runner/persist.py.
        self._turn_start_uuid: Optional[str] = None
        self._turn_user_uuid: Optional[str] = None
        self._last_append_ok: bool = True
        self._turn_written_tool_call_ids: set = set()
        self._turn_written_tool_call_rounds: set = set()
        # What ``append_trace_prelude`` last wrote, so the same header is not
        # repeated on every request of the session.
        self._trace_prelude_key: Optional[str] = None
        self._trace_runtime_key: Optional[str] = None
        # The tool-policy fingerprints that went into the last written prelude,
        # so a guide added mid-session records a new row set once.
        self._trace_policy_key_str: Optional[str] = None
        # Prompt size of the immediately preceding LLM request in the current
        # context window, used to measure step-over-step prefix reuse and cliffs.
        self._last_request_prompt_tokens: int = 0
        # Per-message digests of the preceding request in this window. A cache
        # cliff over an unchanged prefix is the provider dropping its cache; a
        # cliff where these differ is the request itself having changed.
        self._last_request_digests: Optional[List[str]] = None
        self._last_request_model_id: Optional[str] = None

    def begin_turn(self) -> None:
        """Open a turn for incremental writes (resets the per-turn bookkeeping).

        Must be called once per turn, before anything of that turn is appended.
        Everything written mid-turn is recorded here so the end-of-turn write —
        which rebuilds the whole turn from ``run_response.messages`` — skips the
        entries that already reached disk. Without this the two paths would
        duplicate every tool round and resume would replay each of them twice.

        Also pins where this turn's entries begin (``_turn_start_uuid``), which
        is what ``derive_messages(since_uuid=...)`` slices on.
        """
        self._turn_start_uuid = self._last_uuid
        self._turn_user_uuid = None
        self._turn_written_tool_call_ids = set()
        self._turn_written_tool_call_rounds = set()

    @staticmethod
    def _get_version() -> str:
        try:
            from agentica.version import __version__
            return __version__
        except Exception:
            return "unknown"

    @staticmethod
    def _stamp_cwd(work_dir: Optional[str], base_dir: Path) -> str:
        raw = work_dir
        if not raw:
            recorded = read_project_file(base_dir).get("work_dir")
            if isinstance(recorded, str) and recorded:
                raw = recorded
        if raw:
            return os.path.abspath(os.path.expanduser(raw))
        return os.getcwd()

    def set_cwd(self, work_dir: str) -> None:
        """Point later stamps at a new project directory."""
        self._cwd = os.path.abspath(os.path.expanduser(work_dir))
        self._git_branch = self._get_git_branch(self._cwd)

    @staticmethod
    def _get_git_branch(cwd: Optional[str] = None) -> Optional[str]:
        import subprocess
        try:
            result = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=cwd,
                capture_output=True, text=True, timeout=3,
            )
        except (OSError, UnicodeError, subprocess.SubprocessError):
            return None
        branch = result.stdout.strip()
        return branch if result.returncode == 0 and branch else None

    # ------------------------------------------------------------------
    # Append operations (write-only, atomic per line)
    # ------------------------------------------------------------------

    def append(self, role: str, content: str, **meta: Any) -> str:
        """Append a message entry. Returns the generated uuid.

        Args:
            role: "user", "assistant", "system", or "tool"
            content: Message content
            **meta: Extra fields (tool_name, tool_call_id, is_error, model, usage, etc.)
        """
        entry_uuid = str(uuid4())
        entry = {
            "type": role,
            "uuid": entry_uuid,
            "parent_uuid": self._last_uuid,
            "session_id": self.session_id,
            "cwd": self._cwd,
            "timestamp": iso_timestamp(),
            "version": self._version,
            "git_branch": self._git_branch,
            "content": content,
            **meta,
        }
        self._last_append_ok = self._append(entry)
        self._last_uuid = entry_uuid
        self._index_user_row(entry)
        if role in ("user", "assistant") and self.meta_path.exists():
            meta = self._read_meta(self.meta_path)
            if meta.get("settled_at") or meta.get("snoozed_until"):
                self._write_meta({"settled_at": None, "snoozed_until": None})
        return entry_uuid

    def append_steer(self, record: Dict[str, Any]) -> None:
        """Write a delivered steer once, whether flushed live or backfilled."""
        if record["id"] in self._turn_written_tool_call_ids:
            return
        meta = {
            key: record[key] for key in ("automated", "source", "message_id") if record[key]
        }
        self.append("user", record["text"], steer=True, timestamp=record["timestamp"], **meta)
        if self._last_append_ok:
            self._turn_written_tool_call_ids.add(record["id"])

    def append_compact_boundary(
        self,
        summary: str,
        *,
        model: Optional[str] = None,
        covered_prefix_hash: Optional[str] = None,
        window_id: Optional[int] = None,
        trigger: str = "auto",
        notes_path: Optional[str] = None,
        window_topic: str = "",
    ) -> str:
        """Mark a compaction boundary. Breaks the UUID chain (parent_uuid=null).

        On resume, all entries before the last boundary are discarded.
        An empty ``summary`` is a new-window cut (no synthesised summary turn).
        A non-empty summary is legacy Layer 2 and still replayed as a pair.

        ``model`` and ``covered_prefix_hash`` attach projection lineage data:
        the boundary records the identity it was compacted under (see
        ``lineage_key``) plus a hash of the replaced span, so a later resume
        can distrust a stale summary instead of replaying it blindly.

        ``trigger`` is ``"manual"`` for a user's ``/compact`` (CLI or Web) and
        ``"auto"`` for threshold / reactive cuts. The command itself is not a
        logged user row, so a transcript rebuilt from the log (Web refresh)
        reads this to show the ``/compact`` the user typed.

        ``notes_path`` is the session notes file the new window starts from,
        so a replayed compact card can link it even when the preamble carries
        no ``<session_notes>`` (empty notes file).
        """
        entry_uuid = str(uuid4())
        row = {
            "type": "compact_boundary",
            "uuid": entry_uuid,
            "parent_uuid": None,  # breaks the chain — CC convention
            "session_id": self.session_id,
            "cwd": self._cwd,
            "timestamp": iso_timestamp(),
            "version": self._version,
            "git_branch": self._git_branch,
            "summary": summary,
            "window_id": window_id,
            "trigger": trigger,
            "notes_path": notes_path,
            "lineage_key": self.lineage_key(model),
            "model": model,
            "covered_prefix_hash": covered_prefix_hash,
        }
        clean_topic = " ".join((window_topic or "").split())[:100]
        if clean_topic:
            row["window_topic"] = clean_topic
        self._append(row)
        self._last_uuid = entry_uuid
        self._last_request_prompt_tokens = 0
        self._last_request_digests = None
        self._last_request_model_id = None
        return entry_uuid

    def _scan_compact_boundaries(self) -> tuple[int, List[tuple]]:
        """Return ``(max_window_id, [(window_id, topic), ...])``, cached by stat."""
        if not self.path.exists():
            return 0, []
        path_str = str(self.path)
        try:
            stat = self.path.stat()
        except OSError:
            return 0, []
        with _window_toc_lock:
            cached = _window_toc_cache.get(path_str)
            if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
                _window_toc_cache.move_to_end(path_str)
                return cached[2], list(cached[3])
        items: List[tuple] = []
        max_wid = 0
        boundary_count = 0
        try:
            with open(self.path, "rb") as f:
                for raw in f:
                    if b'"compact_boundary"' not in raw:
                        continue
                    try:
                        entry = fast_json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if entry.get("type") != "compact_boundary":
                        continue
                    boundary_count += 1
                    wid = entry.get("window_id")
                    if wid is not None:
                        wid_int = int(wid)
                        if wid_int > max_wid:
                            max_wid = wid_int
                    else:
                        if boundary_count > max_wid:
                            max_wid = boundary_count
                    topic = entry.get("window_topic") or entry.get("summary") or ""
                    if wid is not None and topic:
                        items.append((int(wid), str(topic)[:100]))
        except OSError:
            return 0, []
        with _window_toc_lock:
            _window_toc_cache[path_str] = (stat.st_size, stat.st_mtime_ns, max_wid, items)
            _window_toc_cache.move_to_end(path_str)
            while len(_window_toc_cache) > _WINDOW_TOC_CACHE_MAX:
                _window_toc_cache.popitem(last=False)
        return max_wid, items

    def last_window_id(self) -> int:
        """Highest ``window_id`` recorded on past compact boundaries (0 if none)."""
        max_wid, _ = self._scan_compact_boundaries()
        return max_wid

    def window_toc(self, limit: int = 20) -> List[tuple]:
        """Return ``[(window_id, topic), ...]`` for past compact boundaries."""
        _, items = self._scan_compact_boundaries()
        return items[-max(1, limit):]

    def lineage_key(self, model: Optional[str] = None) -> str:
        """Identity of the cached projection boundary: session + cwd + branch + model.

        Deliberately excludes timestamps, message counts and content hashes —
        those change every turn and would invalidate the projection constantly
        (Reasonix promptCacheKey, internal/agent/preflight.go:280-287). When any
        part changes (model switch, branch hop) an old boundary must not be
        trusted as the conversation summary.
        """
        return "|".join(
            [
                str(self.session_id or ""),
                str(self._cwd or ""),
                str(self._git_branch or ""),
                str(model or ""),
            ]
        )

    def append_post_compact_messages(self, messages: List["Message"]) -> int:
        """Persist the turn compaction preserved, right after a compact_boundary.

        ``load()`` replays only the entries after the last boundary, and
        synthesises the summary turn from the boundary itself. So the caller
        passes the *preserved tail* (never the summary turn, which would then
        appear twice); without it, ``/compact`` followed by ``/fork`` or
        ``/resume`` keeps the summary and drops the pending question.
        System messages are skipped — they are rebuilt when the Agent is created —
        and so are runtime notices (todo reminder, file-change note, the images
        a tool sent for the model to look at, the max-tokens "continue"): the
        tail is the conversation, and those were never part of it. Rows this
        turn already logged are marked ``window_replay``.
        This runs before the request goes out, so the trailing user message is
        still the request copy: it is written without its request-only blocks
        (recall, hook context), which ``load()`` must not replay.
        """
        written = 0
        question_logged = self._turn_user_uuid is not None
        tool_name_by_id: Dict[str, str] = {}
        for m in messages:
            if m.role == "assistant" and m.tool_calls:
                for tc in m.tool_calls:
                    if isinstance(tc, dict) and tc.get("id"):
                        fn = tc.get("function")
                        name = fn.get("name") if isinstance(fn, dict) else None
                        if name:
                            tool_name_by_id[str(tc["id"])] = str(name)
        for msg in messages:
            if msg.role not in ("user", "assistant", "tool"):
                continue
            if msg._runtime_notice:
                continue
            tool_blocks = _anthropic_tool_result_blocks(msg)
            if tool_blocks:
                # Anthropic packs tool results into a role="user" list of
                # tool_result blocks; persist them as separate "tool" rows
                # matching _persist_assistant_tool_calls rather than dumping
                # JSON onto a "user" row.
                for block in tool_blocks:
                    tc_id = str(block["tool_use_id"])
                    tool_meta: Dict[str, Any] = {"tool_call_id": tc_id}
                    if tc_id in self._turn_written_tool_call_ids:
                        tool_meta["window_replay"] = True
                    else:
                        self._turn_written_tool_call_ids.add(tc_id)
                    if tc_id in tool_name_by_id:
                        tool_meta["tool_name"] = tool_name_by_id[tc_id]
                    if block.get("is_error"):
                        tool_meta["is_error"] = True
                    self.append("tool", _text_from_content_blocks(block.get("content")), **tool_meta)
                    written += 1
                continue
            meta: Dict[str, Any] = {}
            if self._already_logged_this_turn(msg, question_logged):
                # The window re-writes it so ``load()`` (which replays from the
                # boundary) has it; the row itself is already on disk above
                # the boundary. Readers of the conversation skip the copy.
                meta["window_replay"] = True
            if msg.role == "user" and not msg._injected:
                question_logged = False  # only the turn's own question was logged
            if msg.role == "user" and msg.automated:
                meta["automated"] = True
            if msg.role == "user" and msg._injected and msg._steered_items:
                meta["steer"] = True
            if msg.tool_call_id:
                meta["tool_call_id"] = msg.tool_call_id
            if msg.tool_name:
                meta["tool_name"] = msg.tool_name
            if msg.tool_args is not None:
                meta["tool_args"] = msg.tool_args
            if msg.tool_calls:
                meta["tool_calls"] = msg.tool_calls
            if msg.reasoning_content:
                meta["reasoning_content"] = msg.reasoning_content
            if msg.finish_reason is not None:
                meta["finish_reason"] = msg.finish_reason
            if msg.provider_checkpoint is not None:
                meta["provider_checkpoint"] = msg.provider_checkpoint
            if msg.metrics:
                meta["metrics"] = msg.metrics
            if msg.role == "tool":
                if msg.tool_call_error:
                    meta["is_error"] = True
                if msg.tool_call_id:
                    self._turn_written_tool_call_ids.add(msg.tool_call_id)
            content = msg.durable_content()
            if msg.role == "assistant":
                if isinstance(content, list):
                    provider_data = dict(msg.provider_data) if isinstance(msg.provider_data, dict) else {}
                    provider_data.setdefault("anthropic_blocks", msg.content)
                    meta["provider_data"] = provider_data
                    content = _text_from_content_blocks(content)
                elif msg.provider_data is not None:
                    meta["provider_data"] = msg.provider_data
                if msg.tool_calls:
                    ids = tuple(str(tc.get("id") or "") for tc in msg.tool_calls if isinstance(tc, dict))
                    if ids and all(ids):
                        self._turn_written_tool_call_rounds.add(ids)
            if msg._request_only_blocks and isinstance(msg.content, str):
                # Replay sends what the provider already cached; the
                # transcript shows what the person typed.
                meta["wire_content"] = msg.content
                meta["request_only_blocks"] = list(msg._request_only_blocks)
            if content is None:
                content = ""
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            self.append(msg.role, content, **meta)
            written += 1
        return written

    def _already_logged_this_turn(self, msg: "Message", question_logged: bool) -> bool:
        """Was ``msg`` written to this log earlier in the current turn?

        Read from the turn's own write bookkeeping (``begin_turn``): the
        question once ``_turn_user_uuid`` is set, a tool round by its call ids,
        a tool result by its call id.
        """
        result_ids = _anthropic_tool_result_ids(msg)
        if result_ids:
            return all(tc_id in self._turn_written_tool_call_ids for tc_id in result_ids)
        if msg.role == "user":
            return question_logged and not msg._injected
        if msg.role == "assistant":
            ids = tuple(str(tc.get("id") or "") for tc in msg.tool_calls or [] if isinstance(tc, dict))
            return bool(ids) and all(ids) and ids in self._turn_written_tool_call_rounds
        return bool(msg.tool_call_id) and msg.tool_call_id in self._turn_written_tool_call_ids

    def append_provider_checkpoint(self, checkpoint: Dict[str, Any]) -> str:
        """Persist opaque provider state without changing the visible transcript."""
        entry_uuid = str(uuid4())
        self._append({
            "type": "provider_checkpoint",
            "uuid": entry_uuid,
            "parent_uuid": self._last_uuid,
            "session_id": self.session_id,
            "cwd": self._cwd,
            "timestamp": iso_timestamp(),
            "version": self._version,
            "git_branch": self._git_branch,
            "checkpoint": checkpoint,
        })
        self._last_uuid = entry_uuid
        return entry_uuid

    # ------------------------------------------------------------------
    # Goal entries (standing-goal loop; see agentica/agent/goals.py)
    # ------------------------------------------------------------------
    # ``type="goal"`` entries snapshot the GoalState. They break the
    # parent_uuid chain (parent_uuid=None) like compact_boundary so they
    # NEVER show up in load() / _build_messages() (which whitelists only
    # user/assistant/system/tool).

    def append_goal(self, goal_state: Any) -> str:
        """Append a goal state snapshot. Returns entry uuid.

        ``goal_state`` may be a ``GoalState`` dataclass or any object with a
        ``to_dict()`` method.
        """
        if isinstance(goal_state, dict):
            payload = dict(goal_state)
        elif isinstance(goal_state, _ToDict):
            payload = goal_state.to_dict()
        else:
            raise TypeError(
                f"append_goal expected GoalState or dict, got {type(goal_state).__name__}"
            )

        entry_uuid = str(uuid4())
        self._append({
            "type": "goal",
            "uuid": entry_uuid,
            "parent_uuid": None,  # break chain like compact_boundary
            "session_id": self.session_id,
            "cwd": self._cwd,
            "timestamp": iso_timestamp(),
            "version": self._version,
            "git_branch": self._git_branch,
            "goal": payload,
        })
        # Do NOT update _last_uuid — goal entries are out-of-band and must
        # not interfere with the conversation UUID chain.
        return entry_uuid

    # ------------------------------------------------------------------
    # Trace lifecycle events (observability; never replayed into the model)
    # ------------------------------------------------------------------
    # ``type="event"`` rows share the JSONL with the conversation. They are
    # out-of-band like ``goal``: parent_uuid is null, ``_last_uuid`` is not
    # advanced, ``load()`` never projects them. Resume stays a whitelist of
    # user/assistant/system/tool; adding a new event name cannot feed the
    # model. The Trace page derives its timeline from these rows plus
    # existing ``tool`` / ``compact_boundary`` entries.

    def append_event(self, name: str, *, timestamp: Optional[str] = None, **payload: Any) -> str:
        """Append a lifecycle event. Returns the entry uuid.

        ``name`` is the event kind (``request_begin``, ``request_end``,
        ``thinking``, ``text``, ``tool_call``, ``approval_decision``,
        ``token_usage``). Extra fields are stored on the row as-is.

        ``timestamp`` (``iso_timestamp()``) records a moment that has already
        passed. A streamed request only knows *afterwards* that reasoning
        stopped at 1.9s and the reply finished at 4.7s, and stamping both rows
        with the time they were written collapses the request into one instant —
        which is what made the Trace timeline draw a single bar over a turn that
        actually thought, called a tool and then answered. Rows stay in write
        order; only the clock is corrected.

        ``cwd`` / ``version`` / ``git_branch`` are deliberately NOT stamped
        here. Events are the bulk of the file (79% of rows in a long session)
        and these three never vary within one, so repeating them cost ~8% of
        the log for no reader: ``trace.py`` takes the first occurrence it sees
        and the conversation rows still carry them. ``session_meta`` records
        them once, up front, for a log that is all events.
        """
        entry_uuid = str(uuid4())
        entry: Dict[str, Any] = {
            "type": "event",
            "name": name,
            "uuid": entry_uuid,
            "parent_uuid": None,
            "session_id": self.session_id,
            "timestamp": timestamp or iso_timestamp(),
        }
        if name == "session_meta":
            # The one event that must stand alone: a session whose log holds no
            # conversation rows yet still needs cwd/branch/version for Trace.
            entry["cwd"] = self._cwd
            entry["version"] = self._version
            entry["git_branch"] = self._git_branch
        entry.update(payload)
        self._append(entry)
        return entry_uuid

    def append_model_switch(
        self,
        *,
        from_profile: str = "",
        from_provider: str = "",
        from_model: str = "",
        from_effort: Optional[str] = None,
        to_profile: str = "",
        to_provider: str = "",
        to_model: str = "",
        to_effort: Optional[str] = None,
    ) -> str:
        """Record a mid-session model or reasoning-effort switch for chat timelines."""
        return self.append_event(
            "model_switch",
            **{
                "from": {
                    "profile": str(from_profile or ""),
                    "provider": str(from_provider or ""),
                    "model": str(from_model or ""),
                    **({"effort": str(from_effort)} if from_effort else {}),
                },
                "to": {
                    "profile": str(to_profile or ""),
                    "provider": str(to_provider or ""),
                    "model": str(to_model or ""),
                    **({"effort": str(to_effort)} if to_effort else {}),
                },
            },
        )

    def has_transcript(self) -> bool:
        """True when this session already has a non-empty JSONL transcript on disk."""
        try:
            return self.path.is_file() and self.path.stat().st_size > 0
        except OSError:
            return False

    def append_trace_prelude(
        self,
        *,
        model: Optional[str],
        provider: Optional[str],
        context_window: Optional[int],
        tools: List[str],
        system_prompt: str,
        runtime_state: Optional[Dict[str, str]] = None,
        agents_md_digest: Optional[str] = None,
        tool_policies: Optional[List[str]] = None,
    ) -> bool:
        """Write the observability header for this session. True if it wrote.

        Three things the timeline cannot reconstruct from the conversation
        rows: which model answered, which tools it could see, and the exact
        system prompt it was given. None of them is in ``load()``'s whitelist,
        so this cannot feed the model — it only makes the Trace page able to
        answer "what was this run actually configured with".

        Deduplicated by content, not by "once": a session that switches profile
        or reloads skills mid-flight writes a second header rather than letting
        the first one describe requests it no longer matches. The key lives on
        the instance, so a new process (``/resume``, an evicted gateway agent)
        writes one header of its own — which is correct, since it is a fresh
        prompt build.
        """
        digest = hashlib.sha1(
            "\u0000".join(
                [str(model or ""), str(provider or ""), *tools, system_prompt]
            ).encode("utf-8", "replace")
        ).hexdigest()
        runtime_key = _runtime_trace_key(runtime_state, agents_md_digest)
        policy_keys = [tool_policy_key(policy) for policy in tool_policies or [] if policy]
        policy_key_str = json.dumps(policy_keys, ensure_ascii=False)
        if digest == self._trace_prelude_key:
            if runtime_key != self._trace_runtime_key or policy_key_str != self._trace_policy_key_str:
                self._trace_runtime_key = runtime_key
                self._trace_policy_key_str = policy_key_str
                self.append_event(
                    "runtime_state",
                    runtime_state=runtime_state or {},
                    agents_md_digest=agents_md_digest or "",
                    tool_policy_keys=policy_keys,
                )
                return True
            return False
        self._trace_prelude_key = digest
        self._trace_runtime_key = runtime_key
        self._trace_policy_key_str = policy_key_str
        self.append_event(
            "session_meta",
            model=model,
            provider=provider,
            context_window=context_window,
            tool_count=len(tools),
            prelude_hash=digest,
            runtime_state=runtime_state or {},
            agents_md_digest=agents_md_digest or "",
            tool_policy_keys=policy_keys,
        )
        self.append_event("tool_list_ready", tools=list(tools), count=len(tools))
        if system_prompt:
            self.append_event(
                "system_prompt",
                content=system_prompt,
                tokens=count_text_tokens(system_prompt, model or "gpt-4o"),
            )
        return True

    def load_active_prelude(self, model: Optional[str] = None) -> ActivePrelude:
        """Recover the active window's last sent system prompt and tool order.

        Keeping ``messages[0]`` and the tool declaration order byte-identical
        across ``/resume`` or Gateway agent rebuilds preserves the provider's
        prefix cache instead of invalidating the entire conversation from
        token 0 when ``Today's date`` or workspace memory drifted on disk.

        Reset at each valid ``compact_boundary`` (a new window re-baselines
        node 0, matching dsh ``startsSeries``) and discarded when the recorded
        ``session_meta.model`` differs from ``model``.
        """
        if not self.path.exists():
            return ActivePrelude(None, [], None, None, [])

        entries = list(self._iter_entries())
        last_boundary_idx = -1
        last_boundary_entry: Optional[Dict[str, Any]] = None
        for idx, entry in enumerate(entries):
            if entry.get("type") == "compact_boundary":
                last_boundary_idx = idx
                last_boundary_entry = entry

        start_idx = 0
        if last_boundary_idx >= 0 and self._projection_valid(last_boundary_entry, model):
            start_idx = last_boundary_idx + 1

        active_model: Optional[str] = None
        active_prompt: Optional[str] = None
        active_tools: List[str] = []
        active_hash: Optional[str] = None
        active_runtime: Optional[Dict[str, str]] = None
        active_digest: Optional[str] = None
        active_policy_keys: Optional[List[str]] = None
        last_prompt_tokens = 0
        last_prompt_model: Optional[str] = None

        for entry in entries[start_idx:]:
            if entry.get("type") != "event":
                continue
            name = entry.get("name")
            if name == "session_meta":
                m = entry.get("model")
                active_model = str(m) if m is not None else None
                h = entry.get("prelude_hash")
                active_hash = str(h) if isinstance(h, str) and h else None
                state, digest = _runtime_fields(entry)
                if state is not None:
                    active_runtime = state
                if digest is not None:
                    active_digest = digest
                keys = _policy_keys_field(entry)
                if keys is not None:
                    active_policy_keys = keys
            elif name == "runtime_state":
                state, digest = _runtime_fields(entry)
                if state is not None:
                    active_runtime = state
                if digest is not None:
                    active_digest = digest
                keys = _policy_keys_field(entry)
                if keys is not None:
                    active_policy_keys = keys
            elif name == "tool_list_ready":
                tools = entry.get("tools")
                if isinstance(tools, list):
                    active_tools = [str(t) for t in tools if t]
            elif name == "system_prompt":
                content = entry.get("content")
                if isinstance(content, str) and content:
                    active_prompt = content
            elif name == "model_switch":
                ev_to = entry.get("to")
                sw_model = ev_to.get("model") if isinstance(ev_to, dict) else None
                if isinstance(sw_model, str) and sw_model:
                    active_model = sw_model
                    last_prompt_tokens = 0
                    last_prompt_model = None
            elif name == "token_usage":
                req = entry.get("request")
                if isinstance(req, dict):
                    p = int(req.get("input") or 0) + int(req.get("cache_read") or 0) + int(req.get("cache_write") or 0)
                    if p > 0:
                        last_prompt_tokens = p
                        req_model = req.get("model")
                        last_prompt_model = (
                            str(req_model).strip()
                            if isinstance(req_model, str) and req_model.strip()
                            else active_model
                        )
            elif name == "request_end":
                end_model = entry.get("model")
                if isinstance(end_model, str) and end_model.strip() and last_prompt_tokens > 0:
                    last_prompt_model = end_model.strip()

        if model and active_model and active_model != model:
            return ActivePrelude(None, [], None, None, [])

        # This read is also the resume path's first look at the window. Seed
        # the trace keys so the next request continues the prelude digest and
        # the cache-cliff baseline instead of writing a second header and
        # treating the first warm step as a cold start.
        if active_hash and self._trace_prelude_key is None:
            self._trace_prelude_key = active_hash
        if self._trace_runtime_key is None and (active_runtime is not None or active_digest):
            self._trace_runtime_key = _runtime_trace_key(active_runtime, active_digest)
        if self._trace_policy_key_str is None and active_policy_keys is not None:
            self._trace_policy_key_str = json.dumps(active_policy_keys, ensure_ascii=False)
        seed_model = last_prompt_model or active_model
        if (
            seed_model
            and last_prompt_tokens > 0
            and self._last_request_prompt_tokens == 0
        ):
            self._last_request_prompt_tokens = last_prompt_tokens
            if self._last_request_model_id is None:
                self._last_request_model_id = seed_model

        return ActivePrelude(
            active_prompt, active_tools, active_runtime, active_digest,
            active_policy_keys or [],
        )

    def iter_raw_entries(self):
        """Yield every JSONL object, skipping blank and corrupt lines."""
        yield from self._iter_entries()

    def load_goal(self) -> Optional[Dict[str, Any]]:
        """Read the LAST goal entry's payload, or None.

        Tail-reverse scan: streams the file in chunks from the end and
        stops at the first ``"type": "goal"`` line. Big-file friendly —
        a goal-less session pays only one stat() + small tail read.
        """
        if not self.path.exists():
            return None

        try:
            with open(self.path, "rb") as f:
                f.seek(0, os.SEEK_END)
                file_size = f.tell()
                chunk_size = 64 * 1024
                pos = file_size
                tail = b""
                while pos > 0:
                    read_size = min(chunk_size, pos)
                    pos -= read_size
                    f.seek(pos)
                    tail = f.read(read_size) + tail
                    # Scan tail lines from newest to oldest.
                    lines = tail.splitlines()
                    # If we haven't reached SOF, the first line may be partial.
                    start_idx = 0 if pos == 0 else 1
                    for line in reversed(lines[start_idx:]):
                        if b'"type":"goal"' not in line and b'"type": "goal"' not in line:
                            continue
                        try:
                            entry = json.loads(line.decode("utf-8"))
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        if entry.get("type") == "goal":
                            return entry.get("goal")
                    # Keep partial first line for next iteration.
                    if pos > 0 and lines:
                        tail = lines[0]
                    else:
                        tail = b""
        except OSError as exc:
            logger.warning("SessionLog.load_goal failed (%s): %s", self.path, exc)
            return None

        return None

    # ------------------------------------------------------------------
    # Load / Resume
    # ------------------------------------------------------------------

    def load_pre_boundary(self) -> List[Dict[str, Any]]:
        """Canonical transcript entries BEFORE the last compact boundary.

        The pre-boundary bytes were never deleted — ``load()`` merely starts
        replaying from the last boundary. This is the read path for checking
        (and rebuilding) the projection: Reasonix's canonical-vs-projection
        split on top of the single append-only jsonl. Returns all entries when
        no boundary exists (the whole log is the canonical prefix).
        """
        if not self.path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        last_boundary_idx = -1
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                entries.append(entry)
                if entry.get("type") == "compact_boundary":
                    last_boundary_idx = len(entries) - 1
        return entries[:last_boundary_idx] if last_boundary_idx >= 0 else entries

    def _conversation_rows(self) -> List[Dict[str, Any]]:
        from agentica.session.search import drop_shadowed_by_boundary

        # Keep compact_boundary in this pass: it is what tells
        # ``drop_shadowed_by_boundary`` where a preserved tail begins, and the
        # tail re-logs rows an in-turn flush already wrote. The boundary itself
        # is not a searchable row and is filtered out below.
        typed = []
        win_id = 1
        turn_no = 0
        for e in self._load_raw_entries_incremental():
            etype = e.get("type", "")
            if etype not in ("user", "assistant", "tool", "tool_audit", "compact_boundary"):
                continue
            if etype == "compact_boundary":
                win_id += 1
                typed.append(e)
                continue
            if etype == "user" and classify_user(e).starts_turn:
                turn_no += 1
            annotated = dict(e)
            annotated["_window_id"] = win_id
            annotated["_turn_no"] = turn_no
            typed.append(annotated)
        rows: List[Dict[str, Any]] = []
        for entry in drop_shadowed_by_boundary(mark_window_replays(typed)):
            if entry.get("type") == "compact_boundary":
                continue
            if is_window_replay(entry) and entry.get("type") != "user":
                continue
            if entry.get("type") == "user" and classify_user(entry).is_pure_window:
                continue
            rows.append(entry)
        return rows

    def search_entries(
        self,
        query: str,
        limit: int = 8,
        role: str = "",
        recent_windows: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Keyword search over conversation rows, including pre-boundary.

        History retrieval must see what ``load()`` skips. Event / goal /
        compact_boundary rows are not hits. Empty query returns no keyword
        hits — use ``list_user_questions`` for the user-question index.
        """
        from agentica.session.search import normalize_role, rank_entries

        q = (query or "").strip()
        if not q:
            return []
        want = normalize_role(role)
        rows = self._conversation_rows()
        if want == "tool":
            rows = [e for e in rows if e.get("type") in ("tool", "tool_audit")]
        elif want:
            rows = [e for e in rows if e.get("type") == want]
        return rank_entries(rows, q, limit=min(20, max(1, int(limit))), recent_windows=recent_windows)

    def find_entries(self, handle: str) -> List[Dict[str, Any]]:
        """Conversation rows addressed by ``handle``, full text.

        ``handle`` is either a tool-call id (the handle Layer 1 leaves in an
        evicted-result placeholder) or a uuid prefix. A tool-call id is matched
        exactly against the raw log and resolves to the earliest row carrying
        it. That is the row written when the tool ran; a preserved tail
        re-logged after a compact boundary repeats it, possibly already as an
        evicted placeholder, and (on the Anthropic wire) as a ``user`` row with
        no call id at all. The search index drops the original in favour of that
        copy, so the index cannot be used to resolve a handle. Otherwise every
        uuid-prefix match is returned so the caller can tell "none" from
        "ambiguous" instead of this layer picking one.
        """
        from agentica.session.search import _prose

        original = next(
            (
                e for e in self._iter_entries()
                if handle
                and e.get("type") in ("tool", "tool_audit")
                and e.get("tool_call_id") == handle
            ),
            None,
        )
        matched = [original] if original is not None else [
            e for e in self._conversation_rows() if e["uuid"].startswith(handle)
        ]
        results: List[Dict[str, Any]] = []
        for e in matched:
            item: Dict[str, Any] = {
                "uuid": e["uuid"],
                "type": "tool" if e["type"] == "tool_audit" else e["type"],
                "timestamp": e.get("timestamp", ""),
                "content": _prose(e),
            }
            model = e.get("model")
            if isinstance(model, str) and model:
                item["model"] = model
            finish_reason = e.get("finish_reason")
            if isinstance(finish_reason, str) and finish_reason:
                item["finish_reason"] = finish_reason
            usage = e.get("usage")
            if isinstance(usage, dict) and usage:
                item["usage"] = usage
            results.append(item)
        return results

    def list_user_questions(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Newest user turns across compact_boundary, preamble skipped."""
        from agentica.session.search import list_user_questions

        return list_user_questions(self._conversation_rows(), limit=limit)

    def cache_warmth_hint(
        self,
        model: Optional[str] = None,
        *,
        ttl_seconds: Optional[float] = None,
    ) -> str:
        """Best-effort warm/cold/unknown estimate for the prefix about to resume.

        Reasonix CacheState{Warm,Cold,Unknown} (internal/agent/preflight.go).
        - ``cold``: a lineage-mismatched boundary forces canonical replay (the
          long rebuilt prefix was never sent before), or the last write is
          older than ``ttl_seconds`` (provider cache TTL, e.g. Anthropic's
          ephemeral 5m, when the caller knows it).
        - ``warm``: a boundary exists whose lineage still matches (or a legacy
          boundary with nothing recorded to judge by).
        - ``unknown``: no compact boundary at all — nothing cached to judge.
        """
        if not self.path.exists():
            return "unknown"
        boundary: Optional[Dict[str, Any]] = None
        last_ts: Optional[float] = None
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if entry.get("type") == "compact_boundary":
                    boundary = entry
                ts = _parse_iso_timestamp(entry.get("timestamp"))
                if ts is not None:
                    last_ts = ts
        if boundary is None:
            return "unknown"
        if not self._projection_valid(boundary, model):
            return "cold"
        if ttl_seconds is not None and last_ts is not None:
            if time.time() - last_ts > ttl_seconds:
                return "cold"
        return "warm"

    def _projection_valid(self, boundary: Optional[Dict[str, Any]], model: Optional[str]) -> bool:
        """True when the boundary's recorded lineage still matches this session.

        Legacy boundaries without a key stay trusted (no data to judge with);
        a caller that cannot name its model also cannot disprove the key, so
        the summary is kept. Only a recorded key that disagrees with the
        current session/model identity demotes the summary back to canonical.
        """
        if not boundary:
            return True
        key = boundary.get("lineage_key")
        if not key or model is None:
            return True
        return key == self.lineage_key(model)

    def _stale_summary(self, boundary: Optional[Dict[str, Any]], model: Optional[str]) -> bool:
        """True when the boundary's summary was written under another lineage.

        Only a boundary that *carries* a summary has a projection to distrust.
        A new-window cut has none: the entries after it are the window itself,
        so a model or branch change after the cut leaves them valid. Treating
        that as a mismatch replays the whole pre-cut transcript, which the cut
        exists to drop, and a rebuilt session lands far over its window.
        """
        if not boundary or not boundary.get("summary"):
            return False
        return not self._projection_valid(boundary, model)

    def load(self, resume_at: Optional[str] = None, model: Optional[str] = None) -> List[Dict[str, Any]]:
        """Replay JSONL log for session resume.

        Args:
            resume_at: Optional UUID — truncate the conversation at this message
                       (inclusive). Mirrors CC's --resume-session-at <uuid>.
                       Messages after this UUID are discarded (forms a fork point).
            model: Optional model id that will consume the transcript. When the
                       last compact boundary's summary was written under a
                       different lineage (model/branch/cwd/session), the stale
                       summary is skipped and the full canonical transcript
                       replays. A boundary without a summary (a new-window
                       cut) is always trusted.

        Returns:
            List of message dicts with 'role' and 'content' keys.
        """
        if not self.path.exists():
            return []

        file_size = self.path.stat().st_size
        if file_size > _LARGE_FILE_THRESHOLD and resume_at is None:
            return self._load_large_file(model=model)

        return self._load_full(resume_at=resume_at, model=model)

    def _load_full(self, resume_at: Optional[str] = None, model: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load entire file (small files < 5MB), optionally truncated at resume_at."""
        entries: List[Dict] = []
        last_boundary_idx = -1
        last_boundary_summary: Optional[str] = None
        last_boundary_entry: Optional[Dict] = None

        with open(self.path, "rb") as f:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    entry = fast_json.loads(raw)
                    entries.append(entry)
                    if entry.get("type") == "compact_boundary":
                        last_boundary_idx = len(entries) - 1
                        last_boundary_summary = entry.get("summary", "")
                        last_boundary_entry = entry
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

        # CC's --resume-session-at: slice(0, target_index + 1)
        if resume_at is not None:
            cut_idx = -1
            for i, e in enumerate(entries):
                if e.get("uuid") == resume_at:
                    cut_idx = i
                    break
            if cut_idx >= 0:
                entries = entries[:cut_idx + 1]
                # Recalculate boundary after truncation
                last_boundary_idx = -1
                last_boundary_summary = None
                last_boundary_entry = None
                for i, e in enumerate(entries):
                    if e.get("type") == "compact_boundary":
                        last_boundary_idx = i
                        last_boundary_summary = e.get("summary", "")
                        last_boundary_entry = e

        if entries:
            self._last_uuid = entries[-1].get("uuid")

        if self._stale_summary(last_boundary_entry, model):
            logger.warning(
                "Compact boundary lineage mismatch for session %s — replaying "
                "canonical transcript instead of the stale summary",
                self.session_id,
            )
            return self._build_messages(entries, -1, None, model=model)

        return self._build_messages(entries, last_boundary_idx, last_boundary_summary, model=model)

    def _load_large_file(self, model: Optional[str] = None) -> List[Dict[str, Any]]:
        """Large file optimization: only parse lines after the last compact_boundary."""
        stat = self.path.stat()
        path_str = str(self.path)
        last_boundary_offset = -1
        last_boundary_summary: Optional[str] = None
        last_boundary_entry: Optional[Dict] = None
        scan_from = 0

        cached_b = _read_cache.get_boundary_state(path_str)
        if cached_b is not None:
            c_size, c_mtime, c_last_off, c_checked_off = cached_b
            if c_size == stat.st_size and c_mtime == stat.st_mtime_ns:
                if c_last_off >= 0:
                    try:
                        with open(self.path, "rb") as f:
                            f.seek(c_last_off)
                            bline = f.readline()
                            bentry = fast_json.loads(bline)
                            if bentry.get("type") == "compact_boundary":
                                last_boundary_offset = c_last_off
                                last_boundary_summary = bentry.get("summary", "")
                                last_boundary_entry = bentry
                                scan_from = c_checked_off
                    except Exception:
                        scan_from = 0
                else:
                    scan_from = c_checked_off
            elif 0 < c_checked_off <= stat.st_size:
                try:
                    with open(self.path, "rb") as f:
                        if _read_cache.line_boundary_intact(f, c_checked_off):
                            if c_last_off >= 0:
                                f.seek(c_last_off)
                                bline = f.readline()
                                bentry = fast_json.loads(bline)
                                if bentry.get("type") == "compact_boundary":
                                    last_boundary_offset = c_last_off
                                    last_boundary_summary = bentry.get("summary", "")
                                    last_boundary_entry = bentry
                                    scan_from = c_checked_off
                            else:
                                scan_from = c_checked_off
                except Exception:
                    scan_from = 0

        checked_offset = scan_from
        if scan_from < stat.st_size:
            with open(self.path, "rb") as f:
                if scan_from > 0:
                    f.seek(scan_from)
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.endswith(b"\n"):
                        checked_offset = f.tell()
                    if b'"compact_boundary"' in line:
                        try:
                            entry = fast_json.loads(line)
                            if entry.get("type") == "compact_boundary":
                                last_boundary_offset = offset
                                last_boundary_summary = entry.get("summary", "")
                                last_boundary_entry = entry
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            pass
            _read_cache.put_boundary_state(
                path_str,
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                last_boundary_offset=last_boundary_offset,
                boundary_checked_offset=checked_offset,
            )

        if self._stale_summary(last_boundary_entry, model):
            logger.warning(
                "Compact boundary lineage mismatch for session %s — replaying "
                "canonical transcript instead of the stale summary",
                self.session_id,
            )
            return self._load_full(model=model)

        entries: List[Dict] = []
        with open(self.path, "rb") as f:
            if last_boundary_offset >= 0:
                f.seek(last_boundary_offset)
                f.readline()  # skip the boundary line itself
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    entry = fast_json.loads(raw)
                    entries.append(entry)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

        if entries:
            self._last_uuid = entries[-1].get("uuid")

        return self._build_messages(
            entries, -1, last_boundary_summary,
            has_boundary=last_boundary_offset >= 0,
            model=model,
            initial_model=(
                last_boundary_entry.get("model")
                if isinstance(last_boundary_entry, dict)
                else None
            ),
        )

    def _build_messages(
        self,
        entries: List[Dict],
        last_boundary_idx: int,
        last_boundary_summary: Optional[str],
        *,
        has_boundary: Optional[bool] = None,
        model: Optional[str] = None,
        initial_model: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Build message list from parsed entries."""
        messages: List[Dict[str, Any]] = []

        # Empty summary is a new-window cut: the post-boundary tail already
        # carries <context_window> / notes. Do not synthesise a fake summary
        # turn (legacy Layer 2 used a non-empty summary here).
        if last_boundary_summary:
            messages.append({
                "role": "user",
                "content": f"[Resumed session — previous context summary]\n\n{last_boundary_summary}",
            })
            messages.append({
                "role": "assistant",
                "content": "Understood. I have the conversation context. Continuing.",
            })

        replay_fields = (
            "tool_call_id",
            "tool_calls",
            "tool_name",
            "tool_args",
            "tool_call_error",
            "reasoning_content",
            "finish_reason",
            "provider_data",
            "provider_checkpoint",
            "metrics",
            "model",
            "usage",
            "automated",
        )
        start_from = last_boundary_idx + 1 if last_boundary_idx >= 0 else 0
        in_post_compact = (last_boundary_idx >= 0) if has_boundary is None else has_boundary
        saw_post_user = False
        pending_calls: set[str] = set()
        tool_name_by_id: Dict[str, str] = {}
        pre_boundary_model_by_round: Dict[tuple, str] = {}
        if last_boundary_idx > 0:
            pre_active_model: Optional[str] = None
            for pre in entries[:last_boundary_idx]:
                pre_type = pre.get("type")
                if pre_type == "event":
                    pre_name = pre.get("name")
                    if pre_name == "session_meta":
                        pm = pre.get("model")
                        if isinstance(pm, str) and pm:
                            pre_active_model = pm
                    elif pre_name == "model_switch":
                        pto = pre.get("to")
                        pm = pto.get("model") if isinstance(pto, dict) else None
                        if isinstance(pm, str) and pm:
                            pre_active_model = pm
                    continue
                if pre_type != "assistant" or not pre.get("tool_calls"):
                    continue
                round_ids = tuple(
                    str(tc.get("id") or "")
                    for tc in pre.get("tool_calls") or []
                    if isinstance(tc, dict)
                )
                if not round_ids or not all(round_ids):
                    continue
                pre_pdata = pre.get("provider_data")
                origin = (
                    pre_pdata.get("anthropic_model")
                    if isinstance(pre_pdata, dict)
                    and isinstance(pre_pdata.get("anthropic_model"), str)
                    and pre_pdata.get("anthropic_model")
                    else (pre.get("model") or pre_active_model)
                )
                if isinstance(origin, str) and origin:
                    pre_boundary_model_by_round[round_ids] = origin
        active_model: Optional[str] = (
            entries[last_boundary_idx].get("model")
            if last_boundary_idx >= 0
            and isinstance(entries[last_boundary_idx].get("model"), str)
            and entries[last_boundary_idx].get("model")
            else (initial_model if isinstance(initial_model, str) and initial_model else None)
        )
        for entry in entries[start_from:]:
            entry_type = entry.get("type", "")
            if entry_type == "event":
                ev_name = entry.get("name")
                if ev_name == "session_meta":
                    ev_model = entry.get("model")
                    if isinstance(ev_model, str) and ev_model:
                        active_model = ev_model
                elif ev_name == "model_switch":
                    ev_to = entry.get("to")
                    ev_model = ev_to.get("model") if isinstance(ev_to, dict) else None
                    if isinstance(ev_model, str) and ev_model:
                        active_model = ev_model
                continue
            if entry_type == "user":
                legacy_blocks = (
                    legacy_tool_result_blocks(entry)
                    if in_post_compact and pending_calls
                    else []
                )
                if legacy_blocks and all(str(b["tool_use_id"]) in pending_calls for b in legacy_blocks):
                    for block in legacy_blocks:
                        tc_id = str(block["tool_use_id"])
                        pending_calls.discard(tc_id)
                        tool_msg: Dict[str, Any] = {
                            "role": "tool",
                            "content": _text_from_content_blocks(block.get("content")),
                            "tool_call_id": tc_id,
                            "tool_call_error": bool(block.get("is_error", False)),
                        }
                        if tc_id in tool_name_by_id:
                            tool_msg["tool_name"] = tool_name_by_id[tc_id]
                        messages.append(tool_msg)
                    continue
                pending_calls.clear()
                if in_post_compact:
                    if saw_post_user and classify_user(entry).starts_turn:
                        in_post_compact = False
                    elif not (entry.get("steer") is True or entry.get("automated") is True):
                        saw_post_user = True
            if entry_type == "user" and entry.get("steer") is True:
                raw_text = str(entry.get("content", "") or "").strip()
                if not raw_text:
                    continue
                if entry.get("automated"):
                    marker = raw_text
                elif raw_text.startswith(f"{STEER_GUIDANCE_PREFIX}\n"):
                    marker = raw_text
                else:
                    marker = f"{STEER_GUIDANCE_PREFIX}\n{raw_text}"
                if messages and messages[-1].get("role") == "tool":
                    existing = str(messages[-1].get("content") or "").rstrip()
                    messages[-1]["content"] = f"{existing}\n\n{marker}" if existing else marker
                else:
                    steered_msg: Dict[str, Any] = {"role": "user", "content": marker}
                    if entry.get("automated") is not None:
                        steered_msg["automated"] = entry["automated"]
                    messages.append(steered_msg)
                continue
            if entry_type in ("user", "assistant", "system", "tool"):
                msg = {
                    "role": entry_type,
                    "content": entry.get("content", ""),
                }
                if entry_type == "user" and isinstance(entry.get("wire_content"), str):
                    msg["content"] = entry["wire_content"]
                    if entry.get("request_only_blocks"):
                        msg["request_only_blocks"] = entry["request_only_blocks"]
                for key in replay_fields:
                    if key in entry and entry[key] is not None:
                        msg[key] = entry[key]
                if entry_type == "tool":
                    msg["tool_call_error"] = tool_error_of(entry)
                    if entry.get("tool_call_id"):
                        pending_calls.discard(str(entry["tool_call_id"]))
                elif entry_type == "assistant":
                    tcs = entry.get("tool_calls") or []
                    if not tcs:
                        pending_calls.clear()
                    for tc in tcs:
                        if isinstance(tc, dict) and tc.get("id"):
                            tc_id = str(tc["id"])
                            pending_calls.add(tc_id)
                            fn = tc.get("function")
                            name = fn.get("name") if isinstance(fn, dict) else None
                            if name:
                                tool_name_by_id[tc_id] = str(name)
                    if tcs:
                        round_ids = tuple(
                            str(tc.get("id") or "")
                            for tc in tcs
                            if isinstance(tc, dict)
                        )
                        entry_model = entry.get("model")
                        issuer_model = (
                            entry_model
                            if isinstance(entry_model, str) and entry_model
                            else (pre_boundary_model_by_round.get(round_ids) or active_model)
                        )
                        if model and issuer_model != model:
                            stripped = strip_tool_call_provider_state(tcs)
                            if stripped is not tcs:
                                msg["tool_calls"] = stripped
                            # Message-level reasoning details are the same
                            # kind of issuer-bound replay state: encrypted
                            # thought signatures the issuing endpoint alone
                            # verifies. Drop them with the tool-call state.
                            pdata = msg.get("provider_data")
                            if isinstance(pdata, dict) and pdata.get("reasoning_details"):
                                cleaned = {k: v for k, v in pdata.items() if k != "reasoning_details"}
                                msg["provider_data"] = cleaned or None
                        legacy_assistant = _legacy_anthropic_assistant_blocks(msg.get("content"))
                        if legacy_assistant:
                            msg["content"] = _text_from_content_blocks(legacy_assistant)
                            pdata = dict(msg.get("provider_data")) if isinstance(msg.get("provider_data"), dict) else {}
                            origin_model = (
                                pdata.get("anthropic_model")
                                if isinstance(pdata.get("anthropic_model"), str)
                                and pdata.get("anthropic_model")
                                else (
                                    entry.get("model")
                                    if isinstance(entry.get("model"), str) and entry.get("model")
                                    else pre_boundary_model_by_round.get(round_ids)
                                )
                            )
                            if origin_model:
                                pdata["anthropic_model"] = origin_model
                                pdata.setdefault("anthropic_blocks", legacy_assistant)
                                msg["provider_data"] = pdata
                messages.append(msg)
            elif entry_type == "provider_checkpoint" and messages:
                checkpoint = entry.get("checkpoint")
                if isinstance(checkpoint, dict):
                    messages[-1]["provider_checkpoint"] = checkpoint

        messages = _drop_consumed_window_preamble(messages)
        logger.debug(
            f"SessionLog.load({self.session_id}): "
            f"{len(entries)} post-boundary entries, "
            f"resumed with {len(messages)} messages"
        )
        return messages

    # ------------------------------------------------------------------
    # Derive (projection used for the trajectory invariant)
    # ------------------------------------------------------------------

    def _iter_entries(self):
        """Yield parsed entries in file order, skipping unparseable lines."""
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    yield fast_json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

    @staticmethod
    def _slim_entry_for_turn_index(e: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Keep only the fields needed for turn indexing / outline previews."""
        etype = e.get("type")
        if etype == "user":
            return e
        if etype == "compact_boundary":
            return {"type": "compact_boundary", "trigger": e.get("trigger")}
        if etype in ("tool", "tool_audit"):
            slim_tool: Dict[str, Any] = {"type": etype, "tool_call_id": e.get("tool_call_id")}
            if e.get("window_replay"):
                slim_tool["window_replay"] = True
            return slim_tool
        if etype == "assistant":
            tcs = e.get("tool_calls") or []
            slim_tcs = [{"id": tc.get("id")} for tc in tcs if isinstance(tc, dict) and tc.get("id")]
            has_reasoning = any(
                isinstance(e.get(k), str) and e.get(k).strip()
                for k in ("reasoning_content", "thinking")
            )
            slim_a: Dict[str, Any] = {
                "type": "assistant",
                "content": e.get("content"),
                "finish_reason": e.get("finish_reason"),
            }
            if "partial_content" in e:
                slim_a["partial_content"] = e.get("partial_content")
            if slim_tcs:
                slim_a["tool_calls"] = slim_tcs
            if has_reasoning:
                slim_a["thinking"] = "1"
            if e.get("window_replay"):
                slim_a["window_replay"] = True
            return slim_a
        if etype == "event" and e.get("name") == "model_switch":
            return e
        return None

    def _scan_slim_entries_with_offsets(self, start_offset: int = 0) -> Tuple[List[Dict[str, Any]], List[int], int, str]:
        """Stream-parse chat entries and byte offsets from ``start_offset`` to EOF."""
        entries: List[Dict[str, Any]] = []
        offsets: List[int] = []
        scanned_off = start_offset
        with open(self.path, "rb") as f:
            if start_offset > 0:
                f.seek(start_offset)
            while True:
                off = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if raw.endswith(b"\n"):
                    scanned_off = f.tell()
                if not raw.strip():
                    continue
                try:
                    parsed = fast_json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if not isinstance(parsed, dict):
                    continue
                slim = self._slim_entry_for_turn_index(parsed)
                if slim is not None:
                    entries.append(slim)
                    offsets.append(off)
            prefix_hash = _raw_prefix_digest(f, scanned_off) if scanned_off > 0 else ""
        return entries, offsets, scanned_off, prefix_hash

    def _sync_turn_cache(self) -> Optional[Dict[str, Any]]:
        """Keep ``session_read_cache.db``'s ``session_turns`` table in sync with this JSONL.

        - Exact ``(size_bytes, mtime_ns)`` hit: 0 file I/O.
        - Pure append without ``compact_boundary`` / ``model_switch``: seeks and
          indexes only the appended bytes in O(delta).
        - Cold start / rewrite / boundary append: single streaming pass replacing
          the session's rows in one SQLite transaction.
        Returns the synced metadata dict, or ``None`` if SQLite is unavailable.
        """
        from agentica.session.trace import index_chat_turns_delta, index_chat_turns_full

        if not self.path.exists():
            return None
        try:
            stat = self.path.stat()
        except OSError:
            return None
        path_str = str(self.path)
        meta = _read_cache.get_turns_meta(path_str)
        if (
            meta is not None
            and meta["size_bytes"] == stat.st_size
            and meta["mtime_ns"] == stat.st_mtime_ns
        ):
            return meta

        # Incremental delta path: strictly appended log with intact prefix and no
        # compact_boundary / model_switch in the newly appended bytes.
        if (
            meta is not None
            and 0 < meta["scanned_offset"] <= stat.st_size
            and meta["size_bytes"] < stat.st_size
            and isinstance(meta.get("state"), dict)
            and meta["state"].get("prefix_hash")
            and not meta["state"].get("in_turn_compact")
            and not meta["state"].get("saw_boundary_since_last_tick")
        ):
            prev_off = meta["scanned_offset"]
            try:
                with open(self.path, "rb") as f:
                    if (
                        _read_cache.line_boundary_intact(f, prev_off)
                        and _raw_prefix_digest(f, prev_off) == meta["state"].get("prefix_hash")
                    ):
                        f.seek(prev_off)
                        tail_bytes = f.read()
                        if b'"compact_boundary"' not in tail_bytes and b'"model_switch"' not in tail_bytes:
                            new_entries: List[Dict[str, Any]] = []
                            new_offsets: List[int] = []
                            new_off = prev_off
                            cursor = 0
                            for raw in tail_bytes.splitlines(keepends=True):
                                row_off = prev_off + cursor
                                cursor += len(raw)
                                if raw.endswith(b"\n"):
                                    new_off = prev_off + cursor
                                if not raw.strip():
                                    continue
                                try:
                                    parsed = fast_json.loads(raw)
                                except (json.JSONDecodeError, UnicodeDecodeError):
                                    continue
                                if not isinstance(parsed, dict):
                                    continue
                                slim = self._slim_entry_for_turn_index(parsed)
                                if slim is not None:
                                    new_entries.append(slim)
                                    new_offsets.append(row_off)
                            upserts, answer_updates, total_chat, last_boundary_off, new_state = (
                                index_chat_turns_delta(
                                    new_entries,
                                    new_offsets,
                                    start_chat_index=meta["total_chat"],
                                    last_boundary_offset=meta["last_boundary_offset"],
                                    state=meta["state"],
                                )
                            )
                            new_state["prefix_hash"] = _raw_prefix_digest(f, new_off) if new_off > 0 else ""
                            if _read_cache.apply_turns_delta(
                                path_str,
                                size_bytes=stat.st_size,
                                mtime_ns=stat.st_mtime_ns,
                                scanned_offset=new_off,
                                total_chat=total_chat,
                                last_boundary_offset=last_boundary_off,
                                state=new_state,
                                upserts=upserts,
                                answer_updates=answer_updates,
                            ):
                                return {
                                    "size_bytes": stat.st_size,
                                    "mtime_ns": stat.st_mtime_ns,
                                    "scanned_offset": new_off,
                                    "total_chat": total_chat,
                                    "last_boundary_offset": last_boundary_off,
                                    "state": new_state,
                                }
            except OSError:
                pass

        # Full streaming rebuild into SQLite (single pass, low memory).
        try:
            slim_entries, offsets, scanned_off, prefix_hash = self._scan_slim_entries_with_offsets(0)
        except OSError:
            return None
        rows, total_chat, last_boundary_off, state = index_chat_turns_full(slim_entries, offsets)
        state["prefix_hash"] = prefix_hash
        if _read_cache.replace_turns(
            path_str,
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            scanned_offset=scanned_off,
            total_chat=total_chat,
            last_boundary_offset=last_boundary_off,
            state=state,
            rows=rows,
        ):
            return {
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "scanned_offset": scanned_off,
                "total_chat": total_chat,
                "last_boundary_offset": last_boundary_off,
                "state": state,
            }
        return None

    def _load_raw_entries_incremental(self) -> List[Dict[str, Any]]:
        """Return parsed JSONL entries, incrementally reading only appended bytes."""
        if not self.path.exists():
            return []
        try:
            stat = self.path.stat()
        except OSError:
            return list(self._iter_entries())

        path_str = str(self.path)
        with _raw_entries_lock:
            cached = _raw_entries_cache.get(path_str)
            if cached is not None:
                if (
                    cached["size_bytes"] == stat.st_size
                    and cached["mtime_ns"] == stat.st_mtime_ns
                    and cached.get("ino") == stat.st_ino
                ):
                    _raw_entries_cache.move_to_end(path_str)
                    return list(cached["entries"])
                prev_off = int(cached["scanned_offset"])
                if (
                    0 < prev_off <= stat.st_size
                    and stat.st_size <= _RAW_ENTRIES_MAX_BYTES
                    and cached.get("ino") == stat.st_ino
                ):
                    try:
                        with open(self.path, "rb") as f:
                            if (
                                _read_cache.line_boundary_intact(f, prev_off)
                                and _raw_prefix_digest(f, prev_off) == cached.get("prefix_hash")
                            ):
                                f.seek(prev_off)
                                new_entries: List[Dict[str, Any]] = []
                                new_off = prev_off
                                while True:
                                    raw = f.readline()
                                    if not raw:
                                        break
                                    if raw.endswith(b"\n"):
                                        new_off = f.tell()
                                    if not raw.strip():
                                        continue
                                    try:
                                        new_entries.append(fast_json.loads(raw))
                                    except (json.JSONDecodeError, UnicodeDecodeError):
                                        continue
                                merged = [*cached["entries"], *new_entries]
                                cached["entries"] = merged
                                cached["size_bytes"] = stat.st_size
                                cached["mtime_ns"] = stat.st_mtime_ns
                                cached["scanned_offset"] = new_off
                                cached["prefix_hash"] = _raw_prefix_digest(f, new_off)
                                cached.pop("outline", None)
                                _raw_entries_cache.move_to_end(path_str)
                                while len(_raw_entries_cache) > 1 and (
                                    len(_raw_entries_cache) > _RAW_ENTRIES_CACHE_MAX
                                    or sum(int(v["size_bytes"]) for v in _raw_entries_cache.values()) > _RAW_ENTRIES_MAX_BYTES
                                ):
                                    _raw_entries_cache.popitem(last=False)
                                return list(merged)
                    except OSError:
                        pass
                if stat.st_size > _RAW_ENTRIES_MAX_BYTES:
                    _raw_entries_cache.pop(path_str, None)

            entries: List[Dict[str, Any]] = []
            scanned_off = 0
            prefix_hash = ""
            with open(self.path, "rb") as f:
                while True:
                    raw = f.readline()
                    if not raw:
                        break
                    if raw.endswith(b"\n"):
                        scanned_off = f.tell()
                    if not raw.strip():
                        continue
                    try:
                        entries.append(fast_json.loads(raw))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                if stat.st_size <= _RAW_ENTRIES_MAX_BYTES:
                    prefix_hash = _raw_prefix_digest(f, scanned_off)
            if stat.st_size <= _RAW_ENTRIES_MAX_BYTES:
                _raw_entries_cache[path_str] = {
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "ino": stat.st_ino,
                    "prefix_hash": prefix_hash,
                    "scanned_offset": scanned_off,
                    "entries": entries,
                }
                _raw_entries_cache.move_to_end(path_str)
                while len(_raw_entries_cache) > 1 and (
                    len(_raw_entries_cache) > _RAW_ENTRIES_CACHE_MAX
                    or sum(int(v["size_bytes"]) for v in _raw_entries_cache.values()) > _RAW_ENTRIES_MAX_BYTES
                ):
                    _raw_entries_cache.popitem(last=False)
            return list(entries)

    def _read_byte_slice_entries(self, byte_start: int, byte_end: int) -> Optional[List[Dict[str, Any]]]:
        """Read and parse JSONL rows in ``[byte_start, byte_end)``; returns ``None`` if boundary markers appear."""
        if byte_start < 0 or byte_end < byte_start:
            return None
        try:
            with open(self.path, "rb") as f:
                if byte_start > 0 and not _read_cache.line_boundary_intact(f, byte_start):
                    return None
                f.seek(byte_start)
                chunk = f.read(byte_end - byte_start)
        except OSError:
            return None
        if b'"compact_boundary"' in chunk or b'"model_switch"' in chunk:
            return None
        entries: List[Dict[str, Any]] = []
        for raw in chunk.splitlines():
            if not raw.strip():
                continue
            try:
                parsed = fast_json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)
        return entries

    def _try_sqlite_turn_slice(
        self,
        meta: Dict[str, Any],
        turns: int,
        *,
        before: Optional[int] = None,
        after: Optional[int] = None,
        around_turn: Optional[int],
        projected: bool,
    ) -> Optional[Dict[str, Any]]:
        """Fast byte-slice read backed by ``session_turns`` (no full JSONL scan)."""
        from agentica.session.trace import chat_turn_page as _trace_chat_turn_page

        path_str = str(self.path)
        total_turns = _read_cache.get_turn_count(path_str)
        if total_turns is None or total_turns <= turns + 2:
            return None
        total_chat = int(meta["total_chat"])
        last_boundary_off = int(meta["last_boundary_offset"])
        size_bytes = int(meta["size_bytes"])

        def _slice_range(read_start_t: int, stop_t: int) -> Optional[Tuple[List[Dict[str, Any]], int, int, int]]:
            rows = _read_cache.get_turn_range(path_str, read_start_t, stop_t)
            if not rows or rows[0]["turn"] != read_start_t:
                return None
            first = rows[0]
            stop_row = rows[-1] if rows[-1]["turn"] == stop_t else None
            if stop_t <= total_turns and stop_row is None:
                return None
            ref_boundary = first["boundary_offset"]
            if any(r["boundary_offset"] != ref_boundary for r in rows):
                return None
            if stop_row is None and last_boundary_off != ref_boundary:
                return None
            if read_start_t > 1 and first["byte_offset"] <= ref_boundary:
                return None
            byte_start = 0 if read_start_t == 1 else first["byte_offset"]
            byte_end = stop_row["byte_offset"] if stop_row is not None else size_bytes
            prefix_chat = 0 if read_start_t == 1 else first["chat_index"]
            prefix_turns = 0 if read_start_t == 1 else first["turn"] - 1
            expected_slice_chat = (stop_row["chat_index"] if stop_row is not None else total_chat) - prefix_chat
            if expected_slice_chat <= 0:
                return None
            slice_entries = self._read_byte_slice_entries(byte_start, byte_end)
            if not slice_entries:
                return None
            return slice_entries, prefix_chat, prefix_turns, expected_slice_chat

        def _finalize(page: Dict[str, Any], prefix_chat: int, expected_slice_chat: int) -> Optional[Dict[str, Any]]:
            if page["total"] != expected_slice_chat:
                return None
            page["offset"] += prefix_chat
            page["next_before"] += prefix_chat
            page["next_after"] += prefix_chat
            page["total"] = total_chat
            page["has_more"] = page["offset"] > 0
            page["has_newer"] = page["next_after"] < total_chat
            if page["has_newer"]:
                page["interrupted"] = False
            return page

        if around_turn is not None:
            clamped = max(1, min(around_turn, total_turns))
            win_start_t = max(1, min(clamped - 1, total_turns - turns + 1))
            win_end_t = min(total_turns, win_start_t + turns - 1)
            sliced = _slice_range(max(1, win_start_t - 1), win_end_t + 2)
            if sliced is None:
                return None
            slice_entries, prefix_chat, prefix_turns, expected_slice_chat = sliced
            page = _trace_chat_turn_page(
                slice_entries, turns, around_turn=(clamped - prefix_turns),
                projected=projected, turns_offset=prefix_turns,
            )
            return _finalize(page, prefix_chat, expected_slice_chat)

        if after is not None:
            if after >= total_chat:
                return None
            first_t = _read_cache.get_turn_at_or_after_chat_index(path_str, after)
            if first_t is None:
                return None
            read_start_t = max(1, first_t - 1)
            stop_t = first_t + turns + 1
            sliced = _slice_range(read_start_t, stop_t)
            if sliced is None:
                return None
            slice_entries, prefix_chat, prefix_turns, expected_slice_chat = sliced
            if after < prefix_chat:
                return None
            page = _trace_chat_turn_page(
                slice_entries, turns, after=(after - prefix_chat),
                projected=projected, turns_offset=prefix_turns,
            )
            return _finalize(page, prefix_chat, expected_slice_chat)

        if before is not None:
            if before <= 0 or before > total_chat:
                return None
            last_t = _read_cache.get_turn_before_chat_index(path_str, before)
            if last_t is None:
                return None
            read_start_t = max(1, last_t - turns - 1)
            stop_t = last_t + 2
            sliced = _slice_range(read_start_t, stop_t)
            if sliced is None:
                return None
            slice_entries, prefix_chat, prefix_turns, expected_slice_chat = sliced
            local_before = before - prefix_chat
            if local_before <= 0 or local_before > expected_slice_chat:
                return None
            page = _trace_chat_turn_page(
                slice_entries, turns, before=local_before,
                projected=projected, turns_offset=prefix_turns,
            )
            return _finalize(page, prefix_chat, expected_slice_chat)

        # Cold tail read: last `turns + 2` turns strictly after the latest compact_boundary.
        sliced = _slice_range(max(1, total_turns - turns - 1), total_turns + 1)
        if sliced is None:
            return None
        slice_entries, prefix_chat, prefix_turns, expected_slice_chat = sliced
        tail_page = _trace_chat_turn_page(
            slice_entries, turns, projected=projected, turns_offset=prefix_turns,
        )
        return _finalize(tail_page, prefix_chat, expected_slice_chat)

    def chat_turn_page(
        self,
        turns: int,
        before: Optional[int] = None,
        include_turn: Optional[int] = None,
        *,
        after: Optional[int] = None,
        around_turn: Optional[int] = None,
        projected: bool = False,
    ) -> Dict[str, Any]:
        """Paginated / windowed chat turn reader backed by SQLite ``session_turns`` and incremental cache."""
        from agentica.session.trace import chat_turn_page as _trace_chat_turn_page

        if not self.path.exists():
            return _trace_chat_turn_page(
                [], turns, before, include_turn, after=after, around_turn=around_turn, projected=projected,
            )

        path_str = str(self.path)
        with _raw_entries_lock:
            warm = path_str in _raw_entries_cache
        if (not warm or around_turn is not None or after is not None or before is not None) and include_turn is None:
            meta = self._sync_turn_cache()
            if meta is not None:
                fast_page = self._try_sqlite_turn_slice(
                    meta, turns, before=before, after=after, around_turn=around_turn, projected=projected,
                )
                if fast_page is not None:
                    return fast_page

        entries = self._load_raw_entries_incremental()
        return _trace_chat_turn_page(
            entries, turns, before, include_turn, after=after, around_turn=around_turn, projected=projected,
        )

    def chat_turn_outline(self) -> List[Dict[str, Any]]:
        """Global outline of all user turns, independent of chat pagination."""
        from agentica.session.trace import chat_turn_outline as _trace_chat_turn_outline

        if not self.path.exists():
            return []
        path_str = str(self.path)
        meta = self._sync_turn_cache()
        if meta is not None:
            cached = _read_cache.get_turn_outline(path_str)
            if cached is not None:
                return cached
        # Graceful fallback when SQLite cache dir is unavailable / read-only.
        try:
            slim_entries, _, _, _ = self._scan_slim_entries_with_offsets(0)
            return _trace_chat_turn_outline(slim_entries)
        except OSError:
            return _trace_chat_turn_outline(self._iter_entries())
    def has_entry(self, entry_uuid: str) -> bool:
        """Whether a row with this ``uuid`` is in the log."""
        return bool(entry_uuid) and any(e.get("uuid") == entry_uuid for e in self._iter_entries())

    def first_user_message(self) -> str:
        """What the person asked first (never a preamble, a steer or a job report), or ``""``."""
        for e in self._iter_entries():
            if e.get("type") == "user":
                view = classify_user(e)
                if view.starts_turn and view.text.strip():
                    return view.text.strip()
        return ""

    def _derived_count_after(self, since_uuid: str) -> Optional[int]:
        """How many projected messages come from entries after ``since_uuid``.

        ``None`` when the uuid is not in the log (caller keeps the whole
        projection). A compact boundary resets the count: ``load()`` replays
        only what follows the last boundary, so the tail can never start
        earlier than that. The two synthesized summary messages are never part
        of the tail — they stand for the *replaced* span, not for anything
        appended after ``since_uuid``.
        """
        count = 0
        seen = False
        found = False
        last_role: Optional[str] = None
        for entry in self._iter_entries():
            entry_type = entry.get("type", "")
            if entry_type == "compact_boundary":
                count = 0
                last_role = None
                continue
            if seen and entry_type in ("user", "assistant", "system", "tool"):
                if entry_type == "user" and entry.get("steer") is True and last_role == "tool":
                    pass
                else:
                    count += 1
                    last_role = entry_type
            elif entry_type in ("user", "assistant", "system", "tool"):
                if not (entry_type == "user" and entry.get("steer") is True and last_role == "tool"):
                    last_role = entry_type
            if entry.get("uuid") == since_uuid:
                seen = True
                found = True
        return count if found else None

    def derive_messages(
        self,
        *,
        model: Optional[str] = None,
        since_uuid: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Project the log into the message sequence a resume would replay.

        Thin wrapper over :meth:`load` — same boundary and lineage rules, no
        second parser — plus an optional tail slice. ``since_uuid`` keeps only
        the messages derived from entries appended *after* that uuid, which is
        how a caller isolates the turn it has just written (see
        ``assert_trajectory_equivalent``). ``load()``'s ``_last_uuid`` side
        effect is undone, so deriving never perturbs the append chain.
        """
        saved_last_uuid = self._last_uuid
        try:
            messages = self.load(model=model)
        finally:
            self._last_uuid = saved_last_uuid
        if since_uuid is None:
            return messages
        count = self._derived_count_after(since_uuid)
        if count is None:
            return messages
        return messages[-count:] if count > 0 else []

    def seal_incomplete_turn(self) -> Optional[str]:
        """Close a turn whose process died mid-write, so resume stays replayable.

        In-process endings persist their own interrupted turn (cancel, error —
        ``agentica/runner/persist.py`` ``_persist_incomplete_turn``). A SIGKILL /
        OOM kill / power loss cannot: with in-turn writes the log then ends on a
        user question or a tool result, i.e. a turn with no assistant reply.
        Replaying that shape puts two consecutive user-role turns on the wire
        once tool artifacts are stripped, which strict providers reject.

        Appends one assistant entry so every turn in the log ends with an
        assistant message again. Append-only (history is never rewritten) and
        idempotent: a log already ending in assistant text is left untouched.

        Returns the uuid of the sealing entry, or ``None`` if nothing needed it.
        """
        if not self.path.exists():
            return None
        last_replayable: Optional[Dict[str, Any]] = None
        tail_uuid: Optional[str] = None
        for entry in self._iter_entries():
            entry_type = entry.get("type", "")
            if entry_type in ("goal", "event"):
                # Out-of-band: deliberately outside the conversation chain.
                continue
            tail_uuid = entry.get("uuid") or tail_uuid
            if entry_type == "compact_boundary":
                last_replayable = None
                continue
            if entry_type in ("user", "assistant", "tool", "tool_audit"):
                last_replayable = entry
        if last_replayable is None:
            return None
        if last_replayable.get("type") == "assistant" and not last_replayable.get("tool_calls"):
            return None
        if self._last_uuid is None:
            # Keep the uuid chain intact: a fresh SessionLog opened for resume
            # has not read the file yet, and parent_uuid=None is the boundary
            # convention, not "first entry of a turn".
            self._last_uuid = tail_uuid
        sealed_uuid = self.append(
            "assistant",
            "[Session ended before the assistant replied]",
            finish_reason="interrupted",
            # Same split as a cancelled turn: ``content`` is the model-facing
            # marker, ``partial_content`` is what a UI shows (nothing was said).
            partial_content="",
        )
        logger.warning(
            "SessionLog %s ended mid-turn (last entry type=%s); sealed it so the "
            "replay stays valid",
            self.session_id,
            last_replayable.get("type"),
        )
        return sealed_uuid

    @staticmethod
    def tail_interrupted(path: Union[str, Path]) -> bool:
        """True when the tail's last replayable entry was sealed as ``interrupted``."""
        from agentica.session.search import drop_shadowed_by_boundary

        p = Path(path)
        try:
            stat = p.stat()
        except OSError:
            return False
        if stat.st_size <= 0:
            return False

        norm_p = _read_cache._norm_path(str(p))
        with _tail_interrupted_lock:
            cached = _tail_interrupted_cache.get(norm_p)
            if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
                _tail_interrupted_cache.move_to_end(norm_p)
                return cached[2]

        role_markers = (b'"user"', b'"assistant"', b'"tool"', b'"tool_audit"', b'"compact_boundary"', b"\\u")
        result = False
        for window in (64 * 1024, 256 * 1024):
            offset = 0 if stat.st_size <= window else (stat.st_size - window)
            try:
                with open(p, "rb") as fh:
                    if offset > 0:
                        fh.seek(offset)
                    raw = fh.read()
            except OSError:
                return False
            if offset > 0:
                if b"\n" not in raw:
                    continue
                raw = raw.split(b"\n", 1)[1]
            typed: List[Dict[str, Any]] = []
            for line in raw.splitlines():
                if not line.strip() or not any(tok in line for tok in role_markers):
                    continue
                try:
                    entry = fast_json.loads(line)
                except Exception:
                    continue
                if entry.get("type", "") in ("user", "assistant", "tool", "tool_audit", "compact_boundary"):
                    typed.append(entry)
            if offset > 0 and window < 256 * 1024 and not any(
                e.get("type") == "user" and classify_user(e).opens_round for e in typed
            ):
                if not any(e.get("type") == "compact_boundary" for e in typed):
                    continue
            last_replayable: Optional[Dict[str, Any]] = None
            for entry in drop_shadowed_by_boundary(mark_window_replays(typed)):
                etype = entry.get("type")
                if etype == "compact_boundary":
                    last_replayable = None
                    continue
                if is_window_replay(entry) and etype != "user":
                    continue
                if etype in ("user", "assistant", "tool", "tool_audit"):
                    last_replayable = entry
            result = bool(
                last_replayable is not None
                and last_replayable.get("type") == "assistant"
                and last_replayable.get("finish_reason") == "interrupted"
            )
            break
        with _tail_interrupted_lock:
            _tail_interrupted_cache[norm_p] = (stat.st_size, stat.st_mtime_ns, result)
            _tail_interrupted_cache.move_to_end(norm_p)
            while len(_tail_interrupted_cache) > _TAIL_INTERRUPTED_CACHE_MAX:
                _tail_interrupted_cache.popitem(last=False)
        return result

    def is_tail_interrupted(self) -> bool:
        """True when this log's tail was sealed with ``finish_reason == 'interrupted'``."""
        return self.tail_interrupted(self.path)

    # ------------------------------------------------------------------
    # Trajectory metrics (read what the writer already records)
    # ------------------------------------------------------------------

    def trajectory_stats(self) -> Dict[str, Any]:
        """Aggregate the trajectory this log recorded, over the whole file.

        Every number comes from a field the writer really puts on disk, checked
        against live transcripts before this was written:

        - turn / step counts from the entry types
        - ``tool_name`` for the per-tool distribution (persist.py)
        - ``is_error`` on tool entries — the on-disk name; ``_build_messages``
          reads it back as ``tool_call_error``, and both spellings are accepted
          here because ``append_post_compact_messages`` replays the latter
        - ``metrics.input_tokens`` / ``output_tokens`` / ``total_tokens``
        - ``metrics.prompt_tokens_details.cached_tokens`` and
          ``cache_read_tokens`` (provider-dependent: OpenAI-compatible writes
          the first, Anthropic-style the second) plus
          ``metrics.completion_tokens_details.reasoning_tokens``
        - ``cache_write_tokens``: the one-time cost of PUTTING a prefix in the
          cache, which Anthropic bills as a third rate separate from both a
          miss and a hit (write > uncached input > hit). Kept apart from the
          two hit counters above on purpose — folding a write into a hit rate
          would report cache spend as cache savings. Read from
          ``prompt_tokens_details.cache_creation_tokens``, falling back to
          ``cache_write_tokens``: the same two spellings, and the same
          preference order, that ``split_prompt_usage`` and
          ``agentica/model/base.py`` already treat as aliases.
        - ``compact_boundary`` entries for the compaction count

        Nothing is estimated or inferred. A metric a log carries no data for
        stays 0, which is a truthful "not recorded", not a guess.
        """
        stats: Dict[str, Any] = {
            "entries": 0,
            "turns": 0,
            "assistant_messages": 0,
            "tool_call_rounds": 0,
            "tool_calls": 0,
            "tool_audit_entries": 0,
            "tool_errors": 0,
            "tool_error_rate": 0.0,
            "tools_by_name": {},
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
            "compactions": 0,
            "cache_cliffs": 0,
        }
        tools_by_name: Dict[str, int] = {}
        raw_entries = list(self._iter_entries())
        stats["entries"] = len(raw_entries)
        for entry in mark_window_replays(raw_entries):
            entry_type = entry.get("type", "")
            if entry_type == "event" and entry.get("name") == "token_usage":
                req = entry.get("request")
                if isinstance(req, dict) and req.get("cache_cliff") is True:
                    stats["cache_cliffs"] += 1
                continue
            if entry_type == "compact_boundary":
                stats["compactions"] += 1
            elif entry_type == "user" and classify_user(entry).starts_turn:
                stats["turns"] += 1
            elif entry_type == "assistant":
                stats["assistant_messages"] += 1
                if entry.get("tool_calls"):
                    stats["tool_call_rounds"] += 1
            elif entry_type in ("tool", "tool_audit"):
                if entry_type == "tool":
                    stats["tool_calls"] += 1
                else:
                    stats["tool_audit_entries"] += 1
                if tool_error_of(entry):
                    stats["tool_errors"] += 1
                name = entry.get("tool_name") or "unknown"
                tools_by_name[name] = tools_by_name.get(name, 0) + 1

            metrics = entry.get("metrics")
            if not isinstance(metrics, dict):
                continue
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = metrics.get(key)
                if isinstance(value, (int, float)):
                    stats[key] += int(value)
            prompt_details = metrics.get("prompt_tokens_details")
            if isinstance(prompt_details, dict):
                for key in ("cached_tokens", "cache_read_tokens"):
                    value = prompt_details.get(key)
                    if isinstance(value, (int, float)):
                        stats[key] += int(value)
                # Aliases for one quantity, so take the first present rather
                # than summing: a provider emitting both would double-bill.
                write = prompt_details.get("cache_creation_tokens")
                if not isinstance(write, (int, float)):
                    write = prompt_details.get("cache_write_tokens")
                if isinstance(write, (int, float)):
                    stats["cache_write_tokens"] += int(write)
            completion_details = metrics.get("completion_tokens_details")
            if isinstance(completion_details, dict):
                value = completion_details.get("reasoning_tokens")
                if isinstance(value, (int, float)):
                    stats["reasoning_tokens"] += int(value)

        executed_tools = stats["tool_calls"] + stats["tool_audit_entries"]
        if executed_tools:
            stats["tool_error_rate"] = round(stats["tool_errors"] / executed_tools, 4)
        stats["tools_by_name"] = dict(sorted(tools_by_name.items()))
        return stats

    # ------------------------------------------------------------------
    # Session listing (for /resume command)
    # ------------------------------------------------------------------

    @classmethod
    def _session_entry(
        cls,
        path: Path,
        work_dir: Optional[str],
        *,
        stat: Optional[os.stat_result] = None,
        cached_ts: Optional[Tuple[Optional[str], Optional[str]]] = None,
        has_meta: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Build one listing row for a session transcript."""
        if stat is None:
            stat = path.stat()
        path_str = str(path)
        if cached_ts is None:
            cached_ts = _read_cache.get_timestamps(path_str, stat.st_size, stat.st_mtime_ns)
        if cached_ts is not None:
            first_timestamp, last_timestamp = cached_ts
        else:
            first_timestamp = None
            last_timestamp = None
            try:
                with open(path, "rb") as fh:
                    head = fh.readline()
                    if head.strip():
                        first_timestamp = fast_json.loads(head).get("timestamp")
                    for tail_bytes in (4096, 128 * 1024):
                        offset = max(0, stat.st_size - tail_bytes)
                        fh.seek(offset)
                        tail = fh.read(stat.st_size - offset).rstrip(b"\r\n")
                        if not tail:
                            break
                        _, separator, last_line = tail.rpartition(b"\n")
                        if separator or not offset:
                            last_timestamp = fast_json.loads(last_line).get("timestamp")
                            break
                    else:
                        # One exceptionally large row: retain activity without
                        # reading the whole tool output into every catalog refresh.
                        last_timestamp = iso_timestamp(stat.st_mtime)
            except Exception:
                pass
            _read_cache.put_timestamps(path_str, stat.st_size, stat.st_mtime_ns, first_timestamp, last_timestamp)

        if has_meta is False:
            meta: Dict[str, Any] = {}
        else:
            meta_path = path.parent / f"{path.stem}.meta.json"
            meta = cls._read_meta(meta_path)
        return {
            "session_id": path.stem,
            "path": str(path),
            "base_dir": str(path.parent),
            "work_dir": work_dir,
            "workspace_dir": cls._meta_workspace_dir(meta),
            "size_bytes": stat.st_size,
            "mtime": stat.st_mtime,
            "mtime_ns": stat.st_mtime_ns,
            "first_timestamp": first_timestamp,
            "last_timestamp": last_timestamp,
            "name": cls._meta_name(meta),
            "archived": cls._meta_archived(meta),
            "pinned": cls._meta_pinned(meta),
            "settled_at": cls._meta_settled_at(meta),
            "snoozed_until": cls._meta_snoozed_until(meta),
            "marked_unread": cls._meta_marked_unread(meta),
            "profile_name": cls._meta_profile_name(meta),
            "profile_source": cls._meta_profile_source(meta),
            "profile_role": cls._meta_profile_role(meta),
            "reasoning_effort_override": cls._meta_reasoning_effort_override(meta),
            "last_read_at": cls._meta_last_read_at(meta),
            "cli": cls._meta_cli(meta),
            "source": cls._meta_source(meta),
            "origin": cls._meta_origin(meta),
            "ticket_id": cls._meta_ticket_id(meta),
            "forked_from": meta.get("forked_from") if isinstance(meta.get("forked_from"), str) else None,
            "forked_at_uuid": (
                meta.get("forked_at_uuid")
                if isinstance(meta.get("forked_at_uuid"), str) and meta.get("forked_at_uuid")
                else (meta.get("fork_point_uuid") if isinstance(meta.get("fork_point_uuid"), str) else None)
            ),
        }

    @classmethod
    def list_sessions(
        cls,
        base_dir: Optional[str] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List all available sessions for resume.

        When ``base_dir`` is not given, sessions are scoped by project
        (``work_dir``) + ``user_id`` so CLI and Web list a consistent set for
        the same project + user.

        Returns list of dicts sorted by mtime descending (most recent first).
        """
        base = (
            Path(base_dir) if base_dir
            else Path(_get_default_base_dir(work_dir=work_dir, user_id=user_id))
        )
        if not base.exists():
            return []

        project_dir = work_dir or cls.project_work_dir(base)
        files_with_stat = []
        meta_names = set()
        try:
            with os.scandir(base) as it:
                for entry in it:
                    name = entry.name
                    if name.endswith(".jsonl") and ".notes." not in name and entry.is_file():
                        try:
                            files_with_stat.append((Path(entry.path), entry.stat()))
                        except OSError:
                            continue
                    elif name.endswith(".meta.json"):
                        meta_names.add(name)
        except OSError:
            return []
        files_with_stat.sort(key=lambda pair: pair[1].st_mtime, reverse=True)
        dir_ts = _read_cache.get_dir_timestamps(str(base)) if files_with_stat else {}
        out = []
        for f, st in files_with_stat:
            cached_row = dir_ts.get(_read_cache._norm_path(str(f))) if dir_ts else None
            cached_ts = (
                (cached_row[2], cached_row[3])
                if cached_row is not None and cached_row[0] == st.st_size and cached_row[1] == st.st_mtime_ns
                else None
            )
            out.append(
                cls._session_entry(
                    f,
                    project_dir,
                    stat=st,
                    cached_ts=cached_ts,
                    has_meta=(f"{f.stem}.meta.json" in meta_names),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Cross-project lookup (resuming a session started in another directory)
    # ------------------------------------------------------------------

    @classmethod
    def project_work_dir(cls, base_dir: Any) -> Optional[str]:
        """Return the work_dir a project directory belongs to, or ``None``.

        Reads ``project.json`` written by :func:`ensure_project_work_dir`.
        Directories created before that file existed fall back to the ``cwd``
        stamped on the first entry of the newest transcript.
        """
        base = Path(base_dir)
        recorded = read_project_file(base).get("work_dir")
        if isinstance(recorded, str) and recorded:
            return recorded
        try:
            transcripts = sorted(
                (p for p in base.glob("*.jsonl") if ".notes." not in p.name),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return None
        for f in transcripts:
            try:
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        cwd = json.loads(line).get("cwd")
                        if isinstance(cwd, str) and cwd:
                            return cwd
                        break
            except (OSError, json.JSONDecodeError):
                continue
        return None

    @classmethod
    def list_projects(cls, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """List every project directory holding sessions for ``user_id``."""
        from agentica.config.project import projects_root

        root = Path(projects_root(user_id))
        if not root.is_dir():
            return []
        projects = []
        for d in root.iterdir():
            if not d.is_dir():
                continue
            projects.append({"base_dir": str(d), "work_dir": cls.project_work_dir(d)})
        return projects

    @classmethod
    def find_sessions(
        cls,
        needle: str,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Find sessions whose id starts with ``needle`` across all projects.

        This is what makes a session resumable from a directory other than the
        one it was started in. Results are newest-first and carry the
        ``work_dir`` of the project they live in so the caller can offer to
        switch to it.
        """
        from agentica.config.project import projects_root

        needle = (needle or "").split("...", 1)[0].strip()
        if not needle:
            return []
        root = Path(projects_root(user_id))
        if not root.is_dir():
            return []

        matches: List[Dict[str, Any]] = []
        for base in root.iterdir():
            if not base.is_dir():
                continue
            try:
                # glob.escape keeps an id prefix literal; resolving the project's
                # work_dir is deferred until something actually matched, so a
                # store with hundreds of projects costs one directory scan each.
                found = [p for p in base.glob(f"{glob.escape(needle)}*.jsonl") if ".notes." not in p.name]
            except OSError:
                continue
            if not found:
                continue
            work_dir = cls.project_work_dir(base)
            matches.extend(cls._session_entry(f, work_dir) for f in found)
        matches.sort(key=lambda s: s["mtime"], reverse=True)
        return matches

    @classmethod
    def session_preview(
        cls,
        path: str,
        max_chars: int = 250,
        recent_limit: int = 5,
    ) -> Dict[str, Any]:
        """Lightweight preview of a session file for the /resume picker.

        Returns ``{"first_user": str, "user_count": int, "recent_users": list}``
        — the first user message (truncated), the number of real user turns,
        and the last ``recent_limit`` user requests (each truncated). Window
        preambles are skipped: those are injected oil-gauge text, not requests.
        Reads the file once line-by-line so even multi-MB logs stay cheap;
        malformed lines are skipped.
        """
        first_user = ""
        cron_job_name = ""
        git_branch = ""
        user_count = 0
        recent: deque = deque(maxlen=max(1, recent_limit))
        use_cache = max_chars == 250 and recent_limit == 5
        scan_from = 0
        try:
            stat = Path(path).stat()
            if use_cache:
                cached = _read_cache.get_preview_state(path)
                if cached is not None:
                    if cached["size_bytes"] == stat.st_size and cached["mtime_ns"] == stat.st_mtime_ns:
                        first_user = cached["first_user"]
                        cron_job_name = cached["cron_job_name"]
                        git_branch = cached.get("git_branch") or ""
                        user_count = cached["user_count"]
                        recent.extend(cached["recent_users"])
                        scan_from = stat.st_size
                    elif 0 < cached["preview_offset"] <= stat.st_size:
                        with open(path, "rb") as check_fh:
                            if _read_cache.line_boundary_intact(check_fh, cached["preview_offset"]):
                                first_user = cached["first_user"]
                                cron_job_name = cached["cron_job_name"]
                                git_branch = cached.get("git_branch") or ""
                                user_count = cached["user_count"]
                                recent.extend(cached["recent_users"])
                                scan_from = cached["preview_offset"]
            if scan_from < stat.st_size or not use_cache:
                safe_offset = scan_from
                with open(path, "rb") as fh:
                    if scan_from > 0:
                        fh.seek(scan_from)
                    while True:
                        raw = fh.readline()
                        if not raw:
                            break
                        if raw.endswith(b"\n"):
                            safe_offset = fh.tell()
                        # Fast structural prefilter: a JSON line with `"type": "user"`
                        # contains `"user"` (or `\u` escape) so non-user rows skip decode.
                        if b'"user"' not in raw and b"\\u" not in raw:
                            continue
                        if not raw.strip():
                            continue
                        try:
                            entry = fast_json.loads(raw)
                        except Exception:
                            continue
                        if entry.get("type") != "user":
                            continue
                        row_branch = entry.get("git_branch")
                        if isinstance(row_branch, str) and row_branch.strip():
                            git_branch = row_branch.strip()
                        view = classify_user(entry)
                        if view.steer:
                            continue
                        # Another agent's message or a job report: not a request
                        # the person made, so not what the picker should show.
                        if view.automated:
                            if not first_user and not cron_job_name:
                                cj = entry.get("cron_job")
                                if isinstance(cj, dict) and isinstance(cj.get("name"), str) and cj["name"].strip():
                                    cron_job_name = cj["name"].strip()[:max_chars]
                            continue
                        content = view.text
                        if not content.strip():
                            continue
                        user_count += 1
                        # A /skill turn is stored expanded; show what was typed.
                        clipped = (invocation_label(content) or content)[:max_chars]
                        if not first_user:
                            first_user = clipped
                        recent.append(clipped)
                if use_cache:
                    _read_cache.put_preview_state(
                        path,
                        size_bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        preview_offset=safe_offset,
                        first_user=first_user,
                        cron_job_name=cron_job_name,
                        user_count=user_count,
                        recent_users=list(recent),
                        git_branch=git_branch,
                    )
        except Exception:
            pass
        out: Dict[str, Any] = {
            "first_user": first_user,
            "git_branch": git_branch,
            "display_title": cls.display_title(
                name=cls._read_meta_name(Path(path).with_suffix(".meta.json")),
                first_user=strip_image_markers(first_user),
                cron_job_name=cron_job_name,
                fallback="Chat",
            ),
            "user_count": user_count,
            "recent_users": list(recent),
        }
        if cron_job_name:
            out["cron_job_name"] = cron_job_name
        return out

    @classmethod
    def recent_turns(
        cls,
        path: Union[str, Path],
        *,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        """Return the last ``limit`` conversation turns from ``path`` via tail reads.

        Each returned dict has keys ``timestamp``, ``user``, ``automated``,
        ``assistant``, ``tool_calls``, and ``interrupted``. Uses expanding tail
        slices so multi-MB session logs do not require a full-file parse.
        """
        from agentica.session.search import drop_shadowed_by_boundary

        n_limit = max(1, int(limit))
        p = Path(path)
        try:
            stat = p.stat()
        except OSError:
            return []
        if stat.st_size <= 0:
            return []

        role_markers = (b'"user"', b'"assistant"', b'"tool"', b'"tool_audit"', b'"compact_boundary"', b"\\u")
        turns: List[Dict[str, Any]] = []
        for window in (256 * 1024, 1024 * 1024, None):
            offset = 0 if (window is None or stat.st_size <= window) else (stat.st_size - window)
            try:
                with open(p, "rb") as fh:
                    if offset > 0:
                        fh.seek(offset)
                    raw = fh.read()
            except OSError:
                return []
            if offset > 0:
                if b"\n" not in raw:
                    continue
                raw = raw.split(b"\n", 1)[1]
            typed: List[Dict[str, Any]] = []
            for line in raw.splitlines():
                if not line.strip() or not any(tok in line for tok in role_markers):
                    continue
                try:
                    entry = fast_json.loads(line)
                except Exception:
                    continue
                if entry.get("type", "") in ("user", "assistant", "tool", "tool_audit", "compact_boundary"):
                    typed.append(entry)
            if offset > 0:
                first_open = next(
                    (i for i, e in enumerate(typed) if e.get("type") == "user" and classify_user(e).opens_round),
                    None,
                )
                if first_open is None:
                    continue
                typed = typed[first_open:]

            turns = []
            cur: Optional[Dict[str, Any]] = None
            for entry in drop_shadowed_by_boundary(mark_window_replays(typed)):
                etype = entry.get("type")
                if etype == "compact_boundary":
                    continue
                if is_window_replay(entry) and etype != "user":
                    continue
                if etype == "user":
                    view = classify_user(entry)
                    if view.is_pure_window or view.steer or not view.opens_round:
                        continue
                    if view.automated:
                        prose, images, audios, transcripts = view.text, [], [], []
                    else:
                        prose, images, audios, transcripts = split_media_markers(view.text)
                    user_text = (invocation_label(prose) or prose).strip()
                    if transcripts:
                        spoken = " ".join(transcripts)
                        user_text = f"{user_text} {spoken}".strip() if user_text else spoken
                    elif audios:
                        audio_tag = "[语音]" if len(audios) == 1 else f"[语音×{len(audios)}]"
                        user_text = f"{user_text} {audio_tag}".strip() if user_text else audio_tag
                    if images:
                        img_tag = "[图片]" if len(images) == 1 else f"[图片×{len(images)}]"
                        user_text = f"{user_text} {img_tag}".strip() if user_text else img_tag
                    cur = {
                        "timestamp": entry.get("timestamp") or "",
                        "assistant_timestamp": "",
                        "user": user_text,
                        "automated": view.automated,
                        "assistant": "",
                        "tool_calls": 0,
                        "interrupted": False,
                    }
                    turns.append(cur)
                elif etype == "assistant" and cur is not None:
                    tcs = entry.get("tool_calls")
                    if isinstance(tcs, list):
                        cur["tool_calls"] += len(tcs)
                    raw_c = entry["partial_content"] if entry.get("partial_content") is not None else entry.get("content")
                    if isinstance(raw_c, list):
                        atext = _text_from_content_blocks(raw_c)
                    else:
                        atext = "" if raw_c is None else str(raw_c)
                    if atext.strip():
                        cur["assistant"] = atext.strip()
                    ats = entry.get("timestamp") or ""
                    if ats and (atext.strip() or not cur["assistant_timestamp"]):
                        cur["assistant_timestamp"] = ats
                    cur["interrupted"] = entry.get("finish_reason") in ("interrupted", "cancelled")
            if len(turns) >= n_limit or offset == 0:
                break
        return turns[-n_limit:]

    def get_recent_turns(self, limit: int = 3) -> List[Dict[str, Any]]:
        """Return the last ``limit`` conversation turns for this session."""
        return self.recent_turns(self.path, limit=limit)

    @staticmethod
    def display_title(
        *,
        name: Optional[str] = None,
        first_user: str = "",
        cron_job_name: str = "",
        fallback: str = "Chat",
        path: str = "",
        max_chars: int = 40,
    ) -> str:
        """The single reader for a session's sidebar title.

        The sidecar ``name`` is authoritative when present. Otherwise read the
        structured transcript facts already supplied by ``session_preview``:
        a real first user request, then the scheduled job's name. Present
        callers must not repeat ``name or first_user or "Chat"`` — doing so
        gives a still-pending title generation a different value per surface.
        """
        if path:
            preview = SessionLog.session_preview(path, max_chars=max(max_chars, 60))
            return SessionLog.display_title(
                name=SessionLog._read_meta_name(Path(path).with_suffix(".meta.json")),
                first_user=preview.get("first_user", ""),
                cron_job_name=preview.get("cron_job_name", ""),
                fallback=fallback,
                max_chars=max_chars,
            )
        name = (name or "").strip()
        if name:
            return name[:60]
        first = strip_image_markers(first_user or "").strip()
        if first:
            return " ".join(first.split())[:max_chars]
        cron = (cron_job_name or "").strip()
        if cron:
            return cron[:max_chars]
        return fallback

    # ---- sidecar metadata (session name) -----------------------------------
    #
    # Each session may have an optional sidecar JSON at
    # ``<base_dir>/<session_id>.meta.json`` carrying user-supplied metadata.
    # Today the only field is ``name`` (a short, human-friendly title shown
    # in /resume picker and /status), but the schema is open so we can add
    # more fields later without touching the JSONL data file.
    #
    # The sidecar is owned by SessionLog so all downstream callers (CLI,
    # TUI, future web UI) get one unified API and never hand-roll the path
    # or JSON shape — that's what
    # ``fix_at_library_layer_for_downstream`` mandates.

    @staticmethod
    def _read_meta(meta_path: Path) -> Dict[str, Any]:
        """Return sidecar metadata, or an empty dict if missing/malformed."""
        try:
            with open(meta_path, "rb") as fh:
                data = fast_json.loads(fh.read())
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _read_meta_name(meta_path: Path) -> Optional[str]:
        """Return the ``name`` field from a sidecar file, or ``None`` if the
        file is missing / malformed / empty. Never raises — callers treat
        a missing name as "no name set" and fall back to a preview."""
        try:
            return SessionLog._meta_name(SessionLog._read_meta(meta_path))
        except Exception:
            return None

    @staticmethod
    def _read_meta_archived(meta_path: Path) -> bool:
        """Return whether a session has been archived in sidecar metadata."""
        return SessionLog._meta_archived(SessionLog._read_meta(meta_path))

    @staticmethod
    def _meta_name(data: Dict[str, Any]) -> Optional[str]:
        name = data.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return None

    @staticmethod
    def _meta_archived(data: Dict[str, Any]) -> bool:
        return bool(data.get("archived"))

    @staticmethod
    def _meta_pinned(data: Dict[str, Any]) -> bool:
        return bool(data.get("pinned"))

    @staticmethod
    def _meta_settled_at(data: Dict[str, Any]) -> Optional[str]:
        value = data.get("settled_at")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @staticmethod
    def _meta_snoozed_until(data: Dict[str, Any]) -> Optional[str]:
        value = data.get("snoozed_until")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @staticmethod
    def _meta_marked_unread(data: Dict[str, Any]) -> bool:
        return bool(data.get("marked_unread"))

    @staticmethod
    def _meta_profile_name(data: Dict[str, Any]) -> Optional[str]:
        name = data.get("profile_name")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return None

    @staticmethod
    def _meta_profile_source(data: Dict[str, Any]) -> Optional[str]:
        source = data.get("profile_source")
        if isinstance(source, str) and source.strip():
            return source.strip()
        return None

    @staticmethod
    def _meta_profile_role(data: Dict[str, Any]) -> Optional[str]:
        role = data.get("profile_role")
        return "auxiliary" if role == "auxiliary" else None

    @staticmethod
    def _meta_reasoning_effort_override(data: Dict[str, Any]) -> Optional[str]:
        value = data.get("reasoning_effort_override")
        return value if isinstance(value, str) and value else None

    @staticmethod
    def _meta_last_read_at(data: Dict[str, Any]) -> Optional[str]:
        value = data.get("last_read_at")
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @staticmethod
    def _meta_cli(data: Dict[str, Any]) -> Dict[str, Any]:
        """Return the sidecar's ``cli`` block (saved CLI toggles), or ``{}``.

        Shape is validated by :func:`agentica.config.prefs.normalize_cli_prefs`,
        deliberately not here: the sidecar is a plain JSON blob and
        ``session_log`` must not grow a dependency on the CLI package. What
        this method guarantees is only that callers get a dict, never a
        string or ``None``.
        """
        value = data.get("cli")
        return dict(value) if isinstance(value, dict) else {}

    @staticmethod
    def _meta_source(data: Dict[str, Any]) -> Optional[str]:
        value = data.get("source")
        return value.strip() if isinstance(value, str) and value.strip() else None

    def get_source(self) -> Optional[str]:
        """Return the entry point of this session's latest turn, if recorded."""
        return self._meta_source(self._read_meta(self.meta_path))

    def set_source(self, source: str) -> None:
        """Record the entry point of the latest turn.

        The first value ever recorded is also kept as ``origin`` (where the
        session was started) and never rewritten: a conversation started on
        WeChat and continued on the web is "latest: web, started: wechat".
        """
        normalized = source.strip()
        if not normalized:
            raise ValueError("session source must be a non-empty string")
        meta = self._read_meta(self.meta_path)
        if self._meta_source(meta) == normalized and self._meta_origin(meta):
            return
        updates: Dict[str, Any] = {"source": normalized}
        if not self._meta_origin(meta):
            updates["origin"] = self._meta_source(meta) or normalized
        self._write_meta(updates)

    @staticmethod
    def _meta_origin(data: Dict[str, Any]) -> Optional[str]:
        value = data.get("origin")
        return value.strip() if isinstance(value, str) and value.strip() else None

    def get_origin(self) -> Optional[str]:
        """Return the entry point this session was started from, if recorded."""
        return self._meta_origin(self._read_meta(self.meta_path))

    @staticmethod
    def _meta_ticket_id(data: Dict[str, Any]) -> Optional[str]:
        # Imported lazily so ``session_log`` keeps no import-time dependency on
        # the ticket module (which ``agentica/__init__`` also loads).
        from agentica.ticket import normalize_ticket_id

        return normalize_ticket_id(data.get("ticket_id"))

    def get_ticket_id(self) -> Optional[str]:
        """Return the dispatch ticket this session belongs to, if recorded.

        ``None`` means unmanaged — a session written before tickets existed.
        Callers must treat that as "not tracked" and never mint a replacement:
        a made-up id would claim a relationship to records that do not share it.
        """
        return self._meta_ticket_id(self._read_meta(self.meta_path))

    def set_ticket_id(self, ticket_id: Optional[str]) -> None:
        """Record the dispatch ticket that owns this session. First write wins.

        A session is one conversation and the ticket names the dispatch that
        started it; later turns continue the same dispatch, so re-stamping it
        would only make the sidecar disagree with the records already written
        under the old value. A new session (``/new``, ``/fork``, a cron run that
        creates its own) has no ticket yet and gets a fresh one.
        """
        from agentica.ticket import normalize_ticket_id

        normalized = normalize_ticket_id(ticket_id)
        if not normalized:
            return
        meta = self._read_meta(self.meta_path)
        if self._meta_ticket_id(meta):
            return
        self._write_meta({"ticket_id": normalized})

    FEEDBACK_RATINGS = ("up", "down")
    FEEDBACK_COMMENT_MAX = 4000
    # Dislike chips, in display order. A like stores an empty list.
    FEEDBACK_TAGS = (
        "task-result",
        "instruction-following",
        "product-interaction",
        "service-stability",
        "resource-cost",
        "security-privacy-permission",
        "other",
    )

    def read_feedback(self) -> Dict[str, Dict[str, Any]]:
        """Per-message feedback from the sidecar: ``{entry_uuid: {rating, tags, comment, at}}``."""
        value = self._read_meta(self.meta_path).get("feedback")
        if not isinstance(value, dict):
            return {}
        return {k: dict(v) for k, v in value.items() if isinstance(k, str) and isinstance(v, dict)}

    def set_feedback(
        self,
        entry_uuid: str,
        rating: Optional[str],
        comment: str = "",
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Record a thumbs up/down, dislike tags, and an optional comment.

        ``rating=None`` clears the vote. The sidecar is what the session UI
        reads. The same row is upserted into the account ``session_index.db``
        (``message_feedback``) so likes and dislikes can be counted across
        sessions. The JSONL stays untouched: a vote is a view annotation.
        """
        entry_uuid = (entry_uuid or "").strip()
        if not entry_uuid:
            raise ValueError("entry uuid is required")
        if rating is not None and rating not in self.FEEDBACK_RATINGS:
            raise ValueError(f"rating must be one of {self.FEEDBACK_RATINGS} or null")
        comment = (comment or "").strip()[: self.FEEDBACK_COMMENT_MAX]
        normalized = self._normalize_feedback_tags(tags, rating)
        feedback = self.read_feedback()
        row: Optional[Dict[str, Any]]
        if rating is None:
            feedback.pop(entry_uuid, None)
            row = None
        else:
            row = {
                "rating": rating,
                "tags": normalized,
                "comment": comment,
                "at": datetime.now(timezone.utc).isoformat(),
            }
            feedback[entry_uuid] = row
        self._write_meta({"feedback": feedback})
        self._sync_feedback_db(entry_uuid, row)
        return feedback

    def _normalize_feedback_tags(self, tags: Optional[List[str]], rating: Optional[str]) -> List[str]:
        if rating != "down" or not tags:
            return []
        allowed = set(self.FEEDBACK_TAGS)
        seen: List[str] = []
        for raw in tags:
            if not isinstance(raw, str):
                raise ValueError(f"unknown feedback tag {raw!r}")
            tag = raw.strip()
            if not tag or tag in seen:
                continue
            if tag not in allowed:
                raise ValueError(f"unknown feedback tag {tag!r}")
            seen.append(tag)
        order = {tag: i for i, tag in enumerate(self.FEEDBACK_TAGS)}
        seen.sort(key=lambda tag: order[tag])
        return seen

    def _feedback_index(self):
        """The account ``session_index.db`` next to this session's project dir.

        Imported lazily: ``session_index`` imports ``session_search``, which
        imports this module.
        """
        from agentica.session.index import INDEX_FILENAME, SessionIndex

        attached = self._search_index
        if isinstance(attached, SessionIndex):
            return attached
        root = str(self.base_dir.parent)
        return SessionIndex.shared(os.path.join(root, INDEX_FILENAME), projects_dir=root)

    def _sync_feedback_db(self, entry_uuid: str, row: Optional[Dict[str, Any]]) -> None:
        index = self._feedback_index()
        if row is None:
            index.clear_message_feedback(self.session_id, entry_uuid)
            return
        index.set_message_feedback(
            self.session_id,
            entry_uuid,
            row["rating"],
            row["tags"],
            row["comment"],
            row["at"],
            work_dir=self._cwd,
        )

    def _write_meta(self, updates: Dict[str, Any]) -> None:
        """Merge sidecar metadata updates and persist atomically."""
        from datetime import datetime, timezone

        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._read_meta(self.meta_path)
        payload.update(updates)
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.meta_path)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise

    def get_name(self) -> Optional[str]:
        """Return the human-friendly name for THIS session, or ``None``
        if the user has never renamed it."""
        return self._read_meta_name(self.meta_path)

    def set_name(self, name: str) -> None:
        """Set (or overwrite) the human-friendly name for this session.

        Writes ``<session_id>.meta.json`` atomically: write to a temp file
        first then ``os.replace`` so a crash mid-write can never leave a
        corrupt sidecar. Empty / whitespace-only names raise ``ValueError``
        — for "clear the name" callers should use :meth:`clear_name`.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("session name must be a non-empty string")
        name = name.strip()
        self._write_meta({"name": name})

    def get_profile_name(self) -> Optional[str]:
        """Return the config.yaml profile this session was last run with."""
        return self._meta_profile_name(self._read_meta(self.meta_path))

    def get_profile_source(self) -> Optional[str]:
        """Return where this session profile came from, if recorded."""
        return self._meta_profile_source(self._read_meta(self.meta_path))

    def get_profile_role(self) -> Optional[str]:
        """Return ``'auxiliary'`` when pinned to a profile's auxiliary model."""
        return self._meta_profile_role(self._read_meta(self.meta_path))

    def model_selection(self) -> tuple[Optional[str], Optional[str]]:
        meta = self._read_meta(self.meta_path)
        return self._meta_profile_name(meta), self._meta_reasoning_effort_override(meta)

    def profile_meta_snapshot(self) -> Dict[str, Any]:
        """Snapshot the sidecar fields that determine this session's model selection."""
        meta = self._read_meta(self.meta_path)
        return {
            "profile_name": meta.get("profile_name"),
            "profile_source": meta.get("profile_source"),
            "profile_role": meta.get("profile_role"),
            "reasoning_effort_override": meta.get("reasoning_effort_override"),
        }

    def restore_profile_meta(self, snapshot: Dict[str, Any]) -> None:
        """Restore a snapshot produced by ``profile_meta_snapshot``."""
        self._write_meta({
            "profile_name": snapshot.get("profile_name"),
            "profile_source": snapshot.get("profile_source"),
            "profile_role": snapshot.get("profile_role"),
            "reasoning_effort_override": snapshot.get("reasoning_effort_override"),
        })

    def get_reasoning_effort_override(self) -> Optional[str]:
        return self.model_selection()[1]

    def set_profile(
        self, name: str, source: str = "", *, clear_effort: bool = False, role: Optional[str] = None,
    ) -> None:
        """Persist the config.yaml profile used by this session.

        The profile body itself stays in config.yaml; the sidecar only records
        the profile name so resume can pick the same provider/model setup even
        when another session in the same work_dir has changed project.json's
        current ``active_profile``.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("session profile name must be a non-empty string")
        updates: Dict[str, Any] = {
            "profile_name": name.strip(),
            "profile_role": "auxiliary" if role == "auxiliary" else None,
        }
        if clear_effort or updates["profile_name"] != self.get_profile_name():
            updates["reasoning_effort_override"] = None
        if isinstance(source, str) and source.strip():
            updates["profile_source"] = source.strip()
        self._write_meta(updates)

    def clear_profile(self) -> None:
        """Clear the pinned profile so this session follows project/global defaults."""
        self._write_meta({
            "profile_name": None,
            "profile_source": None,
            "profile_role": None,
            "reasoning_effort_override": None,
        })

    def set_profile_effort(self, name: str, effort: Optional[str]) -> None:
        """Pin the profile so an endpoint's effort is never applied to another model.

        Clearing the effort restores that profile's default, not profile inheritance.
        """
        self._write_meta({
            "profile_name": name,
            "profile_source": "session",
            "profile_role": None,
            "reasoning_effort_override": effort,
        })

    def get_forked_from(self) -> Optional[str]:
        """Return the session this one was branched from, if it was a fork."""
        return self._read_meta(self.meta_path).get("forked_from")

    def get_cli_prefs(self) -> Dict[str, Any]:
        """Return this session's saved CLI toggles (``{}`` when never set).

        Unlike the model profile — which names a body that lives in
        ``config.yaml`` — these are values with no other home, so the sidecar
        holds them directly. Resume prefers them over ``project.json``: one
        work_dir can hold several sessions that disagreed about, say, whether
        reasoning should be streamed.
        """
        return self._meta_cli(self._read_meta(self.meta_path))

    def set_cli_prefs(self, updates: Dict[str, Any]) -> None:
        """Merge CLI toggles into the ``cli`` block of the sidecar.

        Merging (rather than replacing) is what lets ``/reasoning off`` keep a
        previously saved ``/statusbar`` choice; ``{key: None}`` removes a key
        so a preference can go back to its default.
        """
        if not isinstance(updates, dict) or not updates:
            return
        merged = self.get_cli_prefs()
        for key, value in updates.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
        self._write_meta({"cli": merged})

    def set_archived(self, archived: bool = True) -> None:
        """Set the archived flag in sidecar metadata."""
        self._write_meta({"archived": bool(archived)})

    def delete_subagents(self, *, user_id: Optional[str] = None, work_dir: Optional[str] = None) -> None:
        """Remove owned child transcripts and spills on permanent deletion only.

        Stop local work first. Acquire all leases before removing anything so
        a busy writer leaves the parent and its other children retriable.
        """
        from agentica.subagents import SubagentRegistry
        from agentica.subagents.session import writer_lock

        user = safe_user_segment(user_id if user_id is not None else self.user_id)
        project = work_dir or self._cwd
        # Session storage may be pinned to a different base from tool spills.
        roots = {self.base_dir, Path(get_project_dir(project, user_id=user))}
        pending = [(self.base_dir / "subagents", self.session_id)]
        children: List[Path] = []
        with ExitStack() as leases:
            while pending:
                directory, parent = pending.pop()
                if directory.is_symlink():
                    continue
                prefix = SubagentRegistry._child_session_id(parent, "")
                for sidecar in directory.glob(f"{prefix}sa_*.meta.json"):
                    if sidecar.is_symlink():
                        continue
                    meta = self._read_meta(sidecar)
                    agent_id = meta.get("agent_id")
                    if not isinstance(agent_id, str) or not re.fullmatch(r"sa_[0-9a-f]{16}", agent_id):
                        continue
                    child_id = prefix + agent_id
                    if (
                        sidecar.name != f"{child_id}.meta.json"
                        or meta.get("source") != "subagent"
                        or meta.get("parent_session_id") != parent
                        or meta.get("owner_user_id") != user
                    ):
                        continue
                    child_project = meta.get("project")
                    if isinstance(child_project, str) and child_project:
                        roots.add(Path(get_project_dir(child_project, user_id=user)))
                    transcript = directory / f"{child_id}.jsonl"
                    if transcript.with_suffix(".lock").is_symlink():
                        continue
                    # Do not unlink the lock inode: a writer may already have
                    # opened it but not yet acquired its lease.
                    leases.enter_context(writer_lock(transcript))
                    if self._read_meta(sidecar) != meta:
                        raise BlockingIOError("Subagent changed during deletion")
                    children.append(transcript)
                    pending.append((directory / "subagents", child_id))

            for transcript in reversed(children):
                for root in roots:
                    artifacts = root / transcript.stem
                    outputs = artifacts / "tool-results"
                    if not artifacts.is_symlink() and not outputs.is_symlink() and outputs.is_dir():
                        shutil.rmtree(outputs)
                transcript.unlink(missing_ok=True)
                transcript.with_suffix(".notes.md").unlink(missing_ok=True)
                transcript.with_suffix(".meta.json").unlink(missing_ok=True)

    def set_pinned(self, pinned: bool = True) -> None:
        """Pin the session to the top of its project in the Web sidebar."""
        self._write_meta({"pinned": bool(pinned)})

    def set_settled(self, settled: bool = True, *, when: Optional[str] = None) -> Optional[str]:
        """Mark the session settled (done for now) or clear the settled state."""
        if settled:
            ts = when.strip() if isinstance(when, str) and when.strip() else iso_timestamp()
            self._write_meta({
                "settled_at": ts,
                "snoozed_until": None,
                "marked_unread": False,
            })
            return ts
        self._write_meta({"settled_at": None})
        return None

    def set_snoozed_until(self, until: Optional[str]) -> Optional[str]:
        """Snooze the session until an ISO-8601 UTC timestamp, or clear snooze."""
        if until is None or not str(until).strip():
            self._write_meta({"snoozed_until": None})
            return None
        parsed = _parse_iso_timestamp(str(until).strip())
        if parsed is None:
            raise ValueError(f"Invalid snoozed_until timestamp: {until!r}")
        normalized = iso_timestamp(parsed)
        self._write_meta({
            "snoozed_until": normalized,
            "settled_at": None,
            "marked_unread": False,
        })
        return normalized

    def set_marked_unread(self, unread: bool = True) -> bool:
        """Manually mark a session unread (reactivating it) or clear the manual flag."""
        flag = bool(unread)
        if flag:
            self._write_meta({
                "marked_unread": True,
                "settled_at": None,
                "snoozed_until": None,
            })
        else:
            self._write_meta({"marked_unread": False})
        return flag

    def get_last_read_at(self) -> Optional[str]:
        """When the web UI last opened this session, or None if never marked."""
        return self._meta_last_read_at(self._read_meta(self.meta_path))

    @staticmethod
    def _meta_workspace_dir(meta: Dict[str, Any]) -> Optional[str]:
        value = meta.get("workspace_dir")
        return value if isinstance(value, str) and os.path.isabs(value) else None

    def set_workspace_dir(self, work_dir: str) -> None:
        """Persist a worktree binding without relocating the transcript."""
        self._write_meta({"workspace_dir": work_dir})

    def set_last_read_at(self, when: Optional[str] = None) -> str:
        """Stamp the session as read. ``when`` defaults to now (ISO-8601)."""
        ts = when.strip() if isinstance(when, str) and when.strip() else iso_timestamp()
        self._write_meta({"last_read_at": ts, "marked_unread": False})
        return ts

    def clear_name(self) -> bool:
        """Delete the sidecar file. Returns ``True`` if a file was removed,
        ``False`` if there was nothing to clear. Never raises on a missing
        file — clearing an already-empty name is a no-op success path from
        the caller's POV."""
        try:
            if self.meta_path.exists():
                payload = self._read_meta(self.meta_path)
                if "name" not in payload:
                    return False
                payload.pop("name", None)
                if payload:
                    from datetime import datetime, timezone

                    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
                    tmp = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(payload, fh, ensure_ascii=False, indent=2)
                    os.replace(tmp, self.meta_path)
                else:
                    self.meta_path.unlink()
                return True
        except Exception:
            pass
        return False

    @classmethod
    def rename_session(
        cls,
        session_id: str,
        name: str,
        base_dir: Optional[str] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> bool:
        """Convenience classmethod to rename a session by id without
        instantiating the full ``SessionLog`` (no JSONL must exist either —
        the sidecar can be written ahead of any logged turn).

        Returns ``True`` on success. Raises ``ValueError`` for empty names.
        """
        base = (
            Path(base_dir) if base_dir
            else Path(_get_default_base_dir(work_dir=work_dir, user_id=user_id))
        )
        log = cls(session_id=session_id, base_dir=str(base))
        log.set_name(name)
        return True

    @classmethod
    def archive_session(
        cls,
        session_id: str,
        archived: bool = True,
        base_dir: Optional[str] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> bool:
        """Archive or unarchive a session by id using sidecar metadata."""
        base = (
            Path(base_dir) if base_dir
            else Path(_get_default_base_dir(work_dir=work_dir, user_id=user_id))
        )
        log = cls(session_id=session_id, base_dir=str(base))
        log.set_archived(archived)
        return True

    @classmethod
    def pin_session(
        cls,
        session_id: str,
        pinned: bool = True,
        base_dir: Optional[str] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> bool:
        """Pin or unpin a session by id using sidecar metadata."""
        base = (
            Path(base_dir) if base_dir
            else Path(_get_default_base_dir(work_dir=work_dir, user_id=user_id))
        )
        cls(session_id=session_id, base_dir=str(base)).set_pinned(pinned)
        return True

    @classmethod
    def organize_session(
        cls,
        session_id: str,
        action: str,
        *,
        snoozed_until: Optional[str] = None,
        base_dir: Optional[str] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply a triage/organization action to a session sidecar."""
        act = (action or "").strip().lower()
        if act not in ORGANIZE_ACTIONS:
            raise ValueError(f"Unknown organize action: {action!r}")
        base = (
            Path(base_dir) if base_dir
            else Path(_get_default_base_dir(work_dir=work_dir, user_id=user_id))
        )
        log = cls(session_id=session_id, base_dir=str(base))
        if act == "settle":
            log.set_settled(True)
        elif act == "unsettle":
            log.set_settled(False)
        elif act == "snooze":
            if not snoozed_until or not str(snoozed_until).strip():
                raise ValueError("snooze action requires snoozed_until")
            log.set_snoozed_until(snoozed_until)
        elif act == "unsnooze":
            log.set_snoozed_until(None)
        elif act == "mark_unread":
            log.set_marked_unread(True)
        elif act == "mark_read":
            log.set_last_read_at()
        elif act == "pin":
            log.set_pinned(True)
        elif act == "unpin":
            log.set_pinned(False)
        elif act == "archive":
            log.set_archived(True)
        elif act == "unarchive":
            log.set_archived(False)

        meta = cls._read_meta(log.meta_path)
        until = cls._meta_snoozed_until(meta)
        settled_at = cls._meta_settled_at(meta)
        return {
            "session_id": session_id,
            "action": act,
            "archived": cls._meta_archived(meta),
            "pinned": cls._meta_pinned(meta),
            "settled_at": settled_at,
            "settled": bool(settled_at),
            "snoozed_until": until,
            "snoozed": is_session_snoozed(until),
            "marked_unread": cls._meta_marked_unread(meta),
            "last_read_at": cls._meta_last_read_at(meta),
        }

    @classmethod
    def mark_session_read(
        cls,
        session_id: str,
        base_dir: Optional[str] = None,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
        when: Optional[str] = None,
    ) -> str:
        """Record that the owner opened this session. Returns ``last_read_at``."""
        base = (
            Path(base_dir) if base_dir
            else Path(_get_default_base_dir(work_dir=work_dir, user_id=user_id))
        )
        log = cls(session_id=session_id, base_dir=str(base))
        return log.set_last_read_at(when)

    # ------------------------------------------------------------------
    # Fork: create a new session branching from a specific message
    # ------------------------------------------------------------------

    def _read_complete_entries(self, stop_at_uuid: Optional[str] = None) -> List[Dict[str, Any]]:
        """Parse the log for a copy, without silently losing a row being written.

        A bad line in the *middle* of the file is old damage (a crash, a manual
        edit); skipping it is what forks always did, so logs that have one stay
        forkable. A bad *last* line is what a concurrent append looks like, so
        read again once after a short wait. If it is still incomplete, that only
        matters when the copy needs it — i.e. no ``stop_at_uuid`` was given or
        the fork point was not found before it — and then we fail loudly instead
        of handing back a branch that is missing the newest turn.
        """
        for attempt in range(2):
            lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            parsed: List[Dict[str, Any]] = []
            tail_incomplete = False
            for i, line in enumerate(lines):
                try:
                    parsed.append(json.loads(line))
                except json.JSONDecodeError:
                    tail_incomplete = i == len(lines) - 1
            if not tail_incomplete:
                return parsed
            if attempt == 0:
                time.sleep(0.02)
        if stop_at_uuid and any(e.get("uuid") == stop_at_uuid for e in parsed):
            return parsed
        raise ValueError(
            f"Session log {self.path.name} ends with an incomplete row; it is being "
            "written or was cut off. Retry the fork, or fork at an earlier message."
        )

    def fork(self, new_session_id: str, at_uuid: Optional[str] = None) -> "SessionLog":
        """Fork this session into a new one, optionally truncated at at_uuid.

        Mirrors CC's --fork-session: copies entries (up to at_uuid) into a new
        JSONL file with re-stamped session_id. The original file is untouched
        (append-only principle — old branches stay on disk).

        Args:
            new_session_id: The session_id for the forked session.
            at_uuid: Optional UUID to truncate at (inclusive). None = copy all.

        Returns:
            A new SessionLog instance for the forked session.
        """
        if not self.path.exists():
            raise FileNotFoundError(f"Session log not found: {self.path}")

        entries = self._read_complete_entries(stop_at_uuid=at_uuid)
        # Validate before writing anything: a branch that has to be deleted again
        # would also leave rows behind in the cross-session search index.
        if at_uuid and not any(e.get("uuid") == at_uuid for e in entries):
            raise ValueError(f"No entry {at_uuid} in session {self.session_id}")

        new_log = SessionLog(
            new_session_id,
            base_dir=str(self.base_dir),
            work_dir=self._cwd,
            search_index=self._search_index if self._search_index_healthy else None,
        )
        for entry in entries:
            # Re-stamp session_id (CC convention on fork)
            entry["session_id"] = new_session_id
            new_log._append(entry)
            new_log._last_uuid = entry.get("uuid")
            new_log._index_user_row(entry)

            # Stop at the fork point
            if at_uuid and entry.get("uuid") == at_uuid:
                break

        # Recorded here rather than by the caller so provenance cannot drift
        # from the copy: /status reads it back to show what this branch came from.
        source_meta = self._read_meta(self.meta_path)
        fork_meta = {
            key: source_meta[key]
            for key in ("profile_name", "profile_source", "reasoning_effort_override", "source")
            if isinstance(source_meta.get(key), str) and source_meta[key].strip()
        }
        # A branch is the same conversation seen from a second window; the view
        # preferences travel with it, or the fork would silently start on the
        # defaults while its source still hides reasoning.
        if SessionLog._meta_cli(source_meta):
            fork_meta["cli"] = SessionLog._meta_cli(source_meta)
        fork_meta.update({
            "forked_from": self.session_id,
            "forked_at_uuid": at_uuid,
            "fork_point_uuid": at_uuid or new_log._last_uuid,
        })
        new_log._write_meta(fork_meta)

        logger.debug(f"Forked session {self.session_id} → {new_session_id}"
                    f"{f' at {at_uuid}' if at_uuid else ''}")
        return new_log

    # ------------------------------------------------------------------
    # List user messages (for query-granularity resume picker)
    # ------------------------------------------------------------------

    def list_user_messages(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List user messages from the session log (most recent first).

        Used by /resume to show resumable query points.

        Returns:
            List of dicts with uuid, content (truncated), timestamp.
        """
        if not self.path.exists():
            return []

        user_msgs = []
        for entry in self._conversation_rows():
            if entry.get("type") != "user":
                continue
            view = classify_user(entry)
            # A fork point is a position in the transcript, so a report or peer
            # message counts; a steer joins the turn before it and bare window
            # chrome is nothing anyone said.
            if not view.opens_round:
                continue
            content = view.text
            user_msgs.append({
                "uuid": entry.get("uuid", ""),
                "content": content[:100] + ("..." if len(content) > 100 else ""),
                "timestamp": entry.get("timestamp", ""),
            })

        # Most recent first, limited
        return list(reversed(user_msgs[-limit:]))

    def uuid_before(self, target_uuid: str) -> Optional[str]:
        """Return the uuid of the entry immediately preceding ``target_uuid``.

        ``fork``/``load`` truncate *inclusive* of the uuid they are given, so
        branching off "just before I asked this" needs the entry in front of the
        chosen message. Returns None when the target is the first entry (there
        is nothing to keep) or is not in this log.
        """
        if not self.path.exists():
            return None
        previous: Optional[str] = None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("uuid") == target_uuid:
                return previous
            previous = entry.get("uuid")
        return None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _full_analysis(self) -> Dict[str, Any]:
        """The full analysis (bodies included) of the file as it is now.

        Shared between callers and across requests: **read it, never modify
        it.** Concurrent callers wait for one scan instead of each running
        their own.
        """
        from agentica.session.trace import analyze_entries, analyze_entries_incremental

        try:
            stat = self.path.stat()
        except OSError:
            return analyze_entries(self.iter_raw_entries())
        path_str = str(self.path)
        with _analysis_cache_lock:
            cached = _analysis_cache.get(path_str)
            if cached is not None and cached["mtime_ns"] == stat.st_mtime_ns and cached["size_bytes"] == stat.st_size:
                _analysis_cache.move_to_end(path_str)
                return cached["analysis"]
            entries = self._load_raw_entries_incremental()
            if (
                cached is not None
                and stat.st_size >= cached["size_bytes"]
                and len(entries) >= cached["entry_count"]
            ):
                analysis = analyze_entries_incremental(
                    entries, cached["analysis"], cached["entry_count"],
                )
            else:
                analysis = analyze_entries(entries)
            if stat.st_size <= _ANALYSIS_CACHE_MAX_BYTES:
                _analysis_cache[path_str] = {
                    "mtime_ns": stat.st_mtime_ns,
                    "size_bytes": stat.st_size,
                    "entry_count": len(entries),
                    "analysis": analysis,
                }
                _analysis_cache.move_to_end(path_str)
                while len(_analysis_cache) > 1 and (
                    len(_analysis_cache) > _ANALYSIS_CACHE_MAX_ENTRIES
                    or sum(int(v["size_bytes"]) for v in _analysis_cache.values()) > _ANALYSIS_CACHE_MAX_BYTES
                ):
                    _analysis_cache.popitem(last=False)
            return analysis

    def trace_call_body(self, index: int) -> Optional[Dict[str, Any]]:
        """Body of the call at log line ``index`` (arguments, result, thinking, reply), or None."""
        from agentica.session.trace import call_body_in

        return call_body_in(self._full_analysis(), index)

    def trace_search(self, query: str, limit: int = 500) -> List[int]:
        """Log-line indices of the calls whose text contains ``query``."""
        from agentica.session.trace import search_calls_in

        return search_calls_in(self._full_analysis(), query, limit)

    def analyze(
        self,
        *,
        lite: bool = False,
        calls: bool = True,
        recent_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Read-time Trace analysis over this JSONL (same payload as Web ``/traces``).

        Does not write. Empty or missing files still return a valid analysis
        dict with ``hasTimeline=False``. ``lite`` leaves the bodies out (see
        :func:`agentica.session.trace.analyze_entries`) and is served from the
        shared scan of the file; ``calls=False`` (with ``lite``) also leaves out
        each round's call list, for a reader that only needs the round totals.
        """
        from agentica.session.trace import analyze_entries, lite_view

        if lite:
            analysis = lite_view(self._full_analysis(), calls=calls)
        else:
            analysis = analyze_entries(self._load_raw_entries_incremental())
        all_rounds = analysis.get("rounds") or []
        total_rounds = len(all_rounds)
        if recent_rounds is not None and recent_rounds > 0 and total_rounds > recent_rounds:
            analysis["rounds"] = all_rounds[-recent_rounds:]
            analysis["totalRounds"] = total_rounds
            analysis["truncatedRounds"] = total_rounds - recent_rounds
        else:
            analysis["totalRounds"] = total_rounds
            analysis["truncatedRounds"] = 0
        analysis["session_id"] = self.session_id
        analysis["meta"]["cwd"] = self._cwd
        analysis["meta"]["gitBranch"] = self._git_branch
        size = 0
        modified = ""
        if self.path.exists():
            stat = self.path.stat()
            size = stat.st_size
            modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        analysis["file"] = {
            "path": str(self.path),
            "sizeBytes": size,
            "modifiedAt": modified,
            "name": self.get_name() or "",
        }
        return analysis

    def format_trace(self, *, round_n: Optional[int] = None) -> str:
        """Plain-text Trace report (overview, or 1-based ``round_n`` detail)."""
        from agentica.session.trace import format_trace_text

        return format_trace_text(self.analyze(), round_n=round_n)

    def export(self, dest: Union[str, Path], *, kind: str = "jsonl") -> Path:
        """Write this session's trace to ``dest``.

        ``kind="jsonl"`` copies the file (full transcript + events).
        ``kind="analysis"`` writes the Web-identical analysis JSON.
        """
        dest_path = Path(dest)
        if dest_path.exists() and dest_path.is_dir():
            suffix = ".jsonl" if kind == "jsonl" else ".trace.json"
            dest_path = dest_path / f"{self.session_id}{suffix}"
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "jsonl":
            if not self.path.exists():
                raise FileNotFoundError(f"session log not found: {self.path}")
            shutil.copy2(self.path, dest_path)
            return dest_path
        if kind == "analysis":
            dest_path.write_text(
                json.dumps(self.analyze(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return dest_path
        raise ValueError("kind must be 'jsonl' or 'analysis'")

    def exists(self) -> bool:
        """Check if the session log file exists."""
        return self.path.exists()

    @property
    def search_index_healthy(self) -> bool:
        """Whether dual-write search indexing is still healthy."""
        return self._search_index_healthy

    @property
    def search_index(self) -> Optional[Any]:
        """Cross-session :class:`SessionIndex` this log writes to, if any."""
        return self._search_index if self._search_index_healthy else None

    @property
    def cwd(self) -> str:
        """Project directory stamped on this session's rows."""
        return self._cwd

    def entry_count(self) -> int:
        """Count total entries in the log."""
        if not self.path.exists():
            return 0
        return sum(1 for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip())

    def _append(self, entry: Dict) -> bool:
        """Append a single JSON entry as a new line (atomic write).

        Disk errors are logged but not propagated — session logging is non-critical.
        """
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return True
        except OSError as e:
            logger.warning(f"SessionLog write failed ({self.path}): {e}")
            return False

    def _index_user_row(self, entry: Dict[str, Any]) -> None:
        """Best-effort dual-write of a human ``user`` row to the cross-session index.

        JSONL remains the canonical session store; the index only accelerates
        cross-session lookup and can be rebuilt by ``SessionIndex.backfill``.
        On failure the index is marked unhealthy and dual-write stops for this
        log instance, so a broken index cannot slow every turn.
        """
        if self._search_index is None or not self._search_index_healthy or entry.get("type") != "user":
            return
        try:
            self._search_index.index_user_turn(entry)
        except Exception as e:
            self._search_index_healthy = False
            logger.warning(f"Session index write disabled for session {self.session_id} after failure: {e}")
