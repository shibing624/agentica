"""Identity and retained context of a child across individual executions."""
from __future__ import annotations

import asyncio
import os
import threading
import time
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional

from agentica.compression.tool_result_storage import safe_user_segment
from agentica.security.redact import redact_sensitive_text

if TYPE_CHECKING:
    from agentica.agent import Agent
    from agentica.agent.base import SteerItem
    from agentica.memory.working import WorkingMemory
    from agentica.model.base import Model
    from agentica.subagents.runtime import SubagentConfig, SubagentRun
    from agentica.session.log import SessionLog


@dataclass(frozen=True)
class Owner:
    user: str
    project: str
    parent: str
    base: str


@dataclass
class ParentQueue:
    """Pin the limit while any execution for this owner remains outstanding."""

    limit: int
    slots: dict[str, Future] = field(default_factory=dict)

    def add(self, run_id: str, slot: Future) -> None:
        self.slots[run_id] = slot
        if len(self.slots) <= self.limit:
            slot.set_result(True)

    def release(self, run_id: str) -> None:
        del self.slots[run_id]
        for slot in list(self.slots.values())[:self.limit]:
            if not slot.done():
                slot.set_result(True)


@dataclass
class SubagentSession:
    agent_id: str
    owner: Owner
    subagent_type: str
    model_id: str
    profile: Optional[str]
    model_tier: str
    timeout: int
    max_turns: int
    child_session_id: str
    transcript_path: str = ""
    state: str = "idle"
    latest_run_id: str = ""
    pending: list[SteerItem] = field(default_factory=list)
    active: Optional[Execution] = None
    memory: Optional["WorkingMemory"] = None
    prelude: dict[str, Any] = field(default_factory=dict)
    model_override: Optional[Model] = None
    requires_override: bool = False
    accessed: float = 0.0
    admission: threading.Lock = field(default_factory=threading.Lock)

    def run_metadata(self, run: SubagentRun) -> dict[str, Any]:
        """Resolved settings shared by live events, receipts and history."""
        fields = dict(model_tier=self.model_tier, timeout=self.timeout, max_turns=self.max_turns)
        if self.profile and not self.requires_override:
            fields["profile"] = self.profile
        if run.unavailable_tools:
            fields["unavailable_tools"] = run.unavailable_tools
        return fields

    def save_memory(self, child: Agent) -> None:
        self.memory = child.working_memory
        self.prelude = dict(
            system_prompt=child._pinned_system_prompt,
            runtime_state=child._pinned_runtime_state,
            tool_order=child._pinned_tool_order,
            policies=child._pinned_tool_policies,
            digest=child._agents_md_known_digest,
        )

    def restore_memory(self, child: Agent) -> None:
        if self.prelude:
            child._pinned_system_prompt = self.prelude["system_prompt"]
            child._pinned_runtime_state = self.prelude["runtime_state"]
            child._pinned_tool_order = self.prelude["tool_order"]
            child._pinned_tool_policies = self.prelude["policies"]
            child._agents_md_known_digest = self.prelude["digest"]

    def begin(self, log: SessionLog, run: SubagentRun, inputs: list[SteerItem]) -> None:
        log._write_meta(dict(
            source="subagent", parent_session_id=self.owner.parent, owner_user_id=self.owner.user,
            project=self.owner.project, agent_id=self.agent_id, subagent_type=self.subagent_type,
            model_id=self.model_id, profile=self.profile, model_tier=self.model_tier,
            timeout=self.timeout, max_turns=self.max_turns, requires_override=self.requires_override,
            parent_run_id=run.parent_run_id, subagent_run_id=run.run_id,
            # Cleared by ``SubagentRun.finish_log``. Lets another process ask
            # "is this parent still waiting on a child?" without reading the
            # transcript (see ``inflight_child_runs``).
            inflight_run_id=run.run_id,
        ))
        input_source = "user" if (inputs and all(item.source == "user" for item in inputs)) else "parent"
        log.append_event(
            "subagent.start", agent_id=self.agent_id, run_id=run.run_id,
            parent_run_id=run.parent_run_id, started_at=run.started_at.isoformat(),
            task=run.task_label, task_input=redact_sensitive_text(run.task_description[:4000]),
            message_ids=[item.message_id for item in inputs],
            continued_from=run.continued_from,
            source=input_source,
        )

    @classmethod
    def load(cls, owner: Owner, agent_id: str, path: Path) -> Optional[SubagentSession]:
        from agentica.session.log import SessionLog

        if (path.parent.is_symlink() or path.is_symlink() or path.with_suffix(".meta.json").is_symlink()
                or path.with_suffix(".lock").is_symlink()):
            return None
        meta = SessionLog._read_meta(path.with_suffix(".meta.json"))
        if not path.is_file() or any(meta.get(k) != v for k, v in dict(
            source="subagent", parent_session_id=owner.parent, owner_user_id=owner.user,
            project=owner.project, agent_id=agent_id,
        ).items()):
            return None
        return cls(
            agent_id, owner, meta["subagent_type"], meta["model_id"], meta["profile"],
            meta["model_tier"], meta["timeout"], meta["max_turns"], path.stem,
            str(path), latest_run_id=meta["subagent_run_id"], requires_override=meta["requires_override"],
        )

    def open_log(self) -> SessionLog:
        from agentica.session.log import SessionLog

        return SessionLog(self.child_session_id, base_dir=str(Path(self.transcript_path).parent),
                          work_dir=self.owner.project, user_id=self.owner.user)

    def read_run(self, run_id: str) -> Optional[SubagentRun]:
        """Read only lifecycle rows, even if the turn predates a compact boundary."""
        from agentica.subagents.runtime import SubagentRun

        log = self.open_log()
        run = None
        for row in log.iter_raw_entries():
            if row.get("type") != "event" or row.get("agent_id") != self.agent_id:
                continue
            if row.get("continued_from") == run_id and run:
                run.continued_by_run_id = row["run_id"]
            if row.get("run_id") != run_id:
                continue
            if row["name"] == "subagent.start":
                run = SubagentRun(
                    run_id, self.subagent_type, "", row["task"], row.get("task_input", row["task"]),
                    datetime.fromisoformat(row["started_at"]), status="running",
                    agent_id=self.agent_id, parent_run_id=row["parent_run_id"],
                    owner_user_id=self.owner.user, child_session_id=self.child_session_id,
                    transcript_path=self.transcript_path,
                )
            elif run and row["name"] == "subagent.end":
                run.status = row["status"]
                run.ended_at = datetime.fromisoformat(row["ended_at"])
                run.result = row.get("result")
                run.error = row.get("error")
                run.tool_calls_summary = row.get("tool_calls_summary")
                run.token_usage = row.get("token_usage")
                run.latest_report = row.get("latest_report", "")
                run.unavailable_tools = row.get("unavailable_tools", [])
                run.child_run_id = row.get("child_run_id", "")
        return run


@dataclass
class Execution:
    """Loop-bound resources are held only until this run is settled."""

    run: SubagentRun
    parent: Agent
    config: SubagentConfig
    model: Model
    tools: list
    depth: int
    background: bool
    prompt: str
    max_api_retry: int
    parent_loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.get_running_loop)
    enabled_skills: list[str] | None = None
    notify_parent: bool = True
    lease: ExitStack = field(default_factory=ExitStack)
    slot: Future = field(default_factory=Future)
    changed: Future = field(default_factory=Future)
    done: Future = field(default_factory=Future)
    worker: Optional[Future] = None
    child: Optional[Agent] = None
    stream: Optional[asyncio.Task] = None
    waiters: int = 0
    reports: list[str] = field(default_factory=list)
    seen_report_seq: int = 0
    progress: dict[str, Any] = field(default_factory=dict)


def owner_of(parent: "Agent") -> Owner:
    log = parent._session_log
    return Owner(
        user=safe_user_segment(parent.user_id),
        project=str(Path(parent.work_dir or ".").resolve()),
        parent=parent.session_id if log is not None else parent._subagent_owner_id,
        base=str(log.base_dir.resolve()) if log is not None else "",
    )


#: A child whose transcript has not been written for this long is treated as
#: abandoned (its process died before ``subagent.end``), not in flight.
INFLIGHT_MAX_IDLE_SECONDS = 1800.0

_META_SUFFIX = ".meta.json"


def child_meta_index(transcripts_dir: Path) -> Dict[str, List[Path]]:
    """Sidecars in one ``subagents`` directory, grouped by parent session id.

    A session list asks about every row, so the directory is walked once per
    call instead of once per row.
    """
    index: Dict[str, List[Path]] = {}
    if not transcripts_dir.is_dir():
        return index
    for meta_path in transcripts_dir.glob(f"*{_META_SUFFIX}"):
        stem = meta_path.name[:-len(_META_SUFFIX)]
        index.setdefault(stem.rsplit(".subagent.", 1)[0], []).append(meta_path)
    return index


def inflight_child_runs(
    transcripts_dir: Path, parent_session_id: str, *, now: Optional[float] = None,
    index: Optional[Dict[str, List[Path]]] = None,
) -> int:
    """Child subagent runs of one parent that started and have not ended.

    Cross-process and cheap: the child's sidecar names the run in flight
    (``SubagentSession.begin`` writes it, ``SubagentRun.finish_log`` clears
    it), so no transcript is read. A flag left behind by a dead process
    expires with the idle window instead of pinning the parent to "working"
    forever.
    """
    if not parent_session_id or not transcripts_dir.is_dir():
        return 0
    from agentica.session.log import SessionLog

    now_ts = time.time() if now is None else now
    count = 0
    if index is None:
        index = child_meta_index(transcripts_dir)
    for meta_path in index.get(parent_session_id, ()):
        meta = SessionLog._read_meta(meta_path)
        if (meta.get("source") != "subagent"
                or meta.get("parent_session_id") != parent_session_id
                or not meta.get("inflight_run_id")):
            continue
        transcript = Path(str(meta_path)[:-len(_META_SUFFIX)] + ".jsonl")
        try:
            if now_ts - transcript.stat().st_mtime > INFLIGHT_MAX_IDLE_SECONDS:
                continue
        except OSError:
            continue
        count += 1
    return count


@contextmanager
def writer_lock(transcript: Path) -> Iterator[None]:
    """Hold a nonblocking OS lease across replay, execution and final writes."""
    if transcript.parent.is_symlink() or transcript.with_suffix(".lock").is_symlink():
        raise BlockingIOError("Invalid subagent storage")
    transcript.parent.mkdir(parents=True, exist_ok=True)
    with transcript.with_suffix(".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise BlockingIOError("Subagent busy") from exc
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
