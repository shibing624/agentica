# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Cron job storage and management.

Jobs are stored in JSON file at ~/.agentica/cron/jobs.json.
Execution output is saved to ~/.agentica/cron/output/{job_id}/{timestamp}.md.
"""
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from agentica.agent.permissions import migrate_permission_mode
from agentica.middleware.permission import validate_permission_mode
from agentica.config import AGENTICA_CRON_DIR
from agentica.ticket import new_ticket_id
from agentica.cron.types import (
    Schedule,
    AtSchedule,
    EverySchedule,
    CronSchedule,
    DailyTaskSpec,
    JobStatus,
    RunStatus,
    TaskRun,
    schedule_from_dict,
    validate_deliver,
    validate_job_model,
    validate_target,
)

logger = logging.getLogger(__name__)

# ============== Paths ==============

CRON_DIR = Path(AGENTICA_CRON_DIR)
JOBS_FILE = CRON_DIR / "jobs.json"
RUNS_FILE = CRON_DIR / "runs.jsonl"
OUTPUT_DIR = CRON_DIR / "output"


def _ensure_dirs():
    """Create cron directories if they don't exist."""
    CRON_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============== CronJob Model ==============

@dataclass
class CronJob:
    """A scheduled cron job.

    ``permission_mode`` and ``work_dir`` are the job's mandate: the tier and
    directory of the session that created it, captured at creation and used
    on every tick. A job does not follow the tier the host process happens to
    be in when it fires. Empty means the job predates the mandate (or was
    created without a session, e.g. over HTTP) and runs on the runner's
    default.

    ``paused_reason`` says why the job stopped without a person pausing it:
    the scheduler found its mandate unusable (work_dir gone), or the job
    paused itself because it could not proceed unattended. Resuming clears it.

    ``target`` / ``session_id`` say which conversation a run lands in (see
    ``JOB_TARGETS``). For ``new_once`` the session id is filled in by the
    first run; for ``new`` it is the latest run's conversation.
    """
    id: str
    name: str
    prompt: str
    schedule: Schedule
    user_id: str = "default"
    status: JobStatus = JobStatus.ACTIVE
    timezone: str = "Asia/Shanghai"
    deliver: str = "local"
    created_at_ms: int = 0
    next_run_at_ms: int = 0
    last_run_at_ms: int = 0
    last_status: str = ""
    run_count: int = 0
    enabled: bool = True
    workspace: str | None = None
    permission_mode: str = ""
    work_dir: str | None = None
    paused_reason: str = ""
    timeout_seconds: float = 0.0
    max_retries: int = 0
    retry_count: int = 0
    retry_delay_ms: int = 60000
    target: str = "new_once"
    session_id: str = ""
    profile: str = ""
    model_role: str = ""
    # Dispatch identity for this automation (``agentica.ticket``), minted by
    # ``create_job`` and inherited by every run. One job is one objective; the
    # runs are its occurrences, and a session a run creates records the same
    # value so the automation and its conversations are one lookup apart.
    # A job constructed directly (tests, scripts importing ``CronJob``) stays
    # empty = unmanaged; only the real creation path mints one, and nothing
    # back-fills a made-up id.
    ticket_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "prompt": self.prompt,
            "schedule": self.schedule.to_dict(),
            "user_id": self.user_id,
            "status": self.status.value,
            "timezone": self.timezone,
            "deliver": self.deliver,
            "created_at_ms": self.created_at_ms,
            "next_run_at_ms": self.next_run_at_ms,
            "last_run_at_ms": self.last_run_at_ms,
            "last_status": self.last_status,
            "run_count": self.run_count,
            "enabled": self.enabled,
            "workspace": self.workspace,
            "permission_mode": self.permission_mode,
            "work_dir": self.work_dir,
            "paused_reason": self.paused_reason,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "retry_count": self.retry_count,
            "retry_delay_ms": self.retry_delay_ms,
            "target": self.target,
            "session_id": self.session_id,
            "profile": self.profile,
            "model_role": self.model_role,
            "ticket_id": self.ticket_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CronJob":
        schedule = schedule_from_dict(data.get("schedule", {"kind": "at"}))
        status_str = data.get("status", "active")
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            prompt=data.get("prompt", ""),
            schedule=schedule,
            user_id=data.get("user_id", "default"),
            status=JobStatus(status_str),
            timezone=data.get("timezone", "Asia/Shanghai"),
            deliver=data.get("deliver", "local"),
            created_at_ms=data.get("created_at_ms", 0),
            next_run_at_ms=data.get("next_run_at_ms", 0),
            last_run_at_ms=data.get("last_run_at_ms", 0),
            last_status=data.get("last_status", ""),
            run_count=data.get("run_count", 0),
            enabled=data.get("enabled", True),
            workspace=data.get("workspace"),
            # A job saved before the rename carries ``ask``; passed on as-is,
            # every scheduled run would fail on it.
            permission_mode=migrate_permission_mode(data.get("permission_mode", "")),
            work_dir=data.get("work_dir"),
            paused_reason=data.get("paused_reason", ""),
            timeout_seconds=data.get("timeout_seconds", 0.0),
            max_retries=data.get("max_retries", 0),
            retry_count=data.get("retry_count", 0),
            retry_delay_ms=data.get("retry_delay_ms", 60000),
            target=data.get("target", "new_once"),
            session_id=data.get("session_id", ""),
            profile=data.get("profile", ""),
            model_role=data.get("model_role", ""),
            # Jobs written before tickets existed stay empty = unmanaged; they
            # are not back-filled with a made-up id.
            ticket_id=str(data.get("ticket_id") or ""),
        )

    def delivery_session_id(self) -> str:
        """The conversation the next run reuses, or "" for a fresh one."""
        return "" if self.target == "new" else self.session_id


# ============== Schedule Calculation ==============

def now_ms() -> int:
    """Get current timestamp in milliseconds."""
    return int(time.time() * 1000)


def compute_next_run_at_ms(
    schedule: Schedule,
    current_ms: int | None = None,
    last_run_at_ms: int | None = None,
) -> int | None:
    """Compute the next run time in milliseconds."""
    if current_ms is None:
        current_ms = now_ms()

    if isinstance(schedule, AtSchedule):
        if schedule.at_ms > current_ms:
            return schedule.at_ms
        return None

    if isinstance(schedule, EverySchedule):
        if schedule.interval_ms <= 0:
            return None
        if last_run_at_ms is None:
            return current_ms + schedule.interval_ms
        next_run = last_run_at_ms + schedule.interval_ms
        while next_run <= current_ms:
            next_run += schedule.interval_ms
        return next_run

    if isinstance(schedule, CronSchedule):
        return _compute_cron_next(schedule, current_ms)

    return None


def _compute_cron_next(schedule: CronSchedule, current_ms: int) -> int | None:
    """Compute next run for cron schedule using croniter with fallback."""
    try:
        from croniter import croniter
    except ImportError:
        return _compute_cron_fallback(schedule, current_ms)

    try:
        tz = ZoneInfo(schedule.timezone)
        current_dt = datetime.fromtimestamp(current_ms / 1000, tz=tz)
        parts = schedule.expression.split()
        if len(parts) == 6:
            cron = croniter(schedule.expression, current_dt, second_at_beginning=True)
        else:
            cron = croniter(schedule.expression, current_dt)
        next_dt = cron.get_next(datetime)
        return int(next_dt.timestamp() * 1000)
    except Exception:
        return _compute_cron_fallback(schedule, current_ms)


def _compute_cron_fallback(schedule: CronSchedule, current_ms: int) -> int | None:
    """Fallback cron calculation for simple patterns when croniter is unavailable."""
    parts = schedule.expression.split()
    if len(parts) == 5:
        minute, hour, day, month, weekday = parts
    elif len(parts) == 6:
        _second, minute, hour, day, month, weekday = parts  # noqa: F841
    else:
        return None

    try:
        tz = ZoneInfo(schedule.timezone)
        current_dt = datetime.fromtimestamp(current_ms / 1000, tz=tz)

        # Handle simple daily patterns: "M H * * *"
        if day == "*" and month == "*" and weekday == "*":
            if minute.isdigit() and hour.isdigit():
                target_minute = int(minute)
                target_hour = int(hour)
                next_dt = current_dt.replace(
                    hour=target_hour, minute=target_minute, second=0, microsecond=0,
                )
                if next_dt <= current_dt:
                    next_dt += timedelta(days=1)
                return int(next_dt.timestamp() * 1000)

        # Handle interval patterns: "*/N * * * *"
        if minute.startswith("*/") and hour == "*" and day == "*":
            interval_minutes = int(minute[2:])
            current_minute = current_dt.minute
            next_minute = ((current_minute // interval_minutes) + 1) * interval_minutes
            next_dt = current_dt.replace(second=0, microsecond=0)
            next_dt += timedelta(minutes=next_minute - current_minute)
            return int(next_dt.timestamp() * 1000)

    except Exception:
        pass

    return None


def validate_cron_expression(expression: str) -> bool:
    """Validate a cron expression."""
    parts = expression.split()
    if len(parts) not in (5, 6):
        return False

    try:
        from croniter import croniter
        if len(parts) == 6:
            croniter(expression, second_at_beginning=True)
        else:
            croniter(expression)
        return True
    except ImportError:
        pass
    except Exception:
        return False

    # Basic validation without croniter
    for part in parts:
        if part == "*":
            continue
        if part.startswith("*/"):
            try:
                int(part[2:])
                continue
            except ValueError:
                return False
        if "-" in part or "," in part:
            continue
        try:
            int(part)
        except ValueError:
            return False
    return True


def schedule_to_expr(schedule: Schedule) -> str:
    """Render a schedule back into the string form ``parse_schedule`` accepts.

    ``schedule_to_human`` is one-way ("Daily at 09:00" parses back as nothing),
    so an editor pre-filled from it would either fail or silently reschedule the
    job. This is the round-trip form.
    """
    if isinstance(schedule, CronSchedule):
        return schedule.expression
    if isinstance(schedule, EverySchedule):
        return f"every {schedule.interval_ms // 1000}s"
    if isinstance(schedule, AtSchedule):
        if schedule.at_ms > 0:
            return datetime.fromtimestamp(schedule.at_ms / 1000).isoformat(timespec="seconds")
        return ""
    return ""


def schedule_to_human(schedule: Schedule) -> str:
    """Convert schedule to human-readable description."""
    if isinstance(schedule, AtSchedule):
        if schedule.at_ms > 0:
            dt = datetime.fromtimestamp(schedule.at_ms / 1000)
            return f"Run once at {dt.strftime('%Y-%m-%d %H:%M:%S')}"
        return "No time set"

    if isinstance(schedule, EverySchedule):
        seconds = schedule.interval_ms // 1000
        if seconds < 60:
            return f"Every {seconds} seconds"
        if seconds < 3600:
            return f"Every {seconds // 60} minutes"
        if seconds < 86400:
            return f"Every {seconds // 3600} hours"
        return f"Every {seconds // 86400} days"

    if isinstance(schedule, CronSchedule):
        return _cron_to_human(schedule.expression)

    return "Unknown schedule"


def _cron_to_human(expression: str) -> str:
    """Convert cron expression to human-readable description."""
    parts = expression.split()
    if len(parts) not in (5, 6):
        return f"Cron: {expression}"

    if len(parts) == 6:
        second, minute, hour, day, month, weekday = parts
    else:
        second = "0"
        minute, hour, day, month, weekday = parts

    # Minute-level interval: "*/N * * * *"
    if minute.startswith("*/") and hour == "*" and day == "*" and month == "*" and weekday == "*":
        return f"Every {minute[2:]} minutes"

    # Hour-level interval
    if hour.startswith("*/") and minute == "0" and day == "*" and month == "*" and weekday == "*":
        return f"Every {hour[2:]} hours"

    # Common patterns
    if day == "*" and month == "*":
        time_str = ""
        if minute.isdigit() and hour.isdigit():
            time_str = f"{hour}:{minute.zfill(2)}"

        if weekday == "*":
            return f"Daily at {time_str}" if time_str else f"Cron: {expression}"
        weekday_names = {
            "0": "Sun", "1": "Mon", "2": "Tue", "3": "Wed",
            "4": "Thu", "5": "Fri", "6": "Sat", "7": "Sun",
            "1-5": "weekdays", "0,6": "weekends",
        }
        wd = weekday_names.get(weekday, f"day {weekday}")
        return f"Every {wd} at {time_str}" if time_str else f"Cron: {expression}"

    return f"Cron: {expression}"


# ============== Schedule Parsing ==============

_INTERVAL_PATTERN = re.compile(
    r"^(?:every\s+)?(\d+)\s*"
    r"(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)$",
    re.IGNORECASE,
)


def parse_schedule(schedule_str: str) -> Schedule:
    """Parse a schedule string into a Schedule object.

    Supports:
    - Cron expression: "30 7 * * *"
    - Natural language interval: "30m", "every 2h", "5s"
    - ISO datetime (one-shot): "2024-01-15T09:30:00"
    """
    schedule_str = schedule_str.strip()

    # Try cron expression (5 or 6 parts, starts with a digit or *)
    parts = schedule_str.split()
    if len(parts) in (5, 6) and all(_is_cron_field(p) for p in parts):
        return CronSchedule(expression=schedule_str)

    # Try natural language interval
    m = _INTERVAL_PATTERN.match(schedule_str)
    if m:
        value = int(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("s"):
            seconds = value
        elif unit.startswith("m"):
            seconds = value * 60
        elif unit.startswith("h"):
            seconds = value * 3600
        elif unit.startswith("d"):
            seconds = value * 86400
        else:
            seconds = value * 60
        return EverySchedule.from_seconds(seconds)

    # Try ISO datetime (one-shot)
    try:
        dt = datetime.fromisoformat(schedule_str.replace("Z", "+00:00"))
        return AtSchedule.from_datetime(dt)
    except ValueError:
        pass

    raise ValueError(
        f"Cannot parse schedule: {schedule_str!r}. "
        "Use cron expression (e.g. '30 7 * * *'), "
        "interval (e.g. '30m', 'every 2h'), "
        "or ISO datetime (e.g. '2024-01-15T09:30:00')."
    )


def _is_cron_field(s: str) -> bool:
    """Check if a string looks like a cron field."""
    if s == "*":
        return True
    if s.startswith("*/"):
        return s[2:].isdigit()
    if "," in s:
        return all(p.strip().replace("-", "").isdigit() for p in s.split(","))
    if "-" in s:
        parts = s.split("-")
        return len(parts) == 2 and all(p.isdigit() for p in parts)
    return s.isdigit()


# ============== File Storage ==============

def _load_jobs() -> list[dict[str, Any]]:
    """Load jobs from JSON file."""
    if not JOBS_FILE.exists():
        return []
    try:
        data = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to load jobs file: {e}")
        return []


def _save_jobs(jobs: list[dict[str, Any]]) -> None:
    """Save jobs to JSON file with atomic write."""
    _ensure_dirs()
    tmp_path = JOBS_FILE.with_suffix(".tmp")
    try:
        tmp_path.write_text(
            json.dumps(jobs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(JOBS_FILE)
    except OSError as e:
        logger.error(f"Failed to save jobs file: {e}")
        if tmp_path.exists():
            tmp_path.unlink()
        raise


# ============== CRUD Operations ==============

def create_job(
    prompt: str,
    schedule: str,
    name: str | None = None,
    user_id: str = "default",
    deliver: str = "local",
    timezone: str = "Asia/Shanghai",
    workspace: str | None = None,
    permission_mode: str = "",
    work_dir: str | None = None,
    timeout_seconds: float = 0.0,
    max_retries: int = 0,
    retry_delay_ms: int = 60000,
    target: str = "new_once",
    session_id: str | None = None,
    profile: str = "",
    model_role: str = "",
) -> CronJob:
    """Create a new cron job and persist it.

    Args:
        prompt: The prompt to run when the job fires.
        schedule: Parseable schedule string (cron, interval, or ISO datetime).
        name: Human-friendly name (auto-generated if omitted).
        user_id: Owner user ID.
        deliver: Delivery target. Only "local" (run history + output files) is
            supported; anything else raises ValueError instead of being stored
            and silently never delivered.
        timezone: Timezone for cron expressions.
        workspace: Optional workspace path for product surfaces.
        permission_mode: Tier every run of this job uses ("read-only" / "auto" /
            "allow-all"). Empty: the runner's default.
        work_dir: Directory every run of this job works in. Empty: the
            runner's default.
        timeout_seconds: Per-run timeout. 0 disables timeout.
        max_retries: Number of immediate retries before waiting for the next schedule.
        retry_delay_ms: Delay before a retry run.
        target: Which conversation each run lands in ("session" / "new_once" /
            "new", see ``JOB_TARGETS``).
        session_id: The conversation for ``target='session'``.

    Returns:
        The created CronJob.
    """
    validate_deliver(deliver)
    validate_target(target, session_id)
    job_profile, job_model_role = validate_job_model(profile, model_role)
    if permission_mode:
        validate_permission_mode(permission_mode)
    parsed = parse_schedule(schedule)

    if isinstance(parsed, CronSchedule) and timezone != "Asia/Shanghai":
        parsed = CronSchedule(
            expression=parsed.expression,
            timezone=timezone,
        )

    current = now_ms()
    job_id = uuid.uuid4().hex[:12]
    next_run = compute_next_run_at_ms(parsed, current)

    job = CronJob(
        id=job_id,
        name=name or prompt[:50],
        prompt=prompt,
        schedule=parsed,
        user_id=user_id,
        status=JobStatus.ACTIVE,
        timezone=timezone,
        deliver=deliver,
        created_at_ms=current,
        next_run_at_ms=next_run or 0,
        workspace=workspace,
        permission_mode=permission_mode,
        work_dir=work_dir,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_delay_ms=retry_delay_ms,
        target=target,
        session_id=(session_id or "") if target == "session" else "",
        profile=job_profile,
        model_role=job_model_role,
        ticket_id=new_ticket_id(),
    )

    jobs = _load_jobs()
    jobs.append(job.to_dict())
    _save_jobs(jobs)
    logger.info(f"Created cron job {job_id}: {job.name}")
    return job


def create_daily_task(spec: DailyTaskSpec) -> CronJob:
    """Create a cron-backed job from a product-layer daily task spec."""
    schedule = spec.schedule.to_dict()
    if isinstance(spec.schedule, CronSchedule):
        schedule_str = spec.schedule.expression
        timezone = spec.schedule.timezone
    elif isinstance(spec.schedule, EverySchedule):
        schedule_str = f"{spec.schedule.interval_ms // 1000}s"
        timezone = spec.timezone
    elif isinstance(spec.schedule, AtSchedule):
        dt = datetime.fromtimestamp(spec.schedule.at_ms / 1000)
        schedule_str = dt.isoformat()
        timezone = spec.timezone
    else:
        raise ValueError(f"Unsupported schedule: {schedule}")

    return create_job(
        prompt=spec.prompt,
        schedule=schedule_str,
        name=spec.name,
        user_id=spec.user_id,
        deliver=spec.deliver,
        timezone=timezone,
        workspace=spec.workspace,
        permission_mode=spec.permission_mode,
        work_dir=spec.work_dir,
        timeout_seconds=spec.timeout_seconds,
        max_retries=spec.max_retries,
        retry_delay_ms=spec.retry_delay_ms,
    )


def get_job(job_id: str) -> CronJob | None:
    """Get a job by ID."""
    for data in _load_jobs():
        if data.get("id") == job_id:
            return CronJob.from_dict(data)
    return None


def list_jobs(
    user_id: str | None = None,
    include_disabled: bool = False,
    limit: int = 100,
) -> list[CronJob]:
    """List jobs, optionally filtered by user and status."""
    jobs = []
    for data in _load_jobs():
        if user_id and data.get("user_id") != user_id:
            continue
        if not include_disabled and not data.get("enabled", True):
            continue
        jobs.append(CronJob.from_dict(data))
        if len(jobs) >= limit:
            break
    return jobs


def update_job(job_id: str, updates: dict[str, Any]) -> CronJob | None:
    """Update a job's fields."""
    jobs = _load_jobs()
    for i, data in enumerate(jobs):
        if data.get("id") == job_id:
            # Apply updates (skip schedule — handled separately)
            for key, value in updates.items():
                if key == "schedule" and isinstance(value, (AtSchedule, EverySchedule, CronSchedule)):
                    data["schedule"] = value.to_dict()
                else:
                    data[key] = value
            jobs[i] = data
            _save_jobs(jobs)
            return CronJob.from_dict(data)
    return None


def remove_job(job_id: str) -> bool:
    """Remove a job by ID."""
    jobs = _load_jobs()
    original_len = len(jobs)
    jobs = [j for j in jobs if j.get("id") != job_id]
    if len(jobs) < original_len:
        _save_jobs(jobs)
        logger.info(f"Removed cron job {job_id}")
        return True
    return False


def pause_job(job_id: str, reason: str = "") -> CronJob | None:
    """Pause a job.

    ``reason`` is set when nobody asked for the pause (the scheduler blocked
    the job, or the job paused itself); it is what the CLI shows as needing
    attention. A person pausing a job passes none.
    """
    return update_job(job_id, {
        "status": JobStatus.PAUSED.value,
        "enabled": False,
        "paused_reason": reason,
    })


def resume_job(job_id: str) -> CronJob | None:
    """Resume a paused job."""
    job = get_job(job_id)
    if not job:
        return None
    next_run = compute_next_run_at_ms(job.schedule)
    return update_job(job_id, {
        "status": JobStatus.ACTIVE.value,
        "enabled": True,
        "next_run_at_ms": next_run or 0,
        "paused_reason": "",
    })


# ============== Execution Helpers ==============

def get_due_jobs(current_ms: int | None = None) -> list[CronJob]:
    """Get all jobs that are due to run."""
    if current_ms is None:
        current_ms = now_ms()

    due = []
    for data in _load_jobs():
        if not data.get("enabled", True):
            continue
        if data.get("status") != JobStatus.ACTIVE.value:
            continue
        next_run = data.get("next_run_at_ms", 0)
        if 0 < next_run <= current_ms:
            due.append(CronJob.from_dict(data))
    return due


def mark_job_run(
    job_id: str,
    status: RunStatus,
    result: str = "",
    error: str = "",
    error_type: str = "",
    started_at_ms: int | None = None,
    ended_at_ms: int | None = None,
    attempt: int | None = None,
    usage: dict[str, Any] | None = None,
    session_id: str = "",
) -> CronJob | None:
    """Mark a job as having been run, update next_run_at.

    ``usage`` is the run's token usage (``TaskRun.usage`` keys), when known.
    ``session_id`` is the conversation the run was delivered to; a
    ``new_once`` job keeps it for every later run.
    """
    current = ended_at_ms or now_ms()
    job = get_job(job_id)
    if not job:
        return None

    # Compute next run
    next_run = compute_next_run_at_ms(job.schedule, current, current)
    # A paused job (by the scheduler or by its own run) waits for a person,
    # not for the retry delay.
    should_retry = (
        status != RunStatus.OK
        and job.status != JobStatus.PAUSED
        and job.retry_count < job.max_retries
    )
    retry_count = job.retry_count + 1 if should_retry else 0
    if should_retry:
        next_run = current + max(0, job.retry_delay_ms)

    updates: dict[str, Any] = {
        "last_run_at_ms": current,
        "last_status": status.value,
        "run_count": job.run_count + 1,
        "next_run_at_ms": next_run or 0,
        "retry_count": retry_count,
    }
    if session_id and job.target != "session":
        updates["session_id"] = session_id

    # One-shot jobs: mark completed — unless the run paused its own job, which
    # must stay paused (with its reason) rather than look finished.
    if (
        not should_retry
        and job.status != JobStatus.PAUSED
        and (isinstance(job.schedule, AtSchedule) or next_run is None)
    ):
        updates["status"] = JobStatus.COMPLETED.value
        updates["enabled"] = False

    # Save output
    _save_output(job_id, current, result or error)
    _append_task_run(
        TaskRun(
            run_id=uuid.uuid4().hex,
            task_id=job_id,
            status=status,
            started_at_ms=started_at_ms or current,
            ended_at_ms=current,
            attempt=attempt or job.retry_count + 1,
            result=result,
            error=error,
            error_type=error_type,
            usage=usage,
            session_id=session_id,
        )
    )

    return update_job(job_id, updates)


def list_task_runs(job_id: str | None = None, limit: int = 100) -> list[TaskRun]:
    """List structured run records, newest first."""
    if not RUNS_FILE.exists():
        return []

    runs: list[TaskRun] = []
    try:
        lines = RUNS_FILE.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        logger.warning(f"Failed to read task runs file: {e}")
        return []

    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed task run record")
            continue
        if job_id and data.get("task_id") != job_id:
            continue
        runs.append(TaskRun.from_dict(data))
        if len(runs) >= limit:
            break
    return runs


def _append_task_run(run: TaskRun) -> None:
    """Append one structured run record to JSONL history."""
    _ensure_dirs()
    try:
        with RUNS_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(run.to_dict(), ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning(f"Failed to save task run {run.run_id}: {e}")


def _save_output(job_id: str, timestamp_ms: int, content: str) -> None:
    """Save job execution output to file."""
    if not content:
        return
    try:
        output_dir = OUTPUT_DIR / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        dt = datetime.fromtimestamp(timestamp_ms / 1000)
        filename = dt.strftime("%Y%m%d_%H%M%S") + ".md"
        (output_dir / filename).write_text(content, encoding="utf-8")
    except OSError as e:
        logger.warning(f"Failed to save output for job {job_id}: {e}")
