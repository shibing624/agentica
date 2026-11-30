# -*- coding: utf-8 -*-
"""
@description: Provider Quota Park policy for long-horizon autonomous runs.

Distinguishes transient rate limits (seconds, handled by in-process retry/backoff
and fallback chains) from long-window quota exhaustion (minutes to hours, where
sleeping in-process pins a worker or burns retries).

Strictly parses **explicit structured reset headers** (``Retry-After``,
``x-ratelimit-reset*``, ``anthropic-ratelimit-*-reset``) — never guesses reset
times from prose error messages.
"""
from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Optional, Tuple

import httpx

from agentica.utils.log import logger


_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)", re.IGNORECASE)
_DURATION_UNITS_SEC = {
    "ms": 0.001,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}

_RESET_HEADER_NAMES = (
    "retry-after",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
    "x-ratelimit-reset",
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-tokens-reset",
    "ratelimit-reset",
)

_RATE_LIMIT_ERROR_TYPES = frozenset({
    "rate_limit",
    "rate_limit_error",
    "requests",
    "tokens",
    "insufficient_quota",
})


@dataclass
class QuotaParkPolicy:
    """Configuration for parking long-horizon runs on explicit quota exhaustion.

    Attributes:
        enabled: Opt-in toggle (default False so normal retry semantics are unchanged).
        min_park_seconds: Minimum explicit reset duration to treat as a long-window
            quota exhaustion rather than a short retryable rate limit (default 300s).
        max_park_seconds: Maximum reset duration eligible for parking (default 24h).
            Longer resets fail immediately instead of parking indefinitely.
        resume_buffer_seconds: Safety margin added after the reported reset time
            before scheduling the wake-up job (default 30s).
        schedule_cron_resume: When True, ``GoalMixin.run_goal`` schedules a
            one-shot ``AtSchedule`` cron job to resume the parked session.
    """
    enabled: bool = False
    min_park_seconds: float = 300.0
    max_park_seconds: float = 86_400.0
    resume_buffer_seconds: float = 30.0
    schedule_cron_resume: bool = True


class ProviderQuotaParkError(RuntimeError):
    """Raised when all candidate models are exhausted and an explicit long-window
    quota reset time was reported by the provider.

    Callers (such as ``GoalMixin.run_goal`` or an external orchestrator) can
    catch this exception, pause the session, and schedule a resume after
    ``resume_at_ts``.
    """

    def __init__(
        self,
        *,
        model_id: str,
        retry_after_seconds: float,
        resume_at_ts: float,
        header_source: str,
        original_error: BaseException,
    ) -> None:
        self.model_id = model_id
        self.retry_after_seconds = float(retry_after_seconds)
        self.resume_at_ts = float(resume_at_ts)
        self.header_source = header_source
        self.original_error = original_error
        resume_iso = datetime.fromtimestamp(self.resume_at_ts, tz=timezone.utc).isoformat()
        super().__init__(
            f"Provider quota exhausted on {model_id} "
            f"(reset in {int(self.retry_after_seconds)}s via {header_source}; "
            f"resume at {resume_iso}): {original_error}"
        )

    @property
    def resume_at_iso(self) -> str:
        return datetime.fromtimestamp(self.resume_at_ts, tz=timezone.utc).isoformat()


def _response_of(exc: BaseException) -> Optional[httpx.Response]:
    openai = sys.modules.get("openai")
    anthropic = sys.modules.get("anthropic")
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response
    if openai is not None and isinstance(exc, openai.APIStatusError):
        return exc.response
    if anthropic is not None and isinstance(exc, anthropic.APIStatusError):
        return exc.response
    return None


def _is_quota_or_rate_limit_error(exc: BaseException) -> bool:
    resp = _response_of(exc)
    if resp is not None and resp.status_code == 429:
        return True
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    openai = sys.modules.get("openai")
    if openai is not None and isinstance(exc, openai.APIError):
        if exc.type in _RATE_LIMIT_ERROR_TYPES or exc.code in _RATE_LIMIT_ERROR_TYPES:
            return True
    anthropic = sys.modules.get("anthropic")
    if anthropic is not None and isinstance(exc, anthropic.APIStatusError):
        if exc.type in _RATE_LIMIT_ERROR_TYPES:
            return True
    return False


def _parse_reset_header_value(raw: str, *, now: float) -> Optional[float]:
    """Parse one structured reset header value into seconds from ``now``.

    Accepts:
    - Plain numeric seconds (e.g. ``"600"``) or Unix epoch timestamps (>= 1e9)
    - Go-style durations (e.g. ``"1h30m"``, ``"45m10s"``, ``"600s"``)
    - ISO-8601 timestamps (e.g. ``"2026-11-30T12:00:00Z"``)
    - RFC-7231 HTTP-date strings (e.g. ``"Mon, 30 Nov 2026 12:00:00 GMT"``)
    """
    text = (raw or "").strip()
    if not text:
        return None

    # 1. Plain number: seconds or Unix epoch timestamp.
    try:
        val = float(text)
    except ValueError:
        val = None
    if val is not None:
        if val >= 1_000_000_000:
            delta = val - now
            return delta if delta > 0 else 0.0
        return val if val >= 0 else None

    # 2. Go-style duration (must consume the entire string).
    parts = list(_DURATION_PART_RE.finditer(text))
    if parts:
        reconstructed = "".join(m.group(0) for m in parts)
        if re.sub(r"\s+", "", reconstructed) == re.sub(r"\s+", "", text):
            total = 0.0
            for m in parts:
                total += float(m.group(1)) * _DURATION_UNITS_SEC[m.group(2).lower()]
            return total

    # 3. ISO-8601 timestamp.
    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, dt.timestamp() - now)
    except ValueError:
        pass

    # 4. RFC-7231 HTTP-date (standard Retry-After date form).
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, dt.timestamp() - now)
    except (TypeError, ValueError):
        return None


def extract_quota_reset_seconds(
    exc: BaseException,
    *,
    now: Optional[float] = None,
) -> Optional[Tuple[float, str]]:
    """Return ``(seconds_until_reset, header_name)`` from explicit response headers.

    Returns ``None`` if no explicit structured reset header is present.
    """
    resp = _response_of(exc)
    if resp is None or not resp.headers:
        return None

    ts = time.time() if now is None else float(now)
    best: Optional[Tuple[float, str]] = None
    for name in _RESET_HEADER_NAMES:
        raw = resp.headers.get(name)
        if not raw:
            continue
        secs = _parse_reset_header_value(raw, now=ts)
        if secs is None:
            continue
        if best is None or secs > best[0]:
            best = (secs, name)
    return best


def decide_quota_park(
    exc: BaseException,
    policy: Optional[QuotaParkPolicy],
    *,
    model_id: str = "",
    now: Optional[float] = None,
) -> Optional[ProviderQuotaParkError]:
    """Evaluate whether ``exc`` should park the run under ``policy``."""
    if policy is None or not policy.enabled:
        return None
    if not _is_quota_or_rate_limit_error(exc):
        return None

    ts = time.time() if now is None else float(now)
    parsed = extract_quota_reset_seconds(exc, now=ts)
    if parsed is None:
        return None

    reset_secs, header_source = parsed
    if reset_secs < policy.min_park_seconds or reset_secs > policy.max_park_seconds:
        return None

    resume_at_ts = ts + reset_secs + max(0.0, policy.resume_buffer_seconds)
    return ProviderQuotaParkError(
        model_id=model_id or "unknown",
        retry_after_seconds=reset_secs,
        resume_at_ts=resume_at_ts,
        header_source=header_source,
        original_error=exc,
    )


def schedule_quota_resume_job(
    *,
    session_id: str,
    objective: str,
    resume_at_ts: float,
    work_dir: Optional[str] = None,
    user_id: str = "default",
) -> Optional[Any]:
    """Schedule a one-shot cron job (``AtSchedule``) to resume a parked goal session."""
    from agentica.cron.jobs import create_job

    resume_iso = datetime.fromtimestamp(resume_at_ts, tz=timezone.utc).isoformat()
    prompt = (
        f"[Auto-resume after provider quota reset] Continue working toward the standing goal:\n"
        f"{objective}"
    )
    try:
        return create_job(
            prompt=prompt,
            schedule=resume_iso,
            name=f"quota-resume:{session_id[:12]}",
            user_id=user_id,
            work_dir=work_dir,
            target="session",
            session_id=session_id,
        )
    except Exception as exc:
        logger.warning(f"Failed to schedule quota-resume cron job for session {session_id}: {exc}")
        return None
