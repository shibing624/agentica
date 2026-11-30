# -*- coding: utf-8 -*-
"""Tests for P2-1 (Provider Quota Park) and P2-2 (Model Self-Triggered Milestone Compaction)."""
import asyncio
from dataclasses import dataclass
import time
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from agentica.agent import Agent
from agentica.agent.config import ToolConfig
from agentica.compression.notes_author import notes_instruction
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.runner.quota_park import (
    ProviderQuotaParkError,
    QuotaParkPolicy,
    decide_quota_park,
    extract_quota_reset_seconds,
)


def _http_429(headers: dict, body: str = "rate limited") -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx.Response(429, headers=headers, text=body, request=req)
    return httpx.HTTPStatusError("429 Too Many Requests", request=req, response=resp)


def test_extract_quota_reset_seconds_explicit_headers_only():
    now = 1_800_000_000.0

    # Numeric Retry-After
    exc1 = _http_429({"Retry-After": "900"})
    assert extract_quota_reset_seconds(exc1, now=now) == (900.0, "retry-after")

    # RFC-7231 HTTP-date Retry-After
    future = datetime.fromtimestamp(now + 1200, tz=timezone.utc)
    exc2 = _http_429({"Retry-After": format_datetime(future, usegmt=True)})
    secs, src = extract_quota_reset_seconds(exc2, now=now)
    assert src == "retry-after"
    assert abs(secs - 1200.0) < 2.0

    # Go-style duration header
    exc3 = _http_429({"x-ratelimit-reset-tokens": "1h30m"})
    assert extract_quota_reset_seconds(exc3, now=now) == (5400.0, "x-ratelimit-reset-tokens")

    # ISO-8601 header
    iso_future = (datetime.fromtimestamp(now, tz=timezone.utc) + timedelta(minutes=45)).isoformat()
    exc4 = _http_429({"anthropic-ratelimit-requests-reset": iso_future})
    secs4, src4 = extract_quota_reset_seconds(exc4, now=now)
    assert src4 == "anthropic-ratelimit-requests-reset"
    assert abs(secs4 - 2700.0) < 2.0

    # Prose-only 429 with no reset header -> None (never guesses)
    exc_none = _http_429({}, body="Please retry in 2 hours")
    assert extract_quota_reset_seconds(exc_none, now=now) is None


def test_decide_quota_park_respects_policy_bounds():
    now = 1_800_000_000.0
    policy = QuotaParkPolicy(enabled=True, min_park_seconds=300, max_park_seconds=7200, resume_buffer_seconds=30)

    # Disabled policy -> None
    assert decide_quota_park(_http_429({"Retry-After": "600"}), QuotaParkPolicy(enabled=False), now=now) is None
    # Below min_park_seconds -> None (stays in normal retry)
    assert decide_quota_park(_http_429({"Retry-After": "60"}), policy, now=now) is None
    # Above max_park_seconds -> None (fail fast)
    assert decide_quota_park(_http_429({"Retry-After": "99999"}), policy, now=now) is None

    # Within bounds -> ProviderQuotaParkError
    err = decide_quota_park(_http_429({"Retry-After": "600"}), policy, model_id="claude-x", now=now)
    assert isinstance(err, ProviderQuotaParkError)
    assert err.model_id == "claude-x"
    assert err.retry_after_seconds == 600.0
    assert err.resume_at_ts == now + 630.0


@dataclass
class _QuotaFailingModel(Model):
    id: str = "quota-model"
    name: str = "QuotaFailingModel"
    provider: str = "openai"
    calls: int = 0
    retry_after: str = "1800"

    @property
    def request_kwargs(self):
        return {}

    async def invoke(self, *args, **kwargs):
        return None

    async def invoke_stream(self, *args, **kwargs):
        if False:
            yield None

    def parse_provider_response(self, response, **kwargs):
        return ModelResponse(content="")

    def parse_provider_response_delta(self, response_delta):
        return ModelResponse(content="")

    async def response(self, messages, **kwargs):
        self.calls += 1
        raise _http_429({"Retry-After": self.retry_after})

    async def response_stream(self, messages, **kwargs):
        self.calls += 1
        raise _http_429({"Retry-After": self.retry_after})
        if False:
            yield ModelResponse(content="")


@pytest.mark.asyncio
async def test_run_goal_parks_on_quota_exhaustion_and_schedules_cron_resume(tmp_path, monkeypatch):
    # Isolate cron jobs storage so we never touch ~/.agentica
    import agentica.cron.jobs as cron_jobs

    jobs_file = tmp_path / "cron_jobs.json"
    monkeypatch.setattr(cron_jobs, "JOBS_FILE", jobs_file)

    failing = _QuotaFailingModel(id="quota-primary", retry_after="1800")
    agent = Agent(
        model=failing,
        session_id="quota-park-sess",
        work_dir=str(tmp_path),
        enable_session_log=True,
        max_api_retry=3,
        tool_config=ToolConfig(
            quota_park_policy=QuotaParkPolicy(
                enabled=True,
                min_park_seconds=300,
                schedule_cron_resume=True,
            )
        ),
    )

    result = await agent.run_goal("Finish long migration", isolate=False)
    # Skipped futile same-model retries: called only once!
    assert failing.calls == 1
    assert result.status == "paused"
    assert "Provider quota exhausted" in result.reason
    assert "scheduled cron job" in result.reason
    assert jobs_file.exists()
    stored = cron_jobs.list_jobs()
    assert len(stored) == 1
    assert stored[0].session_id == "quota-park-sess"
    assert stored[0].target == "session"


def test_notes_instruction_includes_compaction_focus(tmp_path):
    notes_file = tmp_path / "sess.notes.md"
    inst = notes_instruction(str(notes_file), custom_instructions="Keep PR #42 commit hashes and DB schema decisions")
    assert "<compaction_focus>" in inst
    assert "PR #42 commit hashes" in inst


@dataclass
class _MilestoneCompactModel(Model):
    """Calls request_compact on turn 1, writes notes on the notes pass, answers cleanly on turn 2."""

    id: str = "milestone-model"
    name: str = "MilestoneCompactModel"
    provider: str = "openai"
    context_window: int = 128_000
    notes_prompt_seen: str = ""
    turn_calls: int = 0

    @property
    def request_kwargs(self):
        return {}

    async def invoke(self, *args, **kwargs):
        return None

    async def invoke_stream(self, *args, **kwargs):
        if False:
            yield None

    def parse_provider_response(self, response, **kwargs):
        return ModelResponse(content="")

    def parse_provider_response_delta(self, response_delta):
        return ModelResponse(content="")

    async def response(self, messages, **kwargs):
        self.turn_calls += 1
        if self.turn_calls == 1:
            tc = {
                "id": "call_compact_1",
                "type": "function",
                "function": {
                    "name": "request_compact",
                    "arguments": '{"focus": "Keep API token schema and endpoint URLs"}',
                },
            }
            messages.append(Message(role="assistant", content="", tool_calls=[tc]))
            return ModelResponse(content="")
        messages.append(Message(role="assistant", content="Phase 1 complete, scheduled rollover."))
        return ModelResponse(content="Phase 1 complete, scheduled rollover.")

    async def response_stream(self, messages, **kwargs):
        # Used by author_session_notes
        self.notes_prompt_seen = str(messages[-1].content)
        yield ModelResponse(content="- Preserved API token schema and endpoint URLs\n")


@pytest.mark.asyncio
async def test_request_compact_triggers_turn_end_rollover_with_focus(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "agentica_home"))
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))

    model = _MilestoneCompactModel()
    agent = Agent(
        model=model,
        session_id="milestone-sess",
        work_dir=str(tmp_path),
        enable_session_log=True,
        add_history_to_context=True,
    )
    agent.get_goal_manager().set("Complete multi-phase refactor")
    agent.enable_goal_tool()

    resp = await agent.run("Finish phase 1 and compact before phase 2")
    assert resp.context_compactions == 1
    assert "Keep API token schema and endpoint URLs" in model.notes_prompt_seen

    notes_path = Path(agent._session_log.path).with_suffix(".notes.md")
    assert notes_path.exists()
    assert "Preserved API token schema" in notes_path.read_text(encoding="utf-8")
