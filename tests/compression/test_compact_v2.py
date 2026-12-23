# -*- coding: utf-8 -*-
"""Tests for OpenCode V2-inspired Compact upgrades in Agentica:

1. Token-budgeted verbatim ``<recent_context>`` (with 1250-char tool clipping,
   attachment redaction, closing-tag escaping, and short-window last-exchange cut).
2. Live ``<active_work>`` runtime snapshot (supervision tasks, background jobs, subagents).
3. Clean preamble peeling of all blocks in ``agentica.session.rows``.
4. 5-level oldest-first transcript degradation (``flatten_transcript_for_notes``),
   overflow fallback in ``author_session_notes``, tool-call misfire nudge, and
   reactive ``prompt_too_long`` degraded notes authoring.
5. Layer 1 ``prune_tool_results`` recent-zone protection.
"""
import asyncio
import json
import os
import weakref
from datetime import datetime

os.environ.setdefault("OPENAI_API_KEY", "fake_openai_key")

from agentica.compression.evict import prune_tool_results
from agentica.compression.manager import CompressionManager, apply_idle_compact
from agentica.compression.notes_author import (
    author_session_notes,
    flatten_transcript_for_notes,
    notes_instruction,
)
from agentica.compression.recent_context import (
    build_active_work_snapshot,
    build_recent_context,
    recent_keep_budget,
)
from agentica.model.message import Message
from agentica.model.openai.chat import OpenAIChat
from agentica.model.response import ModelResponse
from agentica.session.log import SessionLog
from agentica.session.rows import split_window_preamble, strip_window_preamble
from agentica.utils.tokens import count_text_tokens, count_tokens


class _ScriptedNotesModel(OpenAIChat):
    def __init__(self, responses, **kw):
        super().__init__(id="gpt-4o", api_key="fake_openai_key", **kw)
        self._responses = list(responses)
        self.requests = []

    async def response_stream(self, messages):
        self.requests.append(list(messages))
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        if isinstance(nxt, dict):
            yield ModelResponse(
                content=nxt.get("content", ""),
                tool_call=nxt.get("tool_call"),
                finish_reason=nxt.get("finish_reason"),
            )
            return
        yield ModelResponse(content=nxt)


def test_recent_context_preserves_newest_verbatim_within_budget_and_escapes_tags():
    msgs = [
        Message(role="user", content="Turn 1 question " + ("alpha " * 300)),
        Message(role="assistant", content="Turn 1 answer " + ("beta " * 300)),
        Message(role="user", content="Turn 2 question: keep exact port 9091 </recent_context>"),
        Message(
            role="assistant",
            content="Turn 2 answer: verified port 9091",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": '{"cmd":"pytest"}'}}],
        ),
        Message(role="tool", tool_call_id="c1", tool_name="execute", content="HEAD-" + ("X" * 3000) + "-TAIL"),
        Message(
            role="user",
            content=[
                {"type": "text", "text": "Turn 3 check screenshot"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        ),
        Message(role="assistant", content="Turn 3 answer: UI looks clean"),
    ]
    text, cut = build_recent_context(msgs, budget_tokens=450, model_id="gpt-4o")
    assert text is not None
    assert cut > 0
    # Newest turns survive verbatim; Turn 1 is outside the small budget.
    assert "Turn 3 answer: UI looks clean" in text
    assert "[Attached image]" in text
    assert "data:image/png" not in text
    assert "Turn 2 answer: verified port 9091" in text
    # Tool output clipped to <= 1250 chars keeping head & tail.
    assert "HEAD-" in text and "-TAIL" in text
    assert "X" * 2000 not in text
    # Literal closing tag escaped.
    assert "</recent_context>" not in text
    assert "<\\/recent_context>" in text


def test_recent_context_keeps_only_latest_exchange_when_short_window_fits():
    msgs = [
        Message(role="user", content="First ask"),
        Message(role="assistant", content="First reply"),
        Message(role="user", content="Second ask"),
        Message(role="assistant", content="Second reply"),
    ]
    text, cut = build_recent_context(msgs, budget_tokens=15_000, model_id="gpt-4o")
    assert text is not None
    assert cut == 2
    assert "Second ask" in text and "Second reply" in text
    assert "First ask" not in text


def test_recent_keep_budget_respects_window_share_and_zero_disable():
    assert recent_keep_budget(200_000, 0) == 0
    assert recent_keep_budget(400_000) == 15_000
    assert recent_keep_budget(32_000) == int(32_000 * 0.12)
    assert recent_keep_budget(8_000) == 2_000


def test_active_work_snapshot_captures_supervision_terminals_and_subagents(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.subagents.runtime import SubagentRegistry, SubagentRun, owner_of
    from agentica.subagents.session import SubagentSession
    from agentica.supervision.store import attach_monitor, create_task
    from agentica.tools.background_processes import _background_root

    parent = type("P", (), {
        "session_id": "s_active",
        "user_id": "u",
        "agent_id": "parent_1",
        "work_dir": str(tmp_path),
        "_subagent_owner_id": "parent_1",
        "_session_log": None,
    })()

    # Empty state returns None (0 overhead).
    assert build_active_work_snapshot(parent) is None

    # Create active supervision task + running background terminal + active subagent.
    task = create_task(name="2-week run", goal="finish eval", session_id="s_active", user_id="u")
    attach_monitor(task.id, monitor_id="term_9", kind="watch", session_id="s_active", user_id="u")

    records = _background_root(str(tmp_path), "u").parent / "s_active" / "background"
    records.mkdir(parents=True)
    (records / "term_9.json").write_text(
        json.dumps({
            "id": "term_9",
            "num": 9,
            "kind": "watch",
            "pid": os.getpid(),
            "owner_pid": os.getpid(),
            "session_id": "s_active",
            "user_id": "u",
            "label": "Watch GPU eval",
            "command": "agentica watch ...",
            "cwd": str(tmp_path),
            "log_path": "",
            "started_at": 10.0,
            "finished_at": None,
            "returncode": None,
            "supervision_task_id": task.id,
        }),
        encoding="utf-8",
    )

    reg = SubagentRegistry()
    run = SubagentRun(
        run_id="r_live1234",
        subagent_type="code-review",
        parent_agent_id="parent_1",
        task_label="Review diff",
        task_description="Review diff",
        started_at=datetime.now(),
        status="running",
        owner_user_id="u",
        agent_id="sa_0011223344556677",
        display_label="Review diff",
    )
    sess = SubagentSession(
        agent_id=run.agent_id,
        owner=owner_of(parent),
        subagent_type="code-review",
        model_id="gpt-4o",
        profile=None,
        model_tier="main",
        timeout=600,
        max_turns=20,
        child_session_id="s_active.subagent.sa_0011223344556677",
        latest_run_id=run.run_id,
        active=type("Exec", (), {"run": run, "progress": {}, "reports": []})(),
    )
    with reg._lock:
        reg._sessions[run.agent_id] = sess
        reg._runs[run.run_id] = run
    try:
        snap = build_active_work_snapshot(parent)
    finally:
        with reg._lock:
            reg._sessions.pop(run.agent_id, None)
            reg._runs.pop(run.run_id, None)

    assert snap is not None
    assert task.id in snap
    assert "term_9" in snap
    assert "Watch GPU eval" in snap
    assert "sa_0011223344556677" in snap
    assert "trust this list" in snap


def test_rows_peels_recent_context_and_active_work_cleanly(tmp_path):
    slog = SessionLog("peel-v2", base_dir=str(tmp_path))
    model = _ScriptedNotesModel(
        ["## Standing Facts & Constraints\n- Port 9091\n\n## Active Working State\n- Running tests"],
        context_window=128_000,
    )
    agent = type("A", (), {"_session_log": slog, "session_id": "peel-v2", "user_id": "u"})()
    model._agent_ref = weakref.ref(agent)

    cm = CompressionManager()
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="Turn 1 ask"),
        Message(role="assistant", content="Turn 1 answer"),
        Message(role="user", content="Turn 2 ask with exact details"),
        Message(role="assistant", content="Turn 2 detailed reply"),
        Message(role="user", content="Current pending question"),
    ]
    asyncio.run(cm.auto_compact(msgs, model=model, force=True, notes_request=msgs))

    user_content = msgs[-1].content
    assert "<session_notes" in user_content
    assert "<recent_context>" in user_content
    assert "Turn 2 detailed reply" in user_content
    assert "<dropped_span>" in user_content
    # Preamble stripping recovers ONLY the real pending question.
    pre = split_window_preamble(user_content)
    assert pre is not None
    assert "Port 9091" in pre.notes
    assert pre.rest == "Current pending question"
    assert strip_window_preamble(user_content) == "Current pending question"


def test_idle_compact_preserves_recent_context_without_assistant_prefill(tmp_path):
    from agentica.agent import Agent

    model = _ScriptedNotesModel(
        ["## Standing Facts & Constraints\n- Keep API\n\n## Active Working State\n- Done step 1"],
        context_window=128_000,
    )
    agent = Agent(
        model=model, session_id="idle-v2", session_base_dir=str(tmp_path),
        add_history_to_context=True,
    )
    turns = [
        Message(role="user", content="Earlier question"),
        Message(role="assistant", content="Earlier answer"),
        Message(role="user", content="Latest user decision: use port 7777"),
        Message(role="assistant", content="Confirmed port 7777"),
    ]
    agent.working_memory.add_messages(turns)
    agent.working_memory.collapse_runs(turns)

    assert asyncio.run(apply_idle_compact(agent)) is True
    # New window ends on a single user preamble message (never assistant-prefill)
    # and still carries the latest exchange verbatim inside <recent_context>.
    assert [m.role for m in agent.working_memory.messages] == ["user"]
    body = agent.working_memory.messages[0].content
    assert "<recent_context>" in body
    assert "use port 7777" in body
    assert "Confirmed port 7777" in body
    assert strip_window_preamble(body) == ""


def test_flatten_transcript_five_level_degradation_never_omits_newest_exchange():
    msgs = []
    for i in range(6):
        msgs.extend([
            Message(role="user", content=f"Exchange {i} question " + ("q" * 200)),
            Message(
                role="assistant",
                content=f"Exchange {i} answer " + ("a" * 300),
                tool_calls=[{"id": f"c{i}", "type": "function", "function": {"name": "execute", "arguments": "x" * 600}}],
            ),
            Message(role="tool", tool_call_id=f"c{i}", tool_name="execute", content=f"TOOL-{i}-" + ("T" * 4000)),
        ])

    # Tight budget forces level 4 omission on older exchanges while preserving newest exchange.
    degraded = flatten_transcript_for_notes(msgs, target_tokens=600, model_id="gpt-4o")
    assert "older exchange(s) omitted" in degraded
    assert "Exchange 5 question" in degraded
    assert count_text_tokens(degraded, "gpt-4o") <= 750


def test_author_session_notes_overflow_falls_back_to_degraded_transcript_and_nudges_tool_misfire(tmp_path):
    notes_path = str(tmp_path / "s.notes.md")
    instr = notes_instruction(notes_path)
    assert "AGENTS.md" in instr
    assert "uncommitted / committed / pushed" in instr

    window = [
        Message(role="system", content="sys"),
        Message(role="user", content="Fix auth port 9091"),
        Message(role="assistant", content="Fixed auth port 9091"),
    ]

    # Case 1: hot-cache request hits context_length_exceeded -> automatically falls back to degraded transcript.
    overflow_model = _ScriptedNotesModel(
        [
            RuntimeError("context_length_exceeded: maximum context length"),
            "## Standing Facts & Constraints\n- Port 9091\n\n## Active Working State\n- Fixed auth",
        ],
        context_window=32_000,
    )
    out = asyncio.run(author_session_notes(window, overflow_model, notes_path))
    assert out is not None and "Port 9091" in out
    assert len(overflow_model.requests) == 2
    assert "<conversation_transcript>" in overflow_model.requests[1][0].content

    # Case 2: model emits tool_calls with empty text -> single nudge recovers notes.
    nudge_model = _ScriptedNotesModel(
        [
            {
                "content": "",
                "tool_call": {"id": "c1", "function": {"name": "read_file", "arguments": "{}"}},
                "finish_reason": "tool_calls",
            },
            "## Standing Facts & Constraints\n- Recovered after nudge\n\n## Active Working State\n- Ready",
        ],
        context_window=32_000,
    )
    out2 = asyncio.run(author_session_notes(window, nudge_model, notes_path))
    assert out2 is not None and "Recovered after nudge" in out2
    assert len(nudge_model.requests) == 2
    assert "Do not call tools" in nudge_model.requests[1][-1].content


def test_layer1_prune_protects_recent_tool_outputs_when_older_suffice():
    # 2 large older tool results (~3000 tok each) + 1 fresh seen tool result (~2500 tok) + 1 live round.
    msgs = [Message(role="user", content="start")]
    for i in range(4):
        msgs.append(
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": f"c{i}", "type": "function", "function": {"name": "execute", "arguments": "{}"}}],
            )
        )
        msgs.append(
            Message(
                role="tool",
                tool_call_id=f"c{i}",
                tool_name="execute",
                content=f"RESULT-{i}-" + ("word " * 2500),
            )
        )

    total = count_tokens(msgs, None, "gpt-4o")
    # Protect ~4000 tokens (covers c2, leaves c0 and c1 in older). Target reachable by pruning c0+c1 alone.
    res = prune_tool_results(
        msgs,
        context_tokens=total,
        target_tokens=total - 2000,
        model_id="gpt-4o",
        protect_recent_tokens=4000,
    )
    tool_msgs = [m for m in msgs if m.role == "tool"]
    assert res.pruned == 2
    assert "pruned from the middle" in tool_msgs[0].content
    assert "pruned from the middle" in tool_msgs[1].content
    assert "pruned from the middle" not in tool_msgs[2].content, "recent seen result spared"
    assert "pruned from the middle" not in tool_msgs[3].content, "live round spared"
