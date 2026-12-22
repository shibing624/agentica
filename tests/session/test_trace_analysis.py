# -*- coding: utf-8 -*-
"""Trace analysis invariants — sequential scan, not timestamp slicing."""
import json

from agentica.session.log import SessionLog
from agentica.session.trace import (
    analyze_entries, call_body, format_trace_text, last_completed_round,
    search_calls, search_conversation,
)


def _e(ts, **fields):
    row = {"timestamp": ts, **fields}
    return row


def test_events_are_not_replayed_into_model_context(tmp_path):
    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    log.append("user", "hello")
    log.append_event("request_begin")
    log.append_event("text")
    log.append_event("request_end", status="completed")
    log.append("assistant", "hi")
    messages = log.load()
    roles = [m["role"] for m in messages]
    assert roles == ["user", "assistant"]
    raw = list(log.iter_raw_entries())
    assert any(e.get("type") == "event" and e.get("name") == "request_begin" for e in raw)


def test_seal_skips_events_when_finding_the_conversation_tail(tmp_path):
    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    log.append("user", "q")
    log.append("assistant", "a")
    log.append_event("request_end", status="completed")
    assert log.seal_incomplete_turn() is None


def test_trace_prelude_is_written_once_per_content(tmp_path):
    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    args = dict(
        model="gpt-4o-mini", provider="OpenAI", context_window=128000,
        tools=["read_file"], system_prompt="be terse",
    )
    assert log.append_trace_prelude(**args) is True
    assert log.append_trace_prelude(**args) is False
    names = [e.get("name") for e in log.iter_raw_entries()]
    assert names == ["session_meta", "tool_list_ready", "system_prompt"]
    prompt = next(e for e in log.iter_raw_entries() if e.get("name") == "system_prompt")
    assert "tokens" in prompt
    assert "chars" not in prompt
    assert isinstance(prompt["tokens"], int)
    assert prompt["tokens"] > 0
    # A mid-session change (profile switch, skills reload) must be recorded, or
    # the header would describe requests it no longer matches.
    assert log.append_trace_prelude(**{**args, "system_prompt": "be verbose"}) is True
    assert [e.get("name") for e in log.iter_raw_entries()].count("system_prompt") == 2


def test_trace_prelude_is_never_replayed_into_the_model(tmp_path):
    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    log.append_trace_prelude(
        model="m", provider="p", context_window=1, tools=["t"], system_prompt="secret",
    )
    log.append("user", "hi")
    assert [m["role"] for m in log.load()] == ["user"]


def test_serial_model_segments_start_at_previous_event():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="hi"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="thinking"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:04.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert out["hasTimeline"] is True
    segs = out["modelSegments"]
    assert [s["kind"] for s in segs] == ["thinking", "text"]
    assert segs[0]["startTs"] == "2026-01-01T00:00:01.000Z"
    assert segs[0]["endTs"] == "2026-01-01T00:00:02.000Z"
    assert segs[1]["startTs"] == "2026-01-01T00:00:02.000Z"
    assert segs[0]["taskIndex"] == 0
    assert segs[0]["key"]


def test_user_messages_occupy_no_model_bar():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="hi"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
    ]
    kinds = [s["kind"] for s in analyze_entries(entries)["modelSegments"]]
    assert kinds == ["text"]


def test_tool_approval_wait_is_subtracted_from_llm_ms():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="edit"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="apply_patch"),
        _e("2026-01-01T00:00:12.000Z", type="event", name="approval_decision", tool_call_id="c1", decision="allow"),
        _e("2026-01-01T00:00:13.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:14.000Z", type="tool", tool_call_id="c1", content="ok"),
    ]
    out = analyze_entries(entries)
    req = out["requests"][0]
    assert req["durationMs"] == 12000
    assert req["approvalWaitMs"] == 10000
    assert req["activeMs"] == 2000
    assert out["tasks"][0]["llmMs"] == 2000
    span = out["toolSpans"][0]
    assert span["callTs"] == "2026-01-01T00:00:02.000Z"
    assert span["approvalTs"] == "2026-01-01T00:00:12.000Z"
    assert span["outputTs"] == "2026-01-01T00:00:14.000Z"


def test_approval_decision_row_includes_request_wait_and_similar_grant():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="rm"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="execute"),
        _e(
            "2026-01-01T00:00:05.000Z", type="event", name="approval_decision",
            tool_call_id="c1", decision="allow_prefix", tool="execute",
            wait_s=2.8, mode="read-only",
            question="Allow running the following command?",
            preview="rm -f /tmp/a.ini", similar_label="rm -f",
            options=["allow", "allow_prefix", "deny"],
            arguments={"command": "rm -f /tmp/a.ini"},
            grant={
                "scope": "similar", "persisted": True,
                "kind": "command", "command_class": "rm -f",
            },
        ),
        _e("2026-01-01T00:00:06.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:07.000Z", type="tool", tool_call_id="c1", content="ok"),
    ]
    out = analyze_entries(entries)
    assert out["requests"][0]["approvalWaitMs"] == 2800
    row = next(e for e in out["rounds"][0]["entries"] if e["kind"] == "approval_decision")
    assert "allow_prefix execute 2.80s similar=rm -f" == row["summary"]
    assert "Allow running the following command?" in row["detail"]
    assert "command_class" in row["detail"]
    assert "rm -f" in row["detail"]


def test_plain_text_turn_then_next_user_starts_a_new_task():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="one"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T01:00:00.000Z", type="user", content="two"),
        _e("2026-01-01T01:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T01:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T01:00:03.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert [t["taskIndex"] for t in out["tasks"]] == [0, 1]
    assert out["modelSegments"][0]["taskIndex"] == 0
    assert out["modelSegments"][1]["taskIndex"] == 1


def test_tool_call_continues_the_same_task_on_the_next_request():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="do it"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="read_file"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:04.000Z", type="tool", tool_call_id="c1", content="data"),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert len(out["tasks"]) == 1
    assert out["modelSegments"][0]["taskIndex"] == 0
    assert out["modelSegments"][1]["taskIndex"] == 0


def test_compact_boundary_is_its_own_task_and_does_not_fold_the_next_user_turn():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="one"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:04.000Z", type="compact_boundary", summary="sum"),
        _e("2026-01-01T00:00:05.000Z", type="user", content="two"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:08.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    kinds = [bool(t.get("compaction")) for t in out["tasks"]]
    assert True in kinds
    user_tasks = [t for t in out["tasks"] if not t.get("compaction")]
    assert len(user_tasks) == 2


def test_context_snapshot_is_last_request_not_a_sum():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="do"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="read_file"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="token_usage", request={"cache_read": 10, "cache_write": 2, "output": 5, "total": 17}),
        _e("2026-01-01T00:00:04.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="token_usage", request={"cache_read": 80, "cache_write": 0, "output": 20, "total": 100}),
        _e("2026-01-01T00:00:08.000Z", type="event", name="request_end", status="completed"),
    ]
    t = analyze_entries(entries)["tasks"][0]
    assert t["tokens"]["output"] == 25
    assert t["tokens"]["cacheRead"] == 90
    assert t["context"]["cacheRead"] == 80
    assert t["context"]["output"] == 20


def test_elapsed_ms_sums_tasks_not_file_span():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="one"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T10:00:00.000Z", type="user", content="two"),
        _e("2026-01-01T10:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T10:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T10:00:03.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert out["elapsedMs"] < 60_000
    assert out["elapsedMs"] > 0


def test_same_millisecond_rows_stay_on_the_task_the_scan_assigned():
    ts = "2026-01-01T00:00:03.000Z"
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="one"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e(ts, type="event", name="request_end", status="completed"),
        _e(ts, type="compact_boundary", summary="sum"),
        _e(ts, type="user", content="two"),
        _e(ts, type="event", name="request_begin"),
        _e("2026-01-01T00:00:04.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert out["messageTask"][3] == 0
    compact_idx = next(i for i, e in enumerate(entries) if e.get("type") == "compact_boundary")
    compact_task = next(t for t in out["tasks"] if t["taskIndex"] == out["messageTask"][compact_idx])
    assert compact_task.get("compaction") is True
    user2 = next(i for i, e in enumerate(entries) if e.get("type") == "user" and e.get("content") == "two")
    assert out["messageTask"][user2] != out["messageTask"][compact_idx]


def test_steering_user_does_not_start_a_new_task():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="do"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="read_file"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:04.000Z", type="user", content="__RELAYED__ keep going"),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert len([t for t in out["tasks"] if not t.get("compaction")]) == 1


def test_automated_steer_before_first_request_joins_pending_turn():
    log = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="first"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:03.000Z", type="user", content="second"),
        _e("2026-01-01T00:00:04.000Z", type="user", content="report", automated=True, steer=True,
           source="subagent", message_id="msg1"),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_begin"),
    ]
    rounds = analyze_entries(log)["rounds"]
    assert [r["title"] for r in rounds] == ["first", "second"]
    for rows in (rounds[1]["entries"], rounds[1]["calls"]):
        report = next(row for row in rows if row["kind"] == "automated")
        assert report["steer"] and report["source"] == "subagent" and report["messageId"] == "msg1"


def test_child_trace_links_each_execution_to_its_runner_and_inputs(tmp_path):
    log = SessionLog("s.subagent.sa_abc", base_dir=str(tmp_path))
    for n in (1, 2):
        links = {"agent_id": "sa_abc", "run_id": f"r_{n}"}
        log.append_event("subagent.start", **links, parent_run_id=f"parent-{n}", message_ids=[f"m{n}"])
        log.append("user", f"question {n}")
        log.append_event("request_begin")
        log.append_event("request_end", status="completed")
        log.append("assistant", f"answer {n}")
        log.append_event("subagent.end", **links, child_run_id=f"runner-{n}", status="completed")

    first, second = log.analyze(lite=True)["rounds"]
    for n, rd in enumerate((first, second), 1):
        start, end = rd["calls"][0], rd["calls"][-1]
        assert start["kind"] == "subagent.start" and end["kind"] == "subagent.end"
        assert start["agentId"] == end["agentId"] == "sa_abc"
        assert start["runId"] == end["runId"] == f"r_{n}"
        assert start["parentRunId"] == f"parent-{n}" and start["messageIds"] == [f"m{n}"]
        assert end["childRunId"] == f"runner-{n}"


def test_explicit_steer_flag_stays_in_round_and_renders_clean_steering_row():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="do"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="read_file"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:03.500Z", type="tool", tool_call_id="c1", tool_name="read_file", content="ok"),
        _e("2026-01-01T00:00:04.000Z", type="user", steer=True, content="优化展示效果"),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:07.100Z", type="assistant", content="done"),
    ]
    out = analyze_entries(entries)
    rounds = [r for r in out["rounds"] if not r.get("compaction")]
    assert len(rounds) == 1
    steer_calls = [c for c in rounds[0]["calls"] if c["kind"] == "steering"]
    assert len(steer_calls) == 1
    assert steer_calls[0]["summary"] == "优化展示效果"


def test_old_session_without_events_has_no_timeline():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="hi"),
        _e("2026-01-01T00:00:01.000Z", type="assistant", content="hello"),
    ]
    out = analyze_entries(entries)
    assert out["hasTimeline"] is False
    assert out["modelSegments"] == []
    assert out["toolSpans"] == []


class TestRoundView:
    """The per-round view the Trace page draws: attribution, bodies, phases."""

    def _turn(self):
        """One tool-using turn, in the order the runner writes it."""
        return [
            _e("2026-01-01T00:00:00.000Z", type="event", name="session_meta",
               model="gpt-4o-mini", provider="OpenAI", context_window=128000, tool_count=2),
            _e("2026-01-01T00:00:00.001Z", type="event", name="tool_list_ready",
               tools=["read_file", "execute"], count=2),
            _e("2026-01-01T00:00:00.002Z", type="event", name="system_prompt",
               content="You are agentica. Be terse.", chars=27),
            _e("2026-01-01T00:00:00.100Z", type="user", content="how many py files"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:03.000Z", type="event", name="thinking"),
            _e("2026-01-01T00:00:04.000Z", type="event", name="tool_call",
               tool_call_id="c1", tool_name="execute"),
            _e("2026-01-01T00:00:04.100Z", type="event", name="token_usage",
               request={"input": 100, "cache_read": 900, "cache_write": 0, "output": 20, "total": 1020}),
            _e("2026-01-01T00:00:04.200Z", type="event", name="request_end", status="completed"),
            _e("2026-01-01T00:00:04.300Z", type="assistant", content="", reasoning_content="count them",
               tool_calls=[{"id": "c1", "type": "function",
                            "function": {"name": "execute", "arguments": '{"command": "ls"}'}}]),
            _e("2026-01-01T00:00:05.000Z", type="tool", tool_call_id="c1", tool_name="execute",
               content="670", metrics={"time": 0.25}),
            _e("2026-01-01T00:00:05.100Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:07.000Z", type="event", name="text"),
            _e("2026-01-01T00:00:07.100Z", type="event", name="token_usage",
               request={"input": 50, "cache_read": 1000, "cache_write": 0, "output": 30, "total": 1080}),
            _e("2026-01-01T00:00:07.200Z", type="event", name="request_end", status="completed"),
            _e("2026-01-01T00:00:07.300Z", type="assistant", content="670 files."),
        ]

    def test_round_names_the_reply_bubble_it_belongs_to(self):
        entries = self._turn()
        for i, e in enumerate(entries):
            e["uuid"] = f"u{i}"
        rd = analyze_entries(entries)["rounds"][0]
        # The chat bubble ends at the last assistant row and carries its uuid.
        assert rd["replyUuid"] == entries[-1]["uuid"] == f"u{len(entries) - 1}"

    def test_the_question_leads_the_round_it_caused(self):
        out = analyze_entries(self._turn())
        assert len(out["rounds"]) == 1
        rd = out["rounds"][0]
        assert rd["title"] == "how many py files"
        kinds = [e["kind"] for e in rd["entries"]]
        # The prelude configured this round, so it is shown inside it, ahead of
        # the prompt — not orphaned outside every round.
        assert kinds[:4] == ["session_meta", "tool_list_ready", "system_prompt", "user"]

    def test_system_prompt_and_tool_table_are_expandable(self):
        rd = analyze_entries(self._turn())["rounds"][0]
        prompt = next(e for e in rd["entries"] if e["kind"] == "system_prompt")
        assert prompt["detail"] == "You are agentica. Be terse."
        assert prompt["summary"].endswith(" tokens")
        assert "chars" not in prompt["summary"]
        assert analyze_entries(self._turn())["meta"]["systemPromptTokens"] > 0
        tools = next(e for e in rd["entries"] if e["kind"] == "tool_list_ready")
        assert tools["detail"].splitlines() == ["read_file", "execute"]
        assert analyze_entries(self._turn())["meta"]["tools"] == ["read_file", "execute"]

    def test_markers_are_paired_with_the_bodies_written_after_them(self):
        rd = analyze_entries(self._turn())["rounds"][0]
        thinking = next(e for e in rd["entries"] if e["kind"] == "thinking")
        assert thinking["detail"] == "count them"
        text = next(e for e in rd["entries"] if e["kind"] == "text")
        assert text["detail"] == "670 files."
        # A body claimed by a marker must not also appear as its own row.
        assert [e["kind"] for e in rd["entries"]].count("assistant") == 0

    def test_tool_call_carries_arguments_and_the_result_carries_output(self):
        rd = analyze_entries(self._turn())["rounds"][0]
        call = next(e for e in rd["entries"] if e["kind"] == "tool_call")
        assert call["toolName"] == "execute"
        assert '"command": "ls"' in call["detail"]
        result = next(e for e in rd["entries"] if e["kind"] == "tool_result")
        assert result["detail"] == "670"
        assert result["isError"] is False
        assert result["durationMs"] == 250

    def test_implicit_task_role_uses_worker_unless_history_records_otherwise(self):
        entries = [
            _e("2026-01-01T00:00:00.100Z", type="user", content="inspect"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="tool_call", tool_call_id="t1", tool_name="task"),
            _e("2026-01-01T00:00:02.000Z", type="assistant", content="",
               tool_calls=[{"id": "t1", "type": "function", "function": {
                   "name": "task", "arguments": json.dumps({"description": "Inspect", "prompt": "inspect"})}}]),
        ]
        def call():
            return next(e for e in analyze_entries(entries)["rounds"][0]["entries"] if e["kind"] == "tool_call")

        current = call()
        assert current["task"]["subagentType"] == "worker" and current["toolModelTier"] == "main"
        entries.append(_e("2026-01-01T00:00:03.000Z", type="tool", tool_call_id="t1", tool_name="task",
                          content=json.dumps({"success": True, "subagent_type": "explore", "result": "ok"})))
        historical = call()
        assert historical["task"]["subagentType"] == "explore" and historical["toolModelTier"] == "auxiliary"

    def test_task_rows_carry_structured_subagent_fields(self):
        report = "x" * 50000  # past DETAIL_CHAR_CAP: the JSON in `detail` is cut
        result = {
            "success": True, "subagent_type": "explore", "subagent_name": "Explore Agent",
            "result": report, "execution_time": 12.5, "tool_count": 2,
            "tool_calls_summary": [{"name": "grep", "info": "pattern: foo"}, {"name": "read_file", "info": "a.py"}],
        }
        entries = [
            _e("2026-01-01T00:00:00.100Z", type="user", content="find foo"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="t1", tool_name="task"),
            _e("2026-01-01T00:00:02.100Z", type="event", name="request_end", status="completed"),
            _e("2026-01-01T00:00:02.200Z", type="assistant", content="",
               tool_calls=[{"id": "t1", "type": "function", "function": {
                   "name": "task", "arguments": json.dumps({"description": "Find foo\nin repo", "subagent_type": "explore"})}}]),
            _e("2026-01-01T00:00:15.000Z", type="tool", tool_call_id="t1", tool_name="task",
               content=json.dumps(result)),
        ]
        rd = analyze_entries(entries)["rounds"][0]
        call = next(e for e in rd["entries"] if e["kind"] == "tool_call")
        assert call["task"] == {"description": "Find foo\nin repo", "subagentType": "explore"}
        assert call["summary"] == "task Find foo in repo"
        out = next(e for e in rd["entries"] if e["kind"] == "tool_result")
        task = out["task"]
        assert task["success"] is True and task["status"] == "completed"
        assert task["subagentName"] == "Explore Agent"
        assert task["executionMs"] == 12500 and task["toolCount"] == 2
        assert [s["name"] for s in task["steps"]] == ["grep", "read_file"]
        assert task["result"].startswith("xxx")
        assert out["summary"].startswith("Explore Agent · completed · ")

    def test_background_task_and_result_query_retain_distinct_ids(self):
        ids = {"agent_id": "sa_abc", "run_id": "r_123"}
        receipt = {**ids, "background": True, "status": "queued", "success": True, "auto_notify": False,
                   "subagent_type": "worker", "timeout": 0, "max_turns": 200, "model_tier": "auxiliary",
                   "profile": "review", "model": "selected", "unavailable_tools": ["unavailable_query"]}
        result = {
            **ids, "status": "completed", "result": "done", "child_run_id": "runner-uuid",
            "continued_by_run_id": "r_456", "active_run_id": "r_456", "pending_input_count": 0,
            "token_usage": {"model": "gpt-4o", "input_tokens": 200},
        }
        entries = [
            _e("2026-01-01T00:00:00.000Z", type="user", content="investigate"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="t1", tool_name="task"),
            _e("2026-01-01T00:00:03.000Z", type="assistant", content="", tool_calls=[
                {"id": "t1", "function": {"name": "task", "arguments": '{"background":true}'}}]),
            _e("2026-01-01T00:00:04.000Z", type="tool", tool_call_id="t1", tool_name="task",
               content=json.dumps(receipt)),
            _e("2026-01-01T00:00:05.000Z", type="tool", tool_call_id="t2", tool_name="send_input",
               content=json.dumps({**ids, "delivery": "steered", "message_id": "m1"})),
            _e("2026-01-01T00:00:06.000Z", type="tool", tool_call_id="t3", tool_name="get_task_result",
               content=json.dumps(result)),
        ]
        rd = analyze_entries(entries)["rounds"][0]
        start, steer, query = [c for c in rd["calls"] if c["kind"] == "tool"]
        assert start["body"]["taskCall"]["background"] is True
        submitted, done = start["body"]["taskResult"], query["body"]["taskResult"]
        assert start["toolModelTier"] == "profile" and submitted["profile"] == "review"
        assert submitted["timeout"] == 0 and submitted["maxTurns"] == 200
        assert submitted["unavailableTools"] == ["unavailable_query"] and done["totalTokens"] == 200
        assert submitted["agentId"] == steer["agentId"] == done["agentId"] == "sa_abc"
        assert submitted["runId"] == steer["runId"] == done["runId"] == "r_123"
        assert steer["messageId"] == "m1" and steer["body"]["taskResult"]["delivery"] == "steered"
        assert submitted["background"] and submitted["status"] == "queued" and not submitted["autoNotify"]
        assert done["success"] and done["childRunId"] == "runner-uuid"
        assert done["continuedByRunId"] == done["activeRunId"] == "r_456"
        assert done["pendingInputCount"] == 0
        assert "subagentUsage" not in rd  # Retrieving an existing run incurs no new usage.

    def test_task_rows_carry_child_session_links_and_partial_elapsed_seconds(self):
        result = {
            "success": False, "status": "timeout", "subagent_type": "explore",
            "result": "partial", "error": "Subagent timed out", "elapsed_seconds": 1801.25,
            "tool_count": 1, "run_id": "r9",
            "child_session_id": "parent.subagent.r9", "transcript_path": "/tmp/child.jsonl",
        }
        entries = [
            _e("2026-01-01T00:00:00.100Z", type="user", content="find foo"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="t1", tool_name="task"),
            _e("2026-01-01T00:00:02.100Z", type="event", name="request_end", status="completed"),
            _e("2026-01-01T00:00:02.200Z", type="assistant", content="",
               tool_calls=[{"id": "t1", "type": "function", "function": {
                   "name": "task", "arguments": json.dumps({"description": "Find foo", "subagent_type": "explore"})}}]),
            _e("2026-01-01T00:30:03.000Z", type="tool", tool_call_id="t1", tool_name="task",
               content=json.dumps(result)),
        ]
        task = next(e for e in analyze_entries(entries)["rounds"][0]["entries"] if e["kind"] == "tool_result")["task"]
        assert task["executionMs"] == 1801250
        assert task["childSessionId"] == "parent.subagent.r9"
        assert task["transcriptPath"] == "/tmp/child.jsonl"

    def test_task_rows_surface_resolved_model_and_tier_in_calls_and_body(self):
        result = {
            "success": True,
            "subagent_type": "code",
            "subagent_name": "Code Agent",
            "model": "openai/claude-opus-5-5",
            "model_tier": "main",
            "result": "analyzed module",
            "execution_time": 4.2,
            "tool_count": 1,
            "tool_calls_summary": [{"name": "read_file", "info": "a.py"}],
        }
        entries = [
            _e("2026-01-01T00:00:00.100Z", type="user", content="trace module"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e(
                "2026-01-01T00:00:02.000Z",
                type="event",
                name="tool_call",
                tool_call_id="t1",
                tool_name="task",
                model="openai/claude-opus-5-5",
            ),
            _e("2026-01-01T00:00:02.100Z", type="event", name="request_end", status="completed"),
            _e(
                "2026-01-01T00:00:02.200Z",
                type="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "task",
                            "arguments": json.dumps(
                                {"description": "Trace deep module", "subagent_type": "code", "model_tier": "main"}
                            ),
                        },
                    }
                ],
            ),
            _e("2026-01-01T00:00:06.200Z", type="tool", tool_call_id="t1", tool_name="task", content=json.dumps(result)),
        ]
        rd = analyze_entries(entries)["rounds"][0]
        tool_call_row = next(c for c in rd["calls"] if c["kind"] == "tool")
        assert tool_call_row["toolModel"] == "openai/claude-opus-5-5"
        assert tool_call_row["toolModelTier"] == "main"
        assert tool_call_row["body"]["taskResult"]["model"] == "openai/claude-opus-5-5"
        assert tool_call_row["body"]["taskResult"]["modelTier"] == "main"
        model_call_row = next(c for c in rd["calls"] if c["kind"] == "model")
        assert model_call_row["body"]["toolCalls"][0]["toolModel"] == "openai/claude-opus-5-5"
        assert model_call_row["body"]["toolCalls"][0]["toolModelTier"] == "main"

    def test_failed_task_result_shows_its_error(self):
        entries = [
            _e("2026-01-01T00:00:00.100Z", type="user", content="go"),
            _e("2026-01-01T00:00:01.000Z", type="tool", tool_call_id="t1", tool_name="task",
               content=json.dumps({"success": False, "status": "timeout", "error": "timed out after 300s", "run_id": "r9"})),
        ]
        out = next(e for e in analyze_entries(entries)["rounds"][0]["entries"] if e["kind"] == "tool_result")
        assert out["task"]["status"] == "timeout" and out["task"]["runId"] == "r9"
        assert "timed out after 300s" in out["summary"]

    def test_phases_split_the_round_and_never_exceed_it(self):
        rd = analyze_entries(self._turn())["rounds"][0]
        phases = rd["phases"]
        assert phases["thinking"] == 2000
        assert phases["toolArgs"] == 1000
        # From the call being issued to its result landing on disk.
        assert phases["toolExec"] == 1000
        assert phases["text"] == 1900
        assert sum(phases.values()) <= rd["durationMs"] + phases["other"]
        assert phases["other"] >= 0

    def test_totals_report_the_session_at_a_glance(self):
        out = analyze_entries(self._turn())
        totals = out["totals"]
        assert totals["rounds"] == 1
        assert totals["requests"] == 2
        assert totals["toolCalls"] == 1
        assert totals["toolOk"] == 1
        assert totals["toolErrors"] == 0
        assert totals["tokens"]["input"] == 150
        assert totals["tokens"]["cacheRead"] == 1900
        assert totals["tokens"]["cacheWrite"] == 0
        assert totals["tokens"]["output"] == 50
        assert totals["tokens"]["prompt"] == 2050
        assert totals["tokens"]["cacheHitPercent"] == 92.7
        assert totals["costUsd"] > 0
        assert totals["tps"] > 0
        rd = out["rounds"][0]
        assert rd["tokens"]["prompt"] == 2050
        assert rd["tokens"]["cacheHitPercent"] == 92.7

    def test_totals_carry_tool_time_and_mean_first_token_latency(self):
        turn = self._turn()
        # Two answered requests: first tokens at 0.8s and 1.6s.
        turn[9]["metrics"] = {"time_to_first_token": 0.8}
        turn[-1]["metrics"] = {"time_to_first_token": 1.6}
        totals = analyze_entries(turn)["totals"]
        assert totals["ttftMs"] == 1200
        # The tool's own run time (metrics.time), not the gap around it.
        assert totals["toolMs"] == 250
        assert analyze_entries(self._turn())["totals"]["ttftMs"] is None

    def test_cost_is_none_without_a_known_model(self):
        entries = [e for e in self._turn() if e.get("name") != "session_meta"]
        entries = [e for e in entries if e.get("type") != "assistant" or "content" not in e]
        out = analyze_entries([e for e in entries if e.get("type") != "assistant"])
        assert out["meta"]["model"] is None
        assert out["totals"]["costUsd"] is None

    def test_token_usage_without_an_input_bucket_is_derived_not_zero(self):
        entries = [
            _e("2026-01-01T00:00:00.000Z", type="user", content="q"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:02.000Z", type="event", name="token_usage",
               request={"cache_read": 900, "cache_write": 0, "output": 20, "total": 1020}),
            _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        ]
        tok = analyze_entries(entries)["rounds"][0]["tokens"]
        assert tok["input"] == 100
        assert tok["prompt"] == 1000
        assert tok["cacheHitPercent"] == 90.0

    def test_old_session_without_events_still_shows_its_messages(self):
        entries = [
            _e("2026-01-01T00:00:00.000Z", type="user", content="hi"),
            _e("2026-01-01T00:00:01.000Z", type="assistant", content="hello"),
        ]
        out = analyze_entries(entries)
        rd = out["rounds"][0]
        assert [e["kind"] for e in rd["entries"]] == ["user", "assistant"]
        assert rd["entries"][1]["detail"] == "hello"

    def test_a_failed_tool_result_is_flagged(self):
        entries = self._turn()
        for e in entries:
            if e.get("type") == "tool":
                e["is_error"] = True
        out = analyze_entries(entries)
        result = next(e for e in out["rounds"][0]["entries"] if e["kind"] == "tool_result")
        assert result["isError"] is True
        assert out["totals"]["toolErrors"] == 1
        assert out["totals"]["toolOk"] == 0

    def test_calls_fold_request_markers_into_model_calls(self):
        calls = analyze_entries(self._turn())["rounds"][0]["calls"]
        # The markers are not rows; the prelude lives in `meta`.
        assert [c["kind"] for c in calls] == ["system_prompt", "user", "model", "tool", "model"]
        first, tool, second = calls[2], calls[3], calls[4]
        assert first["durationMs"] == 3200
        assert first["tokens"]["prompt"] == 1000 and first["tokens"]["output"] == 20
        assert first["tokens"]["cacheHitPercent"] == 90.0
        assert first["toolCalls"] == 1
        assert first["body"]["thinking"] == "count them"
        assert len(first["body"]["toolCalls"]) == 1
        assert first["body"]["toolCalls"][0]["toolName"] == "execute"
        assert first["body"]["toolCalls"][0]["resultSummary"] == "670"
        assert second["tokens"]["output"] == 30
        assert second["body"]["text"] == "670 files."
        assert second["summary"] == "670 files."
        assert tool["toolName"] == "execute" and tool["durationMs"] == 250
        assert tool["summary"] == 'execute {"command": "ls"}'
        assert tool["resultSummary"] == "670"
        assert '"command": "ls"' in tool["body"]["args"]
        assert tool["body"]["result"] == "670"

    def test_tool_call_carries_its_approval_wait_and_decision(self):
        entries = [
            _e("2026-01-01T00:00:00.000Z", type="user", content="rm"),
            _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
            _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="execute"),
            _e("2026-01-01T00:00:05.000Z", type="event", name="approval_decision",
               tool_call_id="c1", decision="allow", tool="execute", wait_s=3.0),
            _e("2026-01-01T00:00:06.000Z", type="event", name="request_end", status="completed"),
            _e("2026-01-01T00:00:07.000Z", type="tool", tool_call_id="c1", content="ok"),
        ]
        tool = next(c for c in analyze_entries(entries)["rounds"][0]["calls"] if c["kind"] == "tool")
        assert tool["waitMs"] == 3000 and tool["decision"] == "allow"
        assert '"decision": "allow"' in tool["body"]["approval"]

    def test_lite_drops_every_body_and_call_body_returns_one(self):
        full = analyze_entries(self._turn())
        lite = analyze_entries(self._turn(), lite=True)
        assert "modelSegments" not in lite and "entries" not in lite["rounds"][0]
        assert all("body" not in c for c in lite["rounds"][0]["calls"])
        assert lite["totals"] == full["totals"]
        tool = next(c for c in lite["rounds"][0]["calls"] if c["kind"] == "tool")
        assert call_body(self._turn(), tool["index"])["result"] == "670"
        assert call_body(self._turn(), 9999) is None

    def test_search_matches_bodies_not_just_summaries(self):
        calls = analyze_entries(self._turn())["rounds"][0]["calls"]
        tool = next(c for c in calls if c["kind"] == "tool")
        model = next(c for c in calls if c["kind"] == "model")
        # "670" is only in the tool's result body and the final reply.
        hits = search_calls(self._turn(), "670")
        assert tool["index"] in hits
        assert model["index"] not in hits  # the first request only thought
        # Thinking is searched too, case-insensitively.
        assert search_calls(self._turn(), "COUNT THEM") == [model["index"]]
        assert search_calls(self._turn(), "   ") == []


class TestAnalysisCache:
    """One scan of an unchanged log serves the page, each call body and search."""

    def _log(self, tmp_path, n=3):
        log = SessionLog(session_id="cached", base_dir=str(tmp_path))
        log.append("user", "count the files")
        for i in range(n):
            log.append_event("request_begin")
            log.append_event("tool_call", tool_call_id=f"c{i}", tool_name="execute", stop_reason="completed",
                             arguments=json.dumps({"command": f"ls {i}"}))
            log.append_event("request_end", status="completed")
            log.append("tool", f"out-{i}", tool_call_id=f"c{i}")
        log.append("assistant", "done")
        return log

    def _count_scans(self, monkeypatch):
        import agentica.session.trace as trace
        real = trace.analyze_entries
        calls = []

        def counting(*a, **kw):
            calls.append(1)
            return real(*a, **kw)

        monkeypatch.setattr(trace, "analyze_entries", counting)
        return calls

    def test_lookups_after_the_first_do_not_rescan_the_file(self, tmp_path, monkeypatch):
        from agentica.session import log as sl
        sl._analysis_cache.clear()
        log = self._log(tmp_path)
        scans = self._count_scans(monkeypatch)
        lite = log.analyze(lite=True)
        indices = [c["index"] for r in lite["rounds"] for c in r["calls"] if c["kind"] == "tool"]
        assert len(indices) == 3
        for i in indices:
            assert log.trace_call_body(i)["result"].startswith("out-")
        assert log.trace_search("out-1") != []
        assert len(scans) == 1

    def test_a_log_that_grew_is_read_again(self, tmp_path, monkeypatch):
        from agentica.session import log as sl
        sl._analysis_cache.clear()
        log = self._log(tmp_path, n=1)
        scans = self._count_scans(monkeypatch)
        assert log.analyze(lite=True)["totals"]["toolCalls"] == 1
        log.append_event("request_begin")
        log.append_event("tool_call", tool_call_id="late", tool_name="execute", stop_reason="completed")
        log.append_event("request_end", status="completed")
        log.append("tool", "out-late", tool_call_id="late")
        assert log.analyze(lite=True)["totals"]["toolCalls"] == 2
        assert len(scans) == 2

    def test_stamping_session_fields_does_not_leak_into_the_cache(self, tmp_path):
        from agentica.session import log as sl
        sl._analysis_cache.clear()
        log = self._log(tmp_path)
        first = log.analyze(lite=True)
        first["meta"]["cwd"] = "/changed"
        first["rounds"][0]["calls"].clear()
        again = log.analyze(lite=True)
        assert again["meta"]["cwd"] != "/changed"
        assert again["rounds"][0]["calls"], "the cached analysis must not be mutated by a caller"
        assert log.trace_call_body(next(c["index"] for c in again["rounds"][0]["calls"] if c["kind"] == "tool"))

    def test_lite_matches_the_direct_lite_scan_and_can_leave_calls_out(self, tmp_path):
        from agentica.session import log as sl
        sl._analysis_cache.clear()
        log = self._log(tmp_path)
        direct = analyze_entries(log.iter_raw_entries(), lite=True)
        served = log.analyze(lite=True)
        assert served["rounds"] == direct["rounds"]
        assert served["totals"] == direct["totals"]
        assert set(direct) - set(served) == set()
        slim = log.analyze(lite=True, calls=False)
        assert all("calls" not in r for r in slim["rounds"])
        assert slim["rounds"][0]["tokens"] == direct["rounds"][0]["tokens"]

    def test_cache_is_bounded(self, tmp_path):
        from agentica.session import log as sl
        sl._analysis_cache.clear()
        for k in range(sl._ANALYSIS_CACHE_MAX_ENTRIES + 3):
            SessionLog(session_id=f"s{k}", base_dir=str(tmp_path)).append("user", f"q{k}")
            SessionLog(session_id=f"s{k}", base_dir=str(tmp_path)).analyze(lite=True)
        assert len(sl._analysis_cache) <= sl._ANALYSIS_CACHE_MAX_ENTRIES


def test_interrupt_compensation_tool_call_stays_off_the_lane():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="do"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e(
            "2026-01-01T00:00:02.000Z",
            type="event",
            name="tool_call",
            tool_call_id="c1",
            tool_name="execute",
            stop_reason="cancelled",
        ),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
    ]
    out = analyze_entries(entries)
    assert out["toolSpans"] == []
    assert out["modelSegments"][0]["kind"] == "tool_call"


def test_an_event_can_carry_the_moment_it_happened(tmp_path):
    """A streamed request only knows afterwards when reasoning stopped, so the
    row has to be able to say so. Stamping it at write time collapsed the whole
    request into one instant and the timeline drew a single bar."""
    import time

    from agentica.session.log import iso_timestamp

    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    then = time.time() - 30
    log.append_event("thinking", timestamp=iso_timestamp(then))
    (row,) = [e for e in log.iter_raw_entries() if e.get("name") == "thinking"]
    assert row["timestamp"] == iso_timestamp(then)
    assert row["timestamp"] < iso_timestamp()


def test_phase_marks_are_written_in_the_order_they_happened(tmp_path):
    """The analyzer chains segments — one mark's timestamp is the next one's
    start — so a fixed thinking → text order would run the chain backwards for
    a model that answers before it calls a tool, and a negative segment draws as
    a flat edge."""
    import time

    from agentica.model.message import Message
    from agentica.runner.persist import PersistMixin

    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    agent = type("A", (), {"_session_log": log})()
    now = time.time()
    messages = [Message(
        role="assistant", content="answer", reasoning_content="hmm",
        tool_calls=[{"id": "call-1", "function": {"name": "read_file", "arguments": "{}"}}],
    )]
    # Reasoning ran first, the reply came later, the tool call closes the stream.
    PersistMixin._trace_request_segments(
        agent, messages, {"thinking": now - 4, "text": now - 1},
    )
    marks = [e["name"] for e in log.iter_raw_entries()]
    assert marks == ["thinking", "text", "tool_call"]
    stamps = [e["timestamp"] for e in log.iter_raw_entries()]
    assert stamps == sorted(stamps)


def test_a_streamed_turn_shows_thinking_and_reply_as_separate_phases(tmp_path):
    """End to end over the analyzer: the phases a round reports must add up to
    what the model actually spent, not to one lump."""
    import time

    from agentica.session.log import iso_timestamp
    from agentica.session.trace import analyze_entries

    log = SessionLog(session_id="s1", base_dir=str(tmp_path))
    t0 = time.time()
    log.append("user", "hi")
    log.append_event("request_begin", timestamp=iso_timestamp(t0))
    log.append_event("thinking", timestamp=iso_timestamp(t0 + 2))
    log.append_event("text", timestamp=iso_timestamp(t0 + 5))
    log.append_event("request_end", status="completed", timestamp=iso_timestamp(t0 + 5))

    (round0,) = analyze_entries(list(log.iter_raw_entries()))["rounds"]
    assert round0["phases"]["thinking"] == 2000
    assert round0["phases"]["text"] == 3000


def test_last_completed_round_tps_uses_llm_ms_not_gateway_wall():
    """Chat used to divide output by chat_stream wall time (~4s → 2.8 tok/s).

    Trace divides by request_begin→end minus approval wait (1.90s → 5.3 tok/s).
    Footer and View trace must share this round.
    """
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="hi"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:01.100Z", type="event", name="token_usage",
           request={"input": 8900, "cache_read": 4400, "cache_write": 0, "output": 10, "total": 13310}),
        _e("2026-01-01T00:00:02.900Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:02.900Z", type="assistant", content="hi"),
    ]
    rd = last_completed_round(entries)
    assert rd is not None
    assert rd["durationMs"] == 1900
    assert rd["llmMs"] == 1900
    assert rd["tokens"]["output"] == 10
    tps = rd["tps"]
    assert abs(tps - (10 / 1.9)) < 1e-9
    assert f"{tps:.1f}" == "5.3"
    # The wrong denominator (gateway wall ~3.57s) is what printed 2.8 tok/s.
    assert f"{10 / 3.57:.1f}" == "2.8"


def test_session_log_analyze_and_export(tmp_path):
    log = SessionLog(session_id="s-export", base_dir=str(tmp_path))
    log.append("user", "hello")
    log.append_event("request_begin")
    log.append_event("text")
    log.append_event(
        "token_usage",
        request={"input": 10, "cache_read": 0, "cache_write": 0, "output": 4, "total": 14},
    )
    log.append_event("request_end", status="completed")
    log.append("assistant", "hi")
    analysis = log.analyze()
    assert analysis["session_id"] == "s-export"
    assert analysis["file"]["path"] == str(log.path)
    assert analysis["file"]["sizeBytes"] > 0
    assert analysis["hasTimeline"] is True
    text = log.format_trace()
    assert "Totals:" in text
    assert "hello" in text
    assert " B)" not in text
    dest = tmp_path / "copy.jsonl"
    out = log.export(dest)
    assert out == dest
    assert dest.read_text(encoding="utf-8") == log.path.read_text(encoding="utf-8")
    analysis_path = log.export(tmp_path / "s.trace.json", kind="analysis")
    payload = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert payload["session_id"] == "s-export"
    round_text = log.format_trace(round_n=1)
    assert "Round 1:" in round_text
    assert "[user]" in round_text


def test_format_trace_duration_has_no_space():
    text = format_trace_text(
        {
            "session_id": "s",
            "file": {},
            "meta": {},
            "totals": {"rounds": 1, "tokens": {}, "costUsd": 0, "toolCalls": 0, "elapsedMs": 905_000},
            "rounds": [{"title": "q", "durationMs": 3_905_000, "tokens": {}, "costUsd": 0, "toolCalls": 0}],
        }
    )
    assert "15m5s" in text
    assert "15m 5s" not in text
    assert "1h5m5s" in text


def test_format_trace_uses_human_file_size():
    text = format_trace_text(
        {
            "session_id": "s",
            "file": {"name": "s.jsonl", "path": "/tmp/s.jsonl", "sizeBytes": 4_141_579},
            "meta": {},
            "totals": {
                "rounds": 0,
                "tokens": {},
                "costUsd": 0,
                "toolCalls": 0,
                "toolErrors": 0,
                "elapsedMs": 0,
            },
            "rounds": [],
        }
    )
    assert "3.9MB" in text
    assert "4,141,579" not in text


def test_automated_turn_is_its_own_kind_and_not_a_user_title():
    """A background job's report opens a round, but nobody typed it."""
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="run the tests"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:03.100Z", type="assistant", content="started"),
        _e("2026-01-01T00:05:00.000Z", type="user", automated=True,
           content="[Background terminal #1 (term_1) finished: exit 0 after 5m]\nCommand: pytest"),
        _e("2026-01-01T00:05:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:05:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:05:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:05:03.100Z", type="assistant", content="all green"),
    ]
    first, second = analyze_entries(entries)["rounds"]
    assert first["title"] == "run the tests" and first["automated"] is False
    assert second["automated"] is True
    assert second["title"].startswith("[Background terminal #1")
    assert [c["kind"] for c in second["calls"]][:2] == ["automated", "model"]


def test_search_conversation_matches_queries_and_answers_with_turn_numbers():
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="how do I start sglang?"),
        _e("2026-01-01T00:00:01.000Z", type="assistant", content="Run it on gpu 29.206.1.234."),
        _e("2026-01-01T00:00:02.000Z", type="user", content="what about vllm?"),
        _e("2026-01-01T00:00:03.000Z", type="assistant", content="Use gpu4 at 28.8.205.124."),
    ]
    q_hits = search_conversation(entries, "sglang")
    assert len(q_hits) == 1 and q_hits[0]["turn"] == 1 and q_hits[0]["role"] == "user"
    a_hits = search_conversation(entries, "28.8.205.124")
    assert len(a_hits) == 1 and a_hits[0]["turn"] == 2 and a_hits[0]["role"] == "assistant"


def test_window_preamble_with_relayed_mention_is_not_classified_as_steering_or_round_title():
    from agentica.session.trace import chat_turn_page

    preamble = (
        "<context_window>\nCurrent context window 1.\n</context_window>\n\n"
        '<session_notes path="/tmp/s.notes.md">\n- Handled `__RELAYED__` and `steer: true`\n</session_notes>\n\n'
        "<dropped_span>\n- assistant: fixed\n</dropped_span>\n\n"
        "New context window started. Continue from session notes and search_session."
    )
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="first turn"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:03.100Z", type="assistant", content="first reply"),
        _e("2026-01-01T00:00:04.000Z", type="compact_boundary", trigger="manual", summary=""),
        _e("2026-01-01T00:00:04.100Z", type="user", content=preamble),
        _e("2026-01-01T00:00:05.000Z", type="user", content="second turn after compact"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:08.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:08.100Z", type="assistant", content="second reply"),
    ]
    out = analyze_entries(entries)
    non_compact = [r for r in out["rounds"] if not r.get("compaction")]
    assert [r["title"] for r in non_compact] == ["first turn", "second turn after compact"]
    for r in out["rounds"]:
        assert not any(c["kind"] == "steering" for c in r["calls"])

    page = chat_turn_page(entries, turns=1)
    assert page["older_turns"] == 1
    assert page["events"][0]["type"] == "compact_boundary"
    assert page["events"][1]["content"] == preamble
    assert page["events"][2]["content"] == "second turn after compact"


def test_chat_turn_page_keeps_the_unanswered_question_with_its_boundary():
    from agentica.session.trace import chat_turn_page

    question = "batch1 怎么算？"
    preamble = (
        "<context_window>\nCurrent context window 2.\n</context_window>\n\n"
        '<session_notes path="/tmp/s.notes.md">\n- goal: ship\n</session_notes>\n\n'
        "<dropped_span>\n- user: hi\n</dropped_span>\n\n"
        "New context window started. Continue from session notes and search_session.\n\n"
        + question
    )
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="old"),
        _e("2026-01-01T00:00:01.000Z", type="assistant", content="before"),
        _e("2026-01-01T00:00:02.000Z", type="user", content=question),
        _e("2026-01-01T00:00:03.000Z", type="compact_boundary", trigger="auto", summary=""),
        _e("2026-01-01T00:00:04.000Z", type="user", content=preamble),
        _e("2026-01-01T00:00:05.000Z", type="assistant", content="这样算"),
    ]
    page = chat_turn_page(entries, turns=1)
    assert [e["type"] for e in page["events"][:3]] == ["user", "compact_boundary", "user"]
    assert page["events"][0]["content"] == question
    assert page["older_turns"] == 1

    answered = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="q"),
        _e("2026-01-01T00:00:01.000Z", type="assistant", content="a"),
        _e("2026-01-01T00:00:02.000Z", type="compact_boundary", trigger="auto", summary=""),
        _e("2026-01-01T00:00:03.000Z", type="user", content=preamble.replace(question, "q")),
    ]
    kept = chat_turn_page(answered, turns=1)
    assert kept["events"][0]["type"] == "compact_boundary"
    assert kept["older_turns"] == 1


class TestChatTurnPageIncludeTurn:
    """A search hit deep in a long log is reached in one page, not N/6 of them."""

    N = 40

    def _entries(self):
        out = []
        for i in range(1, self.N + 1):
            out.append(_e(f"2026-01-01T00:{i:02d}:00.000Z", type="user", content=f"q{i}"))
            out.append(_e(f"2026-01-01T00:{i:02d}:01.000Z", type="event", name="request_begin"))
            out.append(_e(f"2026-01-01T00:{i:02d}:02.000Z", type="assistant", content=f"a{i}"))
        return out

    @staticmethod
    def _user_turns(page):
        return [int(e["content"][1:]) for e in page["events"] if e["type"] == "user"]

    def test_without_it_the_page_is_the_last_few_turns(self):
        from agentica.session.trace import chat_turn_page
        page = chat_turn_page(self._entries(), 6)
        assert self._user_turns(page) == list(range(35, 41)) and page["older_turns"] == 34

    def test_one_read_reaches_the_turn_with_one_turn_of_context(self):
        from agentica.session.trace import chat_turn_page
        page = chat_turn_page(self._entries(), 6, include_turn=10)
        turns = self._user_turns(page)
        assert turns[0] == 9 and turns[-1] == 40, "from the turn before the hit through the end"
        # What the web client checks to stop paging: the hit is no longer "older".
        assert page["older_turns"] < 10 and page["older_turns"] == 8
        assert page["has_more"] is True and page["next_before"] > 0

    def test_first_turn_reaches_the_start_of_the_log(self):
        from agentica.session.trace import chat_turn_page
        for t in (1, 2):
            page = chat_turn_page(self._entries(), 6, include_turn=t)
            assert self._user_turns(page)[0] == 1 and page["older_turns"] == 0 and page["has_more"] is False

    def test_a_turn_already_in_the_window_changes_nothing(self):
        from agentica.session.trace import chat_turn_page
        plain = chat_turn_page(self._entries(), 6)
        assert chat_turn_page(self._entries(), 6, include_turn=38) == plain
        assert chat_turn_page(self._entries(), 6, include_turn=999) == plain  # beyond the log

    def test_pages_from_a_cursor_only_reach_back_from_that_cursor(self):
        from agentica.session.trace import chat_turn_page
        first = chat_turn_page(self._entries(), 6)
        page = chat_turn_page(self._entries(), 6, before=first["next_before"], include_turn=3)
        turns = self._user_turns(page)
        assert turns[0] == 2 and turns[-1] == 34, "stops where the loaded window begins"
        assert page["older_turns"] == 1


def test_analyze_marks_in_flight_round_until_terminal_row():
    from agentica.session.trace import analyze_entries, last_completed_round

    base = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="q1"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:02.100Z", type="assistant", content="a1", finish_reason="stop"),
        _e("2026-01-01T00:01:00.000Z", type="user", content="q2"),
        _e("2026-01-01T00:01:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:01:02.000Z", type="event", name="tool_call", tool_call_id="tc1", tool_name="execute"),
        _e("2026-01-01T00:01:02.000Z", type="event", name="request_end", status="completed"),
        _e(
            "2026-01-01T00:01:02.100Z",
            type="assistant",
            content="",
            finish_reason="tool_calls",
            tool_calls=[{"id": "tc1", "function": {"name": "execute", "arguments": "{}"}}],
        ),
        _e("2026-01-01T00:01:05.000Z", type="tool", tool_call_id="tc1", tool_name="execute", content="ok"),
    ]
    mid = analyze_entries(base)
    assert len(mid["rounds"]) == 2
    assert not mid["rounds"][0].get("inFlight")
    assert mid["rounds"][1].get("inFlight") is True
    assert last_completed_round(base)["title"] == "q1"

    done = base + [
        _e("2026-01-01T00:01:06.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:01:07.000Z", type="event", name="text"),
        _e("2026-01-01T00:01:07.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:01:07.100Z", type="assistant", content="a2", finish_reason="stop"),
    ]
    settled = analyze_entries(done)
    assert not settled["rounds"][1].get("inFlight")
    assert last_completed_round(done)["title"] == "q2"


def test_search_numbers_turns_the_way_the_page_does():
    """A bare window preamble is chrome: neither counts it as a turn."""
    entries = [
        {"type": "user", "content": "first question"},
        {"type": "assistant", "content": "ok"},
        {"type": "user", "content": "<context_window>\nCurrent context window 2.\n</context_window>"},
        {"type": "user", "content": "needle here"},
    ]
    from agentica.session.trace import with_row_views
    page_turn = with_row_views(entries)[3]["row"]["turn"]
    hits = search_conversation(entries, "needle")
    assert [h["turn"] for h in hits] == [page_turn] == [2]


def test_a_cut_between_two_requests_of_a_turn_stays_inside_that_round():
    """An auto compact fired after a tool round is a step of the turn: the
    round goes on after it, so the reply footer belongs to the round's end."""
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="check params", uuid="u1"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="tool_call", tool_call_id="c1", tool_name="execute"),
        _e("2026-01-01T00:00:03.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:03.100Z", type="assistant", content="", uuid="a1",
           tool_calls=[{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": "{}"}}]),
        _e("2026-01-01T00:00:03.200Z", type="tool", tool_call_id="c1", tool_name="execute", content="ok", uuid="t1"),
        _e("2026-01-01T00:00:04.000Z", type="compact_boundary", trigger="auto", summary=""),
        _e("2026-01-01T00:00:05.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:06.000Z", type="event", name="text"),
        _e("2026-01-01T00:00:07.000Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:07.100Z", type="assistant", content="done", uuid="a2"),
    ]
    out = analyze_entries(entries)
    assert out["compactionCount"] == 1
    assert [(r["title"], r["compaction"], r["replyUuid"]) for r in out["rounds"]] == [("check params", False, "a2")]
    assert out["rounds"][0]["requests"] == 2


def test_trace_aggregates_subagent_usage_separately_from_main_round_tokens():
    """Task tool_results carrying token_usage populate round.subagentUsage + totals without polluting main tokens."""
    import json
    import pytest
    from agentica.model.cost import CostTracker
    from agentica.model.usage_summary import subagent_usage_rows

    sub_ct = CostTracker()
    sub_ct.record("openai/GPT-4o-mini", input_tokens=2000, output_tokens=500, cache_read_tokens=8000)
    live_rows_1 = subagent_usage_rows(sub_ct)
    sub_ct_2 = CostTracker()
    sub_ct_2.record("openai/GPT-4o-mini", input_tokens=4000, output_tokens=300, cache_read_tokens=6000)
    sub_ct_2.record("anthropic/Claude-3-5-Haiku", input_tokens=500, output_tokens=100)
    live_rows_2 = subagent_usage_rows(sub_ct_2)

    task_res_1 = json.dumps({
        "success": True,
        "subagent_type": "code-review",
        "model": "openai/GPT-4o-mini",
        "result": "ok1",
        "token_usage": {
            "model": "gpt-4o-mini",
            "api_calls": 1,
            "input_tokens": 10000,
            "fresh_input_tokens": 2000,
            "cache_read_tokens": 8000,
            "cache_write_tokens": 0,
            "output_tokens": 500,
            "cache_hit_percent": 80.0,
            "cost_usd": live_rows_1[0]["cost_usd"],
            "models": live_rows_1,
        },
    })
    task_res_2 = json.dumps({
        "success": True,
        "subagent_type": "code-review",
        "model": "openai/GPT-4o-mini",
        "result": "ok2",
        "token_usage": {
            "model": "gpt-4o-mini",
            "api_calls": 2,
            "input_tokens": 10500,
            "fresh_input_tokens": 4500,
            "cache_read_tokens": 6000,
            "cache_write_tokens": 0,
            "output_tokens": 400,
            "cache_hit_percent": 57.1,
            "cost_usd": round(sum(r["cost_usd"] for r in live_rows_2), 6),
            "models": live_rows_2,
        },
    })
    entries = [
        _e("2026-01-01T00:00:00.000Z", type="event", name="session_meta", model="gpt-4o", provider="openai"),
        _e("2026-01-01T00:00:00.100Z", type="user", content="review", uuid="u1"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="token_usage",
           request={"input": 100, "cache_read": 900, "cache_write": 0, "output": 40, "total": 1040}),
        _e("2026-01-01T00:00:02.100Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:02.200Z", type="assistant", content="", uuid="a1", tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "task", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "task", "arguments": "{}"}},
        ]),
        _e("2026-01-01T00:00:03.000Z", type="tool", tool_call_id="c1", tool_name="task", content=task_res_1),
        _e("2026-01-01T00:00:04.000Z", type="tool", tool_call_id="c2", tool_name="task", content=task_res_2),
        _e("2026-01-01T00:00:04.100Z", type="assistant", content="all good", uuid="a2"),
    ]
    out = analyze_entries(entries)
    rd = out["rounds"][0]
    # Main model totals stay untouched by subagent counts.
    assert rd["tokens"]["prompt"] == 1000
    assert rd["tokens"]["output"] == 40
    assert rd["tokens"]["cacheHitPercent"] == 90.0
    assert rd["requests"] == 1
    # Subagent rows are merged per model and stay separate, matching live normalised ids.
    combined = CostTracker()
    combined.merge(sub_ct)
    combined.merge(sub_ct_2)
    expected_live = subagent_usage_rows(combined)
    assert [r["model"] for r in rd["subagentUsage"]] == [r["model"] for r in expected_live] == [
        "gpt-4o-mini",
        "claude-3-5-haiku",
    ]
    assert rd["subagentUsage"][0]["apiCalls"] == 2
    assert rd["subagentUsage"][0]["inputTokens"] == 20000
    assert rd["subagentUsage"][0]["cacheHitPercent"] == 70.0
    assert rd["subagentUsage"][1]["inputTokens"] == 500
    assert out["totals"]["subagentCostUsd"] == pytest.approx(combined.total_cost_usd, rel=1e-4)


def test_chat_turn_page_preserves_and_coalesces_model_switches(tmp_path):
    from agentica.session.log import SessionLog
    from agentica.session.trace import chat_turn_page

    log = SessionLog(session_id="s-ms", base_dir=str(tmp_path))
    log.append("user", "first")
    log.append("assistant", "answer 1")
    log.append_model_switch(
        from_profile="ds",
        from_provider="deepseek",
        from_model="deepseek-v4-flash",
        to_profile="mid",
        to_provider="anthropic",
        to_model="claude-sonnet-4-5",
    )
    log.append_model_switch(
        from_profile="mid",
        from_provider="anthropic",
        from_model="claude-sonnet-4-5",
        to_profile="hy4",
        to_provider="openai",
        to_model="hy4",
    )
    log.append("user", "second")
    log.append("assistant", "answer 2")

    page = chat_turn_page(log.iter_raw_entries(), turns=1)
    assert page["older_turns"] == 1
    assert page["events"][0]["type"] == "event"
    assert page["events"][0]["name"] == "model_switch"
    assert page["events"][0]["from"]["model"] == "deepseek-v4-flash"
    assert page["events"][0]["to"]["model"] == "hy4"
    # load() never replays out-of-band model_switch events into model messages.
    replayed = log.load()
    assert [m["role"] for m in replayed] == ["user", "assistant", "user", "assistant"]


def test_fork_exposes_fork_provenance_in_session_listing(tmp_path, monkeypatch):
    from agentica.session.catalog import list_catalog
    from agentica.session.log import SessionLog

    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / ".agentica"))
    proj = tmp_path / "proj"
    proj.mkdir()
    src = SessionLog(session_id="src-1", work_dir=str(proj), user_id="default")
    src.set_source("gateway")
    src.append("user", "q1")
    a1_uuid = src.append("assistant", "a1")
    forked = src.fork("fork-1")
    forked.set_source("gateway")

    listed = {r["session_id"]: r for r in list_catalog(user_id="default", work_dir=str(proj), scope="all").rows}
    assert listed["fork-1"]["forked_from"] == "src-1"
    assert listed["fork-1"]["forked_at_uuid"] == a1_uuid


def test_trace_tracks_per_round_and_per_call_models_across_switches_and_fallback():
    from agentica.session.trace import analyze_entries, lite_view, search_calls_in

    entries = [
        _e("2026-01-01T00:00:00.000Z", type="event", name="session_meta", model="gpt-4o", provider="openai"),
        _e("2026-01-01T00:00:00.100Z", type="user", content="first turn", uuid="u1"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="token_usage",
           request={"input": 1000, "cache_read": 0, "cache_write": 0, "output": 100, "total": 1100}),
        _e("2026-01-01T00:00:02.100Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:02.200Z", type="assistant", content="reply from 4o", model="gpt-4o", uuid="a1"),
        {
            "type": "event",
            "name": "model_switch",
            "timestamp": "2026-01-01T00:01:00.000Z",
            "from": {"profile": "p1", "provider": "openai", "model": "gpt-4o"},
            "to": {"profile": "p2", "provider": "anthropic", "model": "claude-sonnet-4-5"},
        },
        _e("2026-01-01T00:01:01.000Z", type="user", content="second turn", uuid="u2"),
        _e("2026-01-01T00:01:01.100Z", type="event", name="session_meta",
           model="claude-sonnet-4-5", provider="anthropic"),
        _e("2026-01-01T00:01:01.200Z", type="event", name="request_begin"),
        _e("2026-01-01T00:01:02.000Z", type="event", name="token_usage",
           request={"input": 2000, "cache_read": 0, "cache_write": 0, "output": 200, "total": 2200}),
        _e("2026-01-01T00:01:02.100Z", type="event", name="request_end",
           status="completed", model="claude-3-5-haiku", provider="anthropic"),
        _e("2026-01-01T00:01:02.200Z", type="assistant", content="fallback reply",
           model="claude-3-5-haiku", uuid="a2"),
    ]
    full = analyze_entries(entries)
    lite = lite_view(full)

    assert len(lite["rounds"]) == 2
    r1, r2 = lite["rounds"]
    assert r1["model"] == "gpt-4o"
    assert r1["provider"] == "openai"
    r1_model_calls = [c for c in r1["calls"] if c["kind"] == "model"]
    assert r1_model_calls[0]["model"] == "gpt-4o"
    assert r1_model_calls[0]["provider"] == "openai"

    assert r2["model"] == "claude-3-5-haiku"
    assert r2["provider"] == "anthropic"
    r2_model_calls = [c for c in r2["calls"] if c["kind"] == "model"]
    assert r2_model_calls[0]["model"] == "claude-3-5-haiku"
    assert r2_model_calls[0]["provider"] == "anthropic"

    # Searching by model name locates the calls that ran on that model.
    hits = search_calls_in(full, "gpt-4o")
    assert r1_model_calls[0]["index"] in hits
    assert r2_model_calls[0]["index"] not in hits
    sw_calls = [c for c in r1["calls"] if c["kind"] == "model_switch"]
    assert sw_calls and "openai/gpt-4o → anthropic/claude-sonnet-4-5" in sw_calls[0]["summary"]


def test_trace_round_models_support_pre_event_logs_and_cost_attribution():
    from agentica.session.trace import analyze_entries

    pre_event = [
        _e("2026-01-01T00:00:00.000Z", type="user", content="q1", uuid="u1"),
        _e("2026-01-01T00:00:01.000Z", type="assistant", content="a1", model="gpt-4o", uuid="a1"),
        _e("2026-01-01T00:01:00.000Z", type="user", content="q2", uuid="u2"),
        _e("2026-01-01T00:01:01.000Z", type="assistant", content="a2", model="deepseek-chat", uuid="a2"),
    ]
    legacy = analyze_entries(pre_event)
    assert legacy["rounds"][0]["models"] == ["gpt-4o", "deepseek-chat"]
    asst_calls = [c for c in legacy["rounds"][0]["calls"] if c["kind"] == "assistant"]
    assert [c["model"] for c in asst_calls] == ["gpt-4o", "deepseek-chat"]

    # Per-round cost attribution uses each round's own model rather than the last session_meta model.
    switched = [
        _e("2026-01-01T00:00:00.000Z", type="event", name="session_meta", model="gpt-4o", provider="openai"),
        _e("2026-01-01T00:00:00.100Z", type="user", content="q1", uuid="u1"),
        _e("2026-01-01T00:00:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:00:02.000Z", type="event", name="token_usage",
           request={"input": 10000, "cache_read": 0, "cache_write": 0, "output": 1000, "total": 11000}),
        _e("2026-01-01T00:00:02.100Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:00:02.200Z", type="assistant", content="a1", model="gpt-4o", uuid="a1"),
        _e("2026-01-01T00:01:00.000Z", type="event", name="session_meta", model="gpt-4o-mini", provider="openai"),
        _e("2026-01-01T00:01:00.100Z", type="user", content="q2", uuid="u2"),
        _e("2026-01-01T00:01:01.000Z", type="event", name="request_begin"),
        _e("2026-01-01T00:01:02.000Z", type="event", name="token_usage",
           request={"input": 10000, "cache_read": 0, "cache_write": 0, "output": 1000, "total": 11000}),
        _e("2026-01-01T00:01:02.100Z", type="event", name="request_end", status="completed"),
        _e("2026-01-01T00:01:02.200Z", type="assistant", content="a2", model="gpt-4o-mini", uuid="a2"),
    ]
    out = analyze_entries(switched)
    assert [r["model"] for r in out["rounds"]] == ["gpt-4o", "gpt-4o-mini"]
    assert out["rounds"][0]["costUsd"] > out["rounds"][1]["costUsd"]


def test_chat_turn_outline_covers_all_turns_and_aligns_with_page():
    from agentica.session.trace import chat_turn_outline, chat_turn_page

    preamble = "<context_window>\n<session_notes>summary</session_notes>\n</context_window>\n"
    entries = [
        _e("2026-01-01T00:00:00Z", type="user", content="## 第一轮\n\n**提问** `code`", uuid="u1"),
        _e("2026-01-01T00:00:01Z", type="assistant", content="中间说明", tool_calls=[{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}], uuid="a1a"),
        _e("2026-01-01T00:00:02Z", type="tool", tool_call_id="c1", content="ok", uuid="t1"),
        _e("2026-01-01T00:00:03Z", type="user", content="中途插话", steer=True, uuid="s1"),
        _e("2026-01-01T00:00:04Z", type="assistant", content="最终回答\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n结论在此", uuid="a1b"),
        _e("2026-01-01T00:00:05Z", type="user", content="[Background job done]", automated=True, uuid="auto1"),
        _e("2026-01-01T00:00:06Z", type="assistant", content="后台任务已完成", uuid="a1c"),
        # Unanswered question shadowed by an auto compact boundary: should appear once
        # under the post-boundary turn number.
        _e("2026-01-01T00:01:00Z", type="user", content="第二轮问题", uuid="u2a"),
        _e("2026-01-01T00:01:01Z", type="compact_boundary", trigger="auto", uuid="cb1"),
        _e("2026-01-01T00:01:02Z", type="user", content=preamble + "第二轮问题", uuid="u2b"),
        _e("2026-01-01T00:01:03Z", type="assistant", content="第二轮回答", uuid="a2"),
        # Interrupted turn keeps partial_content, never the internal marker in content.
        _e("2026-01-01T00:02:00Z", type="user", content="第三轮" + "字" * 80, uuid="u3"),
        _e("2026-01-01T00:02:01Z", type="assistant", content="[interrupted]", partial_content="说到一半的内容", finish_reason="interrupted", uuid="a3"),
    ]

    outline = chat_turn_outline(entries)
    assert len(outline) == 3
    assert outline[0]["turn"] == 1
    assert outline[0]["query"] == "第一轮 提问 code"
    assert outline[0]["answer"] == "后台任务已完成"
    # u2a was turn 2 and shadowed by u2b (turn 3); u3 is turn 4.
    assert outline[1] == {"turn": 3, "query": "第二轮问题", "answer": "第二轮回答"}
    assert outline[2]["turn"] == 4
    assert len(outline[2]["query"]) == 50
    assert outline[2]["query"].endswith("…")
    assert outline[2]["answer"] == "说到一半的内容"

    # Every outline turn number aligns with chat_turn_page's row.turn & include_turn.
    full_page = chat_turn_page(entries, turns=20, projected=True)
    page_turns = {
        e["row"]["turn"]
        for e in full_page["events"]
        if e.get("type") == "user" and isinstance(e.get("row"), dict) and "turn" in e["row"]
    }
    for item in outline:
        assert item["turn"] in page_turns


def test_chat_turn_outline_does_not_collapse_question_separated_by_automated_row():
    from agentica.session.trace import chat_turn_outline

    preamble = "<context_window>\n<session_notes>summary</session_notes>\n</context_window>\n"
    entries = [
        _e("2026-01-01T00:00:00Z", type="user", content="重复问题", uuid="u1"),
        _e("2026-01-01T00:00:01Z", type="user", content="[Background job done]", automated=True, uuid="auto1"),
        _e("2026-01-01T00:00:02Z", type="compact_boundary", trigger="auto", uuid="cb1"),
        _e("2026-01-01T00:00:03Z", type="user", content=preamble + "重复问题", uuid="u2"),
        _e("2026-01-01T00:00:04Z", type="assistant", content="回答", uuid="a2"),
    ]
    # Mirrors hydrateMessages.ts dropShadowedQuestion: the automated notice sits
    # immediately before the compact card, so u1 is not collapsed into u2.
    outline = chat_turn_outline(entries)
    assert [item["turn"] for item in outline] == [1, 2]
