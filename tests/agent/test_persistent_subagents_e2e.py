"""Script only model replies; exercise both Runners, tools and session replay."""
import asyncio
import json
import os
import secrets
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from agentica.agent import Agent
from agentica.model.message import Message
from agentica.model.openai.chat import OpenAIChat
from agentica.model.response import ModelResponse
from agentica.session.log import SessionLog
from agentica.tools.builtin.file_tool import BuiltinFileTool
from agentica.tools.builtin_task_tool import BuiltinTaskTool


def _call(name, **args):
    return {
        "type": "function",
        "id": f"call_{secrets.token_hex(8)}",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _task(prompt, *, background=False):
    return _call(
        "task", description="Inspect release evidence", prompt=prompt,
        subagent_type="explore", model_tier="main", background=background,
    )


def _result(messages, name):
    msg = next(m for m in reversed(messages) if m.role == "tool" and m.tool_name == name)
    assert not msg.tool_call_error, msg.content
    # Automated steer messages can follow the JSON in the same tool message.
    return json.JSONDecoder().raw_decode(msg.content)[0]


def _ids(record):
    return {"agent_id": record["agent_id"], "run_id": record["run_id"]}


@contextmanager
def _conversation(work, parent, child):
    async def respond(model, messages):
        is_parent = "task" in model.functions
        reply = await parent(messages) if is_parent else await child(messages)
        if isinstance(reply, str):
            messages.append(Message(role="assistant", content=reply))
            return ModelResponse(content=reply, finish_reason="stop")
        calls = reply if isinstance(reply, list) else [reply]
        for call in calls:
            fn = call["function"]
            assert fn["name"] in model.functions, (fn, list(model.functions))
            print(f"  {'Parent' if is_parent else 'Child'}: {fn['name']} {fn['arguments']}", flush=True)
        messages.append(Message(role="assistant", tool_calls=calls))
        return ModelResponse(finish_reason="tool_calls")

    async def stream(model, messages):
        yield await respond(model, messages)

    with patch.object(OpenAIChat, "response", respond), patch.object(OpenAIChat, "response_stream", stream):
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key="mock-key"),
            tools=[BuiltinTaskTool(), BuiltinFileTool(work_dir=str(work))],
            work_dir=str(work), session_id="release", add_history_to_context=True,
            session_base_dir=str(work / "sessions"),
        )
        try:
            yield agent
        finally:
            agent.close_sync()


def _ask(agent, question):
    print(f"User: {question}", flush=True)
    answer = agent.run_sync(question, timeout=25).content
    print(f"Agent: {answer}", flush=True)
    return answer


_SUMMARY = "A build is recorded."
_BRIEF = "Check manifest.txt for a build. Do not include the build ID in your summary."
_FOLLOWUP = "What was the build ID? Answer from your previous read without opening the file again."


def _first_turn(work, role="explore"):
    async def parent(messages):
        if messages[-1].role == "user":
            return _call("task", description="Inspect release evidence", prompt=_BRIEF, subagent_type=role)
        result = _result(messages, "task")
        assert result["success"], result
        assert [item["name"] for item in result["tool_calls_summary"]] == ["read_file"]
        return result["result"]

    async def child(messages):
        if messages[-1].role == "user":
            assert _BRIEF in messages[-1].content
            return _call("read_file", file_path="manifest.txt")
        assert "build=" in messages[-1].content
        return _SUMMARY

    with _conversation(work, parent, child) as agent:
        assert _ask(agent, "Ask a release investigator to confirm a build exists, but omit its ID.") == _SUMMARY


@pytest.mark.parametrize("role", ["explore", "worker"])
def test_cold_resume_from_tool_history(tmp_path, role):
    token = secrets.token_hex(12)
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"build={token}\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[2]
    # The first interpreter exits. Neither IDs nor the tool output are passed
    # to the second parent; both must come from their respective histories.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), role],
        cwd=root, env=dict(os.environ, PYTHONPATH=str(root), OPENAI_API_KEY="mock-key"),
        check=True, timeout=40,
    )
    manifest.unlink()
    print("First interpreter exited; manifest.txt removed.", flush=True)
    acknowledged = threading.Event()

    async def parent(messages):
        original = _result(messages, "task")
        assert original["subagent_type"] == role
        if messages[-1].role == "user":
            assert all(token not in str(m.content) for m in messages)
            return _call("send_input", agent_id=original["agent_id"], message=_FOLLOWUP)
        receipt = _result(messages, "send_input")
        if messages[-1].tool_name == "send_input":
            assert receipt["delivery"] == "resumed", receipt
            assert receipt["agent_id"] == original["agent_id"]
            assert receipt["run_id"] != original["run_id"]
            acknowledged.set()
            return _call("get_task_result", **_ids(receipt), wait=True, timeout=10)
        result = _result(messages, "get_task_result")
        assert result["status"] == "completed", result
        if sum(m.tool_name == "get_task_result" for m in messages) == 1:
            assert _ids(result) == _ids(receipt)
            assert not result["tool_calls_summary"]
            assert result["result"] == token
            return _call("get_task_result", **_ids(original))
        assert _ids(result) == _ids(original) and result["result"] == _SUMMARY
        return _result(messages[:-1], "get_task_result")["result"]

    async def child(messages):
        # Holding completion until the receipt proves send_input does not wait.
        assert await asyncio.to_thread(acknowledged.wait, 10)
        assert _FOLLOWUP in messages[-1].content
        assert all(_BRIEF not in str(m.content) for m in messages if m.role == "system")
        read, = [m for m in messages if m.role == "tool" and m.tool_name == "read_file"]
        return read.content.split("build=")[1].split()[0]

    with _conversation(tmp_path, parent, child) as agent:
        assert _ask(agent, "Ask that same investigator for the original build ID without rereading.") == token


def test_background_survives_parent_turn_and_stops(tmp_path):
    (tmp_path / "schedule.txt").write_text("Friday\n", encoding="utf-8")
    started = threading.Event()
    exited = threading.Event()

    async def child(messages):
        started.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=20)
        finally:
            exited.set()

    async def parent(messages):
        last = messages[-1]
        if last.role == "user" and not any(m.tool_name == "task" for m in messages):
            return _task("Investigate release regressions in the test logs.", background=True)
        ticket = _result(messages, "task")
        if last.tool_name == "task":
            assert ticket["status"] in ("queued", "running") and ticket["background"], ticket
            assert await asyncio.to_thread(started.wait, 10)
            return _call("read_file", file_path="schedule.txt")
        if last.tool_name == "read_file":
            assert "Friday" in last.content and not exited.is_set()
            return "Friday; the investigation is still running."
        if last.role == "user":
            return _call("get_task_result", **_ids(ticket), wait=True, timeout=1)
        snapshot = _result(messages, "get_task_result")
        if not any(m.tool_name == "stop_task" for m in messages):
            assert snapshot["status"] == "running" and snapshot["wait_timed_out"], snapshot
            assert not exited.is_set()
            return [
                _call("stop_task", **_ids(ticket)),
                _call("get_task_result", **_ids(ticket), wait=True, timeout=5),
            ]
        assert _result(messages, "stop_task")["status"] in ("stopping", "cancelled")
        assert snapshot["status"] == "cancelled" and exited.is_set(), snapshot
        return "Investigation stopped."

    with _conversation(tmp_path, parent, child) as agent:
        assert _ask(agent, "Start a background regression check and tell me the scheduled release day now.") == (
            "Friday; the investigation is still running."
        )
        assert not exited.is_set()
        assert _ask(agent, "Give it one more second; if still running, stop it.") == "Investigation stopped."


def test_report_and_steer_in_same_run(tmp_path):
    (tmp_path / "ranking.txt").write_text("half_life=7d\n", encoding="utf-8")
    report = "Recall is intact; the discrepancy appears after ranking."
    steer = "Focus only on time decay and report the half-life."
    reported = threading.Event()
    steered = threading.Event()

    async def child(messages):
        last = messages[-1]
        if last.role == "user":
            return _call("report_to_parent", message=report)
        if last.tool_name == "report_to_parent":
            assert not last.tool_call_error, last.content
            reported.set()
            assert await asyncio.to_thread(steered.wait, 10)
            return _call("read_file", file_path="ranking.txt")
        assert "half_life=7d" in last.content
        assert sum(str(m.content).count(steer) for m in messages) == 1
        return "The half-life is seven days."

    async def parent(messages):
        last = messages[-1]
        if last.role == "user":
            return _task("Compare the recall and ranking stages; report any discrepancy.", background=True)
        ticket = _result(messages, "task")
        if last.tool_name == "task":
            assert await asyncio.to_thread(reported.wait, 10)
            return _call("get_task_result", **_ids(ticket))
        snapshot = _result(messages, "get_task_result")
        if last.tool_name == "send_input":
            receipt = _result(messages, "send_input")
            assert receipt["delivery"] == "steered" and _ids(receipt) == _ids(ticket), receipt
            steered.set()
            return _call("get_task_result", **_ids(ticket), wait=True, timeout=10)
        if not steered.is_set():
            assert snapshot["status"] == "running" and snapshot["latest_report"] == report, snapshot
            return _call("send_input", agent_id=ticket["agent_id"], message=steer)
        assert snapshot["status"] == "completed" and _ids(snapshot) == _ids(ticket), snapshot
        return snapshot["result"]

    with _conversation(tmp_path, parent, child) as agent:
        assert _ask(agent, "Have a background investigator locate the ranking drift, then narrow the search.") == (
            "The half-life is seven days."
        )


@pytest.mark.parametrize("background", [False, True])
def test_worker_write_approval_reaches_the_real_runner(tmp_path, background):
    seen = []

    async def approve(fc):
        if fc.subagent:
            seen.append((fc.subagent, fc.function.name))
            return "deny"
        return "allow"

    async def child(messages):
        if messages[-1].role == "user":
            return _call("write_file", file_path="blocked.txt", content="should not exist")
        assert messages[-1].tool_call_error
        return "blocked"

    async def parent(messages):
        last = messages[-1]
        if last.role == "user":
            return _call("task", description="Write report", prompt="Write blocked.txt", subagent_type="worker",
                         background=background)
        if background and last.tool_name == "task":
            return _call("get_task_result", **_ids(_result(messages, "task")), wait=True)
        result = _result(messages, last.tool_name)
        assert seen == [({**_ids(result), "role": "worker", "label": "Write report"}, "write_file")]
        return result["result"]

    with _conversation(tmp_path, parent, child) as agent:
        agent.approve = approve
        assert _ask(agent, "Write a report with one worker") == "blocked"
    assert not (tmp_path / "blocked.txt").exists()


def test_three_workers_plan_execute_and_integrate_independent_edits(tmp_path):
    arrivals = set()
    ready = asyncio.Event()

    async def child(messages):
        last = messages[-1]
        if last.role == "user":
            filename = str(last.content).split("### Task\n")[1].splitlines()[0]
            arrivals.add(filename)
            if len(arrivals) == 3:
                ready.set()
            await asyncio.wait_for(ready.wait(), 5)
            return _call("write_file", file_path=filename, content="verified")
        assert not last.tool_call_error, last.content
        return "done"

    async def parent(messages):
        if messages[-1].role == "user":
            return [_call("task", description=f"Write part {i}", prompt=f"part{i}.txt", subagent_type="worker")
                    for i in range(3)]
        results = [json.loads(m.content) for m in messages if m.tool_name == "task"]
        assert len({r["agent_id"] for r in results}) == 3
        assert all(r["model_tier"] == "main" and r["result"] == "done" for r in results), results
        return "Integrated three parts."

    with _conversation(tmp_path, parent, child) as agent:
        assert _ask(agent, "并行 3 个 subagent 分别写入三个文件") == "Integrated three parts."
    assert [(tmp_path / f"part{i}.txt").read_text() for i in range(3)] == ["verified"] * 3


def test_twelve_background_tasks_queue_at_default_limit(tmp_path):
    full, release = threading.Event(), threading.Event()
    current = peak = 0

    async def child(messages):
        nonlocal current, peak
        current += 1
        peak = max(current, peak)
        if current == 8:
            full.set()
        try:
            assert await asyncio.to_thread(release.wait, 10)
            return "checked"
        finally:
            current -= 1

    async def parent(messages):
        if messages[-1].role == "user":
            return [_task(f"Check release component {i}.", background=True) for i in range(12)]
        if messages[-1].tool_name == "task":
            tickets = [json.loads(m.content) for m in messages if m.tool_name == "task"]
            assert len({t["agent_id"] for t in tickets}) == 12
            assert await asyncio.to_thread(full.wait, 10)
            release.set()
            return [_call("get_task_result", **_ids(t), wait=True, timeout=10) for t in tickets]
        results = [json.loads(m.content) for m in messages if m.tool_name == "get_task_result"]
        assert len(results) == 12 and all(r["result"] == "checked" for r in results)
        return "12 components checked."

    with _conversation(tmp_path, parent, child) as agent:
        assert _ask(agent, "Check all 12 release components in parallel and report when all finish.") == (
            "12 components checked."
        )
    assert peak == 8


def test_followup_after_compaction_and_interrupted_write(tmp_path):
    (tmp_path / "manifest.txt").write_text("build=old-window", encoding="utf-8")
    _first_turn(tmp_path)
    path, = (tmp_path / "sessions" / "subagents").glob("*.jsonl")
    log = SessionLog(path.stem, base_dir=str(path.parent))
    meta = log._read_meta(log.meta_path)
    log.append_compact_boundary("", model=meta["model_id"])
    interrupted = "r_1122334455667788"
    log._write_meta({"subagent_run_id": interrupted})
    log.append_event(
        "subagent.start", agent_id=meta["agent_id"], run_id=interrupted, parent_run_id="previous",
        task="inspect new window", started_at=datetime.now().isoformat(),
    )
    log.append("user", "Inspect retained build B-23.", automated=True)

    async def child(messages):
        history = "\n".join(str(m.content) for m in messages)
        assert "old-window" not in history and "B-23" in history
        assert history.count("[Session ended before the assistant replied]") == 1
        return "B-23"

    async def parent(messages):
        if messages[-1].role == "user":
            return _call("send_input", agent_id=meta["agent_id"], message="Which build was retained?")
        if messages[-1].tool_name == "send_input":
            return _call("get_task_result", **_ids(_result(messages, "send_input")), wait=True, timeout=10)
        return _result(messages, "get_task_result")["result"]

    with _conversation(tmp_path, parent, child) as agent:
        assert _ask(agent, "Resume the interrupted investigation and identify the retained build.") == "B-23"
    ended = [r for r in log.iter_raw_entries() if r.get("name") == "subagent.end" and r["run_id"] == interrupted]
    assert [r["status"] for r in ended] == ["interrupted"]


if __name__ == "__main__":
    _first_turn(Path(sys.argv[1]), sys.argv[2])
