"""Cross-loop lifecycle tests. Events hold exact boundaries instead of timing sleeps."""
import asyncio
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from agentica.agent import Agent
from agentica.agent.config import ToolConfig
from agentica.agent.runtime_spec import build_product_agent_configs
from agentica.model.message import Message
from agentica.model.openai import OpenAIChat
from agentica.model.response import ModelResponse
from agentica.run.response import RunResponse
from agentica.subagents import (
    SubagentRegistry, get_subagent_config, register_custom_subagent, unregister_custom_subagent,
)
from agentica.subagents.session import owner_of, writer_lock
from agentica.tools.builtin import BuiltinFileTool, BuiltinWebSearchTool
from agentica.tools.builtin_task_tool import BuiltinTaskTool


def _parent(path=None, limit=8):
    return Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        session_id="parent", enable_session_log=path is not None,
        session_base_dir=str(path) if path else None,
        tool_config=ToolConfig(max_concurrent_subagents=limit),
    )


async def _wait(event):
    assert await asyncio.to_thread(event.wait, 5)


async def _result(registry, parent, ticket):
    return await registry.get_task_result(parent, ticket["agent_id"], ticket["run_id"], wait=True, timeout=5)


@pytest.mark.parametrize("background", [False, True])
async def test_worker_delegation_scope(tmp_path, monkeypatch, background):
    pytest.importorskip("mcp", reason="MCP tests require the mcp extra")
    from agentica.tools.base import Tool
    from agentica.tools.builtin import BuiltinExecuteTool, BuiltinTodoTool
    from agentica.tools.mcp_tool import McpTool
    from agentica.tools.skill_tool import SkillTool
    from agentica.tools.use_capability_tool import UseCapabilityTool

    mcp = McpTool(command="unused", defer_loading=True, elicitation_callback=lambda *_: None)
    mcp._register_tool_specs([{"name": n} for n in ("lookup", "disabled", "cronjob", "worktree", "memory_add")])
    parent = Agent(model=OpenAIChat(api_key="fake"), work_dir=str(tmp_path), enable_session_log=False,
                   tools=[BuiltinFileTool(str(tmp_path)), BuiltinExecuteTool(), BuiltinTodoTool(), BuiltinTaskTool(),
                          mcp, SkillTool(), UseCapabilityTool()])
    parent.disable_skill("hidden")
    from agentica.skills import Skill, SkillRegistry

    skills = next(t for t in parent.tools if isinstance(t, SkillTool))
    skills._registry = SkillRegistry()
    for name in ("visible", "hidden"):
        skill = Skill(name=name, description="test", path=tmp_path)
        skill.content = "worker instructions"
        skills.registry.register(skill)
    parent.disable_tool("disabled")
    parent.disable_tool("search_session")
    parent.tools[0].functions["glob"].available_when = lambda: False
    before = [list(t.functions) for t in parent.tools]

    async def stream(child, prompt, config):
        names = {n for t in child.tools if isinstance(t, Tool) for n in t.functions}
        assert names == {"read_file", "grep", "apply_patch", "write_file", "execute", "lookup",
                         "use_capability", "list_skills", "get_skill_info"}, names
        assert not child._is_skill_enabled("hidden")
        delegated = next(t for t in child.tools if isinstance(t, SkillTool))
        assert delegated.registry is not skills.registry
        assert [s.name for s in delegated.registry.list_all()] == ["visible"]
        assert "worker instructions" in delegated.get_skill_info("visible")
        child_mcp = next(t for t in child.tools if isinstance(t, McpTool))
        assert child_mcp.functions["lookup"].deferred
        assert child_mcp._resolve_elicitation_handler() is None
        assert child.tools[0] is not parent.tools[0]
        assert child.sandbox_config is parent.sandbox_config
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    registry = SubagentRegistry()
    try:
        result = await registry.spawn(parent, "inspect", agent_type="worker", background=background)
        if background and "agent_id" in result:
            result = await _result(registry, parent, result)
        assert result["status"] == "completed", result.get("error")
        assert [list(t.functions) for t in parent.tools] == before
    finally:
        await parent.close()


@pytest.mark.parametrize("background", [False, True])
async def test_product_worker_tool_snapshot(tmp_path, monkeypatch, background):
    from agentica.agent.config import SandboxConfig
    from agentica.agent.deep import DeepAgent
    from agentica.tools.background_processes import BackgroundProcessRegistry
    from agentica.tools.product import build_product_tools

    monkeypatch.setattr("agentica.tools.cos_tool.cos_configured", lambda: True)
    root = str(tmp_path)
    sandbox = SandboxConfig(enabled=True, writable_dirs=[root], blocked_paths=["private"])
    parent = DeepAgent(
        model=OpenAIChat(api_key="fake"), tools=build_product_tools(surface="cli", work_dir=root),
        work_dir=root, workspace=root, tool_config=ToolConfig(auto_load_mcp=False),
        include_ask_user_question=True, background_process_registry=BackgroundProcessRegistry(),
        sandbox_config=sandbox, enable_session_log=False,
    )
    delegated = {"read_file", "write_file", "apply_patch", "glob", "grep", "execute", "web_search",
                 "fetch_url", "list_skills", "get_skill_info", "search_session"}
    withheld = {"task", "get_task_result", "send_input", "stop_task", "write_todos", "ask_user_question",
                "self_manage", "worktree", "cronjob", "supervise", "wait", "save_memory", "forget_memory"}
    not_cloneable = {"analyze_image", "publish_markdown", "publish_html", "publish_file", "search_memory"}
    unavailable = []
    try:
        assert {n for t in parent.tools for n in t.functions} == delegated | withheld | not_cloneable
        selected = SubagentRegistry()._select_child_tools(
            parent.tools, get_subagent_config("worker"), background=background, parent=parent, unavailable=unavailable,
        )
        assert {n for t in selected for n in t.functions} == delegated
        assert set(unavailable) == not_cloneable
        for mode, enabled in (("allow-all", False), ("read-only", True)):
            parent.set_permission_mode(mode)
            for tool in selected:
                if {"execute", "write_file"}.intersection(tool.functions):
                    assert tool._sandbox_config is sandbox and sandbox.enabled is enabled
    finally:
        await parent.close()


@pytest.mark.parametrize("background", [False, True])
async def test_custom_writer_parks_on_read_only_parent(tmp_path, monkeypatch, background):
    from agentica.agent.approvals import ApprovalRegistry, SessionGrants, make_approve
    from agentica.tools.base import FunctionCall

    parent = Agent(model=OpenAIChat(api_key="fake"), tools=[BuiltinFileTool(str(tmp_path))],
                   work_dir=str(tmp_path), enable_session_log=False, tool_config=ToolConfig(permission_mode="read-only"))
    pending, cards = ApprovalRegistry(), asyncio.Queue()
    parent.approve = make_approve(get_mode=lambda: parent.tool_config.permission_mode, get_grants=SessionGrants,
                                  get_registry=lambda: pending, get_work_dir=lambda: parent.work_dir,
                                  publish=cards.put_nowait, apply_path_grant=lambda *_: None)

    async def stream(child, prompt, config):
        assert child.tool_config.permission_mode == "read-only"
        fc = FunctionCall(function=child.tools[0].functions["write_file"], call_id="edit", arguments={"file_path": "a"})
        yield RunResponse(content=await child.approve(fc))

    monkeypatch.setattr(Agent, "run_stream", stream)
    registry = SubagentRegistry()
    register_custom_subagent("test-writer", "Writer", "Write files", allowed_tools=["write_file"])
    try:
        task = asyncio.create_task(registry.spawn(parent, "edit", agent_type="test-writer", background=background))
        card = await asyncio.wait_for(cards.get(), 5)
        assert card.subagent["role"] == "test-writer" and pending.size == 1
        assert pending.expire(card.tool_call_id, 10)
        result = await task
        if background:
            result = await _result(registry, parent, result)
        assert result["status"] == "completed" and result["result" if background else "content"] == "deny", result
    finally:
        pending.deny_all()
        unregister_custom_subagent("test-writer")
        await parent.close()


async def test_background_approval_cannot_move_to_next_parent_run(tmp_path, monkeypatch):
    from agentica.agent.approvals import ApprovalRegistry, SessionGrants, make_approve
    from agentica.tools.base import FunctionCall

    parent = Agent(model=OpenAIChat(api_key="fake"), tools=[BuiltinFileTool(str(tmp_path))],
                   work_dir=str(tmp_path), enable_session_log=False, tool_config=ToolConfig(permission_mode="read-only"))
    parent.run_id, parent._run_loop = "first", asyncio.get_running_loop()
    pending, cards, release = ApprovalRegistry(), [], Event()

    def publish(card):
        cards.append(card)
        pending.decide(card.tool_call_id, "allow")

    parent.approve = make_approve(get_mode=lambda: "read-only", get_grants=SessionGrants, get_registry=lambda: pending,
                                  get_work_dir=lambda: parent.work_dir, publish=publish, apply_path_grant=lambda *_: None)

    async def stream(child, prompt, config):
        await _wait(release)
        files = child.tools[0].functions
        assert await child.approve(FunctionCall(function=files["read_file"], arguments={"file_path": "a"})) == "allow"
        fc = FunctionCall(function=files["write_file"], call_id="edit", arguments={"file_path": "a"})
        yield RunResponse(content=await child.approve(fc))

    monkeypatch.setattr(Agent, "run_stream", stream)
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "edit", agent_type="worker", background=True)
        parent.run_id = "second"
        release.set()
        result = await _result(registry, parent, ticket)
        assert result["result"] == "deny" and not cards, result
    finally:
        await parent.close()


async def test_worker_reports_unavailable_tools_and_never_reintroduces_filtered_functions(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="MCP tests require the mcp extra")
    from agentica.tools.base import Tool
    from agentica.tools.mcp_tool import McpTool

    class RebuiltTool(Tool):
        def __init__(self):
            super().__init__()
            self.register(self.first)
            self.register(self.second)

        def first(self):
            return 1

        def second(self):
            return 2

        def clone(self):
            return RebuiltTool()

        clone_for_background = clone

    external = McpTool(session=object())
    external._register_tool_specs([{"name": "unavailable_query"}])
    parent = Agent(model=OpenAIChat(api_key="fake"), tools=[RebuiltTool(), external], enable_session_log=False)
    parent.disable_tool("second")
    events = []
    parent._subagent_event_callback = events.append

    async def respond(model, messages, **kwargs):
        assert "first" in model.functions and "second" not in model.functions
        messages.append(Message(role="assistant", content="done"))
        yield ModelResponse(content="done", finish_reason="stop")

    monkeypatch.setattr(OpenAIChat, "response_stream", respond)
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "test", agent_type="worker", background=True)
        result = await _result(registry, parent, ticket)
        assert result["status"] == "completed", result.get("error")
        assert ticket["unavailable_tools"] == result["unavailable_tools"] == ["unavailable_query"]
        queued = next(e for e in events if e["type"] == "subagent.queued")
        assert queued["unavailable_tools"] == ticket["unavailable_tools"]
        assert queued["model_tier"] == "main" and queued["timeout"] == ticket["timeout"] == result["timeout"] == 0
    finally:
        await parent.close()


@pytest.mark.parametrize("initial_mode", ["read-only", "allow-all"])
async def test_worker_approval_denies_without_channel_and_respects_whitelist(tmp_path, monkeypatch, initial_mode):
    from agentica.tools.base import FunctionCall

    parent = Agent(model=OpenAIChat(api_key="fake"), tools=[BuiltinFileTool(str(tmp_path))],
                   tool_config=ToolConfig(permission_mode=initial_mode), enable_session_log=False)
    parent._enabled_tools = ["write_file"]

    async def stream(child, prompt, config):
        parent.set_permission_mode("read-only")
        files, = child.tools
        assert list(files.functions) == ["write_file"]
        fc = FunctionCall(function=files.functions["write_file"], call_id="write", arguments={"file_path": "a"})
        assert await child.approve(fc) == "deny"
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    result = await SubagentRegistry().spawn(parent, "work", agent_type="worker")
    assert result["status"] == "completed", result.get("error")
    await parent.close()


async def test_parallel_worker_approvals_use_owner_loop_and_unique_ids(tmp_path, monkeypatch):
    from agentica.agent.approvals import ApprovalRegistry, SessionGrants, make_approve
    from agentica.tools.base import FunctionCall

    loop, pending, published = asyncio.get_running_loop(), ApprovalRegistry(), asyncio.Queue()
    parent = Agent(model=OpenAIChat(api_key="fake"), tools=[BuiltinFileTool(str(tmp_path))],
                   work_dir=str(tmp_path), enable_session_log=False, tool_config=ToolConfig(permission_mode="read-only"))

    def publish(card):
        assert asyncio.get_running_loop() is loop
        published.put_nowait(card)

    parent.approve = make_approve(get_mode=lambda: "read-only", get_grants=SessionGrants, get_registry=lambda: pending,
                                  get_work_dir=lambda: str(tmp_path), publish=publish, apply_path_grant=lambda *_: None)

    async def stream(child, prompt, config):
        fc = FunctionCall(function=child.tools[0].functions["write_file"], call_id="same",
                          arguments={"file_path": "a", "content": "test"})
        decision = await child.approve(fc)
        assert fc.call_id == "same" and fc.approval_waited
        yield RunResponse(content=decision)

    monkeypatch.setattr(Agent, "run_stream", stream)
    registry = SubagentRegistry()
    try:
        tickets = [await registry.spawn(parent, str(i), agent_type="worker", background=True) for i in range(3)]
        assert all("agent_id" in t for t in tickets), tickets
        cards = [await asyncio.wait_for(published.get(), 5) for _ in tickets]
        assert len({c.tool_call_id for c in cards}) == 3
        by_run = {c.subagent["run_id"]: c for c in cards}
        for ticket, decision in zip(tickets, ("deny", "allow", "cancel"), strict=True):
            card = by_run[ticket["run_id"]]
            assert card.subagent["agent_id"] == ticket["agent_id"]
            if decision == "cancel":
                registry.stop_task(parent, ticket["agent_id"])
            else:
                assert pending.decide(card.tool_call_id, decision)
            result = await _result(registry, parent, ticket)
            if decision == "cancel":
                assert result["status"] == "cancelled"
            else:
                assert result["result"] == decision, result
        # ``stop_task`` cancels the worker on the background loop; the parked card
        # is released back on this loop by the cancellation callback. The result
        # snapshot can arrive before that callback has run, so let the owner loop
        # drain before checking that nothing is left parked.
        for _ in range(100):
            if not pending.list():
                break
            await asyncio.sleep(0)
        assert not pending.list()
    finally:
        pending.deny_all()
        await parent.close()


def test_product_and_sdk_limits(monkeypatch):
    assert ToolConfig().max_concurrent_subagents == 8
    for bad in (True, 0, -1, 1.5, "16", 17):
        with pytest.raises(ValueError, match="max_concurrent_subagents.*1.*16"):
            ToolConfig(max_concurrent_subagents=bad)
    monkeypatch.setattr("agentica.agent.runtime_spec.get_setting", lambda k, d: {"max_concurrent_subagents": 16}[k])
    config, _, _ = build_product_agent_configs(
        permission_mode="allow-all", enable_evict=True, enable_auto_compact=True, compact_token_limit=None,
    )
    assert config.max_concurrent_subagents == 16


async def test_sixteen_blocking_tools_leave_host_io_and_parent_tools_responsive(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar

    from agentica.tools.base import Function, FunctionCall

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=16))
    registry, parent = SubagentRegistry(), _parent(limit=16)
    trace = ContextVar("trace")
    started, release, lock = asyncio.Event(), Event(), Lock()
    seen = set()

    def block():
        with lock:
            seen.add(trace.get())
            if len(seen) == 16:
                loop.call_soon_threadsafe(started.set)
        assert release.wait(10)
        return trace.get()

    async def stream(child, prompt, config):
        trace.set(child.session_id)
        fc = FunctionCall(function=Function(name="block", entrypoint=block))
        assert await fc.execute(), fc.error
        yield RunResponse(content=fc.result)

    monkeypatch.setattr(Agent, "run_stream", stream)
    tasks = [{"type": "worker", "task": f"lookup {i}"} for i in range(16)]
    batch = asyncio.create_task(registry.spawn_batch(parent, tasks))
    try:
        await asyncio.wait_for(started.wait(), 5)
        trace.set("parent")
        probe = FunctionCall(function=Function(name="probe", entrypoint=lambda: trace.get()))
        results = await asyncio.wait_for(asyncio.gather(asyncio.to_thread(trace.get), probe.execute()), 2)
        assert results == ["parent", True] and probe.result == "parent"
    finally:
        release.set()
        rows = await batch
        await parent.close()
    assert all(row["content"] == row["child_session_id"] for row in rows)


@pytest.mark.asyncio
async def test_direct_sdk_spawn_without_parent_turn_can_resume(tmp_path, monkeypatch):
    registry, parent = SubagentRegistry(), _parent(tmp_path)
    assert not parent.run_id

    async def respond(model, messages, **kwargs):
        reply = "continued" if "follow up" in str(messages[-1].content) else "first answer"
        if reply == "continued":
            assert any(m.role == "assistant" and m.content == "first answer" for m in messages)
        messages.append(Message(role="assistant", content=reply))
        yield ModelResponse(content=reply, finish_reason="stop")

    monkeypatch.setattr(OpenAIChat, "response_stream", respond)
    try:
        first = await registry.spawn(parent, "inspect")
        assert first["content"] == "first answer", first.get("error")
        assert (await registry.get_task_result(parent, first["agent_id"]))["found"]
        receipt = await registry.send_input(parent, first["agent_id"], "follow up")
        assert receipt["delivery"] == "resumed"
        assert (await _result(registry, parent, receipt))["result"] == "continued"
        assert (await registry.get_task_result(parent, first["agent_id"]))["run_id"] == receipt["run_id"]
    finally:
        await parent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [8, 16])
async def test_mixed_runs_share_slots_and_queued_stop_survives_replay(tmp_path, monkeypatch, limit):
    registry, parent = SubagentRegistry(), _parent(tmp_path, limit=limit)
    lock, full, release = Lock(), Event(), Event()
    free_one, first_started = Event(), Event()
    prompts = []
    live = peak = 0

    async def stream(child, prompt, config=None):
        nonlocal live, peak
        if prompt != "seed":
            with lock:
                prompts.append(prompt)
                live += 1
                peak = max(peak, live)
                if live == limit:
                    full.set()
                if prompt == "extra":
                    first_started.set()
            try:
                await _wait(free_one if prompt == "foreground" else release)
            finally:
                with lock:
                    live -= 1
        yield RunResponse(content="ok")

    monkeypatch.setattr(Agent, "run_stream", stream)
    seed = await registry.spawn(parent, "seed")
    foreground = asyncio.create_task(registry.spawn(parent, "foreground"))
    batch = asyncio.create_task(registry.spawn_batch(parent, [{"task": "batch"}]))
    tickets = [await registry.send_input(parent, seed["agent_id"], "follow-up")]
    try:
        for i in range(limit - 3):
            tickets.append(await registry.spawn(parent, f"job {i}", background=True))
        await _wait(full)
        assert {"foreground", "batch"} <= set(prompts) and any("follow-up" in text for text in prompts)
        extra = await registry.spawn(parent, "extra", background=True)
        cancelled = await registry.spawn(parent, "never start", background=True)
        last = await registry.spawn(parent, "last", background=True)
        tickets.extend([extra, last])
        assert (await registry.get_task_result(parent, extra["agent_id"]))["status"] == "queued"
        registry.stop_task(parent, cancelled["agent_id"])
        assert (await _result(registry, parent, cancelled))["status"] == "cancelled"
        assert (await registry.get_task_result(parent, cancelled["agent_id"]))["status"] == "cancelled"
        free_one.set()
        await _wait(first_started)
        assert (await registry.get_task_result(parent, last["agent_id"]))["status"] == "queued"
    finally:
        free_one.set()
        release.set()
        await foreground
        batch_results = await batch
        results = await asyncio.gather(*(_result(registry, parent, t) for t in tickets))
        await parent.close()
    assert all(r["status"] == "completed" for r in results + batch_results)
    assert peak == limit and len(prompts) == limit + 2 and "never start" not in prompts
    assert prompts[-2:] == ["extra", "last"]
    assert not registry.list_active(parent)


@pytest.mark.asyncio
async def test_late_steers_cross_one_boundary_and_old_stop_cannot_cancel_successor(monkeypatch):
    registry, parent = SubagentRegistry(), _parent()
    ready, finish, closing, closed, resumed, release = (Event() for _ in range(6))
    prompts = []
    close = Agent.close

    async def stream(child, prompt, config=None):
        prompts.append(prompt)
        child._begin_steer_window()
        try:
            if len(prompts) == 1:
                child.steer("internal deadline", automated=True, source="wrap_up")
                ready.set()
                await _wait(finish)
            else:
                resumed.set()
                await _wait(release)
            yield RunResponse(content="done")
        finally:
            child._end_steer_window()

    async def hold_close(child, **kwargs):
        if child is not parent and len(prompts) == 1:
            closing.set()
            await _wait(closed)
        await close(child, **kwargs)

    monkeypatch.setattr(Agent, "run_stream", stream)
    monkeypatch.setattr(Agent, "close", hold_close)
    first = await registry.spawn(parent, "original", background=True)
    agent_id = first["agent_id"]
    try:
        await _wait(ready)
        assert (await registry.send_input(parent, agent_id, "first correction"))["delivery"] == "steered"
        finish.set()
        await _wait(closing)
        assert (await registry.send_input(parent, agent_id, "second correction"))["delivery"] == "queued"
        closed.set()
        previous = await _result(registry, parent, first)
        await _wait(resumed)
        assert previous["active_run_id"] == previous["continued_by_run_id"] != first["run_id"]
        assert registry.stop_task(parent, agent_id, first["run_id"])["status"] == "completed"
        release.set()
        result = await registry.get_task_result(parent, agent_id, wait=True, timeout=5)
        assert result["status"] == "completed" and result["run_id"] == previous["continued_by_run_id"]
        assert len(prompts) == 2 and "internal deadline" not in prompts[1]
        assert prompts[1].count("first correction") == prompts[1].count("second correction") == 1
        assert prompts[1].index("first correction") < prompts[1].index("second correction")
    finally:
        finish.set()
        closed.set()
        release.set()
        await parent.close()


@pytest.mark.asyncio
async def test_late_user_steer_crosses_boundary_into_next_run(monkeypatch):
    registry, parent = SubagentRegistry(), _parent()
    ready, finish, resumed, release = (Event() for _ in range(4))
    prompts = []
    notices = []
    parent._subagent_report_callback = notices.append

    async def stream(child, prompt, config=None):
        prompts.append(prompt)
        child._begin_steer_window()
        try:
            if len(prompts) == 1:
                child.steer("internal deadline", automated=True, source="wrap_up")
                ready.set()
                await _wait(finish)
            else:
                resumed.set()
                await _wait(release)
            yield RunResponse(content="done")
        finally:
            child._end_steer_window()

    monkeypatch.setattr(Agent, "run_stream", stream)
    first = await registry.spawn(parent, "original", background=True)
    agent_id = first["agent_id"]
    try:
        await _wait(ready)
        sent = await registry.send_input(parent, agent_id, "user follow-up", from_user=True)
        assert sent["delivery"] == "steered"
        finish.set()
        await _wait(resumed)
        release.set()
        result = await registry.get_task_result(parent, agent_id, wait=True, timeout=5)
        assert result["status"] == "completed"
        assert len(prompts) == 2
        assert "internal deadline" not in prompts[1]
        assert prompts[1].count("user follow-up") == 1
        # A purely user-driven continuation must not wake the parent.
        assert not notices
    finally:
        finish.set()
        release.set()
        await parent.close()


@pytest.mark.asyncio
async def test_wait_receives_each_report_once_and_suppresses_wake(monkeypatch):
    registry, parent = SubagentRegistry(), _parent()
    ready, report, finish = Event(), Event(), Event()
    notices = []
    parent._subagent_report_callback = notices.append

    async def stream(child, prompt, config=None):
        ready.set()
        await _wait(report)
        send = next(tool for tool in child.tools if callable(tool) and tool.__name__ == "report_to_parent")
        assert send("investigate ranking") == "Report recorded."
        assert "Duplicate" in send("investigate ranking")
        await _wait(finish)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    ticket = await registry.spawn(parent, "check", background=True)
    try:
        await _wait(ready)
        asyncio.get_running_loop().call_soon(report.set)
        snapshot = await _result(registry, parent, ticket)
        assert snapshot["reports"] == ["investigate ranking"] and "latest_report" not in snapshot
        snapshot = await registry.get_task_result(parent, ticket["agent_id"], wait=True, timeout=0)
        assert snapshot["wait_timed_out"] and "reports" not in snapshot
        asyncio.get_running_loop().call_soon(finish.set)
        assert (await _result(registry, parent, ticket))["result"] == "done"
        assert not notices
    finally:
        report.set()
        finish.set()
        await parent.close()


@pytest.mark.asyncio
async def test_queue_capacity_close_and_no_orphans(monkeypatch):
    parent, registry = _parent(limit=1), SubagentRegistry()
    started, cancelled = Event(), Event()

    async def stream(child, prompt, config=None):
        started.set()
        try:
            await asyncio.Event().wait()
            yield RunResponse(content="unreachable")
        finally:
            cancelled.set()

    monkeypatch.setattr(Agent, "run_stream", stream)
    first = await registry.spawn(parent, "hold", background=True)
    await _wait(started)
    try:
        for i in range(32):
            assert (await registry.spawn(parent, str(i), background=True))["status"] == "queued"
        assert (await registry.spawn(parent, "full", background=True))["status"] == "error"
    finally:
        await asyncio.wait_for(parent.close(), 5)
    assert cancelled.is_set() and not registry.list_active(parent)
    assert (await _result(registry, parent, first))["status"] == "cancelled"


@pytest.mark.asyncio
async def test_busy_writer_and_memory_only_eviction(tmp_path, monkeypatch):
    async def stream(child, prompt, config=None):
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    registry, parent = SubagentRegistry(), _parent(tmp_path)
    ticket = await registry.spawn(parent, "first")
    with writer_lock(Path(ticket["transcript_path"])):
        assert (await registry.send_input(parent, ticket["agent_id"], "again"))["status"] == "busy"
    await parent.close()
    memory = _parent()
    tickets = [await registry.spawn(memory, str(i)) for i in range(17)]
    assert all(not t["transcript_path"] for t in tickets)
    assert (await registry.send_input(memory, tickets[0]["agent_id"], "old"))["error"] == "context_unavailable"
    latest = await registry.send_input(memory, tickets[-1]["agent_id"], "again")
    assert (await _result(registry, memory, latest))["status"] == "completed"
    await memory.close()
    assert (await registry.send_input(memory, latest["agent_id"], "again"))["error"] == "context_unavailable"


@pytest.mark.asyncio
async def test_custom_type_resumes_with_current_tool_permissions(tmp_path, monkeypatch):
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path))], enable_session_log=False,
    )
    registry = SubagentRegistry()
    seen = []

    async def stream(child, prompt, config=None):
        seen.append((child.tool_config.permission_mode, any(isinstance(t, BuiltinFileTool) for t in child.tools)))
        yield RunResponse(content="ok")

    monkeypatch.setattr(Agent, "run_stream", stream)
    register_custom_subagent("release-investigator", "inspect builds", "Investigate.", allowed_tools=["read_file"])
    try:
        assert "release-investigator" in BuiltinTaskTool().get_system_prompt()
        first = await registry.spawn(parent, "check", agent_type="release-investigator", background=True)
        assert (await _result(registry, parent, first))["status"] == "completed"
        parent.disable_tool("read_file")
        parent.tool_config.permission_mode = "read-only"
        resumed = await registry.send_input(parent, first["agent_id"], "continue")
        result = await _result(registry, parent, resumed)
        assert result["subagent_type"] == "release-investigator" and result["status"] == "completed"
        assert seen == [("allow-all", True), ("read-only", False)]
    finally:
        await parent.close()
        unregister_custom_subagent("release-investigator")


def test_background_rebinds_file_tools_and_refuses_loop_bound_search(tmp_path):
    registry = SubagentRegistry()
    files = BuiltinFileTool(work_dir=str(tmp_path))
    child, = registry._select_child_tools([files], get_subagent_config("explore"), background=True)
    assert child is not files and child._file_locks is not files._file_locks
    custom = BuiltinWebSearchTool(search_fn=lambda q, n: "custom")
    with pytest.raises(ValueError, match="web_search"):
        registry._select_child_tools([custom], get_subagent_config("research"), background=True)


@pytest.mark.asyncio
async def test_send_input_falls_back_to_foreground_for_loop_bound_tools(tmp_path, monkeypatch):
    async def stream(child, prompt, config=None):
        yield RunResponse(content=f"saw:{prompt.splitlines()[-1]}")

    monkeypatch.setattr(Agent, "run_stream", stream)
    custom_search = BuiltinWebSearchTool(search_fn=lambda q, n: "custom")
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[custom_search],
        session_id="parent-research",
        session_base_dir=str(tmp_path / "sessions"),
    )
    registry = SubagentRegistry()
    try:
        first = await registry.spawn(parent, "initial search", agent_type="research", background=False)
        assert first["status"] == "completed"
        resumed = await registry.send_input(parent, first["agent_id"], "follow up search")
        assert resumed["status"] == "completed"
        assert "saw:follow up search" in resumed["content"]
    finally:
        await parent.close()


@pytest.mark.asyncio
async def test_drive_still_settles_on_base_exception(tmp_path, monkeypatch):
    async def crash(self, session, execution):
        raise KeyboardInterrupt("ctrl-c")

    registry, parent = SubagentRegistry(), _parent(tmp_path)
    monkeypatch.setattr(registry, "_execute", crash.__get__(registry, SubagentRegistry))
    with pytest.raises(KeyboardInterrupt):
        await registry.spawn(parent, "boom", background=False)
    assert registry.list_active(parent) == []
    await parent.close()


@pytest.mark.asyncio
async def test_get_task_result_clamps_excessive_timeout(tmp_path, monkeypatch):
    gate = asyncio.Event()
    seen_timeouts = []

    async def stream(child, prompt, config=None):
        await gate.wait()
        yield RunResponse(content="done")

    orig_wait_for = asyncio.wait_for

    async def spy_wait_for(aw, timeout=None):
        seen_timeouts.append(timeout)
        gate.set()
        return await orig_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(Agent, "run_stream", stream)
    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    registry, parent = SubagentRegistry(), _parent(tmp_path)
    try:
        ticket = await registry.spawn(parent, "work", background=True)
        await registry.get_task_result(parent, ticket["agent_id"], wait=True, timeout=86400)
        assert seen_timeouts and seen_timeouts[0] <= 3600
    finally:
        gate.set()
        await parent.close()


@pytest.mark.asyncio
async def test_continued_run_emits_end_before_successor_queued(tmp_path, monkeypatch):
    started, release_first = asyncio.Event(), asyncio.Event()
    turns = 0

    async def stream(child, prompt, config=None):
        nonlocal turns
        turns += 1
        if turns == 1:
            started.set()
            await asyncio.to_thread(lambda: None)
            while not release_first.is_set():
                await asyncio.sleep(0.01)
        yield RunResponse(content=f"turn-{turns}")

    monkeypatch.setattr(Agent, "run_stream", stream)
    events = []
    parent = _parent(tmp_path)
    parent._subagent_event_callback = events.append
    registry = SubagentRegistry()
    try:
        first = await registry.spawn(parent, "first", background=True)
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        # Force queued continuation rather than mid-run steer.
        child_session = registry._lookup(parent, first["agent_id"])
        child_session.active.child._end_steer_window()
        second = await registry.send_input(parent, first["agent_id"], "second")
        assert second["delivery"] == "queued"
        release_first.set()
        await _result(registry, parent, first)
        await asyncio.sleep(0.05)
        end_idx = next(i for i, e in enumerate(events) if e["type"] == "subagent.end" and e["run_id"] == first["run_id"])
        queued_idx = next(i for i, e in enumerate(events) if e["type"] == "subagent.queued" and e["run_id"] != first["run_id"])
        assert end_idx < queued_idx
    finally:
        release_first.set()
        await parent.close()


@pytest.mark.asyncio
async def test_background_completion_notice_spills_long_output_to_readable_file(tmp_path, monkeypatch):
    from agentica.compression.tool_result_storage import spilled_full_copy

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    long_answer = "HEAD_MARKER\n" + ("middle-line\n" * 400) + "TAIL_MARKER"
    assert len(long_answer) > 2000

    async def stream(child, prompt, config=None):
        yield RunResponse(content=long_answer)

    monkeypatch.setattr(Agent, "run_stream", stream)
    notices = []
    delivered = Event()

    def on_notice(text):
        notices.append(text)
        delivered.set()

    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path))],
        work_dir=str(tmp_path),
        session_id="parent-spill",
        enable_session_log=False,
    )
    parent._subagent_report_callback = on_notice
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "long output", background=True)
        await _wait(delivered)
        assert len(notices) == 1
        notice = notices[0]
        assert "<persisted-output>" in notice
        assert "Full output saved to:" in notice
        persisted_body = notice.split("\n", 1)[1]
        full_path = spilled_full_copy(persisted_body)
        assert full_path is not None
        assert Path(full_path).read_text(encoding="utf-8") == long_answer
        snapshot = await registry.get_task_result(parent, ticket["agent_id"], ticket["run_id"], wait=True, timeout=5)
        assert snapshot["result"] == long_answer
    finally:
        await parent.close()


@pytest.mark.asyncio
async def test_background_completion_notice_truncates_when_parent_cannot_read_files(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    long_answer = "A" * 5000

    async def stream(child, prompt, config=None):
        yield RunResponse(content=long_answer)

    monkeypatch.setattr(Agent, "run_stream", stream)
    notices = []
    delivered = Event()

    def on_notice(text):
        notices.append(text)
        delivered.set()

    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        work_dir=str(tmp_path),
        session_id="parent-no-read",
        enable_session_log=False,
    )
    parent._subagent_report_callback = on_notice
    registry = SubagentRegistry()
    try:
        await registry.spawn(parent, "long output no read", background=True)
        await _wait(delivered)
        assert len(notices) == 1
        assert "<truncated-output>" in notices[0]
        assert "Full output saved to:" not in notices[0]
        assert not list((tmp_path / "projects").rglob("*.txt"))
    finally:
        await parent.close()


@pytest.mark.asyncio
async def test_long_report_to_parent_is_accepted_and_spilled_to_file(tmp_path, monkeypatch):
    import json

    from agentica.compression.tool_result_storage import DEFAULT_MAX_RESULT_SIZE_CHARS, spilled_full_copy

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    long_report = "REPORT_START\n" + ("finding detail line\n" * 300) + "REPORT_END"
    huge_report = "HUGE_START\n" + ("X" * (DEFAULT_MAX_RESULT_SIZE_CHARS + 500)) + "\nHUGE_END"
    assert len(long_report) > 2000
    ready, finish = Event(), Event()
    events = []

    async def stream(child, prompt, config=None):
        send = next(tool for tool in child.tools if callable(tool) and tool.__name__ == "report_to_parent")
        assert send(long_report) == "Report recorded."
        assert send(huge_report) == "Report recorded."
        ready.set()
        await _wait(finish)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path)), BuiltinTaskTool()],
        work_dir=str(tmp_path),
        session_id="parent-long-report",
        enable_session_log=False,
    )
    steered = []
    orig_steer = parent.steer

    def spy_steer(text, **kwargs):
        steered.append(text)
        return orig_steer(text, **kwargs)

    parent.steer = spy_steer
    parent._subagent_event_callback = events.append
    parent._begin_steer_window()
    task_tool = next(t for t in parent.tools if isinstance(t, BuiltinTaskTool))
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "long report", background=True)
        await _wait(ready)
        assert len(steered) == 2
        first_body = steered[0].split("\n", 1)[1]
        assert "<persisted-output>" in first_body
        first_path = spilled_full_copy(first_body)
        assert first_path is not None and Path(first_path).read_text(encoding="utf-8") == long_report

        msg_events = [e for e in events if e["type"] == "subagent.message"]
        assert len(msg_events) == 2 and all(len(e["message"]) <= 2000 for e in msg_events)

        raw_snapshot = await task_tool.get_task_result(ticket["agent_id"], ticket["run_id"], wait=False)
        snapshot = json.loads(raw_snapshot)
        assert "<persisted-output>" in snapshot["latest_report"]
        latest_path = spilled_full_copy(snapshot["latest_report"])
        assert latest_path is not None and Path(latest_path).read_text(encoding="utf-8") == huge_report
        # Deduplication: huge_report steered once + queried via latest_report creates one file, not two.
        second_path = spilled_full_copy(steered[1].split("\n", 1)[1])
        assert latest_path == second_path
        assert len(list((tmp_path / "projects").rglob("*.txt"))) == 2
    finally:
        finish.set()
        parent._end_steer_window()
        await parent.close()


@pytest.mark.asyncio
async def test_wait_get_task_result_spills_oversized_reports_list(tmp_path, monkeypatch):
    import json

    from agentica.compression.tool_result_storage import DEFAULT_MAX_RESULT_SIZE_CHARS, spilled_full_copy

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    huge_report = "WAIT_REPORT_START\n" + ("Y" * (DEFAULT_MAX_RESULT_SIZE_CHARS + 500)) + "\nWAIT_REPORT_END"
    send_gate, finish = Event(), Event()

    async def stream(child, prompt, config=None):
        await _wait(send_gate)
        send = next(tool for tool in child.tools if callable(tool) and tool.__name__ == "report_to_parent")
        assert send(huge_report) == "Report recorded."
        await _wait(finish)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path)), BuiltinTaskTool()],
        work_dir=str(tmp_path),
        session_id="parent-wait-spill",
        enable_session_log=False,
    )
    task_tool = next(t for t in parent.tools if isinstance(t, BuiltinTaskTool))
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "wait oversized report", background=True)
        asyncio.get_running_loop().call_later(0.02, send_gate.set)
        raw = await task_tool.get_task_result(ticket["agent_id"], ticket["run_id"], wait=True, timeout=5)
        payload = json.loads(raw)
        assert len(payload["reports"]) == 1
        assert "<persisted-output>" in payload["reports"][0]
        saved_path = spilled_full_copy(payload["reports"][0])
        assert saved_path is not None and Path(saved_path).read_text(encoding="utf-8") == huge_report
    finally:
        send_gate.set()
        finish.set()
        await parent.close()


@pytest.mark.asyncio
async def test_notice_still_spills_when_output_quotes_persisted_tag(tmp_path, monkeypatch):
    from agentica.compression.tool_result_storage import spilled_full_copy

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    quoted_answer = (
        "Found <persisted-output>quoted in code review</persisted-output> inside module.\n"
        + ("detail line\n" * 400)
        + "END_MARKER"
    )
    assert len(quoted_answer) > 2000

    async def stream(child, prompt, config=None):
        yield RunResponse(content=quoted_answer)

    monkeypatch.setattr(Agent, "run_stream", stream)
    notices = []
    delivered = Event()
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path))],
        work_dir=str(tmp_path),
        session_id="parent-quoted-tag",
        enable_session_log=False,
    )
    parent._subagent_report_callback = lambda t: (notices.append(t), delivered.set())
    registry = SubagentRegistry()
    try:
        await registry.spawn(parent, "quoted tag", background=True)
        await _wait(delivered)
        assert len(notices) == 1
        body = notices[0].split("\n", 1)[1]
        assert body.startswith("<persisted-output>\n")
        assert len(notices[0]) < 4000
        full_path = spilled_full_copy(body)
        assert full_path is not None and Path(full_path).read_text(encoding="utf-8") == quoted_answer
    finally:
        await parent.close()


@pytest.mark.asyncio
async def test_multiline_spilled_report_is_readable_via_read_file_and_truncates_without_reader(tmp_path, monkeypatch):
    import json

    from agentica.compression.tool_result_storage import DEFAULT_MAX_RESULT_SIZE_CHARS, spilled_full_copy

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    multiline_report = "\n".join(f"line-{i:04d}: finding payload" for i in range(2500))
    assert len(multiline_report) > DEFAULT_MAX_RESULT_SIZE_CHARS
    send_gate, finish = Event(), Event()

    async def stream(child, prompt, config=None):
        await _wait(send_gate)
        send = next(tool for tool in child.tools if callable(tool) and tool.__name__ == "report_to_parent")
        assert send(multiline_report) == "Report recorded."
        await _wait(finish)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    file_tool = BuiltinFileTool(work_dir=str(tmp_path))
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[file_tool, BuiltinTaskTool()],
        work_dir=str(tmp_path),
        session_id="parent-read-back",
        enable_session_log=False,
    )
    task_tool = next(t for t in parent.tools if isinstance(t, BuiltinTaskTool))
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "multiline report", background=True)
        asyncio.get_running_loop().call_later(0.02, send_gate.set)
        payload = json.loads(await task_tool.get_task_result(ticket["agent_id"], ticket["run_id"], wait=True, timeout=5))
        saved_path = spilled_full_copy(payload["reports"][0])
        assert saved_path is not None
        first_half = await file_tool.read_file(saved_path, offset=0, limit=1500)
        second_half = await file_tool.read_file(saved_path, offset=1500, limit=1500)
        assert "line-0000: finding payload" in first_half
        assert "line-2499: finding payload" in second_half
    finally:
        send_gate.set()
        finish.set()
        await parent.close()

    # Non-recoverable parent gets <truncated-output> on get_task_result without writing spill files.
    send_gate.clear()
    finish.clear()
    no_reader_parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinTaskTool()],
        work_dir=str(tmp_path),
        session_id="parent-no-reader-get",
        enable_session_log=False,
    )
    no_reader_task_tool = next(t for t in no_reader_parent.tools if isinstance(t, BuiltinTaskTool))
    try:
        ticket = await registry.spawn(no_reader_parent, "multiline no reader", background=True)
        asyncio.get_running_loop().call_later(0.02, send_gate.set)
        payload = json.loads(
            await no_reader_task_tool.get_task_result(ticket["agent_id"], ticket["run_id"], wait=True, timeout=5)
        )
        assert "<truncated-output>" in payload["reports"][0]
        assert "Full output saved to:" not in payload["reports"][0]
    finally:
        send_gate.set()
        finish.set()
        await no_reader_parent.close()


@pytest.mark.asyncio
async def test_foreground_explore_delayed_send_input_continues_with_tools(tmp_path, monkeypatch):
    """Issue 1: foreground explore/code/research must survive _settle continued_from follow-up."""
    from agentica.tools.builtin.execute_tool import BuiltinExecuteTool
    from agentica.tools.builtin.file_tool import BuiltinFileTool

    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    registry = SubagentRegistry()
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path)), BuiltinExecuteTool(work_dir=str(tmp_path))],
        work_dir=str(tmp_path),
        session_id="parent-fg-explore",
        enable_session_log=False,
    )
    parent._subagent_report_callback = lambda _t: None
    calls = []
    first_started, allow_finish = Event(), Event()
    followup_done = Event()

    async def stream(child, prompt, config=None):
        child._begin_steer_window()
        if child._on_steer_ready:
            child._on_steer_ready()
        tool_names = [
            fn_name
            for t in (child.tools or [])
            for fn_name in (t.functions.keys() if hasattr(t, "functions") else [getattr(t, "__name__", "")])
        ]
        calls.append((prompt, sorted(tool_names)))
        if len(calls) == 1:
            first_started.set()
            await _wait(allow_finish)
            # Keep the steer un-drained so _drive puts it back into session.pending for _settle.
            child._end_steer_window()
            yield RunResponse(content="read a.txt")
        else:
            followup_done.set()
            child._end_steer_window()
            yield RunResponse(content="read b.txt")

    monkeypatch.setattr(Agent, "run_stream", stream)
    try:
        async def trigger_late_followup():
            await _wait(first_started)
            # Wait until child has entered running state, queue a steer that won't be drained
            # (since mock run_stream finishes without calling _drain_steer).
            owner = owner_of(parent)
            session = next(s for s in registry._sessions.values() if s.owner == owner)
            receipt = await registry.send_input(parent, session.agent_id, "also check b.txt")
            assert receipt["delivery"] == "steered"
            allow_finish.set()

        sender = asyncio.create_task(trigger_late_followup())
        first = await registry.spawn(parent, "check a.txt", agent_type="explore", background=False)
        await sender
        assert first["status"] == "completed"
        await _wait(followup_done)
        first_snap = await registry.get_task_result(parent, first["agent_id"], first["run_id"])
        assert first_snap["continued_by_run_id"]
        snap = await registry.get_task_result(
            parent, first["agent_id"], first_snap["continued_by_run_id"], wait=True, timeout=5,
        )
        assert snap["status"] == "completed", snap
        assert snap["result"] == "read b.txt"
        assert len(calls) == 2
        assert {"read_file", "glob", "grep", "execute"}.issubset(set(calls[1][1]))
    finally:
        allow_finish.set()
        await parent.close()


@pytest.mark.asyncio
async def test_report_to_parent_falls_back_to_callback_when_parent_turn_ended(tmp_path, monkeypatch):
    """Issue 3: report_to_parent must reach parent._subagent_report_callback when parent is idle."""
    notices = []
    delivered = Event()
    release = Event()

    async def stream(child, prompt, config=None):
        send = next(tool for tool in child.tools if callable(tool) and tool.__name__ == "report_to_parent")
        assert send("blocker: fixture missing") == "Report recorded."
        await _wait(release)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        work_dir=str(tmp_path),
        session_id="parent-idle-report",
        enable_session_log=False,
    )
    parent._subagent_report_callback = lambda text: (notices.append(text), delivered.set())
    registry = SubagentRegistry()
    try:
        assert not parent._running
        await registry.spawn(parent, "report while parent idle", background=True)
        await _wait(delivered)
        assert len(notices) == 1
        assert "blocker: fixture missing" in notices[0]
    finally:
        release.set()
        await parent.close()


@pytest.mark.asyncio
async def test_report_to_parent_does_not_double_deliver_when_waiter_enters_during_spill(tmp_path, monkeypatch):
    """Minor: entering get_task_result(wait=True) during spill I/O must not duplicate a steered report."""
    from agentica.subagents import runtime as subagent_runtime

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    long_report = "L" * 2500
    report_done = Event()
    finish = Event()
    waiter_result = {}

    parent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="mock"),
        tools=[BuiltinFileTool(work_dir=str(tmp_path))],
        work_dir=str(tmp_path),
        session_id="parent-no-double-deliver",
        enable_session_log=False,
    )
    parent._begin_steer_window()
    registry = SubagentRegistry()
    orig_spill = subagent_runtime.maybe_persist_agent_result
    entered = Event()

    def spy_spill(*args, **kwargs):
        entered.set()
        time.sleep(0.05)
        return orig_spill(*args, **kwargs)

    monkeypatch.setattr(subagent_runtime, "maybe_persist_agent_result", spy_spill)

    async def stream(child, prompt, config=None):
        send = next(tool for tool in child.tools if callable(tool) and tool.__name__ == "report_to_parent")
        assert send(long_report) == "Report recorded."
        report_done.set()
        await _wait(finish)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)
    try:
        ticket = await registry.spawn(parent, "race spill and waiter", background=True)
        await asyncio.to_thread(entered.wait, 5)
        waiter_result["snap"] = await registry.get_task_result(
            parent, ticket["agent_id"], ticket["run_id"], wait=True, timeout=0.08,
        )
        await _wait(report_done)
        steered = parent._drain_steer()
        assert len(steered) == 1
        assert "reports" not in waiter_result["snap"]
    finally:
        finish.set()
        parent._end_steer_window()
        await parent.close()
