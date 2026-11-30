# -*- coding: utf-8 -*-
"""Tests for P1-2: PersistentPythonTool (NDJSON REPL workbench) & Layer 0 programmatic hint."""
import sys
import pytest

from agentica.compression.tool_result_storage import (
    _build_persisted_message,
    can_recover_spill,
)
from agentica.tools.persistent_python_tool import PersistentPythonTool


@pytest.mark.asyncio
async def test_persistent_python_state_top_level_await_and_reset(tmp_path):
    tool = PersistentPythonTool(work_dir=str(tmp_path))
    try:
        r1 = await tool.run_python("x = 21\ny = x * 2\ny")
        assert "[result]" in r1
        assert "42" in r1

        # Variable survives across calls
        r2 = await tool.run_python("print(f'val={y}')\ny + 8")
        assert "val=42" in r2
        assert "50" in r2

        # Low-level fd 1 writes do not corrupt NDJSON protocol framing
        r3 = await tool.run_python("import os\nos.write(1, b'raw-fd1\\n')\nos.write(2, b'raw-fd2\\n')\n123")
        assert "raw-fd1" in r3
        assert "raw-fd2" in r3
        assert "123" in r3

        # Top-level await works cleanly
        r4 = await tool.run_python("import asyncio\nawait asyncio.sleep(0.01)\n'awaited-ok'")
        assert "'awaited-ok'" in r4

        # Reset clears namespace
        r5 = await tool.run_python("x", reset=True)
        assert "[error]" in r5
        assert "NameError" in r5
    finally:
        await tool.close()


@pytest.mark.asyncio
async def test_persistent_python_timeout_cleans_up_without_unraisable_and_recovers(tmp_path):
    unraisable_events = []
    orig_hook = sys.unraisablehook

    def capture_hook(args):
        unraisable_events.append(args)

    sys.unraisablehook = capture_hook
    tool = PersistentPythonTool(work_dir=str(tmp_path), default_timeout=1)
    try:
        await tool.run_python("sentinel = 'alive'")
        r_timeout = await tool.run_python("import time\ntime.sleep(10)", timeout=1)
        assert "timed out" in r_timeout.lower()

        # Worker cleanly restarts on next call; prior state was cleared
        r_after = await tool.run_python("1 + 1")
        assert "2" in r_after
        r_gone = await tool.run_python("sentinel")
        assert "NameError" in r_gone
    finally:
        await tool.close()
        sys.unraisablehook = orig_hook

    assert unraisable_events == []


@pytest.mark.asyncio
async def test_persistent_python_clone_isolates_state(tmp_path):
    t1 = PersistentPythonTool(work_dir=str(tmp_path))
    t2 = t1.clone()
    try:
        await t1.run_python("shared = 999")
        r2 = await t2.run_python("shared")
        assert "NameError" in r2
    finally:
        await t1.close()
        await t2.close()


def test_layer0_spill_hint_mentions_programmatic_inspection_and_run_python_recovers():
    assert can_recover_spill(["run_python"]) is True
    msg = _build_persisted_message("/tmp/out.json", "x" * 5000)
    assert "read_file" in msg
    assert "Python script" in msg
    assert "run_python" in msg


def test_persistent_python_persists_across_separate_asyncio_run_loops(tmp_path):
    """CLI turns each run in a fresh asyncio.run() loop; REPL state must survive."""
    import asyncio

    unraisable_events = []
    orig_hook = sys.unraisablehook
    sys.unraisablehook = lambda args: unraisable_events.append(args)

    tool = PersistentPythonTool(work_dir=str(tmp_path))
    try:
        r1 = asyncio.run(tool.run_python("turn_state = [10, 20, 30]\nlen(turn_state)"))
        assert "3" in r1
        # Second independent event loop (next CLI turn)
        r2 = asyncio.run(tool.run_python("sum(turn_state)"))
        assert "60" in r2
    finally:
        tool.close_sync()
        sys.unraisablehook = orig_hook

    assert unraisable_events == []


def test_goal_mode_only_default_attachment_and_clean_detach(tmp_path, monkeypatch):
    """PersistentPythonTool is built into Goal mode only, never non-goal DeepAgent."""
    import asyncio
    from agentica.agent import Agent
    from agentica.agent.config import ToolConfig
    from agentica.agent.deep import DeepAgent
    from agentica.model.openai import OpenAIChat
    from agentica.tools.goal_tool import GoalTool

    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))

    # 1. Plain DeepAgent must NOT mount PersistentPythonTool by default
    deep = DeepAgent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="test-key"),
        work_dir=str(tmp_path),
        tool_config=ToolConfig(auto_load_mcp=False),
        enable_session_log=False,
    )
    assert not any(isinstance(t, PersistentPythonTool) for t in (deep.tools or []))

    # 2. Goal mode attaches both GoalTool and goal-managed PersistentPythonTool (idempotently)
    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="test-key"),
        work_dir=str(tmp_path),
        enable_session_log=False,
    )
    assert not any(isinstance(t, PersistentPythonTool) for t in (agent.tools or []))

    agent.enable_goal_tool()
    agent.enable_goal_tool()  # idempotent
    goal_tools = [t for t in (agent.tools or []) if isinstance(t, GoalTool)]
    repl_tools = [t for t in (agent.tools or []) if isinstance(t, PersistentPythonTool)]
    assert len(goal_tools) == 1
    assert len(repl_tools) == 1
    assert repl_tools[0]._goal_managed is True

    # Start the REPL subprocess, then detach — subprocess must terminate cleanly
    out = asyncio.run(repl_tools[0].run_python("k = 7\nk * 6"))
    assert "42" in out
    proc = repl_tools[0]._process
    assert proc is not None and proc.poll() is None

    agent.detach_goal_tool()
    assert not any(isinstance(t, GoalTool) for t in (agent.tools or []))
    assert not any(isinstance(t, PersistentPythonTool) for t in (agent.tools or []))
    assert proc.poll() is not None

    # 3. User-supplied PersistentPythonTool is NOT duplicated or removed by goal detach
    user_repl = PersistentPythonTool(work_dir=str(tmp_path))
    agent.tools = [user_repl]
    agent.enable_goal_tool()
    repl_tools = [t for t in agent.tools if isinstance(t, PersistentPythonTool)]
    assert repl_tools == [user_repl]
    agent.detach_goal_tool()
    assert agent.tools == [user_repl]

    # 4. Can explicitly disable REPL for a goal
    agent2 = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="test-key"),
        work_dir=str(tmp_path),
        enable_session_log=False,
    )
    agent2.enable_goal_tool(include_python_repl=False)
    assert any(isinstance(t, GoalTool) for t in (agent2.tools or []))
    assert not any(isinstance(t, PersistentPythonTool) for t in (agent2.tools or []))


def test_run_python_docstring_distinguishes_from_execute_and_file_tools():
    tool = PersistentPythonTool()
    doc = tool.functions["run_python"].description or tool.run_python.__doc__ or ""
    assert "execute" in doc
    assert "read_file" in doc
    assert "stateful" in doc.lower() or "persist" in doc.lower()

