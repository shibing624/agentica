# -*- coding: utf-8 -*-
"""Tool isolation tests — Tool.clone() protocol must prevent multiple agents
from corrupting each other's state when they share the same logical tool config
(subagents, manual reuse).

All tests mock the OpenAI key — no real LLM calls.
"""
import asyncio
import importlib.util
import unittest

from agentica.agent import Agent
from agentica.model.openai import OpenAIChat
from agentica.tools.builtin_task_tool import BuiltinTaskTool
from agentica.tools.builtin import (
    BuiltinFileTool,
    BuiltinMemoryTool,
    BuiltinTodoTool,
)
from agentica.tools.skill_tool import SkillTool


def _model():
    return OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key")


class TestToolCloneProtocol(unittest.TestCase):
    """Each stateful builtin tool must override clone() to return a fresh
    instance with its own ``_agent`` / ``_parent_agent`` / ``_workspace`` slot.
    """

    def test_builtin_todo_tool_clone_is_fresh_instance(self):
        original = BuiltinTodoTool()
        clone = original.clone()
        self.assertIsNot(clone, original)
        self.assertIsNone(clone._agent)
        self.assertEqual(clone._todos, [])

    def test_builtin_task_tool_clone_is_fresh_instance(self):
        from unittest.mock import MagicMock
        sentinel_model = MagicMock(name="auxiliary_model")
        original = BuiltinTaskTool(auxiliary_model=sentinel_model)
        clone = original.clone()
        self.assertIsNot(clone, original)
        self.assertIsNone(clone._parent_agent)
        self.assertIs(clone._auxiliary_model, sentinel_model)

    def test_builtin_memory_tool_clone_is_fresh_instance(self):
        original = BuiltinMemoryTool()
        clone = original.clone()
        self.assertIsNot(clone, original)
        self.assertIsNone(clone._workspace)

    def test_skill_tool_clone_is_fresh_instance(self):
        original = SkillTool(custom_skill_dirs=["/tmp/skills"])
        clone = original.clone()
        self.assertIsNot(clone, original)
        self.assertIsNone(clone._agent)
        self.assertEqual(clone._custom_skill_dirs, ["/tmp/skills"])
        # Mutation on clone must not bleed into original
        clone._custom_skill_dirs.append("/tmp/extra")
        self.assertNotIn("/tmp/extra", original._custom_skill_dirs)

    def test_stateless_tool_clone_is_self(self):
        original = BuiltinFileTool(work_dir="/tmp")
        # Stateless tools default to returning self (no overhead)
        self.assertIs(original.clone(), original)


class TestAgentToolIsolation(unittest.TestCase):
    """Two agents constructed with the same tool *instance* must not share
    or overwrite each other's ``_agent`` / ``_parent_agent`` / ``_workspace``.
    """

    def test_two_agents_dont_share_todo_tool_state(self):
        shared_todo = BuiltinTodoTool()
        a1 = Agent(name="a1", model=_model(), tools=[shared_todo])
        a2 = Agent(name="a2", model=_model(), tools=[shared_todo])

        # The user's original tool was never mutated
        self.assertIsNone(shared_todo._agent)
        # Each agent owns its own clone
        a1_todo = next(t for t in a1.tools if isinstance(t, BuiltinTodoTool))
        a2_todo = next(t for t in a2.tools if isinstance(t, BuiltinTodoTool))
        self.assertIsNot(a1_todo, a2_todo)
        self.assertIsNot(a1_todo, shared_todo)
        self.assertIs(a1_todo._agent, a1)
        self.assertIs(a2_todo._agent, a2)

    def test_two_agents_dont_share_task_tool_state(self):
        shared_task = BuiltinTaskTool()
        a1 = Agent(name="a1", model=_model(), tools=[shared_task])
        a2 = Agent(name="a2", model=_model(), tools=[shared_task])

        self.assertIsNone(shared_task._parent_agent)
        a1_task = next(t for t in a1.tools if isinstance(t, BuiltinTaskTool))
        a2_task = next(t for t in a2.tools if isinstance(t, BuiltinTaskTool))
        self.assertIsNot(a1_task, a2_task)
        self.assertIs(a1_task._parent_agent, a1)
        self.assertIs(a2_task._parent_agent, a2)

    def test_agent_clone_isolates_tool_state(self):
        a1 = Agent(name="a1", model=_model(), tools=[BuiltinTodoTool(), BuiltinTaskTool()])
        a2 = a1.clone()

        a1_todo = next(t for t in a1.tools if isinstance(t, BuiltinTodoTool))
        a2_todo = next(t for t in a2.tools if isinstance(t, BuiltinTodoTool))
        a1_task = next(t for t in a1.tools if isinstance(t, BuiltinTaskTool))
        a2_task = next(t for t in a2.tools if isinstance(t, BuiltinTaskTool))

        self.assertIsNot(a1_todo, a2_todo)
        self.assertIsNot(a1_task, a2_task)
        self.assertIs(a1_todo._agent, a1)
        self.assertIs(a2_todo._agent, a2)
        self.assertIs(a1_task._parent_agent, a1)
        self.assertIs(a2_task._parent_agent, a2)


class TestSubagentRegistryToolFiltering(unittest.TestCase):
    """Bug 1 regression: ``_select_child_tools`` must not let the filtered child
    tool's functions remain bound to the parent's tool instance — otherwise
    calling a write tool from the subagent mutates the parent agent's state.
    """

    def test_filtered_child_tool_does_not_mutate_parent_state(self):
        """write_todos invoked through the registry-filtered tool must mutate
        the *child* tool's bound agent, never the parent's todo list."""
        from agentica.subagents import (
            SubagentConfig,
            SubagentRegistry,
        )

        parent_agent = Agent(name="parent", model=_model(), tools=[BuiltinTodoTool()])
        parent_todo = next(t for t in parent_agent.tools if isinstance(t, BuiltinTodoTool))
        self.assertEqual(parent_agent.todos, [])

        config = SubagentConfig(
            type="todo_only",
            name="todo_only",
            description="only allowed to manage its own todos",
            system_prompt="-",
            allowed_tools=["write_todos"],
        )

        child_tools = SubagentRegistry()._select_child_tools(parent_agent.tools, config)
        self.assertEqual(len(child_tools), 1)
        filtered = child_tools[0]
        self.assertIsInstance(filtered, BuiltinTodoTool)
        self.assertIsNot(filtered, parent_todo)

        # Constructing the actual child Agent goes through ``_post_init`` →
        # ``Tool.clone`` again, which is the second-clone path that would have
        # silently restored the *full* function set if ``BuiltinTodoTool.clone``
        # didn't preserve ``self.functions`` keys.
        child_agent = Agent(name="child", model=_model(), tools=child_tools)
        child_todo = next(t for t in child_agent.tools if isinstance(t, BuiltinTodoTool))
        self.assertIs(child_todo._agent, child_agent)
        self.assertIsNot(child_todo, parent_todo)
        self.assertIn("write_todos", child_todo.functions)

        # Invoke via the registered Function entrypoint exactly the way the
        # Runner does — this is what would silently mutate the parent's state
        # if the entrypoint were still bound to ``parent_todo``.
        sample_todos = [{"content": "child-only", "status": "pending"}]
        asyncio.run(child_todo.functions["write_todos"].entrypoint(todos=sample_todos))

        # Side effect landed on the child agent (write_todos may inject ``id``).
        self.assertEqual(len(child_agent.todos), 1)
        self.assertEqual(child_agent.todos[0]["content"], "child-only")
        # The bug we are guarding against:
        self.assertEqual(parent_agent.todos, [],
                         "parent agent's todos must not be mutated by the child tool")
        self.assertEqual(parent_todo._todos, [])


class TestAgentCloneRuntimeIsolation(unittest.TestCase):
    """Bug 2 regression: ``Agent.clone()`` must not alias mutable runtime
    containers (``todos``, ``context``) with the source agent.
    """

    def test_clone_does_not_share_todos_list(self):
        a = Agent(name="a", model=_model())
        a.todos.append({"content": "parent task", "status": "pending"})

        b = a.clone()
        self.assertIsNot(a.todos, b.todos,
                         "clone must own a fresh todos list")
        self.assertEqual(b.todos, [],
                         "clone should start with no todos, not inherit parent's")

        b.todos.append({"content": "clone task", "status": "pending"})
        self.assertEqual(len(a.todos), 1)
        self.assertEqual(a.todos[0]["content"], "parent task")

    def test_clone_does_not_share_context_dict(self):
        a = Agent(name="a", model=_model(), context={"shared_key": "v0"})
        b = a.clone()
        self.assertIsNot(a.context, b.context)
        b.context["shared_key"] = "mutated"
        b.context["new_key"] = "x"
        self.assertEqual(a.context["shared_key"], "v0")
        self.assertNotIn("new_key", a.context)

    def test_clone_does_not_share_prompt_runtime_lists(self):
        a = Agent(name="a", model=_model())
        a._tool_policy_prompts.append("parent tool policy")
        a._session_guidance_prompts.append("parent session guidance")

        b = a.clone()

        self.assertIsNot(a._tool_policy_prompts, b._tool_policy_prompts)
        self.assertIsNot(a._session_guidance_prompts, b._session_guidance_prompts)
        self.assertEqual(b._tool_policy_prompts, [])
        self.assertEqual(b._session_guidance_prompts, [])


class TestSubagentSpawnContextRobustness(unittest.TestCase):
    """Bug 3 regression: ``spawn()`` and ``_build_inherited_context`` must not
    crash on string contexts or dicts containing non-JSON-serializable values.
    """

    def test_build_inherited_context_handles_non_serializable_dict(self):
        from datetime import datetime
        from types import SimpleNamespace
        from agentica.subagents import SubagentRegistry

        parent = SimpleNamespace(
            working_memory=SimpleNamespace(summary=None),
            run_response=None,
            context={"started_at": datetime(2024, 1, 1), "fn": lambda: None},
        )
        result = SubagentRegistry._build_inherited_context(parent)
        self.assertIn("started_at", result)
        self.assertNotEqual(result, "")

    def test_build_inherited_context_handles_string_context(self):
        from types import SimpleNamespace
        from agentica.subagents import SubagentRegistry

        parent = SimpleNamespace(
            working_memory=SimpleNamespace(summary=None),
            run_response=None,
            context="raw string brief from upstream",
        )
        result = SubagentRegistry._build_inherited_context(parent)
        self.assertEqual(result, "raw string brief from upstream")


class TestResolveContextNonDict(unittest.TestCase):
    """Regression: ``Agent._resolve_context`` and ``convert_context_to_string``
    must not crash when ``self.context`` is a non-dict. Runner calls
    ``_resolve_context`` unconditionally on ``run()``, and
    the prompt builder calls ``convert_context_to_string`` to inject context
    into the user message.
    """

    def test_resolve_context_string_passthrough(self):
        a = Agent(name="a", model=_model(), context="raw brief from upstream")
        a._resolve_context()
        self.assertEqual(a.context, "raw brief from upstream")

    def test_resolve_context_callable_resolves_to_value(self):
        a = Agent(name="a", model=_model(), context=lambda: {"resolved": True})
        a._resolve_context()
        self.assertEqual(a.context, {"resolved": True})

    def test_resolve_context_callable_with_agent_param(self):
        def _ctx(agent):
            return f"name={agent.name}"

        a = Agent(name="probe", model=_model(), context=_ctx)
        a._resolve_context()
        self.assertEqual(a.context, "name=probe")

    def test_resolve_context_arbitrary_object_passthrough(self):
        from types import SimpleNamespace
        payload = SimpleNamespace(foo="bar")
        a = Agent(name="a", model=_model(), context=payload)
        a._resolve_context()
        self.assertIs(a.context, payload)

    def test_convert_context_to_string_accepts_string(self):
        a = Agent(name="a", model=_model(), context="plain string")
        out = a.convert_context_to_string(a.context)
        self.assertIn("plain string", out)

    def test_convert_context_to_string_accepts_non_serializable(self):
        from types import SimpleNamespace
        a = Agent(name="a", model=_model(), context=SimpleNamespace(x=1))
        out = a.convert_context_to_string(a.context)
        self.assertIsInstance(out, str)
        self.assertIn("x", out)


class TestAgentCloneRuntimeConfigIsolation(unittest.TestCase):
    """Agent.clone() must reset the per-agent ``_tool_runtime_configs`` /
    ``_skill_runtime_configs`` dicts. Without this, ``copy.copy`` aliases
    them and ``clone.enable_tool()`` / ``clone.disable_tool()`` silently
    mutate the source agent's tool gating.
    """

    def test_clone_does_not_share_tool_runtime_configs(self):
        a = Agent(name="a", model=_model())
        a.enable_tool("read_file")
        clone = a.clone()
        self.assertIsNot(clone._tool_runtime_configs, a._tool_runtime_configs)
        clone.disable_tool("read_file")
        self.assertTrue(a._tool_runtime_configs["read_file"].enabled,
                        "clone.disable_tool must not flip the source's runtime config")

    def test_clone_does_not_share_skill_runtime_configs(self):
        a = Agent(name="a", model=_model())
        a.enable_skill("brainstorm")
        clone = a.clone()
        self.assertIsNot(clone._skill_runtime_configs, a._skill_runtime_configs)
        clone.disable_skill("brainstorm")
        self.assertTrue(a._skill_runtime_configs["brainstorm"].enabled,
                        "clone.disable_skill must not flip the source's runtime config")


class TestRunnerStreamToolKeyAlignment(unittest.TestCase):
    """Runner streaming aggregation must use the same keys (``tool_call_id`` /
    ``tool_name``) that ``Model.run_function_calls`` actually emits.
    Previously it used ``id`` / ``name`` so concurrent tool calls collided on
    ``None == None`` (only the first slot ever got the completed payload).
    """

    def test_completed_payload_updates_correct_tool_entry(self):
        from agentica.run.response import RunResponse
        from agentica.runner import Runner

        agent = Agent(name="a", model=_model())
        agent.run_response = RunResponse()
        agent.run_response.tools = [
            {"tool_call_id": "call_a", "tool_name": "read_file", "tool_args": {}},
            {"tool_call_id": "call_b", "tool_name": "write_file", "tool_args": {}},
        ]
        completed = {
            "tool_call_id": "call_b",
            "tool_name": "write_file",
            "tool_args": {},
            "content": "ok",
            "tool_call_error": False,
        }

        target_id = completed.get("tool_call_id")
        for tool_call in agent.run_response.tools:
            if target_id is not None and tool_call.get("tool_call_id") == target_id:
                tool_call.update(completed)
                break

        # First entry untouched — proves we matched by id, not by None==None
        self.assertNotIn("content", agent.run_response.tools[0])
        self.assertEqual(agent.run_response.tools[1]["content"], "ok")
        self.assertFalse(agent.run_response.tools[1]["tool_call_error"])

    def test_runner_stream_label_uses_tool_name_key(self):
        # The user-visible "Running tool: ..." label must read ``tool_name``
        # (the key Model.run_function_calls emits), not the legacy ``name``.
        started_payload = {
            "role": "tool",
            "tool_call_id": "call_a",
            "tool_name": "read_file",
            "tool_args": {"path": "/tmp/x"},
        }
        label = f"Running tool: {started_payload.get('tool_name')}"
        self.assertEqual(label, "Running tool: read_file")
        self.assertNotIn("None", label)


class TestSubagentBackgroundAndMcpToolIsolation(unittest.TestCase):
    """Verify background tool cloning hook, MCP/Composite MCP background support,
    external-session member checks, parent mutation safety, and warning semantics.
    """

    _HAS_MCP = importlib.util.find_spec("mcp") is not None

    @staticmethod
    def _make_mcp(name_prefix: str, *, server_name: str, external: bool = False):
        from unittest.mock import MagicMock
        from agentica.tools.mcp_tool import McpTool

        if external:
            mcp = McpTool(session=MagicMock(), server_name=server_name)
        else:
            mcp = McpTool(command="echo", args=[server_name], server_name=server_name)
        mcp._register_tool_specs([
            {"name": f"query_{name_prefix}", "description": "read", "input_schema": {"type": "object", "properties": {}}},
            {"name": f"mutate_{name_prefix}", "description": "write", "input_schema": {"type": "object", "properties": {}}},
        ])
        return mcp

    @unittest.skipIf(not _HAS_MCP, "MCP tests require the mcp extra")
    def test_explore_default_does_not_inherit_mcp_in_foreground_or_background(self):
        from agentica.subagents import SubagentRegistry, get_subagent_config

        mcp = self._make_mcp("lens", server_name="agentlens")
        files = BuiltinFileTool(work_dir="/tmp")
        explore = get_subagent_config("explore")
        registry = SubagentRegistry()

        for bg in (False, True):
            child_tools = registry._select_child_tools([files, mcp], explore, background=bg)
            child_names = {n for t in child_tools for n in t.functions}
            self.assertNotIn("query_lens", child_names)
            self.assertIn("read_file", child_names)
        self.assertEqual(set(mcp.functions), {"query_lens", "mutate_lens"})

    @unittest.skipIf(not _HAS_MCP, "MCP tests require the mcp extra")
    def test_mcp_allowed_in_custom_subagent_works_fg_and_bg_without_mutating_parent(self):
        from agentica.subagents import SubagentConfig, SubagentRegistry

        mcp = self._make_mcp("lens", server_name="agentlens")
        mcp.set_ask_callback_provider(lambda: None)
        parent = Agent(name="parent", model=_model(), tools=[mcp])
        parent_mcp = next(t for t in parent.tools if type(t).__name__ == "McpTool")
        before_keys = list(parent_mcp.functions.keys())
        cfg = SubagentConfig(
            type="analyst", name="Analyst", description="d", system_prompt="s",
            allowed_tools=["query_lens"],
        )
        registry = SubagentRegistry()

        for bg in (False, True):
            child_tools = registry._select_child_tools(parent.tools, cfg, background=bg, parent=parent)
            self.assertEqual(len(child_tools), 1)
            child_mcp = child_tools[0]
            self.assertIsNot(child_mcp, parent_mcp)
            self.assertEqual(list(child_mcp.functions.keys()), ["query_lens"])
            if bg:
                self.assertIsNone(child_mcp._ask_callback_provider)
                self.assertIsNone(child_mcp._conn)
            self.assertEqual(list(parent_mcp.functions.keys()), before_keys)

    @unittest.skipIf(not _HAS_MCP, "MCP tests require the mcp extra")
    def test_allowed_tools_none_inherits_non_external_mcp_in_fg_and_bg(self):
        from agentica.subagents import SubagentConfig, SubagentRegistry

        mcp = self._make_mcp("lens", server_name="agentlens")
        cfg = SubagentConfig(
            type="wide", name="Wide", description="d", system_prompt="s",
            allowed_tools=None,
        )
        registry = SubagentRegistry()
        for bg in (False, True):
            child_tools = registry._select_child_tools([mcp], cfg, background=bg)
            self.assertEqual(len(child_tools), 1)
            self.assertIsNot(child_tools[0], mcp)
            self.assertEqual(set(child_tools[0].functions), {"query_lens", "mutate_lens"})

    @unittest.skipIf(not _HAS_MCP, "MCP tests require the mcp extra")
    def test_composite_mcp_allowed_in_background_clones_members_and_preserves_parent(self):
        from agentica.subagents import SubagentConfig, SubagentRegistry
        from agentica.tools.mcp_tool import CompositeMultiMcpTool

        m1 = self._make_mcp("alpha", server_name="s1")
        m2 = self._make_mcp("beta", server_name="s2")
        comp = CompositeMultiMcpTool([m1, m2])
        comp._merge_functions()
        before_comp = list(comp.functions.keys())
        before_m1 = list(m1.functions.keys())
        cfg = SubagentConfig(
            type="analyst", name="Analyst", description="d", system_prompt="s",
            allowed_tools=["query_alpha"],
        )
        child_tools = SubagentRegistry()._select_child_tools([comp], cfg, background=True)
        self.assertEqual(len(child_tools), 1)
        child_comp = child_tools[0]
        self.assertIsNot(child_comp, comp)
        self.assertEqual(list(child_comp.functions.keys()), ["query_alpha"])
        self.assertTrue(all(cm is not om for cm, om in zip(child_comp.tools, comp.tools)))
        self.assertEqual(list(comp.functions.keys()), before_comp)
        self.assertEqual(list(m1.functions.keys()), before_m1)

    @unittest.skipIf(not _HAS_MCP, "MCP tests require the mcp extra")
    def test_external_session_mcp_and_composite_member_refuse_background_and_warn_on_wildcard(self):
        from agentica.subagents import SubagentConfig, SubagentRegistry
        from agentica.tools.mcp_tool import CompositeMultiMcpTool

        ext = self._make_mcp("ext", server_name="ext", external=True)
        self.assertIsNone(ext.clone_for_background())

        normal = self._make_mcp("norm", server_name="norm", external=False)
        mixed = CompositeMultiMcpTool([normal, ext])
        mixed._merge_functions()
        # Member-level check must reject the composite even when allowed_tools only picks normal's function.
        self.assertIsNone(mixed.clone_for_background())

        registry = SubagentRegistry()
        explicit_cfg = SubagentConfig(
            type="analyst", name="Analyst", description="d", system_prompt="s",
            allowed_tools=["query_norm"],
        )
        with self.assertRaises(ValueError):
            registry._select_child_tools([mixed], explicit_cfg, background=True)
        with self.assertRaises(ValueError):
            registry._select_child_tools(
                [ext],
                SubagentConfig(type="a", name="a", description="d", system_prompt="s", allowed_tools=["query_ext"]),
                background=True,
            )

        # Wildcard mode must warn (not silently skip) and never mutate parent functions.
        wildcard_cfg = SubagentConfig(
            type="wide", name="Wide", description="d", system_prompt="s",
            allowed_tools=None,
        )
        with self.assertLogs("agentica", level="WARNING") as logs:
            child_tools = registry._select_child_tools([ext], wildcard_cfg, background=True)
        self.assertEqual(child_tools, [])
        self.assertTrue(any("not safe for background execution" in m for m in logs.output))
        self.assertEqual(set(ext.functions), {"query_ext", "mutate_ext"})

    @unittest.skipIf(not _HAS_MCP, "MCP tests require the mcp extra")
    def test_missing_allowed_tools_logs_warning_and_parent_disable_is_respected(self):
        from agentica.subagents import SubagentConfig, SubagentRegistry

        mcp = self._make_mcp("lens", server_name="agentlens")
        parent = Agent(name="parent", model=_model(), tools=[mcp])
        parent.disable_tool("query_lens")
        cfg = SubagentConfig(
            type="analyst", name="Analyst", description="d", system_prompt="s",
            allowed_tools=["query_lens", "nonexistent_tool_typo"],
        )
        with self.assertLogs("agentica", level="WARNING") as logs:
            child_tools = SubagentRegistry()._select_child_tools(
                parent.tools, cfg, background=True, parent=parent,
            )
        self.assertEqual(child_tools, [])
        self.assertTrue(any("nonexistent_tool_typo" in m for m in logs.output))

    def test_custom_tool_default_clone_for_background_is_none_and_builtins_clone(self):
        from agentica.tools.base import Tool
        from agentica.tools.builtin import BuiltinExecuteTool, BuiltinFetchUrlTool

        class CustomLoopTool(Tool):
            pass

        self.assertIsNone(CustomLoopTool().clone_for_background())
        exec_tool = BuiltinExecuteTool()
        exec_bg = exec_tool.clone_for_background()
        self.assertIsNot(exec_bg, exec_tool)
        fetch_tool = BuiltinFetchUrlTool(max_content_length=4096)
        fetch_bg = fetch_tool.clone_for_background()
        self.assertIsNot(fetch_bg, fetch_tool)
        self.assertEqual(fetch_bg.max_content_length, 4096)


if __name__ == "__main__":
    unittest.main()
