"""Tests for the stable `use_capability` proxy (Reasonix TOOL_CONTRACT.zh-CN.md
use_capability 移植) and McpTool defer_loading.

The proxy's provider-visible schema must be fixed (action + name + arguments),
so MCP/dynamic-skill inventory churn no longer cold-starts the prompt cache —
the whole point of extracting optional tools out of the top-level schema.
"""
import json
import unittest

from agentica.model.openai import OpenAIChat
from agentica.tools.base import FunctionCall, get_function_call
from agentica.tools.decorators import tool


def _build_agent_with_deferred():
    from agentica.agent import Agent
    from agentica.tools.use_capability_tool import UseCapabilityTool

    @tool(deferred=True)
    def get_weather(city: str) -> str:
        """Get the weather for a city.

        Args:
            city: City name.
        """
        return f"sunny in {city}"

    @tool(deferred=True)
    def ping_service() -> str:
        """Check health status without arguments."""
        return "pong"

    @tool(deferred=True)
    def query_trace(trace_id: str) -> str:
        """Fetch an observability trace by trace_id.

        Args:
            trace_id: Trace identifier.
        """
        return f"trace:{trace_id}"

    def direct_echo(text: str) -> str:
        """Echo text directly."""
        return text

    agent = Agent(
        name="CapabilityProxy",
        model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
        tools=[get_weather, ping_service, query_trace, direct_echo, UseCapabilityTool()],
    )
    agent.update_model()
    return agent


class TestUseCapabilityProxySchema(unittest.TestCase):
    def test_proxy_schema_is_fixed_closed_fields(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        self.assertEqual(
            set(fn.parameters["properties"].keys()),
            {"action", "name", "query", "arguments", "limit"},
        )
        # action is a closed enum -> schema cannot drift with inventory.
        self.assertEqual(
            fn.parameters["properties"]["action"]["enum"],
            ["search", "list", "inspect", "call", "decline"],
        )

    def test_deferred_tool_not_in_top_level_schema(self):
        agent = _build_agent_with_deferred()
        wire = agent.model.get_tools_for_api()
        tool_names = {t["function"]["name"] for t in wire}
        self.assertIn("use_capability", tool_names)
        self.assertIn("direct_echo", tool_names)
        self.assertNotIn("get_weather", tool_names)
        self.assertNotIn("ping_service", tool_names)
        # but it stays executable via the host registry
        self.assertIn("get_weather", agent.model.functions)
        # defer_loading must never leak into provider wire schema
        for entry in wire:
            self.assertNotIn("defer_loading", entry)
            self.assertNotIn("defer_loading", entry["function"])


class TestUseCapabilityDispatch(unittest.IsolatedAsyncioTestCase):
    async def test_search_ranks_and_caps_deferred_tools(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(
            function=fn,
            arguments={"action": "search", "query": "trace_id", "limit": 1},
        )
        ok = await fc.execute()
        self.assertTrue(ok)
        out = str(fc.result)
        self.assertIn("query_trace", out)
        self.assertNotIn("get_weather", out)

    async def test_list_with_query_filters_results(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(function=fn, arguments={"action": "list", "query": "weather"})
        ok = await fc.execute()
        self.assertTrue(ok)
        out = str(fc.result)
        self.assertIn("get_weather", out)
        self.assertNotIn("query_trace", out)

    async def test_list_returns_deferred_tool_names(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(function=fn, arguments={"action": "list"})
        ok = await fc.execute()
        self.assertTrue(ok)
        self.assertIn("get_weather", str(fc.result))

    async def test_inspect_returns_deferred_tool_schema(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(function=fn, arguments={"action": "inspect", "name": "get_weather"})
        ok = await fc.execute()
        self.assertTrue(ok)
        self.assertIn("city", str(fc.result))

    async def test_call_dispatches_to_deferred_tool(self):
        agent = _build_agent_with_deferred()
        fc = get_function_call(
            "use_capability", json.dumps({"action": "call", "name": "get_weather", "arguments": {"city": "Beijing"}}),
            "proxy_call_1", agent.model.functions,
        )
        results = []
        async for _ in agent.model.run_function_calls([fc], results):
            pass
        self.assertEqual(results[0].tool_call_id, "proxy_call_1")
        self.assertEqual(results[0].content, "sunny in Beijing")

    async def test_call_dispatches_zero_arg_deferred_tool_without_arguments(self):
        agent = _build_agent_with_deferred()
        fc = get_function_call(
            "use_capability",
            json.dumps({"action": "call", "name": "ping_service"}),
            "proxy_call_zero",
            agent.model.functions,
        )
        results = []
        async for _ in agent.model.run_function_calls([fc], results):
            pass
        self.assertEqual(results[0].tool_call_id, "proxy_call_zero")
        self.assertFalse(results[0].tool_call_error)
        self.assertEqual(results[0].content, "pong")

    async def test_inspect_and_call_direct_tool_guides_direct_use(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc_inspect = FunctionCall(function=fn, arguments={"action": "inspect", "name": "direct_echo"})
        await fc_inspect.execute()
        self.assertIn("directly callable", str(fc_inspect.result))

        fc_call = FunctionCall(function=fn, arguments={"action": "call", "name": "direct_echo", "arguments": {"text": "hi"}})
        await fc_call.execute()
        self.assertIn("directly callable", str(fc_call.result))

    async def test_unknown_name_suggests_close_matches(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(function=fn, arguments={"action": "inspect", "name": "get_weathr"})
        await fc.execute()
        self.assertIn("Did you mean", str(fc.result))
        self.assertIn("get_weather", str(fc.result))
    async def test_proxy_call_preserves_target_approval(self):
        agent = _build_agent_with_deferred()
        seen = []

        async def approve(call):
            seen.append((call.function.name, call.arguments))
            return "deny" if call.function.name == "get_weather" else "allow"

        agent.approve = approve
        fc = get_function_call(
            "use_capability", json.dumps({"action": "call", "name": "get_weather", "arguments": {"city": "Beijing"}}),
            "proxy_call_1", agent.model.functions,
        )
        results = []
        async for _ in agent.model.run_function_calls([fc], results):
            pass
        self.assertEqual(seen, [("get_weather", {"city": "Beijing"})])
        self.assertTrue(results[0].tool_call_error)
        self.assertNotIn("sunny", results[0].content)

    async def test_call_unknown_name_reports_error(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(
            function=fn,
            arguments={"action": "call", "name": "no_such_tool", "arguments": {}},
        )
        ok = await fc.execute()
        self.assertTrue(ok)  # proxy itself succeeded; it reports the dispatch error in text
        self.assertIn("no_such_tool", str(fc.result))

    async def test_decline_acknowledges(self):
        agent = _build_agent_with_deferred()
        fn = agent.model.functions["use_capability"]
        fc = FunctionCall(function=fn, arguments={"action": "decline", "name": "get_weather"})
        ok = await fc.execute()
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
