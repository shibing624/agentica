# -*- coding: utf-8 -*-
"""
Tests for HandoffContext + default_handoff_mapper.

P1-6: structured context handed off from parent to a Subagent sub-task. Replaces the previous ad-hoc string concatenation in
``Subagent._build_inherited_context``.
"""
import asyncio
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from agentica.agent import Agent
from agentica.model.openai import OpenAIChat
from agentica.run.response import RunResponse
from agentica.subagents import SubagentConfig, SubagentRegistry
from agentica.subagents.handoff import HandoffContext, default_handoff_mapper
from agentica.subagents.runtime import _RUNTIME_SUBAGENT_CONFIGS


class TestHandoffContext(unittest.TestCase):
    def test_render_includes_required_sections(self):
        ctx = HandoffContext(
            parent_name="Planner",
            task="Write a unit test for the parser.",
            parent_instructions="Be concise and rigorous.",
            extra_context="Repo uses pytest.",
        )
        rendered = ctx.render()
        self.assertIn("Handoff from Planner", rendered)
        self.assertIn("Write a unit test for the parser.", rendered)
        self.assertIn("Be concise and rigorous.", rendered)
        self.assertIn("Repo uses pytest.", rendered)

    def test_render_omits_empty_sections(self):
        ctx = HandoffContext(parent_name="P", task="T")
        rendered = ctx.render()
        self.assertNotIn("Workspace Summary", rendered)
        self.assertNotIn("Recent History", rendered)
        self.assertNotIn("Additional Context", rendered)
        self.assertIn("Handoff from P", rendered)
        self.assertIn("T", rendered)


class TestDefaultHandoffMapper(unittest.TestCase):
    def test_uses_parent_name_and_instructions(self):
        parent = Agent(name="Coordinator", instructions="Always cite sources.")
        ctx = default_handoff_mapper(parent, task="Find latest figures.")
        self.assertEqual(ctx.parent_name, "Coordinator")
        self.assertEqual(ctx.task, "Find latest figures.")
        self.assertEqual(ctx.parent_instructions, "Always cite sources.")

    def test_handles_list_instructions(self):
        parent = Agent(name="C", instructions=["Step 1", "Step 2"])
        ctx = default_handoff_mapper(parent, task="x")
        self.assertIn("Step 1", ctx.parent_instructions or "")
        self.assertIn("Step 2", ctx.parent_instructions or "")

    def test_handles_callable_instructions(self):
        parent = Agent(name="C", instructions=lambda: "dyn")
        ctx = default_handoff_mapper(parent, task="x")
        # Callable instructions are out of scope for static handoff —
        # mapper must NOT crash and may return None.
        self.assertIsNone(ctx.parent_instructions)

    def test_extra_context_passthrough(self):
        parent = Agent(name="C")
        ctx = default_handoff_mapper(parent, task="t", extra_context="hint!")
        self.assertEqual(ctx.extra_context, "hint!")

    def test_default_parent_name_when_none(self):
        parent = Agent()
        ctx = default_handoff_mapper(parent, task="t")
        self.assertTrue(ctx.parent_name)


class TestSubagentUsesMapper(unittest.TestCase):
    """Smoke test: SubagentRegistry.spawn() routes through default_handoff_mapper."""

    def test_spawn_sends_handoff_once_as_first_user_message(self):
        parent = Agent(
            name="P",
            instructions="parent inst",
            model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
            enable_session_log=False,
        )
        prompts = []

        async def run_stream(child, task, config=None):
            prompts.append((child.instructions, task))
            yield RunResponse(content="ok")

        for inherit in (True, False):
            config = SubagentConfig(
                type="mapper-test", name="worker", description="test",
                system_prompt="stable role", inherit_context=inherit,
            )
            with self.subTest(inherit=inherit), patch.dict(
                _RUNTIME_SUBAGENT_CONFIGS, {config.type: config}
            ), patch(
                "agentica.subagents.runtime.default_handoff_mapper", wraps=default_handoff_mapper
            ) as mapper, patch.object(Agent, "run_stream", run_stream):
                result = asyncio.run(SubagentRegistry().spawn(
                    parent, task="do thing", agent_type=config.type, context="ctx-mark"
                ))
                self.assertEqual(result["status"], "completed")
                mapper.assert_called_once()
                args, kwargs = mapper.call_args
                self.assertIs(kwargs.get("parent_agent") or args[0], parent)
                instructions, prompt = prompts.pop()
                self.assertIn("stable role", instructions)
                for text in ("parent inst", "do thing", "ctx-mark", "Handoff from P"):
                    self.assertNotIn(text, instructions)
                self.assertIn("Handoff from P", prompt)
                self.assertEqual(prompt.count("do thing"), 1)
                self.assertEqual(prompt.count("ctx-mark"), 1)
                self.assertEqual("parent inst" in prompt, inherit)


if __name__ == "__main__":
    unittest.main()
