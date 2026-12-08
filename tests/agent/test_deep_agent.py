import tempfile
import unittest
from unittest.mock import MagicMock, patch


class TestDeepAgentDefaults(unittest.TestCase):
    """DeepAgent should be the batteries-included default."""

    def test_deep_agent_defaults_enable_skills_and_auto_load_mcp(self):
        from agentica.agent.deep import DeepAgent
        from agentica.tools.skill_tool import SkillTool

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ) as load_mcp_tools, patch(
            "agentica.agent.base.Agent._merge_tool_system_prompts"
        ):
            agent = DeepAgent(model=MagicMock(), workspace=tmpdir)

        self.assertTrue(agent.tool_config.auto_load_mcp)
        self.assertTrue(any(isinstance(tool, SkillTool) for tool in agent.tools))
        load_mcp_tools.assert_called_once()

    def test_deep_agent_model_exposes_file_tools(self):
        from agentica.agent.deep import DeepAgent
        from agentica.model.openai import OpenAIChat

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ):
            agent = DeepAgent(
                model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
                workspace=tmpdir,
                include_skills=False,
            )
            agent.update_model()

        self.assertIn("read_file", agent.model.functions)
        self.assertIn("apply_patch", agent.model.functions)
        self.assertNotIn("write_html", agent.model.functions)
        self.assertNotIn("ls", agent.model.functions)
        self.assertNotIn("edit_file", agent.model.functions)
        self.assertNotIn("undo_edit", agent.model.functions)
        self.assertNotIn("request_path_access", agent.model.functions)
        tool_names = {tool["function"]["name"] for tool in agent.model.tools}
        self.assertIn("read_file", tool_names)
        self.assertIn("apply_patch", tool_names)
        self.assertNotIn("write_html", tool_names)
        self.assertNotIn("ls", tool_names)

    def test_deep_agent_enables_experience_capture_by_default(self):
        """DeepAgent is the self-evolving flagship: experience + all capture_* on."""
        from agentica.agent.deep import DeepAgent

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ), patch(
            "agentica.agent.base.Agent._merge_tool_system_prompts"
        ):
            agent = DeepAgent(model=MagicMock(), workspace=tmpdir)

        self.assertTrue(
            agent.enable_experience_capture,
            "DeepAgent.enable_experience_capture must default True",
        )
        self.assertTrue(agent.experience_config.capture_tool_errors)
        self.assertTrue(agent.experience_config.capture_user_corrections)
        self.assertFalse(agent.experience_config.capture_success_patterns)
        self.assertIsNone(agent.experience_config.skill_upgrade)
        # auto_extract_memory: fallback memory extraction after each run.
        self.assertTrue(agent.long_term_memory_config.auto_extract_memory)
        self.assertTrue(agent.long_term_memory_config.auto_archive)

    def test_deep_agent_respects_explicit_experience_false(self):
        """Passing enable_experience_capture=False must override the default."""
        from agentica.agent.deep import DeepAgent

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ), patch(
            "agentica.agent.base.Agent._merge_tool_system_prompts"
        ):
            agent = DeepAgent(
                model=MagicMock(),
                workspace=tmpdir,
                enable_experience_capture=False,
            )

        self.assertFalse(agent.enable_experience_capture)

    def test_deep_agent_wires_default_auxiliary_model(self):
        """DeepAgent must default auxiliary_model to the main model instance.

        No hardcoded provider/model: reusing the main model lets the whole
        stack run on a single API key. Users pass an explicit auxiliary_model
        to offload side tasks onto a cheaper sibling.
        """
        from agentica.agent.deep import DeepAgent

        main_model = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ), patch(
            "agentica.agent.base.Agent._merge_tool_system_prompts"
        ):
            agent = DeepAgent(model=main_model, workspace=tmpdir)

        self.assertIs(agent.auxiliary_model, main_model)
        # CompressionManager must have been wired with the auxiliary model.
        cm = agent.tool_config.compression_manager
        self.assertIsNotNone(cm)
        self.assertIs(cm.model, agent.auxiliary_model)

    def test_deep_agent_explicit_auxiliary_model_passthrough(self):
        """An explicit auxiliary_model must be honored, not overridden."""
        from agentica.agent.deep import DeepAgent
        from agentica.model.openai import OpenAIChat

        custom_auxiliary = OpenAIChat(id="gpt-4o-mini-custom", api_key="fake_openai_key")
        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ), patch(
            "agentica.agent.base.Agent._merge_tool_system_prompts"
        ):
            agent = DeepAgent(
                model=MagicMock(),
                workspace=tmpdir,
                auxiliary_model=custom_auxiliary,
            )

        self.assertIs(agent.auxiliary_model, custom_auxiliary)

    def test_deep_agent_disable_long_term_memory_keeps_session_recall_and_agents_md(self):
        import asyncio
        from agentica.agent.deep import DeepAgent
        from agentica.agent.hooks import IntentTrackHooks
        from agentica.model.openai import OpenAIChat
        from agentica.workspace import Workspace

        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as proj, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ):
            ws = Workspace(tmpdir, user_id="u1")
            ws.initialize()
            ws.write_user_agents_md("Always reply in Chinese.")
            asyncio.run(ws.write_memory_entry(title="fact", content="Secret workspace fact", memory_type="project"))
            agent = DeepAgent(
                model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
                workspace=ws,
                work_dir=proj,
                session_id="deep-mem-off",
                session_base_dir=tmpdir,
                include_skills=False,
                enable_long_term_memory=False,
            )
            agent.update_model()
            sys_msg = asyncio.run(agent.get_system_message())

        self.assertNotIn("save_memory", agent.model.functions)
        self.assertNotIn("search_memory", agent.model.functions)
        self.assertNotIn("forget_memory", agent.model.functions)
        self.assertIn("search_session", agent.model.functions)
        self.assertFalse(agent.long_term_memory_config.auto_archive)
        self.assertFalse(agent.long_term_memory_config.auto_extract_memory)
        self.assertFalse(agent.long_term_memory_config.load_workspace_memory)
        self.assertFalse(agent.long_term_memory_config.recall_memories)
        self.assertTrue(agent.long_term_memory_config.load_workspace_context)
        self.assertTrue(agent.long_term_memory_config.recall_sessions)
        self.assertTrue(agent.long_term_memory_config.track_intents)
        self.assertTrue(any(isinstance(h, IntentTrackHooks) for h in agent._default_run_hooks._hooks_list))
        self.assertIn("Always reply in Chinese.", sys_msg.content)
        self.assertNotIn("Secret workspace fact", sys_msg.content)
        self.assertNotIn("save_memory", sys_msg.content)


class TestDeepAgentSignature(unittest.TestCase):
    """DeepAgent forwards to Agent by name, not through **kwargs."""

    def test_deep_agent_declares_every_agent_parameter(self):
        """Parity is the reason **kwargs could be dropped without losing reach.

        Adding a parameter to Agent without adding it here silently makes it
        unreachable through the preset, which is why this asserts the set
        difference rather than a hand-picked sample.
        """
        import inspect
        from agentica.agent.base import Agent
        from agentica.agent.deep import DeepAgent

        agent_params = set(inspect.signature(Agent.__init__).parameters) - {"self"}
        deep_params = set(inspect.signature(DeepAgent.__init__).parameters) - {"self"}

        self.assertEqual(agent_params - deep_params, set())
        self.assertFalse(
            any(
                p.kind is inspect.Parameter.VAR_KEYWORD
                for p in inspect.signature(DeepAgent.__init__).parameters.values()
            ),
            "DeepAgent must not take **kwargs: a forwarded typo then fails "
            "inside Agent.__init__ with no mention of DeepAgent",
        )

    def test_unknown_parameter_raises_naming_deep_agent(self):
        from agentica.agent.deep import DeepAgent

        # Built at runtime so the static keyword-arg checker does not flag the
        # deliberate typo this test exists to catch.
        bad_kwargs = {"model": MagicMock(), "include_web_serch": False}
        with self.assertRaises(TypeError) as ctx:
            DeepAgent(**bad_kwargs)

        message = str(ctx.exception)
        self.assertIn("DeepAgent", message)
        self.assertIn("include_web_serch", message)

    def test_passthrough_agent_parameters_take_effect(self):
        """The params in-repo callers rely on must reach Agent, not vanish."""
        from agentica.agent.deep import DeepAgent

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "agentica.agent.base.Agent._load_mcp_tools"
        ), patch(
            "agentica.agent.base.Agent._merge_tool_system_prompts"
        ):
            agent = DeepAgent(
                model=MagicMock(),
                workspace=tmpdir,
                description="a description",
                instructions=["do the thing"],
                session_id="sig-smoke",
                session_base_dir=tmpdir,
                enable_session_log=False,
            )

        self.assertEqual(agent.description, "a description")
        self.assertEqual(agent.instructions, ["do the thing"])
        self.assertIsNone(agent._session_log)


if __name__ == "__main__":
    unittest.main()
