# -*- coding: utf-8 -*-
"""After /compact, session log must carry the post-compact transcript so
/fork and /resume keep the same stack the live process holds in memory.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault("OPENAI_API_KEY", "fake_openai_key")

from agentica.cli.commands.context import CommandContext
from agentica.agent.hooks import MemoryExtractHooks
from agentica.cli.commands.session import _cmd_compact
from agentica.memory.models import AgentRun
from agentica.session.log import SessionLog
from agentica.memory.working import WorkingMemory
from agentica.model.message import Message
from agentica.model.openai import OpenAIChat
from agentica.run.response import RunResponse


def _run(turn: int) -> AgentRun:
    user = Message(role="user", content=f"question {turn} about the API design")
    assistant = Message(role="assistant", content=f"answer {turn} with details")
    return AgentRun(
        message=user,
        messages=[user],
        response=RunResponse(messages=[user, assistant]),
    )


def _agent_with_log_in(base: str, n_runs: int = 3):
    from agentica import Agent

    agent = Agent(
        model=OpenAIChat(id="gpt-4o", api_key="fake_openai_key"),
        add_history_to_context=True,
    )
    wm = WorkingMemory()
    for i in range(n_runs):
        run = _run(i)
        wm.add_run(run)
        wm.add_messages(run.response.messages)
    agent.working_memory = wm
    slog = SessionLog("compact-persist-test", base_dir=base)
    for msg in wm.messages:
        if msg.role == "system":
            continue
        slog.append(msg.role, msg.content or "")
    agent._session_log = slog
    agent.model._agent_ref = lambda: agent
    return agent, slog


class TestCompactPersistsForForkResume(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.base = self._tmpdir.name

    def tearDown(self):
        self._tmpdir.cleanup()

    def _agent_with_log(self, n_runs: int = 3):
        return _agent_with_log_in(self.base, n_runs)

    def test_compact_writes_boundary_and_post_compact_messages(self):
        agent, slog = self._agent_with_log()
        cm = agent.tool_config.compression_manager
        pre_compact = MagicMock()

        class Hooks:
            async def on_pre_compact(self, agent, messages=None, **kwargs):
                pre_compact()

            async def on_post_compact(self, agent, messages=None, **kwargs):
                pass

        # As in a live idle session: the agent's hooks are its defaults, and
        # the per-run slot was cleared when the last run ended.
        agent._default_run_hooks = Hooks()
        self.assertIsNone(agent._run_hooks)
        ctx = CommandContext(
            agent_config={"model_provider": "openai", "model_name": "gpt-4o"},
            current_agent=agent,
            tui_state={"context_tokens": 50_000, "context_window": 128_000},
        )

        # Notes authoring is a model call; with a fake key it would retry
        # against the network for seconds. A failed notes call is the case this
        # test asserts anyway (no .notes.md, span fallback).
        with patch("agentica.compression.manager.author_session_notes", AsyncMock(return_value=None)):
            _cmd_compact(ctx)

        pre_compact.assert_called_once()
        lines = Path(slog.path).read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines if line.strip()]
        types = [e["type"] for e in entries]
        self.assertIn("compact_boundary", types)
        boundary = next(e for e in entries if e["type"] == "compact_boundary")
        self.assertEqual(boundary.get("summary"), "")
        self.assertEqual(boundary.get("window_id"), 1)

        resumed = slog.load()
        contents = " ".join(str(m.get("content") or "") for m in resumed)
        self.assertNotIn("[Resumed session — previous context summary]", contents)
        self.assertIn("<context_window>", contents)
        self.assertIn("New context window started", contents)
        self.assertEqual([m.get("role") for m in resumed], ["user"])
        self.assertIn("<dropped_span", contents)
        self.assertFalse(Path(slog.path).with_suffix(".notes.md").exists())

    def test_fork_after_compact_keeps_summary_and_tail(self):
        agent, slog = self._agent_with_log()
        cm = agent.tool_config.compression_manager
        ctx = CommandContext(
            agent_config={"model_provider": "openai", "model_name": "gpt-4o"},
            current_agent=agent,
            tui_state={"context_tokens": 50_000, "context_window": 128_000},
        )
        with patch("agentica.compression.manager.author_session_notes", AsyncMock(return_value=None)):
            _cmd_compact(ctx)

        forked = slog.fork("forked-after-compact")
        resumed = forked.load()
        contents = " ".join(str(m.get("content") or "") for m in resumed)
        self.assertIn("<context_window>", contents)
        self.assertIn("New context window started", contents)
        self.assertEqual([m.get("role") for m in resumed], ["user"])


class TestCompactShowsNotes(unittest.TestCase):
    """/compact prints the notes path and the notes diff, not message counts."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.base = self._tmpdir.name

    def tearDown(self):
        self._tmpdir.cleanup()

    def _compact(self, author):
        from rich.console import Console
        from unittest.mock import patch

        agent, slog = _agent_with_log_in(self.base)
        notes_path = Path(slog.path).with_name(f"{Path(slog.path).stem}.notes.md")
        notes_path.write_text("# Notes\n- old fact\n", encoding="utf-8")
        ctx = CommandContext(
            agent_config={"model_provider": "openai", "model_name": "gpt-4o"},
            current_agent=agent,
        )
        con = Console(record=True, width=200)
        with patch("agentica.cli.commands.session.get_console", return_value=con), \
                patch("agentica.compression.manager.author_session_notes", author):
            _cmd_compact(ctx)
        return con.export_text(), notes_path

    def test_rewritten_notes_are_shown_as_diff_with_path(self):
        async def author(messages, model, path, **_kwargs):
            Path(path).write_text("# Notes\n- new fact\n", encoding="utf-8")
            return "written"

        out, notes_path = self._compact(author)
        self.assertIn("Compacted 6 messages.", out)
        self.assertIn("Session notes updated (+1 -1):", out)
        self.assertIn(f"diff -- {notes_path}", out)
        self.assertNotIn("--- a/", out)
        self.assertNotIn("+++ b/", out)
        self.assertIn("-- old fact", out)
        self.assertIn("+- new fact", out)
        self.assertNotIn("->", out)
        self.assertNotIn("New context window", out)

    def test_unwritten_notes_show_path_without_diff(self):
        async def author(messages, model, path, **_kwargs):
            return None

        out, notes_path = self._compact(author)
        self.assertIn("Session notes unchanged:", out)
        self.assertIn(notes_path.name, out)
        self.assertNotIn("old fact", out)


class TestMemoryExtractFitsAuxWindow(unittest.TestCase):
    def test_fit_text_keeps_tail_within_aux_window(self):
        model = MagicMock()
        model.context_window = 1_000  # tiny aux → 4*0.4*1000 = 1600 chars
        huge = ("OLD-TURN\n" * 500) + "RECENT-PREF keep this"
        fitted = MemoryExtractHooks._fit_text_to_model(model, huge)
        self.assertLessEqual(len(fitted), 1600)
        self.assertIn("RECENT-PREF", fitted)
        self.assertLess(len(fitted), len(huge))


if __name__ == "__main__":
    unittest.main()
