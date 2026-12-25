# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: `agentica --query ... --print` — the machine-readable one-shot mode.

This is what a delegating session runs, so its stdout has to be the answer and
only the answer.
"""
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentica.cli.main import main
from agentica.cli.runtime import parse_args

# `agentica.cli.main` as a dotted patch target resolves to the `main` function
# re-exported by `agentica.cli` on Python 3.10; patch the module object instead.
cli_main = importlib.import_module("agentica.cli.main")
from agentica.llm import Usage
from agentica.run.response import RunEvent, RunResponse


def _run_one_shot(chunks, *, print_mode, query="say hi", stream=None, captured=None, resolved_extra=None, configs=None):
    argv = [
        "agentica",
        "--query",
        query,
        "--model_provider",
        "openai",
        "--model_name",
        "gpt-4o-mini",
        "--no-workspace",
        "--no-experience",
    ]
    if print_mode:
        argv.append("--print")
    with patch.object(sys, "argv", argv):
        args = parse_args()

    async def default_stream(*_args, **_kwargs):
        for chunk in chunks:
            yield RunResponse(event=RunEvent.run_response.value, content=chunk)

    stream = stream or default_stream
    agent = SimpleNamespace(
        run_stream=stream,
        model=SimpleNamespace(usage=Usage()),
        session_id="session-1",
        _session_log=SimpleNamespace(exists=lambda: True),
    )
    resolved = {"model_provider": "openai", "model_name": "gpt-4o-mini", "base_url": None}
    resolved.update(resolved_extra or {})

    def fake_create_agent(*args, **kwargs):
        if captured is not None:
            captured.update(kwargs)
        if configs is not None:
            configs.append(args[0])
        return agent

    with (
        patch.object(cli_main, "parse_args", return_value=args),
        patch.object(cli_main, "_enable_cli_file_logging"),
        patch.object(cli_main, "refresh_model_catalog_in_background"),
        patch.object(cli_main, "resolve_model_config", return_value=resolved),
        patch.object(cli_main, "create_agent", side_effect=fake_create_agent),
    ):
        main()


class TestPrintMode:
    def test_stdout_is_the_answer_and_nothing_else(self, capsys):
        _run_one_shot(["Ported the parser.", " The v1 shim is gone."], print_mode=True)

        assert capsys.readouterr().out == "Ported the parser. The v1 shim is gone.\n"

    def test_without_it_the_run_still_announces_itself(self, capsys):
        _run_one_shot(["Ported the parser."], print_mode=False)

        out = capsys.readouterr().out
        assert "Running query" in out
        assert "gpt-4o-mini" in out

    def test_brackets_in_the_answer_survive(self, capsys):
        # Rich would read [bold] as markup and print nothing for it, quietly
        # corrupting an answer that talks about, say, a log line.
        _run_one_shot(["the log says [warn] retrying"], print_mode=True)

        assert capsys.readouterr().out == "the log says [warn] retrying\n"

    def test_a_failed_run_exits_non_zero(self):
        async def exploding_stream(*_args, **_kwargs):
            raise RuntimeError("model refused")
            yield

        with pytest.raises(SystemExit) as exit_info:
            _run_one_shot([], print_mode=True, stream=exploding_stream)

        # The delegating caller decides what to do next from this status.
        assert exit_info.value.code == 1

    def test_a_one_shot_run_is_not_given_the_question_tool(self, capsys):
        """`--query` has no TUI, so there is nobody to answer a question.

        ``ask_user_question`` waits for a person by design, so a run with no
        person must not be handed it. The previous arrangement mounted it and
        had a canned "no user is available" string answer in the user's place —
        the model asked, and got words the user never said.

        One-shot ``agentica --query ... --print`` inherits the absence rather
        than needing its own wiring.
        """
        captured = {}
        _run_one_shot(["done"], print_mode=True, captured=captured)
        capsys.readouterr()

        assert captured["include_ask_user_question"] is False

    def test_startup_carries_the_auto_review_model_block(self, capsys):
        # The /model path copies these through resolve_named_profile_config;
        # startup dropped them, so the profile's reviewer model was ignored
        # until the first switch.
        configs = []
        _run_one_shot(
            ["done"], print_mode=True, configs=configs,
            resolved_extra={
                "auto_review_model_provider": "zhipuai",
                "auto_review_model_name": "glm-4.7-flash",
                "auto_review_api_key": "k",
            },
        )
        capsys.readouterr()
        cfg = configs[0]
        assert cfg["auto_review_model_provider"] == "zhipuai"
        assert cfg["auto_review_model_name"] == "glm-4.7-flash"
        assert cfg["auto_review_api_key"] == "k"

    def test_startup_carries_the_cache_routing_knobs(self, capsys):
        # /model copies default_headers; startup dropped them, so a
        # sticky-routing header was missing until the first switch and one
        # prefix's requests landed on different upstream accounts.
        configs = []
        _run_one_shot(
            ["done"], print_mode=True, configs=configs,
            resolved_extra={"default_headers": {"X-Sticky-Routing": "acct-1"}},
        )
        capsys.readouterr()
        cfg = configs[0]
        assert cfg["default_headers"] == {"X-Sticky-Routing": "acct-1"}

    def test_print_mode_consumes_only_text_delta_events_from_stream_sync(self, capsys):
        from agentica.run.events import (
            ReasoningDeltaEvent,
            RunFailedEvent,
            RunFinishedEvent,
            TextDeltaEvent,
            ToolCallStartEvent,
        )

        def _typed_events(_agent, _query):
            yield ReasoningDeltaEvent(delta="internal thought")
            yield ToolCallStartEvent(call_id="t1", name="read_file", args={"file_path": "a.py"})
            yield TextDeltaEvent(delta="answer ")
            yield TextDeltaEvent(delta="[ok]")
            yield RunFinishedEvent(run_id="r1")

        with patch.object(cli_main, "stream_sync", side_effect=_typed_events):
            _run_one_shot([], print_mode=True)

        assert capsys.readouterr().out == "answer [ok]\n"

        def _failed_events(_agent, _query):
            yield RunFailedEvent(error="upstream boom")

        with (
            patch.object(cli_main, "stream_sync", side_effect=_failed_events),
            pytest.raises(SystemExit) as exit_info,
        ):
            _run_one_shot([], print_mode=True)
        assert exit_info.value.code == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
