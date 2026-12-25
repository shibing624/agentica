# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Tests for the standalone result printer helpers in
``agentica.agent.printer`` (SDK v2 Phase 1B) and the legacy ``PrinterMixin``
delegation onto them.
"""
import asyncio
import inspect
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest

from agentica.agent import printer as printer_mod
from agentica.agent.printer import (
    PrinterMixin,
    print_result,
    print_stream,
    print_stream_sync,
)
from agentica.model.openai import OpenAIChat
from agentica.run.response import RunEvent, RunResponse, ToolCallInfo


def _make_model():
    return OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key")


def _tool_dict(name, **extra):
    """Raw tool-call dict, the shape ``RunResponse.tools`` holds."""
    data = {"tool_call_id": f"c-{name}", "tool_name": name, "tool_args": {"x": 1}}
    data.update(extra)
    return data


def _tool(name, **extra):
    """Typed ``ToolCallInfo``, the shape ``RunResponse.tool_call`` holds."""
    return ToolCallInfo.from_dict(_tool_dict(name, **extra))


# ===========================================================================
# print_result() — standalone, no Agent / PrinterMixin needed
# ===========================================================================


class TestPrintResult:
    def test_signature_takes_response_not_agent(self):
        params = list(inspect.signature(print_result).parameters)
        assert params[0] == "response"
        assert "self" not in params
        assert not isinstance(inspect.getattr_static(printer_mod, "print_result"), (staticmethod, classmethod))

    def test_prints_response_header_and_content(self, capsys):
        print_result(RunResponse(content="the answer"))
        out = capsys.readouterr().out
        assert "🤖 RESPONSE" in out
        assert "the answer" in out
        # Nothing else present -> no ANSWER sub-header, no THINKING block
        assert "💭 THINKING" not in out
        assert "💬 ANSWER" not in out

    def test_prints_reasoning_before_answer(self, capsys):
        print_result(
            RunResponse(content="answer", reasoning_content="deep thought"),
            work_dir=os.getcwd(),
        )
        out = capsys.readouterr().out
        assert "💭 THINKING" in out
        assert "deep thought" in out
        assert "💬 ANSWER" in out
        assert out.index("deep thought") < out.index("answer")

    def test_show_reasoning_false_hides_thinking(self, capsys):
        print_result(RunResponse(content="answer", reasoning_content="deep thought"), show_reasoning=False)
        out = capsys.readouterr().out
        assert "deep thought" not in out
        assert "🤖 RESPONSE" in out

    def test_prints_tool_calls_and_execute_result(self, capsys):
        resp = RunResponse(
            content="done",
            tools=[
                _tool_dict("execute", tool_args={"command": "ls"}, content="BETA_CONTENT"),
                _tool_dict("read_file", tool_args={"file_path": "a.py"}, content="ALPHA_CONTENT"),
            ],
        )
        print_result(resp)
        out = capsys.readouterr().out
        assert "🔧 execute ls" in out
        assert "📤 execute: BETA_CONTENT" in out
        # read_file body is hidden: the call line is enough (same as the web row)
        assert "ALPHA_CONTENT" not in out
        assert "💬 ANSWER" in out

    def test_show_tool_calls_false_hides_tools(self, capsys):
        resp = RunResponse(content="done", tools=[_tool_dict("execute", content="BETA_CONTENT")])
        print_result(resp, show_tool_calls=False)
        out = capsys.readouterr().out
        assert "🔧" not in out
        assert "BETA_CONTENT" not in out
        assert "done" in out

    def test_tool_dict_entries_are_coerced(self, capsys):
        resp = RunResponse(
            content="done",
            tools=[{"tool_call_id": "c1", "tool_name": "execute", "tool_args": {"command": "ls"}, "content": "OK"}],
        )
        print_result(resp)
        out = capsys.readouterr().out
        assert "🔧 execute ls" in out
        assert "📤 execute: OK" in out

    def test_work_dir_shortens_display_paths(self, capsys):
        resp = RunResponse(
            content="done",
            tools=[_tool_dict("read_file", tool_args={"file_path": "/tmp/proj/pkg/mod.py"})],
        )
        print_result(resp, work_dir="/tmp/proj")
        out = capsys.readouterr().out
        assert "pkg/mod.py" in out
        assert "/tmp/proj/pkg/mod.py" not in out

    def test_model_resolver_labels_handoff_tool_lines(self, capsys):
        calls = []

        def resolver(name, args):
            calls.append((name, args))
            return "fake-model"

        print_result(
            RunResponse(content="done", tools=[_tool_dict("task", tool_args={"description": "x"})]),
            model_resolver=resolver,
        )
        out = capsys.readouterr().out
        assert calls and calls[0][0] == "task"
        assert "🔧 task" in out
        assert "fake-model" in out

    def test_model_resolver_exception_is_swallowed(self, capsys):
        def resolver(name, args):
            raise RuntimeError("config.yaml unreadable")

        print_result(
            RunResponse(content="done", tools=[_tool_dict("task", tool_args={"description": "x"})]),
            model_resolver=resolver,
        )
        out = capsys.readouterr().out
        assert "🔧 task" in out
        assert "config.yaml unreadable" not in out

    def test_missing_tool_sections_render_answer_without_sub_header(self, capsys):
        """A plain text turn shows the body only — no THINKING / TOOLS banner."""
        print_result(RunResponse(content="just text"))
        out = capsys.readouterr().out
        assert out.count("-" * 40) == 0

    def test_works_on_duck_typed_response(self, capsys):
        """Any object with the RunResponse attributes renders — no isinstance gate."""

        class Fake:
            content = "duck typed"
            reasoning_content = None
            tools = None

        print_result(Fake())
        assert "duck typed" in capsys.readouterr().out


# ===========================================================================
# print_stream() — standalone, takes the iterator
# ===========================================================================


class TestPrintStream:
    def test_signature_takes_stream_iter(self):
        params = list(inspect.signature(print_stream).parameters)
        assert params[0] == "stream_iter"
        assert inspect.iscoroutinefunction(print_stream)

    def test_drains_content_and_ignores_metadata_events(self, capsys):
        """Chunks are deltas: the renderer concatenates them verbatim."""
        async def _stream():
            yield RunResponse(event=RunEvent.run_response.value, content="hello ")
            yield RunResponse(event=RunEvent.tool_call_started.value, content="RUNNING_TOOL_NOISE")
            yield RunResponse(event=RunEvent.run_response.value, content="world")

        asyncio.run(print_stream(_stream()))
        out = capsys.readouterr().out
        assert "🤖 RESPONSE" in out
        assert "hello world" in out
        assert "RUNNING_TOOL_NOISE" not in out

    def test_repeated_identical_deltas_are_not_dropped(self, capsys):
        """``content`` deltas are incremental, so ``"a", "a", "a"`` is ``aaa``.

        The v1 renderer deduped by value (``content != _last_content``) and
        silently swallowed every repeated delta — visible as dropped
        characters on any reply containing ``"\\n\\n"`` or ``"  "``.
        """
        async def _stream():
            for delta in ("a", "a", "a"):
                yield RunResponse(event=RunEvent.run_response.value, content=delta)
            for delta in ("\n", "\n"):
                yield RunResponse(event=RunEvent.run_response.value, content=delta)

        asyncio.run(print_stream(_stream()))
        out = capsys.readouterr().out
        body = out.split("🤖 RESPONSE")[-1].split("====")[-1]
        assert "aaa" in body
        assert "aaa\n\n" in body

    def test_repeated_identical_reasoning_deltas_are_not_dropped(self, capsys):
        async def _stream():
            for _ in range(3):
                yield RunResponse(event=RunEvent.run_response.value, reasoning_content="x")
            yield RunResponse(event=RunEvent.run_response.value, content="done")

        asyncio.run(print_stream(_stream()))
        out = capsys.readouterr().out
        assert "xxx" in out
        assert "done" in out

    def test_show_reasoning_false_hides_thinking_deltas(self, capsys):
        async def _stream():
            yield RunResponse(event=RunEvent.run_response.value, reasoning_content="secret-thought")
            yield RunResponse(event=RunEvent.run_response.value, content="visible")

        asyncio.run(print_stream(_stream(), show_reasoning=False))
        out = capsys.readouterr().out
        assert "secret-thought" not in out
        assert "💭 THINKING" not in out
        assert "visible" in out

    def test_tool_events_render_call_lines_and_results(self, capsys):
        async def _stream():
            yield RunResponse(
                event=RunEvent.tool_call_started.value,
                content="Running tool: execute",
                tool_call=_tool("execute", tool_args={"command": "ls"}),
            )
            yield RunResponse(
                event=RunEvent.tool_call_completed.value,
                content="Tool completed: execute",
                tool_call=_tool("execute", tool_args={"command": "ls"}, content="BETA_CONTENT"),
            )
            yield RunResponse(event=RunEvent.run_response.value, content="all done")

        asyncio.run(print_stream(_stream()))
        out = capsys.readouterr().out
        assert "🔧 execute ls" in out
        assert "📤 execute: BETA_CONTENT" in out
        assert "Running tool:" not in out
        assert "Tool completed:" not in out
        assert "all done" in out

    def test_show_tool_calls_false_hides_tool_events(self, capsys):
        async def _stream():
            yield RunResponse(
                event=RunEvent.tool_call_started.value,
                tool_call=_tool("execute", tool_args={"command": "ls"}),
            )
            yield RunResponse(event=RunEvent.run_response.value, content="all done")

        asyncio.run(print_stream(_stream(), show_tool_calls=False))
        out = capsys.readouterr().out
        assert "🔧" not in out
        assert "all done" in out

    def test_thinking_deltas_are_labelled(self, capsys):
        async def _stream():
            yield RunResponse(event=RunEvent.run_response.value, reasoning_content="think-1")
            yield RunResponse(event=RunEvent.run_response.value, content="final")

        asyncio.run(print_stream(_stream()))
        out = capsys.readouterr().out
        assert out.count("💭 THINKING") == 1
        assert "think-1" in out
        assert "💬 ANSWER" in out
        assert "final" in out

    def test_work_dir_is_forwarded(self, capsys):
        async def _stream():
            yield RunResponse(
                event=RunEvent.tool_call_started.value,
                tool_call=_tool("read_file", tool_args={"file_path": "/tmp/proj/pkg/mod.py"}),
            )

        asyncio.run(print_stream(_stream(), work_dir="/tmp/proj"))
        out = capsys.readouterr().out
        assert "pkg/mod.py" in out
        assert "/tmp/proj/pkg/mod.py" not in out

    def test_print_stream_sync_accepts_sync_iterator(self, capsys):
        def _sync_stream():
            yield RunResponse(event=RunEvent.run_response.value, content="sync answer")

        print_stream_sync(_sync_stream())
        assert "sync answer" in capsys.readouterr().out

    def test_print_stream_sync_accepts_async_iterator(self, capsys):
        async def _stream():
            yield RunResponse(event=RunEvent.run_response.value, content="async answer")

        print_stream_sync(_stream())
        assert "async answer" in capsys.readouterr().out

    def test_print_stream_sync_works_inside_a_running_event_loop(self, capsys):
        """``run_sync`` must hop to a worker thread when a loop is already live.

        The common case is a notebook / web handler / pytest-asyncio test that
        calls the sync adapter from inside an event loop.
        """
        async def _stream():
            yield RunResponse(event=RunEvent.run_response.value, content="loop answer")

        async def _caller():
            print_stream_sync(_stream())

        asyncio.run(_caller())
        assert "loop answer" in capsys.readouterr().out

    def test_print_stream_sync_rejects_coroutine_object(self):
        """``run()`` is not a stream: fail loudly instead of hanging."""

        async def _not_a_stream():
            return RunResponse(content="single result")

        coro = _not_a_stream()
        with pytest.raises(TypeError) as exc:
            print_stream_sync(coro)
        msg = str(exc.value)
        assert "print_stream_sync()" in msg
        assert "run_stream" in msg
        assert "print_result" in msg
        # Must be closed so Python does not warn "coroutine was never awaited".
        assert coro.cr_frame is None


# ===========================================================================
# PrinterMixin — legacy surface, delegates to the standalone helpers
# ===========================================================================


class TestPrinterMixinDelegation:
    def test_mixin_methods_are_kept_for_phase1(self):
        for name in (
            "print_response",
            "print_response_stream",
            "print_response_sync",
            "print_response_stream_sync",
            "cli_app",
        ):
            assert callable(getattr(PrinterMixin, name))

    def test_print_response_delegates_to_print_result(self, monkeypatch, capsys):
        seen = {}
        real = printer_mod.print_result

        def spy(response, **kwargs):
            seen["response"] = response
            seen["kwargs"] = kwargs
            return real(response, **kwargs)

        monkeypatch.setattr(printer_mod, "print_result", spy)

        class Host(PrinterMixin):
            work_dir = "/tmp/proj"
            response_model = None

            async def run(self, message=None, messages=None, **kwargs):
                return RunResponse(content="from run()")

        asyncio.run(Host().print_response("hi", show_message=False))
        out = capsys.readouterr().out
        assert seen["response"].content == "from run()"
        assert seen["kwargs"]["work_dir"] == "/tmp/proj"
        assert "from run()" in out

    def test_print_response_shows_message_header(self, capsys):
        class Host(PrinterMixin):
            work_dir = None
            response_model = None

            async def run(self, message=None, messages=None, **kwargs):
                return RunResponse(content="ok")

        asyncio.run(Host().print_response("my prompt", show_message=True))
        out = capsys.readouterr().out
        assert "📝 MESSAGE" in out
        assert "my prompt" in out
        assert "ok" in out

    def test_print_response_stream_delegates_to_print_stream(self, monkeypatch, capsys):
        seen = {}
        real = printer_mod.print_stream

        async def spy(stream_iter, **kwargs):
            seen["kwargs"] = kwargs
            return await real(stream_iter, **kwargs)

        monkeypatch.setattr(printer_mod, "print_stream", spy)

        async def _stream(message=None, messages=None, **kwargs):
            seen["stream_kwargs"] = kwargs
            yield RunResponse(event=RunEvent.run_response.value, content="streamed")

        class Host(PrinterMixin):
            work_dir = None
            response_model = None

            def run_stream(self, **kwargs):
                return _stream(**kwargs)

        asyncio.run(Host().print_response_stream("hi", show_message=False))
        out = capsys.readouterr().out
        assert "streamed" in out
        assert "work_dir" in seen["kwargs"]
        # print_response_stream must ask the runner for intermediate steps so
        # tool/thinking events actually reach the renderer.
        assert seen["stream_kwargs"]["config"].stream_intermediate_steps is True

    def test_print_response_stream_falls_back_for_structured_output(self, capsys):
        class Host(PrinterMixin):
            work_dir = None
            response_model = object()

            async def run(self, message=None, messages=None, **kwargs):
                return RunResponse(content="non-streamed fallback")

            def run_stream(self, **kwargs):  # pragma: no cover - must not be used
                raise AssertionError("run_stream must not be called for response_model")

        asyncio.run(Host().print_response_stream("hi", show_message=False))
        assert "non-streamed fallback" in capsys.readouterr().out

    def test_sync_wrappers_still_callable(self, capsys):
        class Host(PrinterMixin):
            work_dir = None
            response_model = None

            async def run(self, message=None, messages=None, **kwargs):
                return RunResponse(content="sync run")

            async def run_stream(self, message=None, messages=None, **kwargs):
                yield RunResponse(event=RunEvent.run_response.value, content="sync stream")

        Host().print_response_sync("hi", show_message=False)
        assert "sync run" in capsys.readouterr().out
        Host().print_response_stream_sync("hi", show_message=False)
        assert "sync stream" in capsys.readouterr().out

    def test_docstrings_mark_deprecation(self):
        for name in (
            "print_response",
            "print_response_stream",
            "print_response_sync",
            "print_response_stream_sync",
            "cli_app",
        ):
            doc = getattr(PrinterMixin, name).__doc__ or ""
            assert "eprecat" in doc, f"{name} docstring should note deprecation"
        assert "eprecat" in PrinterMixin.__doc__ or "Deprecated" in PrinterMixin.__doc__


# ===========================================================================
# Agent v2 surface — PrinterMixin removed from Agent; standalone helpers used
# ===========================================================================


class TestAgentPrintSurface:
    def test_agent_no_longer_inherits_printer_mixin(self):
        from agentica.agent import Agent

        assert not issubclass(Agent, PrinterMixin)
        agent = Agent(name="A", model=_make_model())
        for name in (
            "print_response",
            "print_response_stream",
            "print_response_sync",
            "print_response_stream_sync",
            "cli_app",
        ):
            assert not hasattr(agent, name), f"Agent must not expose legacy {name} in v2.0"

    def test_standalone_print_stream_renders_agent_stream(self, capsys):
        from agentica.agent import Agent

        async def _stream(*args, **kwargs):
            yield RunResponse(
                event=RunEvent.tool_call_started.value,
                tool_call=_tool("execute", tool_args={"command": "ls"}),
            )
            yield RunResponse(
                event=RunEvent.tool_call_completed.value,
                tool_call=_tool("execute", tool_args={"command": "ls"}, content="BETA_CONTENT"),
            )
            yield RunResponse(event=RunEvent.run_response.value, content="all done")

        agent = Agent(name="A", model=_make_model())
        agent.run_stream = _stream
        asyncio.run(print_stream(agent.run_stream("go")))
        out = capsys.readouterr().out
        assert "🔧 execute ls" in out
        assert "📤 execute: BETA_CONTENT" in out
        assert "all done" in out

    def test_print_stream_renders_typed_v2_events(self, capsys):
        from agentica.run.events import (
            ReasoningDeltaEvent,
            RunFinishedEvent,
            RunStartedEvent,
            TextDeltaEvent,
            ToolCallEndEvent,
            ToolCallStartEvent,
        )

        async def _events():
            yield RunStartedEvent(run_id="r1")
            yield ReasoningDeltaEvent(delta="thinking...", run_id="r1")
            yield ToolCallStartEvent(call_id="c1", name="execute", args={"command": "echo hi"}, run_id="r1")
            yield ToolCallEndEvent(
                call_id="c1",
                name="execute",
                args={"command": "echo hi"},
                result="hi",
                run_id="r1",
            )
            yield TextDeltaEvent(delta="Final ", run_id="r1")
            yield TextDeltaEvent(delta="answer", run_id="r1")
            yield RunFinishedEvent(run_id="r1")

        asyncio.run(print_stream(_events()))
        out = capsys.readouterr().out
        assert "💭 THINKING" in out
        assert "thinking..." in out
        assert "🔧 execute echo hi" in out
        assert "📤 execute: hi" in out
        assert "💬 ANSWER" in out
        assert "Final answer" in out

    def test_print_stream_sync_renders_typed_v2_events(self, capsys):
        from agentica.run.events import RunFinishedEvent, TextDeltaEvent

        def _sync_events():
            yield TextDeltaEvent(delta="hello ")
            yield TextDeltaEvent(delta="sync")
            yield RunFinishedEvent()

        print_stream_sync(_sync_events())
        out = capsys.readouterr().out
        assert "hello sync" in out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
