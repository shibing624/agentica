# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Tests for __init__.py lazy loading mechanism.
"""
import sys
import os
import threading
import importlib
import subprocess

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ===========================================================================
# TestCoreImports
# ===========================================================================


class TestCoreImports:
    """Test that Tier 1 core symbols are importable from top-level agentica."""

    def test_agent_importable(self):
        from agentica import Agent
        assert Agent is not None

    def test_model_importable(self):
        from agentica import Model
        assert Model is not None

    def test_create_model_importable(self):
        from agentica import create_model
        assert create_model is not None

    def test_message_importable(self):
        from agentica import Message
        assert Message is not None

    def test_run_result_importable(self):
        from agentica import RunResult
        assert RunResult is not None

    def test_tool_importable(self):
        from agentica import Tool, Toolset, HostedTool, tool, ToolContext
        assert Tool is not None
        assert Toolset is not None
        assert HostedTool is not None
        assert tool is not None
        assert ToolContext is not None

    def test_run_and_loop_apis_importable(self):
        from agentica import run, stream, run_sync, stream_sync, agent_loop, iter_run, TurnStep
        assert all(x is not None for x in (run, stream, run_sync, stream_sync, agent_loop, iter_run, TurnStep))

    def test_session_and_middleware_importable(self):
        from agentica import Session, Middleware, Event
        assert Session is not None
        assert Middleware is not None
        assert Event is not None

    def test_submodules_importable_from_canonical_paths(self):
        from agentica.model.openai.chat import OpenAIChat
        from agentica.workspace import Workspace
        from agentica.memory import WorkingMemory
        assert OpenAIChat is not None
        assert Workspace is not None
        assert WorkingMemory is not None


# ===========================================================================
# TestLazyLoadOptional
# ===========================================================================


class TestLazyLoadOptional:
    """Test that optional modules use lazy loading."""

    def test_agentica_import_does_not_load_provider_sdks(self):
        """Bare SDK import should not eagerly import provider/OCR dependencies."""
        script = """
import json
import sys
import agentica
heavy = (
    'openai', 'anthropic', 'imgocr', 'cv2',
    'agentica.memory.summarizer', 'agentica.agent.base',
    'agentica.compression', 'httpx', 'rich.console',
)
loaded = [name for name in heavy if name in sys.modules]
print(json.dumps(loaded))
raise SystemExit(1 if loaded else 0)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def test_cli_main_import_does_not_load_provider_sdks_or_ocr(self):
        """Importing the CLI entrypoint should stay lightweight before model creation."""
        script = """
import json
import sys
import agentica.cli.main
loaded = [name for name in ('openai', 'anthropic', 'imgocr', 'cv2') if name in sys.modules]
print(json.dumps(loaded))
raise SystemExit(1 if loaded else 0)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def test_guardrails_importable(self):
        """Guardrails should be accessible."""
        try:
            from agentica.guardrails import InputGuardrail, OutputGuardrail
            assert InputGuardrail is not None
        except ImportError:
            pytest.skip("Guardrails not available")


# ===========================================================================
# TestThreadSafety
# ===========================================================================


class TestThreadSafety:
    """Test that concurrent imports don't cause issues."""

    def test_concurrent_imports_no_error(self):
        """Multiple threads importing agentica simultaneously should not crash."""
        errors = []

        def _import_agentica():
            try:
                import agentica
                _ = agentica.Agent
                _ = agentica.create_model
                _ = agentica.Tool
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_import_agentica) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert len(errors) == 0, f"Import errors: {errors}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
