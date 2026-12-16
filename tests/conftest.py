# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Shared fixtures for all test modules.
"""
import asyncio
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# IMPORTANT: disable agentica's default file sink (~/.agentica/logs/<date>.log)
# for the entire pytest session. Tests deliberately trigger error paths
# (e.g. "fts unavailable" mocks, fake corrupt sessions) and the resulting
# WARNING/ERROR lines must NOT pollute the user's real CLI log file —
# users tail that file and would mistake test-induced warnings for runtime
# bugs.
#
# Must be set BEFORE any `import agentica.*` because agentica/config/env.py
# reads this env var at import time and wires up loguru sinks immediately.
# Empty string is the documented "disable file sink" sentinel in config/env.py.
os.environ.setdefault("AGENTICA_LOG_FILE", "")

# Runner egress installs lazily even in SDK/non-interactive paths. Never let a
# test process execute the user's real hook consumers from ~/.agentica.
# Hook-specific tests install explicit in-memory configs or override this env.
os.environ["AGENTICA_HOOKS_ENABLED"] = "0"

# A background pytest must not register its simulated watches with its host.
os.environ.pop("AGENTICA_BG_RECORD_PATH", None)
os.environ.pop("AGENTICA_BG_WATCH_SPEC_PATH", None)

# The gateway's local token gate is ON in production, and every existing
# gateway test is about what a route *does*, not about how it is guarded — so
# they run with the gate open rather than each one carrying a header. The gate
# itself is covered by tests/gateway/test_gateway_auth.py, which turns it back
# on explicitly (auth.auth_enabled() reads the env per request, so a test can).
os.environ["GATEWAY_AUTH"] = "false"

import atexit
import shutil
import tempfile

# Runtime state under $AGENTICA_CACHE_DIR (the peers tree, and the gateway's
# runtime.json holding a live port + token) must not be the user's real one:
# a TestClient runs the gateway lifespan for real, and publishing from a test
# would overwrite the record of the gateway they actually have running — a
# desktop shell would then attach to a port nobody is listening on. Set before
# any `import agentica.*`, which reads this env at import time.
_CACHE_TMPDIR = tempfile.mkdtemp(prefix="agentica-test-cache-")
os.environ["AGENTICA_CACHE_DIR"] = _CACHE_TMPDIR
os.environ.setdefault("AGENTICA_DOTENV_PATH", os.path.join(_CACHE_TMPDIR, ".env"))
atexit.register(shutil.rmtree, _CACHE_TMPDIR, ignore_errors=True)

# Never let test runs (pytest fixtures / mock agents like `prefix-keep`) emit
# traces to the developer's real Langfuse project via shell env, ~/.agentica/.env,
# or ~/.agentica/config.yaml. Clear before importing `agentica.*` (so `env.py`
# does not freeze them) and also clear after import in case `load_dotenv()` /
# `apply_global_config()` populated them from CWD `.env` or `config.yaml`.
_LANGFUSE_ENV_KEYS = (
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_HOST",
)
for _k in _LANGFUSE_ENV_KEYS:
    os.environ.pop(_k, None)
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

import pytest
from unittest.mock import AsyncMock, MagicMock
from agentica.agent import Agent
import agentica.agent.base as _agent_base_mod
import agentica.config as _config_mod
import agentica.config.env as _config_env_mod
import agentica.utils.langfuse_integration as _langfuse_mod
from agentica.model.base import Model
from agentica.model.response import ModelResponse

for _k in _LANGFUSE_ENV_KEYS:
    os.environ.pop(_k, None)
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
for _mod in (_config_mod, _config_env_mod, _agent_base_mod, _langfuse_mod):
    for _attr in ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_BASE_URL"):
        if _attr in _mod.__dict__:
            setattr(_mod, _attr, None)
_langfuse_mod._langfuse_available = False

# One session-wide root for the per-test isolation dirs. Creating a directory
# per test is cheap; deleting one per test is not (rmtree per test added
# seconds to the suite, and a background thread still writing during cleanup
# turned into xdist teardown errors). Everything goes away with the root.
_SESSION_TEST_ROOT = tempfile.mkdtemp(prefix="agentica-test-dirs-")
atexit.register(shutil.rmtree, _SESSION_TEST_ROOT, ignore_errors=True)


def _fresh_test_dir(prefix: str) -> str:
    """A unique directory under the session root (never cleaned per test)."""
    return tempfile.mkdtemp(prefix=prefix, dir=_SESSION_TEST_ROOT)


@pytest.fixture(autouse=True)
def _isolate_langfuse(monkeypatch):
    """Ensure every test runs with Langfuse disabled unless it mocks it explicitly."""
    for key in _LANGFUSE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    for mod in (_config_mod, _config_env_mod, _agent_base_mod, _langfuse_mod):
        for attr in ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_BASE_URL"):
            if attr in mod.__dict__:
                monkeypatch.setattr(mod, attr, None)
    monkeypatch.setattr(_langfuse_mod, "_langfuse_available", False)
    yield


@pytest.fixture(autouse=True)
def _isolate_default_project_dir(monkeypatch):
    """Prevent tests from spilling real files into ~/.agentica/projects/.

    SessionLog, tool-result spill, peers, and project.json all resolve paths
    via ``project_store`` (live ``AGENTICA_PROJECTS_DIR`` env). Patch the env
    for every test so accidental Agent/SessionLog construction cannot write
    into this repo's real projects tree. ``AGENTICA_HOME`` isolates callers
    that read ``os.getenv("AGENTICA_HOME")`` dynamically (e.g. ``MCPConfig``,
    ``project_store``, ``profiles``); import-time constants are not altered.
    """
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", _fresh_test_dir("projects-"))
    monkeypatch.setenv("AGENTICA_HOME", _fresh_test_dir("home-"))
    yield


@pytest.fixture(autouse=True)
def _isolate_gateway_accounts():
    """Keep the gateway's password hash and web sessions out of the real home.

    ``auth.json`` lives under ``$AGENTICA_HOME`` (a cache wipe must not lose a
    password), and ``AGENTICA_HOME`` is read at import — so the env var is not
    the seam here; the store is. Skipped entirely without ``[gateway]``.
    """
    try:
        from agentica_gateway import accounts
    except ImportError:
        yield
        return
    accounts.use_store_for_tests(os.path.join(_fresh_test_dir("gateway-"), "auth.json"))
    try:
        yield
    finally:
        accounts.use_store_for_tests(accounts.AUTH_FILE)


@pytest.fixture(autouse=True)
def opened_externally(monkeypatch):
    """Nothing a test does may open a window on the developer's desktop.

    The gateway's ``POST /api/open`` ends in ``settings._open_os`` (``open``,
    ``open -R``, ``xdg-open``, ``explorer``), and the WeChat login falls back to
    ``webbrowser.open`` for its QR code. One test once let a real authorised
    ``/api/open`` through and every test run popped Finder on /tmp. Both are
    replaced for every test; a test that cares asks for this fixture and
    asserts on what was recorded, as ``(target, app)`` or ``(url, "browser")``.
    The argv each platform would run is ``settings._open_command``, a pure
    function, tested on its own.
    """
    opened: list = []
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append((url, "browser")) or True)
    try:
        from agentica_gateway.routes import settings as settings_routes
    except ImportError:  # bare CI: no gateway, nothing to open
        yield opened
        return
    def _record(target, app):
        opened.append((target, app))

    # The real one, for the single test that checks it with Popen stubbed.
    _record.real = settings_routes._open_os
    monkeypatch.setattr(settings_routes, "_open_os", _record)
    # The folder chooser blocks on a real window the same way; a test that wants
    # a pick replaces this itself.
    _no_pick = lambda cmd: None  # noqa: E731
    _no_pick.real = settings_routes._pick_directory_os
    monkeypatch.setattr(settings_routes, "_pick_directory_os", _no_pick)
    yield opened


@pytest.fixture(scope="session", autouse=True)
def _isolate_model_catalog():
    """Prevent background model-catalog refreshes from fetching models.dev during tests."""
    import agentica.model.cost as _cost_mod

    def _noop_background_refresh() -> None:
        with _cost_mod._CATALOG_REFRESH_LOCK:
            _cost_mod._CATALOG_REFRESH_INFLIGHT = False

    with _cost_mod._CATALOG_REFRESH_LOCK:
        _cost_mod._CATALOG_REFRESH_INFLIGHT = False
        _cost_mod._CATALOG_REFRESH_STARTED = False
    mp = pytest.MonkeyPatch()
    mp.setattr(_cost_mod, "_run_background_refresh", _noop_background_refresh)
    try:
        yield
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
def _isolate_skill_dir(monkeypatch):
    """Keep skill loading and skill CRUD off the user's real
    ``~/.agentica/skills``."""
    tmpdir = _fresh_test_dir("skills-")
    monkeypatch.setenv("AGENTICA_SKILL_DIR", tmpdir)
    monkeypatch.setattr("agentica.config.AGENTICA_SKILL_DIR", tmpdir, raising=False)
    monkeypatch.setattr("agentica.skills.skill_loader.AGENTICA_SKILL_DIR", tmpdir, raising=False)
    yield


# ---------------------------------------------------------------------------
# Simple tool helpers (usable as Agent tools)
# ---------------------------------------------------------------------------

def sync_add(a: int, b: int) -> str:
    """Add two numbers synchronously."""
    return str(a + b)


def sync_multiply(a: int, b: int) -> str:
    """Multiply two numbers synchronously."""
    return str(a * b)


async def async_search(query: str) -> str:
    """Search for something asynchronously."""
    await asyncio.sleep(0.01)
    return f"Result for: {query}"


async def async_slow_tool(seconds: float = 0.1) -> str:
    """A slow async tool for timing tests."""
    await asyncio.sleep(seconds)
    return f"Completed after {seconds}s"


def failing_tool() -> str:
    """A tool that always raises."""
    raise ValueError("Tool intentionally failed")


async def async_failing_tool() -> str:
    """An async tool that always raises."""
    raise RuntimeError("Async tool intentionally failed")


# ---------------------------------------------------------------------------
# Model fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_model_response():
    """A simple ModelResponse with text content."""
    return ModelResponse(content="Hello from mock model!")


@pytest.fixture
def mock_model(mock_model_response):
    """A mock Model that returns a simple text response via async response()."""
    model = MagicMock(spec=Model)
    model.id = "mock-model"
    model.name = "MockModel"
    model.provider = "mock"
    model.tools = None
    model.functions = {}
    model.function_call_stack = None
    model.run_tools = True
    model.tool_call_limit = None
    model.system_prompt = None
    model.instructions = None
    model.use_structured_outputs = None
    model.supports_structured_outputs = False
    model.context_window = 128000
    model.metrics = {}
    model.response_format = None
    model.session_id = None
    model.user_id = None
    model.agent_name = None
    model.tool_choice = None

    model.response = AsyncMock(return_value=mock_model_response)
    model.response_stream = AsyncMock(return_value=_empty_async_iter())
    model.get_tools_for_api = MagicMock(return_value=None)
    model.add_tool = MagicMock()
    model.sanitize_messages = Model.sanitize_messages
    model.to_dict = MagicMock(return_value={"id": "mock-model"})
    model.deactivate_function_calls = MagicMock()
    return model


@pytest.fixture
def simple_agent(mock_model):
    """An Agent with a mock model and no tools (for basic run tests)."""
    agent = Agent(name="TestAgent", model=mock_model)
    return agent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _empty_async_iter():
    """An empty async iterator."""
    return
    yield  # noqa – makes this an async generator


async def async_iter_from_list(items):
    """Turn a list into an async iterator."""
    for item in items:
        yield item
