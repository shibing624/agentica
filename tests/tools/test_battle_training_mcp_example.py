"""Offline unit tests for examples/mcp/05_remote_streamable_http_battle_training.py."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "mcp"
    / "05_remote_streamable_http_battle_training.py"
)


def _load_example_module():
    spec = importlib.util.spec_from_file_location("battle_training_mcp_example", EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validate_mcp_url_accepts_https_and_localhost():
    mod = _load_example_module()
    assert mod.validate_mcp_url("https://api.battle.training/mcp") == "https://api.battle.training/mcp"
    assert mod.validate_mcp_url("http://127.0.0.1:8000/mcp") == "http://127.0.0.1:8000/mcp"
    assert mod.validate_mcp_url("http://localhost:8000/mcp") == "http://localhost:8000/mcp"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://api.battle.training/mcp",
        "file:///etc/passwd",
        "ftp://example.com/mcp",
        "https://",
    ],
)
def test_validate_mcp_url_rejects_unsafe_urls(bad_url: str):
    mod = _load_example_module()
    with pytest.raises(ValueError):
        mod.validate_mcp_url(bad_url)


def test_ensure_read_only_tool_blocks_write_tools():
    mod = _load_example_module()
    assert mod.ensure_read_only_tool("get_rules") == "get_rules"
    assert mod.ensure_read_only_tool("get_ladder") == "get_ladder"
    with pytest.raises(PermissionError):
        mod.ensure_read_only_tool("create_bot")
    with pytest.raises(PermissionError):
        mod.ensure_read_only_tool("upload_version")


def test_create_readonly_mcp_tool_sets_include_tools():
    mod = _load_example_module()
    tool = mod.create_readonly_mcp_tool()
    assert tool._url == mod.DEFAULT_MCP_URL
    assert set(tool.include_tools or []) == set(mod.READ_ONLY_TOOLS)


def test_call_read_only_tool_invokes_mock_client():
    mod = _load_example_module()
    fake_client = SimpleNamespace(
        call_tool=AsyncMock(return_value={"content": [{"type": "text", "text": "rules ok"}]}),
        extract_result_text=lambda r: r["content"][0]["text"],
    )
    out = asyncio.run(mod.call_read_only_tool(fake_client, "get_rules", {}))
    assert out == "rules ok"
    fake_client.call_tool.assert_awaited_once_with("get_rules", {})

    with pytest.raises(PermissionError):
        asyncio.run(mod.call_read_only_tool(fake_client, "create_bot", {"name": "x"}))
