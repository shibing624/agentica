# -*- coding: utf-8 -*-
"""Tests for Claude Code / Codex MCP importer and auto_defer threshold."""
import importlib.util
import json
from types import SimpleNamespace

import pytest

from agentica.mcp.config import (
    AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD,
    AUTO_DEFER_MCP_TOOL_THRESHOLD,
    AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD,
    MCPConfig,
)
from agentica.mcp.importer import discover_external_mcp_servers, import_mcp_servers


def test_discover_and_import_claude_code_and_codex(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".claude.json").write_text(json.dumps({
        "mcpServers": {
            "cc-docs": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer abc"}},
            "cc-off": {"command": "npx", "disabled": True},
        }
    }), encoding="utf-8")

    codex_dir = home / ".codex"
    codex_dir.mkdir()
    (codex_dir / "config.toml").write_text(
        '[mcp_servers.cx-files]\ncommand = "npx"\nargs = ["-y", "@example/files"]\n'
        '[mcp_servers.cx-files.env]\nAPI_TOKEN = "secret"\n\n'
        '[mcp_servers.cx-off]\ncommand = "node"\nenabled = false\n',
        encoding="utf-8",
    )

    target = tmp_path / "agentica" / "mcp.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"mcpServers": {"cc-docs": {"url": "https://existing.local"}}}), encoding="utf-8")

    preview = discover_external_mcp_servers(home_dir=home, env={}, target_path=target)
    names = [s["name"] for s in preview["servers"]]
    assert names == ["cc-docs", "cx-files"]
    assert preview["servers"][0]["already_exists"] is True
    assert preview["servers"][1]["already_exists"] is False
    assert preview["servers"][1]["env_keys"] == ["API_TOKEN"]

    res = import_mcp_servers(
        home_dir=home,
        env={},
        target_path=target,
        defer_loading=True,
        overwrite=False,
    )
    assert res["imported"] == [{"name": "cx-files", "source": "codex"}]
    assert res["skipped"] == [{"name": "cc-docs", "source": "claude-code", "reason": "already_exists"}]

    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["mcpServers"]["cx-files"]["defer_loading"] is True
    assert written["mcpServers"]["cx-files"]["env"]["API_TOKEN"] == "secret"
    assert written["mcpServers"]["cc-docs"]["url"] == "https://existing.local"


def test_discover_and_import_kimi_zcode_and_antigravity(tmp_path):
    home = tmp_path / "home"
    home.mkdir()

    # Kimi Code (~/.kimi-code/mcp.json)
    kimi_dir = home / ".kimi-code"
    kimi_dir.mkdir()
    (kimi_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "km-http": {"transport": "http", "url": "https://kimi.example/mcp"},
            "km-remote": {"command": "npx", "environment_id": "remote-box"},
            "km-cloud": {"command": "node", "executor": "cloud"},
            "km-sse-skip": {"transport": "sse", "url": "https://sse.example/mcp"},
        }
    }), encoding="utf-8")

    # ZCode (~/.zcode/cli/config.json -> mcp.servers)
    zcode_dir = home / ".zcode" / "cli"
    zcode_dir.mkdir(parents=True)
    (zcode_dir / "config.json").write_text(json.dumps({
        "mcp": {
            "servers": {
                "zc-local": {"type": "stdio", "command": "uvx", "args": ["mcp-server-git"]},
                "zc-remote": {"type": "streamableHttp", "url": "https://zc.example/mcp"},
                "zc-off": {"command": "node", "disabled": True},
            }
        }
    }), encoding="utf-8")

    # Antigravity (~/.gemini/config/mcp_config.json with serverUrl)
    ag_dir = home / ".gemini" / "config"
    ag_dir.mkdir(parents=True)
    (ag_dir / "mcp_config.json").write_text(json.dumps({
        "mcpServers": {
            "ag-url": {"serverUrl": "https://ag.example/mcp", "headers": {"X-Key": "k"}},
        }
    }), encoding="utf-8")

    target = tmp_path / "agentica" / "mcp.json"
    preview = discover_external_mcp_servers(home_dir=home, env={}, target_path=target)
    by_name = {s["name"]: s for s in preview["servers"]}
    assert set(by_name) == {"km-http", "zc-local", "zc-remote", "ag-url"}
    assert by_name["km-http"]["source"] == "kimi-code"
    assert by_name["km-http"]["type"] == "sse"
    assert by_name["zc-local"]["source"] == "zcode"
    assert by_name["zc-local"]["type"] == "stdio"
    assert by_name["zc-remote"]["source"] == "zcode"
    assert by_name["ag-url"]["source"] == "antigravity"
    assert by_name["ag-url"]["type"] == "sse"

    res = import_mcp_servers(home_dir=home, env={}, target_path=target, defer_loading=False)
    assert {r["name"] for r in res["imported"]} == {"km-http", "zc-local", "zc-remote", "ag-url"}
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["mcpServers"]["ag-url"]["url"] == "https://ag.example/mcp"
    assert written["mcpServers"]["km-http"]["url"] == "https://kimi.example/mcp"
    assert written["mcpServers"]["zc-local"]["command"] == "uvx"
    assert written["mcpServers"]["zc-remote"]["url"] == "https://zc.example/mcp"


def test_antigravity_empty_file_is_ignored_cleanly(tmp_path):
    home = tmp_path / "home"
    ag_dir = home / ".gemini" / "config"
    ag_dir.mkdir(parents=True)
    (ag_dir / "mcp_config.json").write_text("   \n", encoding="utf-8")

    preview = discover_external_mcp_servers(
        sources=["antigravity"],
        home_dir=home,
        env={},
        target_path=tmp_path / "mcp.json",
    )
    assert preview["servers"] == []
    assert preview["errors"] == []


def test_default_target_preserves_legacy_mcp_config_json(tmp_path, monkeypatch):
    from agentica.mcp.importer import default_agentica_mcp_path

    agentica_home = tmp_path / "home"
    agentica_home.mkdir()
    legacy = agentica_home / "mcp_config.json"
    legacy.write_text('{"mcpServers":{"old":{"command":"echo"}}}', encoding="utf-8")
    monkeypatch.setenv("AGENTICA_HOME", str(agentica_home))
    assert default_agentica_mcp_path() == legacy


def test_auto_defer_threshold_marks_large_implicit_mcp_server(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="MCP tests require the mcp extra")
    from agentica.agent import Agent
    from agentica.agent.config import ToolConfig
    from agentica.model.openai import OpenAIChat
    from agentica.tools import mcp_tool

    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(json.dumps({
        "mcpServers": {
            "large_implicit": {"command": "test-large"},
            "large_eager": {"command": "test-eager", "defer_loading": False},
        }
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    many = [{"name": f"t_{i}"} for i in range(AUTO_DEFER_MCP_TOOL_THRESHOLD + 2)]

    def discover(servers):
        for s in servers:
            s._register_tool_specs(many)
        return servers

    monkeypatch.setattr(mcp_tool, "prepare_mcp_servers", discover)

    cfg = MCPConfig(config_path=str(cfg_path))
    assert cfg.servers["large_implicit"].defer_loading_explicit is False
    assert cfg.servers["large_eager"].defer_loading_explicit is True

    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="fake"),
        tool_config=ToolConfig(auto_load_mcp=True),
    )
    agent.update_model()
    wire_names = {t.get("function", {}).get("name") or t.get("name") for t in (agent.model.tools or [])}
    # large_implicit (> threshold, no explicit defer_loading) was auto-deferred -> UseCapabilityTool added
    assert "use_capability" in wire_names
    assert "t_0" not in wire_names or any(
        fn.deferred for fn in agent.model.functions.values() if fn.origin and fn.origin.provider_name == "large_implicit"
    )


def test_auto_defer_triggers_by_schema_size_and_aggregate_budget(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="MCP tests require the mcp extra")
    from agentica.agent import Agent
    from agentica.agent.config import ToolConfig
    from agentica.model.openai import OpenAIChat
    from agentica.tools import mcp_tool

    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(json.dumps({
        "mcpServers": {
            "heavy_few_tools": {"command": "test-heavy"},
            "medium_a": {"command": "test-med-a"},
            "medium_b": {"command": "test-med-b"},
            "medium_c": {"command": "test-med-c"},
            "explicit_eager": {"command": "test-explicit", "defer_loading": False},
        }
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    heavy_desc = "X" * (AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD // 2 + 200)
    med_desc = "M" * (AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD // 3)

    def discover(servers):
        for s in servers:
            label = s._config_server_name
            if label == "heavy_few_tools":
                # Only 2 tools (<= 8) but schema exceeds per-server char budget.
                s._register_tool_specs([
                    {"name": "heavy_1", "description": heavy_desc},
                    {"name": "heavy_2", "description": heavy_desc},
                ])
            elif label == "explicit_eager":
                s._register_tool_specs([{"name": "eager_tool", "description": med_desc}])
            else:
                s._register_tool_specs([{"name": f"{label}_tool", "description": med_desc}])
        return servers

    monkeypatch.setattr(mcp_tool, "prepare_mcp_servers", discover)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="fake"),
        tool_config=ToolConfig(auto_load_mcp=True),
    )
    agent.update_model()

    # heavy_few_tools exceeded per-server schema budget despite having only 2 tools.
    assert agent.model.functions["heavy_1"].deferred is True
    assert agent.model.functions["heavy_2"].deferred is True
    # explicit defer_loading=False stays eager even under aggregate budget pressure.
    assert agent.model.functions["eager_tool"].deferred is False
    # Aggregate budget deferred at least one implicit medium server so total eager stays bounded.
    medium_deferred = [
        agent.model.functions[f"{name}_tool"].deferred
        for name in ("medium_a", "medium_b", "medium_c")
    ]
    assert any(medium_deferred)
    assert not all(medium_deferred)


def test_sdk_backed_names_keep_the_install_hint_without_the_extra():
    """The package and its config/importer submodules import without the SDK;
    only the SDK-backed classes (MCPClient, MCPServer*) raise the install hint."""
    if importlib.util.find_spec("mcp") is not None:
        pytest.skip("mcp SDK installed")
    import agentica.mcp as mcp_pkg

    with pytest.raises(ImportError, match=r"pip install agentica\[mcp\]"):
        _ = mcp_pkg.MCPClient
