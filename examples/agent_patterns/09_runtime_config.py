# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Runtime Config Demo - Tool/Skill enable/disable control.

Demonstrates three levels of tool/skill control:
1. Agent-level: enable_tool / disable_tool / enable_skill / disable_skill
2. Workspace-level: .agentica/runtime_config.yaml
3. Query-level: run(agent, ..., options=RunOptions(enabled_tools=[...]))
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, RunOptions
from agentica.toolsets import FileToolset, ShellToolset, TodoToolset, WebToolset


def _make_default_toolsets():
    return [FileToolset(), ShellToolset(), WebToolset(), TodoToolset()]


def demo_agent_level_control():
    """Demo 1: Agent-level tool enable/disable."""
    print("=" * 60)
    print("Demo 1: Agent-level tool enable/disable")
    print("=" * 60)

    agent = Agent(
        name="demo-agent",
        model="openai:gpt-4o-mini",
        tools=_make_default_toolsets(),
    )

    all_tools = agent.get_tools()
    print(f"\nTotal toolsets: {len(all_tools)}")

    # Disable execute tool
    agent.disable_tool("execute")
    print(f"After disable_tool('execute'): execute enabled = {agent._is_tool_enabled('execute')}")
    print(f"  read_file enabled = {agent._is_tool_enabled('read_file')}")

    # Re-enable
    agent.enable_tool("execute")
    print(f"After enable_tool('execute'): execute enabled = {agent._is_tool_enabled('execute')}")
    print()


def demo_query_level_control():
    """Demo 2: Query-level tool whitelist via RunOptions."""
    print("=" * 60)
    print("Demo 2: Query-level tool whitelist via RunOptions")
    print("=" * 60)

    agent = Agent(
        name="demo-agent",
        model="openai:gpt-4o-mini",
        tools=_make_default_toolsets(),
    )

    # When enabled_tools is set, only listed tools are available for that run
    options = RunOptions(enabled_tools=["web_search", "read_file"])
    print(f"\nRunOptions(enabled_tools={options.enabled_tools})")
    print("  - web_search: allowed")
    print("  - read_file: allowed")
    print("  - execute: blocked (not in whitelist)")
    print("  - write_file: blocked (not in whitelist)")

    # Simulates what Runner applies inside run(agent, ..., options=options)
    agent._enabled_tools = options.enabled_tools
    print(f"\n  agent._is_tool_enabled('web_search') = {agent._is_tool_enabled('web_search')}")
    print(f"  agent._is_tool_enabled('read_file') = {agent._is_tool_enabled('read_file')}")
    print(f"  agent._is_tool_enabled('execute') = {agent._is_tool_enabled('execute')}")
    print(f"  agent._is_tool_enabled('write_file') = {agent._is_tool_enabled('write_file')}")

    agent._enabled_tools = None
    print()


def demo_priority():
    """Demo 3: Priority - query > agent > default."""
    print("=" * 60)
    print("Demo 3: Priority - query-level > agent-level > default")
    print("=" * 60)

    agent = Agent(
        name="demo-agent",
        model="openai:gpt-4o-mini",
        tools=_make_default_toolsets(),
    )

    print(f"\n[Default] execute = {agent._is_tool_enabled('execute')}")

    agent.disable_tool("execute")
    print(f"[Agent-level disable] execute = {agent._is_tool_enabled('execute')}")

    agent._enabled_tools = ["execute", "read_file"]
    print(f"[Query-level whitelist] execute = {agent._is_tool_enabled('execute')}")
    print(f"[Query-level whitelist] write_file = {agent._is_tool_enabled('write_file')}")

    agent._enabled_tools = None
    print()


def demo_yaml_config():
    """Demo 4: Workspace YAML config — create file, load, and verify."""
    print("=" * 60)
    print("Demo 4: Workspace YAML config — create, load & verify")
    print("=" * 60)

    yaml_content = """\
tools:
  execute:
    enabled: false
  write_file:
    enabled: true
  web_search:
    enabled: true

skills:
  iwiki-doc:
    enabled: false
  paper-digest:
    enabled: true
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        config_dir = os.path.join(tmpdir, ".agentica")
        os.makedirs(config_dir, exist_ok=True)
        config_path = os.path.join(config_dir, "runtime_config.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)
        print(f"\nCreated YAML config at: {config_path}")
        print(f"Content:\n{yaml_content}")

        original_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            agent = Agent(
                name="yaml-demo-agent",
                model="openai:gpt-4o-mini",
                tools=_make_default_toolsets(),
            )

            print("Loaded _tool_runtime_configs:")
            for name, cfg in agent._tool_runtime_configs.items():
                print(f"  {name}: enabled={cfg.enabled}")

            print("\nLoaded _skill_runtime_configs:")
            for name, cfg in agent._skill_runtime_configs.items():
                print(f"  {name}: enabled={cfg.enabled}")

            assert agent._is_tool_enabled("execute") is False, "execute should be disabled"
            assert agent._is_tool_enabled("write_file") is True, "write_file should be enabled"
            assert agent._is_tool_enabled("read_file") is True, "read_file should default to True"
            assert agent._is_skill_enabled("iwiki-doc") is False, "iwiki-doc should be disabled"
            assert agent._is_skill_enabled("paper-digest") is True, "paper-digest should be enabled"
            print("\n✅ All YAML config assertions passed!")
        finally:
            os.chdir(original_cwd)
    print()


if __name__ == "__main__":
    demo_agent_level_control()
    demo_query_level_control()
    demo_priority()
    demo_yaml_config()
