# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: User-registered CLI tools.

A CLI tool is a local command (e.g. ``gh``, ``kubectl``, ``docker``) exposed to
the agent as a callable function. Definitions live in ``$AGENTICA_HOME/cli_tools.json``:

    {
      "cliTools": {
        "gh": {
          "description": "GitHub CLI: issues, pull requests, releases",
          "command": "gh",
          "args": [],
          "env": {},
          "timeout": 60
        }
      }
    }

Commands run with ``shell=False`` (arguments are shlex-split by the agent-facing
parameter, never parsed by a shell), so a model-supplied argument string cannot
inject shell syntax. They share the agent's OS sandbox when ``SandboxConfig``
turns it on, and approvals classify them like ``execute`` (read-only mode parks
non-read-only commands; the hard-unsafe check applies).
"""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from agentica.config import AGENTICA_HOME
from agentica.tools.base import Tool
from agentica.tools.safety import check_command_safety, is_catastrophic

MAX_OUTPUT_CHARS = 20_000
_ACTIVE_CLI_TOOLS: Dict[str, str] = {}
_CONFIG_CACHE: Dict[str, Any] = {"key": None, "configs": {}}


def cli_tools_config_path() -> Path:
    return Path(os.path.expanduser(os.getenv("AGENTICA_HOME", AGENTICA_HOME))) / "cli_tools.json"


def load_cli_tool_configs(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    p = Path(path) if path else cli_tools_config_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    tools = data.get("cliTools") if isinstance(data, dict) else None
    if not isinstance(tools, dict):
        return {}
    return {
        str(name): cfg
        for name, cfg in tools.items()
        if isinstance(cfg, dict) and str(cfg.get("command") or "").strip()
    }


def cli_tool_base_command(name: str) -> Optional[str]:
    """Command prefix registered for CLI tool ``name`` (used by approvals).

    Falls back to reading ``cli_tools.json`` so a classification running before
    any CliTool was constructed still knows the tool is command execution.
    """
    if name in _ACTIVE_CLI_TOOLS:
        return _ACTIVE_CLI_TOOLS[name]
    cfg = _cached_cli_tool_configs().get(name)
    if not cfg:
        return None
    command = str(cfg.get("command") or "").strip()
    if not command:
        return None
    prefix_args = [str(a) for a in (cfg.get("args") or [])]
    return " ".join([command, *prefix_args])


def _cached_cli_tool_configs() -> Dict[str, Dict[str, Any]]:
    """Configs cached by file mtime — approvals classify many calls per turn."""
    p = cli_tools_config_path()
    try:
        key = (str(p), p.stat().st_mtime_ns)
    except OSError:
        _CONFIG_CACHE["key"] = None
        _CONFIG_CACHE["configs"] = {}
        return {}
    if _CONFIG_CACHE["key"] != key:
        _CONFIG_CACHE["key"] = key
        _CONFIG_CACHE["configs"] = load_cli_tool_configs(p)
    return _CONFIG_CACHE["configs"]


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


class CliTool(Tool):
    """Wrap each configured CLI command as one agent tool accepting ``args``."""

    def __init__(
        self,
        configs: Optional[Dict[str, Dict[str, Any]]] = None,
        work_dir: Optional[str] = None,
        sandbox_config: Any = None,
    ):
        super().__init__(name="cli", description="User-registered command-line tools")
        self.configs = configs if configs is not None else load_cli_tool_configs()
        self.work_dir = work_dir
        self.sandbox_config = sandbox_config
        for name, cfg in self.configs.items():
            self._register_one(name, cfg)

    def clone_for_background(self) -> "CliTool":
        return CliTool(configs=self.configs, work_dir=self.work_dir, sandbox_config=self.sandbox_config)

    async def _sandbox_argv(self, shell_cmd: str) -> list[str]:
        from agentica.tools.os_sandbox import (
            SandboxPolicy,
            protected_repo_roots,
            resolve_policy_paths,
            wrap_command,
        )

        config = self.sandbox_config
        session_dir = str(self.work_dir) if self.work_dir else os.getcwd()
        dirs = [*config.writable_dirs, session_dir]
        roots, read_only = await resolve_policy_paths(dirs)
        repo_roots = await asyncio.to_thread(protected_repo_roots, dirs)
        policy = SandboxPolicy(
            writable_roots=roots,
            read_only_paths=read_only,
            blocked_components=tuple(config.blocked_paths),
            network_access=config.network_access,
            protected_repo_roots=repo_roots,
        )
        return wrap_command(shell_cmd, policy)

    def _register_one(self, name: str, cfg: Dict[str, Any]) -> None:
        command = str(cfg.get("command") or "").strip()
        prefix_args = [str(a) for a in (cfg.get("args") or [])]
        timeout = float(cfg.get("timeout") or 60)
        cwd = cfg.get("cwd") or self.work_dir or None
        env_extra = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        user_desc = str(cfg.get("description") or "").strip()
        _ACTIVE_CLI_TOOLS[name] = " ".join([command, *prefix_args])
        os_sandbox = bool(self.sandbox_config is not None and getattr(self.sandbox_config, "os_sandbox", False))

        async def run(args: str = "", input: str = "") -> str:
            try:
                extra = shlex.split(args or "")
            except ValueError as exc:
                return f"Invalid arguments: {exc}"
            tokens = [command, *prefix_args, *extra]
            shell_cmd = shlex.join(tokens)
            safety = check_command_safety(shell_cmd)
            if safety["action"] == "block":
                from agentica.agent.approvals import approved_by_user

                if is_catastrophic(safety) and not approved_by_user.get():
                    return (
                        f"{safety['reason']}. Refused in every permission mode; if this is really "
                        "intended, the user must run it themselves."
                    )
            env = {**os.environ, **env_extra} if env_extra else None
            try:
                if os_sandbox:
                    argv = await self._sandbox_argv(shell_cmd)
                else:
                    argv = tokens
                proc = await asyncio.to_thread(
                    subprocess.run,
                    argv,
                    input=input if input else None,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    cwd=cwd,
                    env=env,
                )
            except FileNotFoundError:
                return f"CLI not found: {command}"
            except subprocess.TimeoutExpired:
                return f"Command timed out after {timeout:g}s: {command}"
            except OSError as exc:
                return f"Failed to run {command}: {exc}"
            parts = [f"exit_code: {proc.returncode}"]
            if proc.stdout:
                parts.append(f"stdout:\n{proc.stdout}")
            if proc.stderr:
                parts.append(f"stderr:\n{proc.stderr}")
            return _truncate("\n".join(parts))

        run.__name__ = name
        run.__doc__ = (
            f"{user_desc or f'Run the {command} command-line tool.'}\n\n"
            "Args:\n"
            "    args: Command-line arguments passed to the tool (split like a shell, no shell interpretation).\n"
            "    input: Optional text written to the command's stdin."
        )
        self.register(
            run,
            is_read_only=False,
            parameters_override={
                "type": "object",
                "properties": {
                    "args": {"type": "string", "description": "Command-line arguments passed to the tool."},
                    "input": {"type": "string", "description": "Optional stdin text."},
                },
                "required": [],
            },
        )
