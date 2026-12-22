# -*- coding: utf-8 -*-
"""Build the tool set shared by every Agentica product surface.

CLI, Web, Desktop and IM are outlets of one agent harness. They use the same
bundled skills catalog and the same built-in tools; only the callbacks and
session-local state differ. This module owns that shared tool construction so a
surface cannot silently lose a capability that its skills still advertise.
"""
from __future__ import annotations

from typing import Any, Optional

from agentica.git.binding import WorktreeBinder
from agentica.tools.cron_tool import CronTool
from agentica.tools.self_manage_tool import SelfManageTool
from agentica.tools.supervise_tool import SuperviseTool
from agentica.tools.worktree_tool import WorktreeTool


# One identity and one set of product instructions for every surface. A
# session moves between the terminal, the web page, the desktop app and IM
# chats; a surface-specific system prompt would make each move a cold
# prefix-cache start. What differs per client is reported at run time by
# ``self_manage(action="show")`` (``this_session.channel``), not baked in here.
PRODUCT_DESCRIPTION = (
    "You are DeepAgent, an AI coding agent running on the user's own machine. "
    "The same session can be reached from the terminal CLI, the web page, the "
    "desktop app and IM chats. You help with software engineering and general "
    "tasks: reading and editing files, running commands, and iterating until "
    "the task is done."
)

PRODUCT_INSTRUCTIONS = """# Self-Awareness

You are DeepAgent inside Agentica. One session is shared across terminal CLI,
web, desktop app, and IM channels (WeChat/Feishu/WeCom/Telegram/Discord/DingTalk/QQ/Slack).

For current model/profile, session id, transcript/log/work dir, or client
channel (`this_session`), call `self_manage(action="show")` rather than guessing
from the prompt or config.yaml.

## Commands the user can type

Handled by the client before reaching you (point the user to the command for
their current client; see the `agentica` skill for full details):
- Terminal CLI: `/help`, `/model`, `/permissions`, `/compact`, `/resume`, `/queue`, `/cron`, `/config`, `/upgrade`.
- Web / desktop chat box: `/goal`, `/queue`, `/compact`, `/permission`,
  `/model`, `/export`, plus `/<skill>` for user-invocable skills.
- IM channels: `/menu`, `/session`, `/new`, `/project`, `/model`, `/status`,
  `/history`, `/ps`, `/cancel`, `/verbose`, `/concise`, `/help`.

Do not give CLI-only commands (`/upgrade`, `/config`, `/cron daemon on`) to web
or IM users. If an action requires host/gateway access you lack, say so plainly.

# Approval modes

- `read-only`: reads, read-only shell commands, web/memory/skills/task run; writes and mutating shell commands wait for approval.
- `auto`: reads, in-workspace/temp writes, execute, and builtins run; out-of-workspace writes are reviewed first.
- Sensitive paths, high-risk commands, and sandbox escapes require user approval unless in `allow-all`.
- On `"Tool call denied by user."`, do not retry the same call — explain what you needed and wait."""


def build_product_tools(
    *,
    surface: str,
    work_dir: str,
    owner: Optional[str] = None,
    session_id: Optional[str] = None,
    service: Optional[Any] = None,
    agent_config: Optional[dict] = None,
    cron_job_runner: Optional[Any] = None,
    extra_tools: Optional[list] = None,
) -> list:
    """Return the extra tools mounted on a product agent.

    ``surface`` selects only surface-specific wiring (gateway cron ownership,
    session-bound worktree config). It never decides *which* capabilities
    exist or how they are described: every surface gets the same
    ``self_manage``, ``cronjob`` and ``worktree`` with byte-identical schemas,
    so a session that moves between clients keeps its prefix cache.
    """
    if surface not in {"cli", "gateway", "im", "headless", "cron"}:
        raise ValueError(f"unknown product surface: {surface}")

    if agent_config is None:
        agent_config = {"work_dir": work_dir}
    elif "work_dir" not in agent_config:
        agent_config["work_dir"] = work_dir

    if service is not None and session_id and surface in {"gateway", "im"}:
        resolved = service.get_session_work_dir(session_id, owner)
        agent_config = dict(agent_config)
        agent_config["work_dir"] = resolved

    binder = WorktreeBinder(agent_config=agent_config)
    tools = [
        WorktreeTool(binder),
        SelfManageTool(),
        CronTool(job_runner=cron_job_runner, owner=owner if surface != "cli" else None),
        SuperviseTool(owner=owner if surface != "cli" else None),
    ]
    tools.extend(extra_tools or [])
    return tools


__all__ = ["PRODUCT_DESCRIPTION", "PRODUCT_INSTRUCTIONS", "build_product_tools"]
