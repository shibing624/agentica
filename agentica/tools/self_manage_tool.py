# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Self-management tool — lets the agent inspect and modify its own
runtime configuration and upgrade itself.

Single compressed action-oriented tool (mirrors cron_tool design) to avoid
schema/context bloat. The agent calls ``self_manage(action=...)`` to read config,
edit a config.yaml profile field, set/delete a .env variable, check for a new
release, or self-upgrade via pip.

Secrets are masked on read. Edits to config.yaml preserve comments; .env edits
preserve other lines and take effect in-process immediately.
"""
from typing import Any, Dict, Optional

import agentica.config
from agentica.tools.base import Tool
from agentica.tools.decorators import tool
from agentica.tools.helpers import tool_result, tool_error
from agentica.cli import self_manage as sm


# One wording for every surface: the tool description is part of the cached
# prefix, and a session moves between the terminal and the gateway. It covers
# both cases — a terminal user can exit and rerun `agentica` themselves; the
# gateway (web / desktop / IM) is a server process only its operator restarts.
# ``this_session.channel`` from action='show' says which case applies.
DEFAULT_RESTART_HINT = (
    "Restarting is required to load a new version: in the terminal CLI the "
    "user exits and reruns `agentica`; on the web / desktop an administrator "
    "uses the sidebar's update button, which upgrades and restarts the "
    "gateway; for an IM chat, whoever manages this deployment restarts the "
    "server process — you cannot do this yourself from the conversation."
)


def _build_description(restart_hint: str) -> str:
    return f"""Inspect and modify agentica's own runtime configuration, or upgrade itself.

Actions:
- action='show'                 -> this session (id, transcript file, work dir, model, profile,
                                   runtime log file) + config.yaml profiles + settings (cron
                                   scheduler enabled/interval, etc.) + .env vars (secrets masked)
- action='set_config'           -> edit a config.yaml profile field.
                                   Requires key + value + 'profile' (name it
                                   explicitly — see below). Editable keys: model_provider, model_name, base_url, api_key,
                                   wire_api, max_tokens, temperature, reasoning,
                                   reasoning_effort, top_p, context_window, compact_token_limit,
                                   enable_cache_control, cache_control_messages,
                                   cache_control_session_header, max_api_retry,
                                   extra_body, extra_headers, default_headers (value must be a JSON object string
                                   for these three, e.g. '{{"chat_template_kwargs": {{"reasoning_effort": "high"}}}}').
- action='set_env'              -> set a .env variable. Requires key + value.
                                   Pass value='-' to delete the variable.
- action='check_upgrade'        -> report current vs latest PyPI version (no install).
- action='upgrade'              -> pip install -U agentica (requires confirm=True). {restart_hint}
- action='install_skill'        -> install a skill from a git URL or local path. Requires value=<source>.
                                   Optional force=confirm-style via confirm=True to overwrite existing.

Use this to optimize your own setup, e.g. raise max_tokens or add an API key.
Config file edits persist; model changes take effect on next agent rebuild/restart.

The profile the current session is running on is NOT editable here: a stored
profile can be prepared for later, but changing the model this session bills to
is the user's decision, made with /model <profile>. If that is what is wanted,
say so and let them run it.

Standing instructions ("remember: always X") are not a config setting — they live in
AGENTS.md. See the agentica skill for where that file is and how to edit it."""


_SELF_MANAGE_DESCRIPTION = _build_description(DEFAULT_RESTART_HINT)


def _session_snapshot(agent: Any) -> Dict[str, Any]:
    """Where this conversation lives and what it runs on, read off the agent."""
    log = agent.session_log
    model = agent.model
    return {
        "session_id": agent.session_id,
        "session_log": str(log.path) if log is not None else None,
        "work_dir": agent.work_dir,
        "workspace": str(agent.workspace.path) if agent.workspace is not None else None,
        "profile": agent.session_profile,
        "model": {"provider": model.provider, "id": model.id, "base_url": model.base_url} if model else None,
        # The client this turn came through ("wechat", "feishu" …); None = web,
        # CLI or SDK. Decides which command list applies to the user.
        "channel": agent._run_channel,
        "runtime_log": agentica.config.AGENTICA_LOG_FILE or None,
    }


def _do_self_manage(
    action: str,
    key: Optional[str] = None,
    value: Optional[str] = None,
    profile: Optional[str] = None,
    confirm: bool = False,
    restart_hint: str = DEFAULT_RESTART_HINT,
    agent: Any = None,
) -> str:
    """Pure business implementation of the self_manage tool.

    This is the single source of truth for every action. Both the module-level
    ``@tool``-decorated entry point and ``SelfManageTool.self_manage`` delegate
    here, so neither of them depends on the decorator's ``__call__`` transparency
    (which was a fragile implicit contract).
    """
    action = (action or "").strip().lower()

    if action == "show":
        return tool_result(
            # None when called outside an agent (the bare function in a script).
            this_session=_session_snapshot(agent) if agent is not None else None,
            config=sm.read_config_summary(),
            env=sm.read_dotenv(),
            config_path=sm.config_file_path(),
            env_path=sm.dotenv_path(),
            current_version=sm.get_current_version(),
        )

    if action == "set_config":
        if not key or value is None:
            return tool_error("set_config requires 'key' and 'value'.")
        try:
            # allow_active=False: a stored profile can be prepared for later,
            # but the one this session is running on is the user's to change —
            # see the description below.
            updated = sm.set_profile_field(key, value, profile, allow_active=False)
        except ValueError as e:
            return tool_error(str(e))
        return tool_result(
            success=True,
            profile=profile or "active",
            updated_field=key,
            new_value=sm.mask_secret(key, value),
            note="Saved to config.yaml. Takes effect on next agent rebuild/restart.",
            profile_snapshot=updated,
        )

    if action == "set_env":
        if not key:
            return tool_error("set_env requires 'key'.")
        try:
            if value == "-" or value is None:
                sm.set_dotenv_var(key, None)
                return tool_result(success=True, deleted=key, note="Removed from .env and process env.")
            sm.set_dotenv_var(key, value)
        except ValueError as e:
            return tool_error(str(e))
        return tool_result(
            success=True,
            key=key,
            value=sm.mask_secret(key, value),
            note="Saved to .env and applied to current process.",
        )

    if action == "install_skill":
        source = value or key
        if not source:
            return tool_error("install_skill requires 'value' = git URL or local path.")
        try:
            from agentica.skills import install_skills
            installed = install_skills(source, force=confirm)
        except Exception as e:
            return tool_error(f"Skill install failed: {e}")
        return tool_result(
            success=True,
            installed=[s.name for s in installed],
            note="Skill(s) installed at user level. Use list_skills to see them.",
        )

    if action == "check_upgrade":
        current = sm.get_current_version()
        latest = sm.get_latest_version()
        if latest is None:
            return tool_error("Could not reach PyPI to check latest version.",
                              current_version=current)
        return tool_result(
            current_version=current,
            latest_version=latest,
            upgrade_available=sm.is_upgrade_available(current, latest),
        )

    if action == "upgrade":
        current = sm.get_current_version()
        latest = sm.get_latest_version()
        if not sm.is_upgrade_available(current, latest):
            return tool_result(success=True, current_version=current,
                               note="Already up to date.")
        if not confirm:
            return tool_error(
                "Upgrade requires confirm=True (this installs a new version and "
                "needs a CLI restart afterwards).",
                current_version=current, latest_version=latest,
            )
        code, output, installed, new_latest = sm.upgrade_with_verification("agentica")
        installed_ver = installed.get("agentica")
        target_ver = new_latest or latest
        if code == 0 and target_ver and installed_ver and sm.is_upgrade_available(installed_ver, target_ver):
            return tool_error(
                f"pip exited 0, but installed agentica is still {installed_ver} (PyPI latest is {target_ver}).",
                installed_version=installed_ver,
                latest_version=target_ver,
                output=output.strip()[-2000:],
            )
        return tool_result(
            success=(code == 0),
            exit_code=code,
            installed_version=installed_ver,
            output=output.strip()[-2000:],  # surface real pip signal, capped
            note=restart_hint if code == 0 else "pip failed; see output.",
        )

    return tool_error(
        f"Unknown action '{action}'. Valid: show, set_config, set_env, "
        f"check_upgrade, upgrade, install_skill."
    )


@tool(name="self_manage", description=_SELF_MANAGE_DESCRIPTION, is_destructive=True)
def self_manage(
    action: str,
    key: Optional[str] = None,
    value: Optional[str] = None,
    profile: Optional[str] = None,
    confirm: bool = False,
) -> str:
    """Self-management tool handler. See decorator description for actions."""
    return _do_self_manage(action, key, value, profile, confirm)


_SELF_MANAGE_PARAMETERS = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["show", "set_config", "set_env", "check_upgrade", "upgrade", "install_skill"],
            "description": "Management action to perform.",
        },
        "key": {
            "type": "string",
            "description": "For set_config: profile field name; for set_env: environment variable name.",
        },
        "value": {
            "type": "string",
            "description": "For set_config: new field value; for set_env: value (or '-' to delete); for install_skill: git URL or local path.",
        },
        "profile": {
            "type": "string",
            "description": "For set_config: target config.yaml profile name (must not be the active session profile).",
        },
        "confirm": {
            "type": "boolean",
            "description": "Set True to confirm upgrade or overwrite an existing skill in install_skill.",
        },
    },
    "required": ["action"],
}


class SelfManageTool(Tool):
    """Self-management tool for Agent integration.

    Usage:
        agent = Agent(tools=[SelfManageTool()])

    Args:
        restart_hint: surface-specific phrasing for how a new version is
            loaded after ``action='upgrade'``, baked into both the tool
            description and the upgrade result's ``note``. Defaults to
            ``DEFAULT_RESTART_HINT``, which every product surface uses so the
            schema is byte-identical across them; an SDK app may pass its own.
    """

    def __init__(self, restart_hint: Optional[str] = None):
        self._restart_hint = restart_hint or DEFAULT_RESTART_HINT
        super().__init__(name="self_manage", description=_build_description(self._restart_hint))
        self.register(
            self.self_manage,
            is_destructive=True,
            parameters_override=_SELF_MANAGE_PARAMETERS,
        )

    # No docstring on the method: Tool.register() falls back to self.description
    # (set in __init__ from _build_description()) when function.__doc__ is None,
    # so the LLM-facing schema stays in sync with the surface-specific restart_hint
    # without duplicating the description text.
    def self_manage(
        self,
        action: str,
        key: Optional[str] = None,
        value: Optional[str] = None,
        profile: Optional[str] = None,
        confirm: bool = False,
        agent: Any = None,
    ) -> str:
        return _do_self_manage(
            action, key, value, profile, confirm, restart_hint=self._restart_hint, agent=agent,
        )

    def __repr__(self) -> str:
        return "SelfManageTool()"
