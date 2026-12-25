# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CLI main entry point
"""

import importlib
import os
import sys
import time

_LAZY_CLI_MAIN = {
    "get_console": "agentica.cli.runtime",
    "parse_args": "agentica.cli.args",
    "configure_tools": "agentica.cli.runtime",
    "create_agent": "agentica.cli.runtime",
    "display_agent_execution_error": "agentica.cli.display",
    "format_session_summary": "agentica.cli.display",
    "resumable_session_id": "agentica.cli.display",
    "apply_cli_prefs": "agentica.config.prefs",
    "read_project_prefs": "agentica.config.prefs",
    "resolve_model_config": "agentica.cli.setup",
    "run_onboarding": "agentica.cli.setup",
    "refresh_model_catalog_in_background": "agentica.model.cost",
    "AgentCancelledError": "agentica.run.response",
    "stream_sync": "agentica",
    "TextDeltaEvent": "agentica.run.events",
    "RunCancelledEvent": "agentica.run.events",
    "RunFailedEvent": "agentica.run.events",
    "install_hook_egress": "agentica.shell_hooks",
    "suppress_console_logging": "agentica.utils.log",
    "enable_process_file_logging": "agentica.utils.log",
    "route_library_stderr_to_log": "agentica.utils.log",
    "replace_invalid_utf8": "agentica.utils.string",
    "Workspace": "agentica.workspace",
    "load_system_skills": "agentica.skills",
    "get_skill_registry": "agentica.skills",
}


def __getattr__(name: str):
    mod_path = _LAZY_CLI_MAIN.get(name)
    if mod_path is not None:
        mod = importlib.import_module(mod_path)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _sym(name: str):
    return getattr(sys.modules[__name__], name)


def _enable_cli_file_logging() -> str:
    """Attach a file handler for this CLI session. See ``enable_process_file_logging``."""
    return _sym("enable_process_file_logging")()


def main():
    # `agentica watch` — the watcher for a detached job (see the long-running-jobs
    # skill). Before anything else: it runs as a background command and must
    # not set up logging, hooks or a model.
    if len(sys.argv) > 1 and sys.argv[1] == "watch":
        from agentica.tools.job_watch import main as watch_main

        sys.exit(watch_main(sys.argv[2:]))

    if len(sys.argv) > 1 and sys.argv[1] == "jobs":
        from agentica.tools.background_processes import jobs_main

        sys.exit(jobs_main(sys.argv[2:]))

    if len(sys.argv) > 1 and sys.argv[1] == "supervise":
        from agentica.tools.supervise_cli import main as supervise_main

        sys.exit(supervise_main(sys.argv[2:]))

    if len(sys.argv) > 1 and sys.argv[1] == "mcp":
        from agentica.mcp.importer import mcp_main

        sys.exit(mcp_main(sys.argv[2:]))

    args = _sym("parse_args")()

    # Enable a default file log for the CLI (SDK stays silent by default).
    _enable_cli_file_logging()

    # Library warnings and third-party log records must not reach the user's
    # window: under the TUI, stderr is rendered above the prompt. Routed into
    # the log file instead.
    _sym("route_library_stderr_to_log")()

    # External hook egress (settings.hooks in ~/.agentica/config.yaml). Only
    # the CLI wires it — interactive, --query/--print, the
    # cron daemon and ACP are all this user's own runs. An SDK process never
    # reads that file on its own, so a service embedding Agent on this machine
    # gets no recall injected and is not captured by the user's consumers.
    _sym("install_hook_egress")()

    if getattr(args, "chat_only", False):
        from agentica.utils.log import logger, CHAT_LEVEL

        logger.setLevel(CHAT_LEVEL)
        for h in logger.handlers:
            h.setLevel(CHAT_LEVEL)

    # Handle ACP mode for IDE integration
    if args is None or (hasattr(args, "command") and args.command == "acp"):
        from agentica.acp.server import ACPServer

        server = ACPServer()
        server.run()
        return

    if hasattr(args, "command") and args.command in ("skills", "extensions"):
        from agentica.cli.extensions import run_extensions_command

        run_extensions_command(args)
        return

    # `agentica setup` — re-run the onboarding wizard and exit.
    if hasattr(args, "command") and args.command == "setup":
        _sym("run_onboarding")(_sym("get_console")())
        return

    # `agentica doctor` — run the environment health check and exit.
    if hasattr(args, "command") and args.command == "doctor":
        from agentica.cli.doctor_display import show_doctor

        show_doctor(
            _sym("get_console")(),
            enable_diagnostics=args.enable_diagnostics,
            diagnostics_servers=args.diagnostics_servers,
            work_dir=args.work_dir,
        )
        return

    # `agentica cron daemon` — run the standalone cron scheduler in foreground.
    if hasattr(args, "command") and args.command == "cron":
        from agentica.cli.cron_daemon import run_cron_daemon

        run_cron_daemon(args, _sym("get_console")())
        return

    # Keep local catalog reads on the startup path and refresh stale pricing /
    # capability metadata in parallel. The daemon has a hard network timeout
    # and never delays the first prompt.
    _sym("refresh_model_catalog_in_background")()

    # Resolve provider/model/base_url: CLI args > saved config > defaults.
    # Triggers the first-run wizard when no key/config is present on a TTY.
    resolved = _sym("resolve_model_config")(args, console=_sym("get_console")())

    # Store agent configuration parameters
    agent_config = {
        # Which saved profile this session is on (empty when a flag replaced
        # the model, so no profile describes it). Read via setup.session_profile.
        "profile_name": resolved.get("profile_name"),
        "profile_source": resolved.get("profile_source"),
        "model_provider": resolved["model_provider"],
        "model_name": resolved["model_name"],
        "base_url": resolved["base_url"],
        "wire_api": resolved.get("wire_api"),
        # CLI flag wins; otherwise use the key stored in a config.yaml profile
        # for the resolved provider/base_url. If both are None the model factory
        # falls back to the provider's env var (backwards-compat).
        "api_key": args.api_key or resolved.get("api_key"),
        # Model tuning params: CLI flag wins, else the active profile's value
        # (resolved from config.yaml), else None (model/factory default).
        "max_tokens": args.max_tokens if args.max_tokens is not None else resolved.get("max_tokens"),
        "temperature": args.temperature if args.temperature is not None else resolved.get("temperature"),
        "reasoning_effort": args.reasoning_effort or resolved.get("reasoning_effort"),
        # Responses reasoning maps to reasoning: {effort: ...}. ``wire_api``
        # selects the protocol independently, so Responses also works without
        # a reasoning override.
        "reasoning": resolved.get("reasoning"),
        "top_p": args.top_p if args.top_p is not None else resolved.get("top_p"),
        "context_window": args.context_window if args.context_window is not None else resolved.get("context_window"),
        "compact_token_limit": args.compact_token_limit if args.compact_token_limit is not None else resolved.get("compact_token_limit"),
        # Raw passthrough dicts (profile-only, no CLI flag — see cli/setup.py's
        # _RAW_PASSTHROUGH_KEYS) for endpoints whose tuning knobs don't map to
        # a standard OpenAI param (e.g. Hunyuan's taiji gateway).
        "extra_body": resolved.get("extra_body"),
        "extra_headers": resolved.get("extra_headers"),
        # Client-level static headers (e.g. a sticky-routing header): without
        # them on the first launch, requests for one prefix spread across
        # upstream accounts and the cache is written but never read.
        "default_headers": resolved.get("default_headers"),
        # Prompt caching (OpenAI-compatible proxies fronting Claude).
        # CLI flag wins; otherwise the active profile's value; else None (auto:
        # on for known proxy base_urls, off otherwise).
        "enable_cache_control": args.enable_cache_control if args.enable_cache_control is not None else resolved.get("enable_cache_control"),
        "cache_control_messages": args.cache_control_messages if args.cache_control_messages is not None else resolved.get("cache_control_messages"),
        "cache_control_session_header": args.cache_control_session_header or resolved.get("cache_control_session_header"),
        # Auxiliary model (None means reuse main model). CLI flags win (applied
        # inside resolve_model_config); otherwise the active profile's optional
        # ``auxiliary_model`` block is used; else None. The auxiliary model drives all
        # background LLM work AND the `task` subagent tool.
        "auxiliary_model_provider": resolved.get("auxiliary_model_provider"),
        "auxiliary_model_name": resolved.get("auxiliary_model_name"),
        "auxiliary_base_url": resolved.get("auxiliary_base_url"),
        "auxiliary_api_key": resolved.get("auxiliary_api_key"),
        "auxiliary_wire_api": resolved.get("auxiliary_wire_api"),
        "auxiliary_extra_body": resolved.get("auxiliary_extra_body"),
        "auxiliary_extra_headers": resolved.get("auxiliary_extra_headers"),
        "auxiliary_reasoning": resolved.get("auxiliary_reasoning"),
        "auxiliary_reasoning_effort": resolved.get("auxiliary_reasoning_effort"),
        # Auto-tier reviewer model (profile ``auto_review_model`` block). The
        # /model path copies these through ``resolve_named_profile_config``;
        # startup must too, or the block is silently ignored until a switch.
        **{
            key: resolved.get(key)
            for key in (
                "auto_review_model_provider",
                "auto_review_model_name",
                "auto_review_base_url",
                "auto_review_api_key",
                "auto_review_wire_api",
                "auto_review_extra_body",
                "auto_review_extra_headers",
                "auto_review_reasoning",
                "auto_review_reasoning_effort",
            )
        },
        # Cross-provider fallback chain (resilience) + per-model API attempts.
        # Both are hand-edited in config.yaml (no CLI flags / wizard prompt).
        # Default max_api_retry=2 so the main model retries once before the
        # fallback chain takes over (SDK default is 1 = no same-model retry).
        "fallback_models": resolved.get("fallback_models") or [],
        "max_api_retry": (
            resolved.get("max_api_retry")
            if resolved.get("max_api_retry") is not None
            else 2
        ),
        "debug": args.debug > 0,
        # Whether the user named these on the command line. Saved CLI
        # preferences (project.json `cli`, and the resumed session's sidecar)
        # fill them in below, but a flag is a decision for this run only and
        # must not be silently overridden by what was saved last time.
        "_debug_explicit": bool(args.debug),
        "_permissions_explicit": bool(args.allow_all) or args.permissions is not None,
        "work_dir": args.work_dir,
        # Resolved by the interactive app after `resume` has settled the
        # directory, because both compete to decide where this session works.
        "worktree": args.worktree,
        "enable_experience_capture": not args.no_experience,
        "enable_evict": args.evict,
        "enable_auto_compact": args.auto_compact,
        "enable_skill_upgrade": args.enable_skill_upgrade,
        "skill_upgrade_mode": args.skill_upgrade_mode,
        "permissions": "allow-all" if args.allow_all else (args.permissions or "allow-all"),
        "sandbox": args.sandbox,
        "enable_diagnostics": args.enable_diagnostics,
        "diagnostics_servers": args.diagnostics_servers,
        "_model_config_explicit": any(
            value is not None
            for value in (
                args.profile,
                args.model_provider,
                args.model_name,
                args.base_url,
                args.api_key,
                args.max_tokens,
                args.temperature,
                args.reasoning_effort,
                args.top_p,
                args.context_window,
                args.compact_token_limit,
                args.enable_cache_control,
                args.cache_control_messages,
                args.cache_control_session_header,
                args.auxiliary_model_provider,
                args.auxiliary_model_name,
                args.auxiliary_base_url,
                args.auxiliary_api_key,
            )
        ),
    }
    if getattr(args, "command", None) == "resume":
        agent_config["session_id"] = args.resume_session_id
        agent_config["_resume_at_uuid"] = args.resume_at_uuid
        agent_config["_resume_requested"] = True
    extra_tool_names = list(args.tools) if args.tools else None

    # Preferences this work_dir was last driven with (`/reasoning off`,
    # `/statusbar`, `/debug`, `/permissions`, `/tools add`). Read here rather
    # than in create_agent so the very first prompt — and the header the user
    # reads before it — already reflect them, and again after `/resume`, which
    # may have moved us to a session saved in another directory (see
    # `cli/commands/session.py::_cmd_resume`).
    saved_prefs = _sym("read_project_prefs")(agent_config.get("work_dir") or os.getcwd())
    _sym("apply_cli_prefs")(agent_config, saved_prefs)
    if saved_prefs.get("extra_tools"):
        # Union, not replace: `--tools` says "also give me these", and dropping
        # a tool the user saved for this directory would answer a question they
        # did not ask. To drop one, `/tools remove` it — that writes the new
        # set, which is what the next launch reads.
        saved = list(saved_prefs["extra_tools"])
        if extra_tool_names:
            extra_tool_names = list(dict.fromkeys(extra_tool_names + saved))
        else:
            extra_tool_names = saved

    # Initialize workspace with default user
    workspace = None
    if not args.no_workspace:
        workspace_path = args.workspace  # Can be None for default
        workspace = _sym("Workspace")(workspace_path, user_id="default")
        if not workspace.exists():
            workspace.initialize()
        else:
            # Ensure user directory exists
            workspace._initialize_user_dir()

    # Load skills only if explicitly enabled
    skills_registry = None
    if args.enable_skills:
        # Suppress logging during skill loading for cleaner output
        if args.debug == 0:
            _sym("suppress_console_logging")()
        _sym("load_system_skills")()
        skills_registry = _sym("get_skill_registry")()

    if args.query:
        # Non-interactive mode
        con = _sym("get_console")()
        query = _sym("replace_invalid_utf8")(args.query)
        # --print means the caller wants the answer and nothing else: another
        # agentica session delegating work, or a shell pipeline. Anything on
        # stdout that is not the answer is noise there, including log lines.
        if args.print_only:
            _sym("suppress_console_logging")()
        else:
            con.print(f"Running query: {query}", style="cyan")
            tools_info = f", Extra Tools: {', '.join(extra_tool_names)}" if extra_tool_names else ""
            con.print(
                f"Model: {agent_config['model_provider']}/{agent_config['model_name']}{tools_info}",
                style="magenta",
            )

        extra_tools = _sym("configure_tools")(extra_tool_names) if extra_tool_names else None
        agent_instance = _sym("create_agent")(
            agent_config,
            extra_tools,
            workspace,
            skills_registry,
            # One-shot run: no TUI, so nobody can answer a question. Without a
            # callback the tool would fall through to a bare input() on a
            # non-interactive stdin and ask a terminal that is not there.
            include_ask_user_question=False,
        )
        started_at = time.monotonic()
        cancelled_err = _sym("AgentCancelledError")
        text_delta_cls = _sym("TextDeltaEvent")
        run_cancelled_cls = _sym("RunCancelledEvent")
        run_failed_cls = _sym("RunFailedEvent")
        try:
            for ev in _sym("stream_sync")(agent_instance, query):
                if isinstance(ev, text_delta_cls) and ev.delta:
                    if args.print_only:
                        # Raw write: the answer may contain [brackets] that
                        # rich would read as markup and swallow.
                        sys.stdout.write(ev.delta)
                    else:
                        con.print(ev.delta, end="")
                elif isinstance(ev, run_cancelled_cls):
                    raise cancelled_err("Agent run cancelled")
                elif isinstance(ev, run_failed_cls):
                    raise RuntimeError(ev.error or "Agent run failed")
            if args.print_only:
                sys.stdout.write("\n")
                sys.stdout.flush()
            else:
                con.print()  # final newline
        except (KeyboardInterrupt, InterruptedError, cancelled_err):
            con.print("\n[yellow]Interrupted.[/yellow]")
            assert agent_instance.model is not None
            con.print(
                _sym("format_session_summary")(
                    elapsed_seconds=time.monotonic() - started_at,
                    usage=agent_instance.model.usage,
                    session_id=_sym("resumable_session_id")(agent_instance),
                )
            )
            sys.exit(130)
        except Exception as e:
            _sym("display_agent_execution_error")(con, e)
            # A one-shot run that failed must say so in its exit status: the
            # caller is a script or a delegating session, and both decide what
            # to do next from the return code.
            sys.exit(1)
        finally:
            try:
                agent_instance.close_sync(timeout=3.0)
            except Exception:
                pass
            # Same Langfuse atexit block as the interactive exit: bound it so
            # a `agentica "query"` subprocess handed to a script/parent agent
            # doesn't dangle for seconds after its last token.
            try:
                from agentica.utils.langfuse_integration import shutdown_langfuse_bounded
                shutdown_langfuse_bounded(timeout=0.8)
            except Exception:
                pass
    else:
        # Interactive mode
        from agentica.cli.interactive import run_interactive

        run_interactive(agent_config, extra_tool_names, workspace, skills_registry)


if __name__ == "__main__":
    main()
