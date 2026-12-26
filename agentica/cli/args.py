# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Lightweight CLI argument parser (kept free of Rich / Agent /
Compression / Skills imports so ``agentica --help`` and subcommands stay fast).
"""
import argparse
import sys

from agentica.agent.permissions import SANDBOX_MODES
from agentica.tools.registry import TOOL_REGISTRY
from agentica.version import __version__

CLI_MODEL_PROVIDERS = (
    "openai",
    "azure",
    "moonshot",
    "zhipuai",
    "deepseek",
    "yi",
    "ark",
    "anthropic",
    "gemini",
)


def parse_args():
    # `agentica setup`, `agentica --setup`, `agentica acp setup`, `agentica acp --setup`
    # all launch the interactive provider/API key onboarding wizard.
    if len(sys.argv) > 1 and sys.argv[1] in ("setup", "--setup"):
        return argparse.Namespace(command="setup")

    # Check if running in ACP mode (special handling)
    if len(sys.argv) > 1 and sys.argv[1] == "acp":
        if len(sys.argv) > 2 and sys.argv[2] in ("setup", "--setup"):
            return argparse.Namespace(command="setup")
        return None  # Signal to run in ACP mode

    # `agentica doctor` — run the environment health check and exit.
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        doctor_parser = argparse.ArgumentParser(description="Run Agentica environment diagnostics")
        doctor_parser.add_argument(
            "--enable-diagnostics",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Report diagnostics as enabled (default: on; use --no-enable-diagnostics to disable)",
        )
        doctor_parser.add_argument(
            "--diagnostics-server",
            action="append",
            dest="diagnostics_servers",
            default=None,
            help="LSP server to check (repeatable, default: pyright)",
        )
        doctor_parser.add_argument(
            "--work_dir", type=str, default=None, help="Workspace directory to inspect for git/LSP suitability"
        )
        args = doctor_parser.parse_args(sys.argv[2:])
        args.command = "doctor"
        return args

    # `agentica cron daemon` — run the standalone cron scheduler (no interactive CLI).
    if len(sys.argv) > 1 and sys.argv[1] == "cron":
        cron_parser = argparse.ArgumentParser(description="Agentica cron scheduler")
        cron_sub = cron_parser.add_subparsers(dest="cron_command", required=True)
        daemon_parser = cron_sub.add_parser("daemon", help="Run the cron scheduler in the foreground (Ctrl-C to stop)")
        daemon_parser.add_argument(
            "--interval", type=int, default=60, help="Seconds between schedule checks (default: 60)"
        )
        daemon_parser.add_argument("--verbose", action="store_true", help="Verbose tick logging")
        args = cron_parser.parse_args(sys.argv[2:])
        args.command = "cron"
        return args

    if len(sys.argv) > 1 and sys.argv[1] in ("skills", "extensions"):
        parser = argparse.ArgumentParser(description="Manage Agentica skills")
        subparsers = parser.add_subparsers(dest="skills_command", required=True)

        install_parser = subparsers.add_parser(
            "install",
            help="Install skills from a git repository URL or local directory",
        )
        install_parser.add_argument("source", help="Git repository URL or local path")
        install_parser.add_argument(
            "--target-dir",
            default=None,
            help="Install target directory (default: ~/.agentica/skills)",
        )
        install_parser.add_argument(
            "--force",
            action="store_true",
            help="Replace already installed skills with the same name",
        )

        list_parser = subparsers.add_parser(
            "list",
            help="List installed skills from the target directory",
        )
        list_parser.add_argument(
            "--target-dir",
            default=None,
            help="Skill directory to inspect (default: ~/.agentica/skills)",
        )

        remove_parser = subparsers.add_parser(
            "remove",
            help="Remove an installed skill by name",
        )
        remove_parser.add_argument("skill_name", help="Installed skill directory name")
        remove_parser.add_argument(
            "--target-dir",
            default=None,
            help="Skill directory to modify (default: ~/.agentica/skills)",
        )

        reload_parser = subparsers.add_parser(
            "reload",
            help="Reload skills from disk and print the current registry count",
        )
        reload_parser.add_argument(
            "--target-dir",
            default=None,
            help="Skill directory to inspect (default: ~/.agentica/skills)",
        )

        args = parser.parse_args(sys.argv[2:])
        args.command = "skills"
        return args

    parser = argparse.ArgumentParser(description="CLI for agentica")
    parser.add_argument(
        "-V", "-v", "--version", action="version", version=f"agentica {__version__}"
    )

    parser.add_argument("--query", type=str, help="Question to ask the LLM", default=None)
    parser.add_argument(
        "--print",
        dest="print_only",
        action="store_true",
        help="With --query: write only the agent's final answer to stdout, no banner "
        "or styling. For scripts and for one agentica session delegating to another.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Run on a saved config.yaml profile instead of the active one, for this "
        "session only (nothing is written). The way to start a session on a "
        "different provider; --model_name alone cannot leave the current endpoint.",
    )
    parser.add_argument(
        "--model_provider", type=str, choices=list(CLI_MODEL_PROVIDERS), help="LLM model provider", default=None
    )
    parser.add_argument(
        "--model_name",
        type=str,
        help="LLM model name to use, can be deepseek-v4-flash/deepseek-v4-pro/gpt-5/glm-4.7-flash/...",
        default=None,
    )
    parser.add_argument("--base_url", type=str, help="API base URL for the LLM")
    parser.add_argument("--api_key", type=str, help="API key for the LLM")
    parser.add_argument("--max_tokens", type=int, help="Max output tokens (output limit) for the LLM")
    parser.add_argument("--temperature", type=float, help="Temperature for the LLM")
    parser.add_argument("--top_p", type=float, help="Top-p (nucleus sampling) for the LLM")
    parser.add_argument(
        "--context_window",
        type=int,
        help="Context window size (context limit) in tokens; overrides the value auto-detected "
        "from the model catalog. Used for context-budget display and compression "
        "(not sent to the API)",
    )
    parser.add_argument(
        "--compact-token-limit",
        type=int,
        dest="compact_token_limit",
        help="Working token cap for auto-compression. Layer 2 fires at "
        "min(this, 95%% of context_window). Does not change the model's "
        "context_window. Profile compact_token_limit / settings.compact_token_limit "
        "also apply.",
    )
    parser.add_argument(
        "--reasoning_effort",
        type=str,
        help="Reasoning/thinking depth for thinking models; passed through as-is "
        "(no enum). DeepSeek CLI defaults to max when unset.",
    )

    parser.add_argument(
        "--auxiliary_model_provider",
        type=str,
        choices=list(CLI_MODEL_PROVIDERS),
        help="Provider for the auxiliary model (defaults to --model_provider)",
    )
    parser.add_argument(
        "--auxiliary_model_name",
        type=str,
        help="Model id for the auxiliary model (background tasks + `task` subagent; required to enable a separate auxiliary)",
    )
    parser.add_argument("--auxiliary_base_url", type=str, help="Base URL for the auxiliary model")
    parser.add_argument("--auxiliary_api_key", type=str, help="API key for the auxiliary model")

    parser.add_argument(
        "--enable_cache_control",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable Anthropic-style cache_control blocks (for OpenAI-compatible proxies).",
    )
    parser.add_argument(
        "--cache_control_messages",
        type=int,
        default=None,
        help="Max cache breakpoints on trailing messages (Anthropic caps total at 4).",
    )
    parser.add_argument(
        "--cache_control_session_header",
        type=str,
        default=None,
        help="Sticky-routing header name for cache hits (e.g. X-Session-Id).",
    )

    parser.add_argument("--debug", type=int, help="enable verbose mode", default=0)
    parser.add_argument(
        "--chat-only",
        action="store_true",
        help="Show only inter-agent CHAT messages (suppress INFO/DEBUG/WARNING)",
    )
    parser.add_argument("--work_dir", type=str, help="Working directory for file operations", default=None)
    parser.add_argument(
        "--worktree",
        type=str,
        default=None,
        help=(
            "Start this process inside a per-task git worktree "
            "(.worktrees/<name>, branch wt/<name>). Created on first "
            "use. Mid-session worktrees do not move this process — pass "
            "work_dir= on file/execute calls instead."
        ),
    )
    parser.add_argument(
        "--tools",
        nargs="*",
        choices=list(TOOL_REGISTRY.keys()),
        help="Additional tools to enable (on top of built-in tools)",
    )
    parser.add_argument(
        "--no-experience", action="store_true", help="Disable experience capture and self-evolution hooks"
    )
    parser.add_argument(
        "--evict",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Layer 1: at the compaction line, prune old tool results to head + tail "
        "(default: on; --no-evict disables). config.yaml settings.enable_evict also applies.",
    )
    parser.add_argument(
        "--auto-compact",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="auto_compact",
        help="Layer 2: start a new context window when the window fills "
        "(default: on; --no-auto-compact disables). /compact still works. "
        "config.yaml settings.enable_auto_compact also applies.",
    )
    parser.add_argument(
        "--enable-skill-upgrade", action="store_true", help="Enable automatic experience-to-skill upgrade"
    )
    parser.add_argument(
        "--skill-upgrade-mode",
        type=str,
        default="shadow",
        choices=["shadow", "draft"],
        help="Skill upgrade mode when --enable-skill-upgrade is set",
    )
    parser.add_argument(
        "--workspace", type=str, default=None, help="Workspace directory path (default: ~/.agentica/workspace)"
    )
    parser.add_argument("--no-workspace", action="store_true", help="Disable workspace context injection")
    parser.add_argument(
        "--enable-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable edit-time LSP diagnostics for built-in file tools (default: on; use --no-enable-diagnostics to disable). Needs a working language server, e.g. pip install 'pyright[nodejs]'; startup degrades if initialize fails.",
    )
    parser.add_argument(
        "--diagnostics-server",
        action="append",
        dest="diagnostics_servers",
        default=None,
        help="LSP server to use for diagnostics (repeatable, default: pyright)",
    )
    parser.add_argument("--enable-skills", action="store_true", help="Enable skills loading (disabled by default)")
    parser.add_argument("--allow-all", action="store_true", help="Auto-approve all tool executions without prompting")
    parser.add_argument(
        "--permissions",
        type=str,
        default=None,
        choices=["read-only", "auto", "allow-all"],
        help="Permission mode: read-only (reads and network run; writes and "
        "mutating commands need approval), auto (in-workspace writes and "
        "ordinary commands run; the model reviews the rest before a human is "
        "asked), allow-all (never ask; default — the CLI is a single-user tool)",
    )
    parser.add_argument(
        "--sandbox",
        type=str,
        default=None,
        choices=list(SANDBOX_MODES),
        help="OS sandbox for shell commands: off (default) or workspace-write "
        "(macOS Seatbelt / Linux bubblewrap: writes only in the project, temp and "
        "caches, no network; a command that needs more is re-run with the user's "
        "approval). config.yaml settings.sandbox / settings.sandbox_network_access also apply.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["acp", "resume", "supervise", "watch", "jobs"],
        help="Run ACP/resume, or a lightweight script subcommand such as watch/jobs/supervise",
    )
    parser.add_argument(
        "resume_session_id",
        nargs="?",
        help="Session id for `agentica resume <session-id>`",
    )
    parser.add_argument(
        "--resume-at",
        dest="resume_at_uuid",
        default=None,
        help="Resume the session at a specific message UUID",
    )
    args = parser.parse_args()
    if args.command == "resume" and not args.resume_session_id:
        parser.error("agentica resume requires a session id")
    if args.command != "resume" and args.resume_session_id is not None:
        parser.error("a session id is only valid with `agentica resume`")
    return args
