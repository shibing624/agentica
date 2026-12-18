# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: CLI self-management primitives.

Lets the agentica CLI (and the agent itself, via tools) inspect and modify its
own runtime: self-upgrade the pip package, read/edit the unified config files
(``~/.agentica/config.yaml`` and ``~/.agentica/.env``). These are the building
blocks shared by the slash commands (human-facing) and the agent tools
(conversation-facing) so both paths run identical logic.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from agentica.version import __version__
from agentica.config.profiles import (
    load_global_config,
    get_profile,
    get_active_profile_name,
    resolve_active_profile_name,
    upsert_profile,
    global_config_path,
)
from agentica.cli.setup import _validate_profile

# Keys whose leaf values must never be echoed back in clear text.
# Match the whole key (or a `_api_key` / `_token` suffix), not a substring —
# otherwise `compact_token_limit` is masked because it contains `token`.
_SECRET_KEY_PATTERN = re.compile(
    r"(?:^|_)(api_key|token|secret|password|passwd)$",
    re.IGNORECASE,
)


def mask_secret(key: str, value: Any) -> Any:
    """Mask a secret leaf; walk dicts/lists so nested ``api_key`` fields are masked too."""
    if isinstance(value, dict):
        return {k: mask_secret(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_secret(key, item) for item in value]
    if value is None:
        return value
    if not _SECRET_KEY_PATTERN.search(str(key)):
        return value
    s = str(value)
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


# ==================== Self-upgrade ====================

def get_current_version() -> str:
    """Return the installed agentica version string."""
    return __version__


def get_latest_version(timeout: float = 5.0) -> Optional[str]:
    """Query PyPI for the latest published agentica version.

    Returns the version string, or None if the lookup fails (offline, etc.).
    The failure is intentionally soft — the caller decides how to surface it.
    """
    url = "https://pypi.org/pypi/agentica/json"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("info", {}).get("version")
    except Exception:
        return None


def _version_tuple(v: str) -> Tuple[int, ...]:
    """Best-effort numeric version parse for comparison (e.g. '1.4.6' -> (1,4,6))."""
    parts = []
    for chunk in re.split(r"[._-]", v):
        m = re.match(r"\d+", chunk)
        parts.append(int(m.group()) if m else 0)
    return tuple(parts)


def is_upgrade_available(current: str, latest: Optional[str]) -> bool:
    """True if ``latest`` is strictly newer than ``current``."""
    if not latest:
        return False
    return _version_tuple(latest) > _version_tuple(current)


def _find_uv_binary() -> Optional[str]:
    found = shutil.which("uv")
    if found:
        return found
    if sys.platform == "darwin":
        candidate = os.path.expanduser("~/Library/Application Support/Agentica/bin/uv")
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local")
        candidate = os.path.join(local, "Agentica", "bin", "uv.exe")
    else:
        data = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
        candidate = os.path.join(data, "agentica", "bin", "uv")
    return candidate if os.path.isfile(candidate) and os.access(candidate, os.X_OK) else None


def run_pip_upgrade(
    target: Union[str, Sequence[str]] = "agentica",
    pre: bool = False,
    index_url: Optional[str] = None,
) -> Tuple[int, str]:
    """Run ``pip install -U`` for the target package(s) in the current interpreter.

    Falls back to ``uv pip install --python <sys.executable> -U`` when running
    inside a ``uv venv`` that has no ``pip`` module installed.

    Returns ``(exit_code, combined_output)``. Output (stdout+stderr) is captured
    and returned verbatim so callers can surface the real pip signal rather than
    swallowing failures.
    """
    targets = [target] if isinstance(target, str) else [str(t) for t in target]
    cmd = [sys.executable, "-m", "pip", "install", "-U", *targets]
    if pre:
        cmd.append("--pre")
    if index_url:
        cmd.extend(["--index-url", index_url])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0 and "No module named pip" in output:
        uv = _find_uv_binary()
        if uv:
            uv_cmd = [uv, "pip", "install", "--python", sys.executable, "-U", *targets]
            if pre:
                uv_cmd.append("--prerelease=allow")
            if index_url:
                uv_cmd.extend(["--index-url", index_url])
            proc = subprocess.run(uv_cmd, capture_output=True, text=True)
            output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output


def get_installed_versions(
    packages: Sequence[str] = ("agentica", "agentica-gateway"),
) -> Dict[str, Optional[str]]:
    """Read the distribution versions currently installed on disk for ``sys.executable``.

    Spawns a short subprocess rather than reading in-process ``importlib.metadata``
    or ``__version__``, so newly installed wheels are observed accurately after
    ``run_pip_upgrade`` runs inside a long-lived gateway process.
    """
    names = [str(p) for p in packages]
    script = (
        "import importlib.metadata as m, json, sys;"
        "out={};"
        "[out.__setitem__(n, (lambda: m.version(n))()) for n in sys.argv[1:] "
        "if any(d.metadata.get('Name','').lower().replace('_','-')==n.lower().replace('_','-') for d in m.distributions())];"
        "print(json.dumps(out))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, *names],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        return {n: None for n in names}
    try:
        parsed = json.loads(proc.stdout.strip() or "{}")
    except ValueError:
        return {n: None for n in names}
    return {n: parsed.get(n) for n in names}


def upgrade_with_verification(
    target: Union[str, Sequence[str]] = ("agentica", "agentica-gateway"),
    pre: bool = False,
) -> Tuple[int, str, Dict[str, Optional[str]], Optional[str]]:
    """Upgrade ``target`` and verify the installed on-disk versions match PyPI.

    When the environment's default pip mirror lags behind PyPI, ``pip install -U``
    can exit 0 with ``Requirement already satisfied`` on an old version. If the
    on-disk version stays older than PyPI's ``latest``, retry once directly
    against ``https://pypi.org/simple`` so mirror lag does not masquerade as a
    completed upgrade.
    """
    targets = (target,) if isinstance(target, str) else tuple(str(t) for t in target)
    code, output = run_pip_upgrade(targets, pre=pre)
    if code != 0:
        return code, output, get_installed_versions(targets), None
    latest = get_latest_version()
    installed = get_installed_versions(targets)
    needs_official = bool(
        latest
        and any(
            installed.get(pkg) and is_upgrade_available(str(installed[pkg]), latest)
            for pkg in targets
        )
    )
    if needs_official:
        retry_code, retry_out = run_pip_upgrade(
            targets, pre=pre, index_url="https://pypi.org/simple",
        )
        output = f"{output.rstrip()}\n[fallback --index-url https://pypi.org/simple]\n{retry_out}".strip()
        if retry_code != 0:
            return retry_code, output, get_installed_versions(targets), latest
        installed = get_installed_versions(targets)
    return 0, output, installed, latest


# ==================== config.yaml editing ====================

def config_file_path() -> str:
    """Absolute path of the unified config.yaml."""
    return global_config_path()


def read_config_summary(reveal_secrets: bool = False) -> Dict[str, Any]:
    """Return a masked snapshot of the global config for display.

    Secrets in profiles and the env block are masked unless ``reveal_secrets``.
    Includes the top-level ``settings`` block (cron.enabled/cron.interval,
    cli_markdown, etc. — see ``global_config.get_setting``/``set_setting``) so
    callers (the `self_manage` tool's ``action='show'``) can answer questions
    like "is the cron scheduler daemon on?" without a separate lookup.
    """
    config = load_global_config()
    if not config:
        return {}
    snapshot: Dict[str, Any] = {}
    snapshot["active_profile"] = get_active_profile_name(config)
    profiles_out: Dict[str, Any] = {}
    for name, profile in (config.get("profiles") or {}).items():
        if not isinstance(profile, dict):
            continue
        profiles_out[name] = {
            k: (v if reveal_secrets else mask_secret(k, v))
            for k, v in profile.items()
        }
    snapshot["profiles"] = profiles_out
    env_block = config.get("env")
    if isinstance(env_block, dict):
        snapshot["env"] = {
            k: (v if reveal_secrets else mask_secret(k, v))
            for k, v in env_block.items()
        }
    settings_block = config.get("settings")
    if isinstance(settings_block, dict):
        snapshot["settings"] = dict(settings_block)
    return snapshot


# Profile fields the agent is allowed to tune. api_key is editable too but is
# masked on read; deleting required identity fields is blocked.
_EDITABLE_PROFILE_FIELDS = {
    "model_provider", "model_name", "base_url", "api_key",
    "wire_api", "max_tokens", "temperature", "reasoning", "reasoning_effort", "top_p", "context_window",
    "compact_token_limit",
    "enable_cache_control", "cache_control_messages", "cache_control_session_header",
    "max_api_retry",
    "extra_body", "extra_headers", "default_headers",
}

# Values that are numeric on the model side; coerced from string input.
_NUMERIC_FIELDS = {
    "max_tokens", "context_window", "compact_token_limit",
    "cache_control_messages", "max_api_retry",
}
_FLOAT_FIELDS = {"temperature", "top_p"}
_BOOL_FIELDS = {"enable_cache_control"}
# Raw passthrough dicts for endpoints whose tuning knobs don't map to a
# standard OpenAI param (e.g. Hunyuan's taiji gateway wants reasoning_effort
# inside extra_body.chat_template_kwargs). Set via a JSON object string.
_JSON_FIELDS = {"extra_body", "extra_headers", "default_headers"}


def _coerce_profile_value(field: str, value: str) -> Any:
    """Coerce a string CLI/tool input into the right type for a profile field."""
    if isinstance(value, bool):
        return value
    if value == "" or value.lower() in ("none", "null"):
        return None
    if field in _BOOL_FIELDS:
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"{field} must be true or false, got {value!r}.")
    if field in _NUMERIC_FIELDS:
        if field == "compact_token_limit":
            from agentica.compression.manager import is_compact_limit_disabled
            if is_compact_limit_disabled(value):
                return value.strip().lower()
        return int(value)
    if field in _FLOAT_FIELDS:
        return float(value)
    if field in _JSON_FIELDS:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(f"{field} must be a JSON object, e.g. '{{\"key\": \"value\"}}': {e}")
        if not isinstance(parsed, dict):
            raise ValueError(f"{field} must be a JSON object (dict), got {type(parsed).__name__}.")
        return parsed
    return value


def set_profile_field(
    field: str,
    value: str,
    profile_name: Optional[str] = None,
    *,
    allow_active: bool = True,
) -> Dict[str, Any]:
    """Set a single field on a config.yaml profile (comment-preserving write).

    Returns the updated (masked) profile dict. Raises ValueError on an
    unknown/forbidden field so the caller surfaces a clear error.

    ``allow_active=False`` refuses the profile currently in effect and requires
    an explicit ``profile_name``. The agent-facing tool passes it: editing a
    *stored* profile prepares a model for later, but editing the active one
    changes which model this session bills to, and switching that is the user's
    move (``/model <profile>``). The user's own commands leave the default on.
    """
    if field not in _EDITABLE_PROFILE_FIELDS:
        raise ValueError(
            f"Field '{field}' is not editable. Allowed: "
            f"{', '.join(sorted(_EDITABLE_PROFILE_FIELDS))}"
        )
    # When the caller doesn't pin a profile, target the one actually in effect
    # for the current work_dir (respecting any project-scoped override), NOT
    # the global default. Otherwise the agent tool would happily edit some
    # other profile while the user sees no change in their session.
    active_name = resolve_active_profile_name(work_dir=os.getcwd())[0]
    if not allow_active:
        if not profile_name:
            raise ValueError(
                f"This is the profile in effect for the current session ('{active_name}'), "
                f"so it is not editable here. Pass an explicit 'profile' to prepare a "
                f"different one, or ask the user to switch with /model <profile> — "
                f"changing the model this session runs on is theirs to do."
            )
        if profile_name == active_name:
            raise ValueError(
                f"Profile '{profile_name}' is the one in effect for the current session, "
                f"so it is not editable here. Prepare a different profile, or ask the "
                f"user to switch with /model <profile>."
            )
    if profile_name:
        name = profile_name
    else:
        name = active_name
    profile = dict(get_profile(name))
    coerced = _coerce_profile_value(field, value)
    if coerced is None:
        profile.pop(field, None)
    else:
        profile[field] = coerced
    # config.yaml is core: refuse to persist an invalid profile. Catches e.g.
    # `/model set temperature 99` or `/model set base_url not-a-url`.
    errors = _validate_profile(profile)
    if errors:
        raise ValueError("; ".join(errors))
    upsert_profile(name, profile, make_active=False)
    return {k: mask_secret(k, v) for k, v in get_profile(name).items()}


# ==================== .env editing ====================

def dotenv_path() -> str:
    """Absolute path of the global .env file.

    Read dynamically from agentica.config rather than snapshotting at import
    time, so the resolved path always reflects the authoritative source.
    """
    import agentica.config as _cfg
    return _cfg.AGENTICA_DOTENV_PATH


def read_dotenv(reveal_secrets: bool = False) -> Dict[str, str]:
    """Parse the global .env into a dict, masking secret-looking values."""
    path = dotenv_path()
    result: Dict[str, str] = {}
    if not os.path.exists(path):
        return result
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            result[key] = val if reveal_secrets else mask_secret(key, val)
    return result


def set_dotenv_var(key: str, value: Optional[str]) -> None:
    """Upsert (or delete, if ``value`` is None) a key in the global .env file.

    Preserves all other lines/comments. Creates the file (0o600) if missing.
    Also updates ``os.environ`` so the change is live in-process.
    """
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
        raise ValueError(f"Invalid env var name: {key!r}")
    path = dotenv_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines: List[str] = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()

    new_line = None if value is None else f'{key}="{value}"\n'
    found = False
    out: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            existing_key = stripped.partition("=")[0].strip()
            if existing_key == key:
                found = True
                if new_line is not None:
                    out.append(new_line)
                continue  # delete -> drop the line
        out.append(line)
    if not found and new_line is not None:
        if out and not out[-1].endswith("\n"):
            out[-1] = out[-1] + "\n"
        out.append(new_line)

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(out)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass

    # Make it live immediately for the running process.
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
