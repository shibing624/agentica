# -*- coding: utf-8 -*-
"""Import MCP server definitions from external coding tools (Claude Code, Codex, Kimi Code, ZCode, Antigravity)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from agentica.config import AGENTICA_HOME

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


SUPPORTED_SOURCES = ("claude-code", "codex", "kimi-code", "zcode", "antigravity")


def default_agentica_mcp_path() -> Path:
    home = os.path.expanduser(os.getenv("AGENTICA_HOME", AGENTICA_HOME))
    base = Path(home)
    primary = base / "mcp.json"
    if primary.exists():
        return primary
    legacy = base / "mcp_config.json"
    if legacy.exists():
        return legacy
    return primary


def _source_path(source: str, *, home_dir: Optional[Path] = None, env: Optional[Mapping[str, str]] = None) -> Path:
    env_map = env if env is not None else os.environ
    home = home_dir if home_dir is not None else Path.home()
    if source == "claude-code":
        cfg_dir = (env_map.get("CLAUDE_CONFIG_DIR") or "").strip()
        base = Path(cfg_dir).expanduser() if cfg_dir else home
        return base / ".claude.json"
    if source == "codex":
        codex_home = (env_map.get("CODEX_HOME") or "").strip()
        base = Path(codex_home).expanduser() if codex_home else (home / ".codex")
        return base / "config.toml"
    if source == "kimi-code":
        kimi_home = (env_map.get("KIMI_CODE_HOME") or "").strip()
        base = Path(kimi_home).expanduser() if kimi_home else (home / ".kimi-code")
        return base / "mcp.json"
    if source == "zcode":
        return home / ".zcode" / "cli" / "config.json"
    if source == "antigravity":
        return home / ".gemini" / "config" / "mcp_config.json"
    raise ValueError(f"Unsupported MCP import source: {source!r}")


_ZCODE_REMOTE_TYPES = frozenset({"http", "remote", "streamableHttp"})


def _normalize_server_entry(raw: Mapping[str, Any], *, source: str) -> Optional[Dict[str, Any]]:
    if raw.get("disabled") is True or raw.get("enable") is False or raw.get("enabled") is False:
        return None

    if source in ("codex", "kimi-code"):
        env_id = raw.get("environment_id")
        if isinstance(env_id, str) and env_id.strip() and env_id.strip() != "local":
            return None
    if source == "kimi-code":
        executor = raw.get("executor")
        if isinstance(executor, str) and executor.strip() and executor.strip() != "local":
            return None
        transport = raw.get("transport")
        if isinstance(transport, str) and transport.strip() and transport.strip() not in ("stdio", "http"):
            return None
    if source == "zcode":
        srv_type = raw.get("type")
        if isinstance(srv_type, str) and srv_type.strip() and srv_type.strip() not in ("stdio", *_ZCODE_REMOTE_TYPES):
            return None

    url = raw.get("url")
    if (not isinstance(url, str) or not url.strip()) and source == "antigravity":
        url = raw.get("serverUrl")
    command = raw.get("command")
    entry: Dict[str, Any] = {}
    if isinstance(url, str) and url.strip():
        entry["url"] = url.strip()
        headers = raw.get("headers") or raw.get("http_headers")
        if isinstance(headers, Mapping) and headers:
            entry["headers"] = {str(k): str(v) for k, v in headers.items()}
    elif isinstance(command, str) and command.strip():
        entry["command"] = command.strip()
        raw_args = raw.get("args")
        if isinstance(raw_args, list):
            entry["args"] = [str(a) for a in raw_args]
        else:
            entry["args"] = []
        cwd = raw.get("cwd")
        if isinstance(cwd, str) and cwd.strip():
            entry["cwd"] = cwd.strip()
    else:
        return None

    raw_env = raw.get("env")
    if isinstance(raw_env, Mapping) and raw_env:
        entry["env"] = {str(k): str(v) for k, v in raw_env.items()}

    if source == "codex":
        startup_timeout = raw.get("startup_timeout_sec")
        if isinstance(startup_timeout, (int, float)) and not isinstance(startup_timeout, bool) and startup_timeout > 0:
            entry["timeout"] = float(startup_timeout)
        tool_timeout = raw.get("tool_timeout_sec")
        if isinstance(tool_timeout, (int, float)) and not isinstance(tool_timeout, bool) and tool_timeout > 0:
            entry["read_timeout"] = float(tool_timeout)
    else:
        timeout = raw.get("timeout")
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and timeout > 0:
            entry["timeout"] = float(timeout)
        read_timeout = raw.get("read_timeout")
        if isinstance(read_timeout, (int, float)) and not isinstance(read_timeout, bool) and read_timeout > 0:
            entry["read_timeout"] = float(read_timeout)

    return entry


def _read_json_servers_table(
    path: Path,
    *,
    source: str,
    label: str,
    allow_empty: bool = False,
) -> Dict[str, Dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8")
    if allow_empty and not raw_text.strip():
        return {}
    data = json.loads(raw_text or "{}")
    if not isinstance(data, dict):
        raise ValueError(f"Top-level {label} config must be a JSON object")
    if source == "zcode":
        mcp_section = data.get("mcp")
        if mcp_section is None:
            servers = data.get("mcpServers")
        elif isinstance(mcp_section, dict):
            servers = mcp_section.get("servers")
        else:
            raise ValueError("mcp must be a JSON object")
    else:
        servers = data.get("mcpServers")
    if servers is None:
        return {}
    if not isinstance(servers, dict):
        raise ValueError(f"{label} servers table must be a JSON object")
    out: Dict[str, Dict[str, Any]] = {}
    for name, raw in servers.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            continue
        norm = _normalize_server_entry(raw, source=source)
        if norm is not None:
            out[name] = norm
    return out


def _read_claude_code(path: Path) -> Dict[str, Dict[str, Any]]:
    return _read_json_servers_table(path, source="claude-code", label="Claude Code")


def _read_kimi_code(path: Path) -> Dict[str, Dict[str, Any]]:
    return _read_json_servers_table(path, source="kimi-code", label="Kimi Code")


def _read_zcode(path: Path) -> Dict[str, Dict[str, Any]]:
    return _read_json_servers_table(path, source="zcode", label="ZCode")


def _read_antigravity(path: Path) -> Dict[str, Dict[str, Any]]:
    return _read_json_servers_table(
        path, source="antigravity", label="Antigravity", allow_empty=True,
    )


def _read_codex(path: Path) -> Dict[str, Dict[str, Any]]:
    if tomllib is None:
        raise RuntimeError("Reading Codex config.toml requires Python 3.11+ or the 'tomli' package")
    data = tomllib.loads(path.read_text(encoding="utf-8") or "")
    servers = data.get("mcp_servers")
    if servers is None:
        return {}
    if not isinstance(servers, dict):
        raise ValueError("mcp_servers must be a TOML table")
    out: Dict[str, Dict[str, Any]] = {}
    for name, raw in servers.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            continue
        norm = _normalize_server_entry(raw, source="codex")
        if norm is not None:
            out[name] = norm
    return out


_SOURCE_READERS = {
    "claude-code": _read_claude_code,
    "codex": _read_codex,
    "kimi-code": _read_kimi_code,
    "zcode": _read_zcode,
    "antigravity": _read_antigravity,
}


def _load_target_servers(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    servers = data.get("mcpServers")
    return dict(servers) if isinstance(servers, dict) else {}


def write_mcp_servers(path: Path, servers: Dict[str, Any]) -> None:
    """Atomically write ``mcpServers`` to ``path``, preserving other top-level JSON keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8") or "{}")
            if isinstance(existing, dict):
                payload = dict(existing)
        except Exception:
            payload = {}
    payload["mcpServers"] = servers
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".mcp-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def discover_external_mcp_servers(
    sources: Sequence[str] = SUPPORTED_SOURCES,
    *,
    home_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    target_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Discover importable MCP servers from Claude Code and/or Codex without writing."""
    dest = Path(target_path) if target_path is not None else default_agentica_mcp_path()
    existing = _load_target_servers(dest)

    discovered: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    source_files: List[Dict[str, Any]] = []

    for src in sources:
        if src not in SUPPORTED_SOURCES:
            errors.append({"source": src, "error": f"Unknown source {src!r}"})
            continue
        p = _source_path(src, home_dir=home_dir, env=env)
        if not p.exists():
            source_files.append({"source": src, "path": str(p), "exists": False, "count": 0})
            continue
        try:
            parsed = _SOURCE_READERS[src](p)
        except Exception as exc:
            source_files.append({"source": src, "path": str(p), "exists": True, "count": 0, "error": str(exc)})
            errors.append({"source": src, "path": str(p), "error": str(exc)})
            continue

        source_files.append({"source": src, "path": str(p), "exists": True, "count": len(parsed)})
        for name, cfg in parsed.items():
            discovered.append({
                "source": src,
                "name": name,
                "type": "sse" if cfg.get("url") else "stdio",
                "command": cfg.get("command", ""),
                "args": list(cfg.get("args") or []),
                "url": cfg.get("url", ""),
                "env_keys": sorted(list((cfg.get("env") or {}).keys())),
                "already_exists": name in existing,
                "config": cfg,
            })

    return {
        "target_path": str(dest),
        "sources": source_files,
        "servers": discovered,
        "errors": errors,
    }


def import_mcp_servers(
    sources: Sequence[str] = SUPPORTED_SOURCES,
    *,
    names: Optional[Iterable[str]] = None,
    overwrite: bool = False,
    defer_loading: bool = False,
    dry_run: bool = False,
    target_path: Optional[Path] = None,
    home_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Import MCP servers from external tools into Agentica's ``mcp.json``."""
    preview = discover_external_mcp_servers(
        sources, home_dir=home_dir, env=env, target_path=target_path,
    )
    dest = Path(preview["target_path"])
    selected = set(names) if names is not None else None
    target_servers = _load_target_servers(dest)

    imported: List[Dict[str, str]] = []
    skipped: List[Dict[str, str]] = []

    for item in preview["servers"]:
        name = item["name"]
        if selected is not None and name not in selected:
            continue
        if name in target_servers and not overwrite:
            skipped.append({"name": name, "source": item["source"], "reason": "already_exists"})
            continue
        cfg = dict(item["config"])
        if defer_loading:
            cfg["defer_loading"] = True
        target_servers[name] = cfg
        imported.append({"name": name, "source": item["source"]})

    if imported and not dry_run:
        write_mcp_servers(dest, target_servers)

    return {
        "target_path": str(dest),
        "dry_run": dry_run,
        "imported": imported,
        "skipped": skipped,
        "errors": preview["errors"],
    }


def mcp_main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for ``agentica mcp ...``."""
    parser = argparse.ArgumentParser(prog="agentica mcp", description="Manage Agentica MCP servers")
    sub = parser.add_subparsers(dest="subcommand")

    p_import = sub.add_parser(
        "import",
        help="Import MCP servers from Claude Code, Codex, Kimi Code, ZCode, or Antigravity",
    )
    p_import.add_argument(
        "source",
        nargs="?",
        default="all",
        choices=[*SUPPORTED_SOURCES, "all"],
        help="Source tool to import from (default: all)",
    )
    p_import.add_argument("--overwrite", action="store_true", help="Overwrite existing servers with the same name")
    p_import.add_argument(
        "--defer-loading",
        dest="defer_loading",
        action="store_true",
        help="Mark imported servers with defer_loading=true",
    )
    p_import.add_argument("--dry-run", action="store_true", help="Preview changes without modifying mcp.json")

    sub.add_parser("list", help="List configured Agentica MCP servers")

    args = parser.parse_args(argv)
    if args.subcommand == "list":
        dest = default_agentica_mcp_path()
        servers = _load_target_servers(dest)
        if not servers:
            print(f"No MCP servers configured at {dest}")
            return 0
        print(f"Configured MCP servers ({dest}):")
        for name in sorted(servers):
            cfg = servers[name]
            kind = "sse" if cfg.get("url") else "stdio"
            defer = " [defer_loading]" if cfg.get("defer_loading") is True else ""
            target = cfg.get("url") or f"{cfg.get('command', '')} {' '.join(cfg.get('args') or [])}".strip()
            print(f"  - {name} ({kind}{defer}): {target}")
        return 0

    if args.subcommand == "import":
        sources = SUPPORTED_SOURCES if args.source == "all" else (args.source,)
        res = import_mcp_servers(
            sources,
            overwrite=bool(args.overwrite),
            defer_loading=bool(args.defer_loading),
            dry_run=bool(args.dry_run),
        )
        prefix = "[dry-run] " if res["dry_run"] else ""
        print(f"{prefix}Target: {res['target_path']}")
        for item in res["imported"]:
            print(f"  + imported {item['name']} (from {item['source']})")
        for item in res["skipped"]:
            print(f"  - skipped  {item['name']} (from {item['source']}: {item['reason']})")
        for err in res["errors"]:
            print(f"  ! error    {err['source']}: {err['error']}", file=sys.stderr)
        if not res["imported"] and not res["skipped"] and not res["errors"]:
            print("  (no external MCP servers found)")
        return 0

    parser.print_help()
    return 0
