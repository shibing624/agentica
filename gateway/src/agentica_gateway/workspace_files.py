# -*- coding: utf-8 -*-
"""Path resolution for the web workspace file browser.

A relative path, once resolved, must stay inside the session's working
directory. The check is lexical and then canonical (realpath) so ``..`` and
symlink escapes are both refused.
"""
from __future__ import annotations

import codecs
import os
from pathlib import Path, PureWindowsPath
from threading import Event
from time import monotonic

from agentica.workspace import Workspace
# 256 KiB preview cap; 50 MiB hard ceiling for a full inline read.
TEXT_PREVIEW_BYTES = 256 * 1024
# Raw bytes are streamed from disk (and the browser asks for ranges), so this is
# not a memory limit; it only stops previewing something absurd inline.
# Text previews never read more than TEXT_PREVIEW_BYTES whatever the file size.
MAX_READ_BYTES = 1024 * 1024 * 1024

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json",
    ".js": "text/javascript; charset=utf-8",
    ".ts": "text/plain; charset=utf-8",
    ".tsx": "text/plain; charset=utf-8",
    ".jsx": "text/plain; charset=utf-8",
    ".py": "text/plain; charset=utf-8",
    ".sh": "text/plain; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".yml": "text/plain; charset=utf-8",
    ".toml": "text/plain; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".csv": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".tex": "text/plain; charset=utf-8",
    ".sty": "text/plain; charset=utf-8",
    ".cls": "text/plain; charset=utf-8",
    ".bib": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}

# Same-origin HTML/SVG would execute in the browser; inline preview falls back
# to text/plain so the SPA can still show source.
SCRIPTABLE = {".html", ".htm", ".svg"}

# Known binary container suffixes (aligned with dsh's UNVIEWABLE_BINARY_EXTENSIONS
# plus raster/PDF formats that use dedicated non-text viewers). Unknown suffixes
# stay out of this set and fall back to a NUL-checked text read.
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".pdf",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv", ".m4v",
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".opus",
    ".zip", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".7z", ".rar", ".tar", ".jar", ".whl",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods", ".odp", ".pages", ".numbers",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".class", ".pyc", ".pyo", ".pyd", ".wasm",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".dmg", ".iso", ".img", ".sqlite", ".sqlite3", ".db",
    ".psd", ".ai", ".sketch", ".tiff", ".tif", ".heic", ".heif", ".avif",
    ".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".parquet", ".feather", ".arrow", ".pkl", ".pickle",
}


class WorkspacePathError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def account_files_root(workspace: Path, owner: str) -> Path:
    """Regular accounts get a files area, not access to the gateway user's home."""
    base = workspace.resolve()
    expected = base / "users" / Workspace.sanitize_user_id(owner) / "files"
    if expected.resolve() != expected:
        raise WorkspacePathError(403, "Account filesystem root must not be redirected")
    return expected


def authorized_workspace_root(root: str, workspace: Path, owner: str, is_admin: bool) -> Path:
    if not root or "\0" in root:
        raise WorkspacePathError(400, "root is required")
    target = Path(root).expanduser().resolve()
    if not is_admin and not _is_inside(target, account_files_root(workspace, owner)):
        raise WorkspacePathError(403, "Workspace is not allowed for this account")
    return resolve_root(str(target))


def require_relative_path(path: str) -> None:
    for parsed in (Path(path), PureWindowsPath(path)):
        if parsed.anchor or ".." in parsed.parts:
            raise WorkspacePathError(400, "Workspace operations require a relative path inside the session root")


def _is_inside(target: Path, base: Path) -> bool:
    try:
        target.relative_to(base)
        return True
    except ValueError:
        return False


def resolve_root(root: str) -> Path:
    if not root or "\0" in root:
        raise WorkspacePathError(400, "root is required")
    base = Path(root).expanduser().resolve()
    if not base.exists() or not base.is_dir():
        raise WorkspacePathError(404, "workspace root is missing")
    return base


def lexical_target(base: Path, rel: str) -> Path:
    if "\0" in (rel or ""):
        raise WorkspacePathError(400, "path is invalid")
    target = (base / (rel or ".")).resolve()
    if not _is_inside(target, base):
        raise WorkspacePathError(400, "path must be inside the workspace")
    return target


def resolve_existing(root: str, rel: str) -> Path:
    """Canonical path of an existing file or directory inside ``root``."""
    base = resolve_root(root)
    target = lexical_target(base, rel)
    try:
        canonical = target.resolve(strict=True)
    except FileNotFoundError:
        raise WorkspacePathError(404, "path not found") from None
    if not _is_inside(canonical, base):
        raise WorkspacePathError(400, "path must be inside the workspace")
    return canonical


def resolve_write(root: str, rel: str) -> Path:
    """Lexical destination for a write; parent must stay inside ``root``."""
    if not rel or rel.endswith("/") or rel.endswith("\\"):
        raise WorkspacePathError(400, "upload path must be a file")
    base = resolve_root(root)
    dest = lexical_target(base, rel)
    parent = dest.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    parent_real = parent.resolve()
    if not _is_inside(parent_real, base) and parent_real != base:
        raise WorkspacePathError(400, "path must be inside the workspace")
    return dest


# Raster formats only: never sniff SVG/HTML from extensionless files as active content.
def _sniff_image_mime(path: Path) -> str | None:
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
    except OSError:
        return None
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"BM"):
        return "image/bmp"
    return None


def content_type_for(name: str, *, inline: bool, path: Path | None = None) -> str:
    ext = Path(name).suffix.lower()
    if inline and ext in SCRIPTABLE:
        return "text/plain; charset=utf-8"
    mime = CONTENT_TYPES.get(ext)
    if mime is not None:
        return mime
    if inline and path is not None:
        sniffed = _sniff_image_mime(path)
        if sniffed is not None:
            return sniffed
    return "application/octet-stream"


def is_text_ext(name: str) -> bool:
    ext = Path(name).suffix.lower()
    if ext in BINARY_EXTS:
        return False
    return True


def list_entries(root: str, rel: str) -> list[dict]:
    directory = resolve_existing(root, rel)
    if not directory.is_dir():
        raise WorkspacePathError(400, "path is not a directory")
    base = resolve_root(root)
    rows: list[dict] = []
    try:
        children = list(directory.iterdir())
    except PermissionError:
        return []
    for child in children:
        try:
            canonical = child.resolve()
        except OSError:
            continue
        if not _is_inside(canonical, base):
            continue
        try:
            st = canonical.stat()
        except OSError:
            continue
        is_dir = canonical.is_dir()
        rows.append({
            "name": child.name,
            "kind": "dir" if is_dir else "file",
            "sizeBytes": 0 if is_dir else st.st_size,
            "mtime": _mtime_iso(st.st_mtime),
        })
    rows.sort(key=lambda r: (0 if r["kind"] == "dir" else 1, r["name"].lower()))
    return rows


def _mtime_iso(ts: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def stat_existing(root: str, paths: list[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for rel in paths:
        if not rel or rel in seen:
            continue
        seen.add(rel)
        try:
            p = resolve_existing(root, rel)
        except WorkspacePathError:
            continue
        if p.is_file():
            found.append(rel)
    return found


def search_workspace(root: str, query: str, cancelled: Event) -> dict:
    """Bounded filename search (no file reads and no directory redirects)."""
    base = resolve_root(root)
    wanted = query.casefold()
    pending = [base]
    matches: list[str] = []
    examined = 0
    deadline = monotonic() + 1.5
    while pending:
        parent = pending.pop()
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    if cancelled.is_set() or examined >= 20_000 or monotonic() >= deadline or len(matches) >= 200:
                        return {"paths": sorted(matches), "truncated": True}
                    examined += 1
                    if entry.name == ".git" or entry.is_symlink():
                        continue
                    target = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        # Windows junctions are not necessarily symlinks.
                        if target.resolve() == target:
                            pending.append(target)
                    elif entry.is_file(follow_symlinks=False) and wanted in entry.name.casefold():
                        matches.append(target.relative_to(base).as_posix())
        except (OSError, RuntimeError):
            continue
    return {"paths": sorted(matches), "truncated": False}


def read_preview_text(path: Path, *, limit: int = TEXT_PREVIEW_BYTES) -> tuple[str, bool]:
    """First ``limit`` bytes only — do not slurp a multi-megabyte file then slice.

    Refuses binary files (NUL bytes outside a BOM-marked UTF-16 stream) with
    HTTP 415 so unknown extensions can safely try a plain-text preview without
    dumping decoded binary garbage into the panel.
    """
    size = path.stat().st_size
    with path.open("rb") as f:
        data = f.read(limit)
    truncated = size > len(data)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = codecs.getincrementaldecoder("utf-16")("replace").decode(data, final=not truncated)
        if "\x00" in text:
            raise WorkspacePathError(415, "not a text file")
        return text, truncated
    if b"\x00" in data:
        raise WorkspacePathError(415, "not a text file")
    text = codecs.getincrementaldecoder("utf-8")("replace").decode(data, final=not truncated)
    return text, truncated
