# -*- coding: utf-8 -*-
"""Path resolution for the web workspace file browser.

A relative path, once resolved, must stay inside the session's working
directory. The check is lexical and then canonical (realpath) so ``..`` and
symlink escapes are both refused.
"""
from __future__ import annotations

import codecs
import os
import stat
import tempfile
from pathlib import Path, PureWindowsPath
from threading import Event
from time import monotonic

# 256 KiB preview cap; 50 MiB hard ceiling for a full inline read.
TEXT_PREVIEW_BYTES = 256 * 1024
# Hard ceiling for inline text edits saved from the web sidebar.
MAX_TEXT_WRITE_BYTES = 5 * 1024 * 1024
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


# Heavy/generated directories skipped when resolving nested relative file paths.
_SKIP_WALK_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next", ".nuxt",
    "dist", "build", "target", ".tox", ".eggs", ".idea", ".vscode",
})


def _clean_rel_candidate(rel: str) -> str | None:
    """Normalize a relative POSIX path for suffix lookup; return None if unsafe."""
    s = rel.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    if not s or s.startswith("/") or s.startswith("~") or "\x00" in s:
        return None
    parts = s.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return s


def _strip_root_prefix(base: Path, clean_rel: str) -> str | None:
    """When ``clean_rel`` starts with the workspace folder name itself (e.g.
    ``ai_sales/prompts/a.md`` inside ``/repo/ai_sales``), return the tail."""
    prefix = base.name + "/"
    if clean_rel.startswith(prefix) and len(clean_rel) > len(prefix):
        return clean_rel[len(prefix):]
    return None


def _walk_suffix_matches(
    base: Path,
    needles: list[str],
    *,
    max_examined: int = 20_000,
    timeout_seconds: float = 0.8,
    max_per_needle: int = 12,
) -> dict[str, list[str]]:
    """Bounded workspace walk matching each normalized relative ``needle`` by
    exact path or ``/<needle>`` suffix (or basename when ``needle`` has no ``/``)."""
    by_basename: dict[str, list[str]] = {}
    hits: dict[str, list[str]] = {}
    for needle in needles:
        bn = needle.rsplit("/", 1)[-1].casefold()
        by_basename.setdefault(bn, []).append(needle)
        hits[needle] = []

    pending = [base]
    examined = 0
    deadline = monotonic() + timeout_seconds
    while pending:
        parent = pending.pop()
        try:
            with os.scandir(parent) as entries:
                for entry in entries:
                    if examined >= max_examined or monotonic() >= deadline:
                        return {k: sorted(v) for k, v in hits.items()}
                    examined += 1
                    if entry.name in _SKIP_WALK_DIRS or entry.is_symlink():
                        continue
                    target = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if target.resolve() == target:
                            pending.append(target)
                    elif entry.is_file(follow_symlinks=False):
                        cands = by_basename.get(entry.name.casefold())
                        if not cands:
                            continue
                        rel_posix = target.relative_to(base).as_posix()
                        rel_cf = rel_posix.casefold()
                        for needle in cands:
                            bucket = hits[needle]
                            if len(bucket) >= max_per_needle:
                                continue
                            n_cf = needle.casefold()
                            if "/" in needle:
                                if rel_cf == n_cf or rel_cf.endswith("/" + n_cf):
                                    bucket.append(rel_posix)
                            else:
                                bucket.append(rel_posix)
        except (OSError, RuntimeError):
            continue
    return {k: sorted(v) for k, v in hits.items()}


def resolve_path_candidates(root: str, rel: str) -> dict:
    """Resolve a possibly nested or root-prefixed relative path inside ``root``.

    Returns ``{"resolved": str | None, "candidates": list[str]}``:
    - Exact file match -> ``resolved = rel``.
    - Stripping redundant workspace folder prefix -> ``resolved = tail``.
    - Bounded suffix scan -> ``resolved`` when unique (len == 1), otherwise
      ``candidates`` lists all matches so the UI can prompt the user.
    """
    base = resolve_root(root)
    clean = _clean_rel_candidate(rel)
    if clean is None:
        return {"resolved": None, "candidates": []}

    # 1. Exact path inside root
    try:
        exact = resolve_existing(root, clean)
        if exact.is_file():
            rel_posix = exact.relative_to(base).as_posix()
            return {"resolved": rel_posix, "candidates": [rel_posix]}
    except WorkspacePathError:
        pass

    # 2. Redundant leading workspace folder prefix (e.g. `ai_sales/a.md` inside `.../ai_sales`)
    stripped = _strip_root_prefix(base, clean)
    if stripped:
        try:
            direct = resolve_existing(root, stripped)
            if direct.is_file():
                rel_posix = direct.relative_to(base).as_posix()
                return {"resolved": rel_posix, "candidates": [rel_posix]}
        except WorkspacePathError:
            pass

    # 3. Bounded suffix search for files nested inside subdirectories
    search_needles = [clean]
    if stripped:
        search_needles.append(stripped)
    found_map = _walk_suffix_matches(base, search_needles, timeout_seconds=1.5)
    candidates: list[str] = []
    seen: set[str] = set()
    for needle in search_needles:
        for item in found_map.get(needle, []):
            if item not in seen:
                seen.add(item)
                candidates.append(item)
    resolved = candidates[0] if len(candidates) == 1 else None
    return {"resolved": resolved, "candidates": candidates}


def stat_existing(root: str, paths: list[str]) -> list[str]:
    base = resolve_root(root)
    found: list[str] = []
    found_set: set[str] = set()
    seen: set[str] = set()
    unmatched_needles: list[str] = []

    def _add(rel_path: str) -> None:
        if rel_path not in found_set:
            found_set.add(rel_path)
            found.append(rel_path)

    for rel in paths:
        if not rel or rel in seen:
            continue
        seen.add(rel)
        try:
            p = resolve_existing(root, rel)
            if p.is_file():
                _add(rel)
                continue
        except WorkspacePathError:
            pass

        clean = _clean_rel_candidate(rel)
        if clean is None:
            continue
        stripped = _strip_root_prefix(base, clean)
        if stripped:
            try:
                p2 = resolve_existing(root, stripped)
                if p2.is_file():
                    _add(p2.relative_to(base).as_posix())
                    continue
            except WorkspacePathError:
                pass
        unmatched_needles.append(clean)

    if unmatched_needles:
        # Single bounded walk resolves nested paths only when the suffix match is unique.
        matches = _walk_suffix_matches(base, unmatched_needles, timeout_seconds=0.5, max_per_needle=2)
        for needle in unmatched_needles:
            hits = matches.get(needle, [])
            if len(hits) == 1:
                _add(hits[0])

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


def read_preview_text_with_meta(
    path: Path, *, limit: int = TEXT_PREVIEW_BYTES
) -> tuple[str, bool, str]:
    """Read up to ``limit`` bytes and return ``(text, truncated, mtime_ns_str)``
    from the same open file descriptor so content and mtime cannot skew.

    Refuses binary files (NUL bytes outside a BOM-marked UTF-16 stream) with
    HTTP 415 so unknown extensions can safely try a plain-text preview without
    dumping decoded binary garbage into the panel.
    """
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            data = f.read(limit)
    except FileNotFoundError:
        raise WorkspacePathError(404, "path not found") from None
    except PermissionError:
        raise WorkspacePathError(403, "permission denied") from None
    except OSError as exc:
        raise WorkspacePathError(500, f"failed to read file: {exc}") from exc
    truncated = st.st_size > len(data)
    mtime_ns = str(st.st_mtime_ns)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = codecs.getincrementaldecoder("utf-16")("replace").decode(data, final=not truncated)
        if "\x00" in text:
            raise WorkspacePathError(415, "not a text file")
        return text, truncated, mtime_ns
    if b"\x00" in data:
        raise WorkspacePathError(415, "not a text file")
    text = codecs.getincrementaldecoder("utf-8")("replace").decode(data, final=not truncated)
    return text, truncated, mtime_ns


def read_preview_text(path: Path, *, limit: int = TEXT_PREVIEW_BYTES) -> tuple[str, bool]:
    """First ``limit`` bytes only — do not slurp a multi-megabyte file then slice."""
    text, truncated, _ = read_preview_text_with_meta(path, limit=limit)
    return text, truncated


def write_text_file(
    root: str,
    rel: str,
    content: str,
    *,
    expected_mtime_ns: str | None = None,
) -> dict:
    """Atomically overwrite an existing text file inside ``root``.

    Preserves file permissions and UTF-16 BOM encoding if present; refuses
    binary extensions, binary NUL-byte files, oversized payloads, path escapes,
    and stale mtimes. ``mtime_ns`` is passed and returned as a decimal string so
    64-bit nanosecond timestamps do not lose precision in JavaScript IEEE-754
    numbers.
    """
    target = resolve_existing(root, rel)
    if not target.is_file():
        raise WorkspacePathError(400, "path is not a file")
    if not is_text_ext(target.name):
        raise WorkspacePathError(415, "not a text file")

    try:
        with target.open("rb") as fh:
            st = os.fstat(fh.fileno())
            sample = fh.read(8192)
    except FileNotFoundError:
        raise WorkspacePathError(404, "path not found") from None
    except PermissionError:
        raise WorkspacePathError(403, "permission denied") from None
    except OSError as exc:
        raise WorkspacePathError(500, f"failed to inspect file: {exc}") from exc

    if expected_mtime_ns is not None and str(st.st_mtime_ns) != expected_mtime_ns:
        raise WorkspacePathError(409, "file changed on disk")

    is_utf16_le = sample.startswith(b"\xff\xfe")
    is_utf16_be = sample.startswith(b"\xfe\xff")
    if not is_utf16_le and not is_utf16_be and b"\x00" in sample:
        raise WorkspacePathError(415, "not a text file")

    try:
        if is_utf16_le:
            encoded = codecs.BOM_UTF16_LE + content.encode("utf-16-le")
        elif is_utf16_be:
            encoded = codecs.BOM_UTF16_BE + content.encode("utf-16-be")
        else:
            encoded = content.encode("utf-8")
    except UnicodeEncodeError:
        raise WorkspacePathError(400, "invalid text encoding") from None

    if len(encoded) > MAX_TEXT_WRITE_BYTES:
        raise WorkspacePathError(413, "file too large to save")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(encoded)
            tmp.flush()
        os.chmod(tmp_path, stat.S_IMODE(st.st_mode))
        os.replace(tmp_path, target)
        tmp_path = None
        new_st = target.stat()
    except PermissionError:
        raise WorkspacePathError(403, "permission denied") from None
    except OSError as exc:
        raise WorkspacePathError(500, f"failed to write file: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return {"size": len(encoded), "mtime_ns": str(new_st.st_mtime_ns)}
