# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Built-in file tools (read_file/write_file/apply_patch/glob/grep)
"""
import asyncio
import difflib
import json
import os
import re
import shutil
import tempfile
import threading
from collections import OrderedDict, deque
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Tuple

from agentica.tools.base import Tool, run_in_tool_pool
from agentica.tools.helpers import ToolDisplayOutput, file_change_meta, file_display_meta
from agentica.tools.os_sandbox import cache_roots, repository_paths, writable_temp_roots
from agentica.tools.patch import (
    FilePatch,
    PatchContextError,
    PatchNoChangeError,
    apply_diff,
    parse_patch_envelope,
)
from agentica.utils.async_utils import close_subprocess_transport, terminate_subprocess
from agentica.utils.log import logger
from agentica.utils.string import truncate_if_too_long

# grep/glob self-imposed timeout (seconds). Covers rg, pathlib.glob, and the
# pure-Python grep fallback so a missing rg or a stuck network mount cannot
# walk huge trees for the outer 120s executor timeout. Both tools are marked
# manages_own_timeout=True. Not exposed to the model: an unbounded override
# would defeat fail-fast, and a silent clamp is the same class of bug wait()
# already deleted. On timeout the error tells the model to narrow path.
# 20s matches kimi-cli / Claude Code. glob keeps a timeout too: pathlib.glob
# walks the whole tree before returning, so a match cap cannot bound NFS hangs.
_GLOB_TIMEOUT = 20
_GREP_TIMEOUT = 20
# Tail / negative-offset reads scan the file from the start (deque of N lines).
# A multi-GB log must not pin the turn; 20s matches grep/glob. Not exposed.
_READ_TIMEOUT = 20
# How many seen files are stat-checked for external changes; the oldest drop.
EXTERNAL_CHANGE_TRACK_LIMIT = 200


def _read_patch_text(path: Path) -> str:
    # Preserve CRLF when apply_diff writes the result back.
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def format_external_change_note(paths: List[str]) -> str:
    """User-role note listing files that changed since the model read them."""
    listed = "\n".join(f"- {p}" for p in paths)
    return (
        "[File change notice] These files changed on disk after you last read "
        "or wrote them (the user, another process, or a shell command you ran). "
        "What you saw of them may be out of date; read them again before "
        "relying on or editing their contents.\n" + listed
    )


def _effective_tail(tail) -> Optional[int]:
    """Last-N count from the ``tail`` argument, or None to page from the start.

    ``tail=0`` / omit means "not a tail read" — models send 0 when they want
    the default top-of-file page. A negative value is last ``|N|`` lines
    (same window as ``offset=-N``).
    """
    if tail is None or tail == "":
        return None
    try:
        n = int(tail)
    except (TypeError, ValueError):
        return None
    if n == 0:
        return None
    return abs(n)
_FURTHER_TRUNCATED = "... (further results truncated)"
_GREP_LONG_LINE_THRESHOLD = 2000
_GREP_CONTEXT_CHARS = 200
# Per-line ceiling when reading rg stdout. There is no line-length limit in
# the reader itself (asyncio's 64 KiB stream buffer used to abort the whole
# grep on one long JSONL record), but an unbounded accumulator would let a
# single newline-free file buffer the entire file into memory. Past this the
# rest of the line is consumed and dropped: the window is bounded anyway.
_RG_MAX_LINE_BYTES = 10 * 1024 * 1024
# Leftmost `path:line:` — a greedy `(.*):(\d+):` steals `"12:30:45"` from JSONL.
_RG_LINE_PREFIX = re.compile(r"^(.*?):(\d+):(.*)$")
_RG_COLUMN_PREFIX = re.compile(r"^(\d+):(.*)$")
_ORIG_PATH_GLOB = Path.glob


def _scan_unreadable_dirs(
    base_path: Path,
    noise_dirs: frozenset,
    nested: tuple,
    stop: Optional[threading.Event] = None,
) -> tuple[int, str]:
    """Return ``(count, first_sample)`` for subdirectories that fail ``scandir``."""
    if not base_path.is_dir():
        return 0, ""
    count = 0
    first = ""
    nested_prefixes = tuple(os.path.realpath(p) for p in nested)

    def _walk(cur: Path) -> None:
        nonlocal count, first
        if stop is not None and stop.is_set():
            return
        try:
            with os.scandir(cur) as it:
                subdirs = []
                for entry in it:
                    if stop is not None and stop.is_set():
                        return
                    if entry.name in noise_dirs:
                        continue
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    if nested_prefixes:
                        real = os.path.realpath(entry.path)
                        if any(real == np or real.startswith(np + os.sep) for np in nested_prefixes):
                            continue
                    subdirs.append(Path(entry.path))
        except OSError as exc:
            count += 1
            if not first:
                rel = _relativize(str(cur), str(base_path))
                first = f"{rel}: {exc.strerror or exc}"
            return
        for sub in subdirs:
            _walk(sub)

    _walk(base_path)
    return count, first

# Directories every search skips. ``.agentica`` earns its place for a specific
# reason: with ``settings.worktree.root`` pointing inside the repository
# (``.agentica/worktrees``), a full second checkout lives under it, and a bare
# ``glob("**/*.py")`` would then return every file twice — once really, once in
# each worktree. Verified before fixing: the duplicate was returned, and the
# dangerous half of that is not the noise but an edit landing in the copy.
# ``grep`` shells out to ripgrep, which already skips it via .gitignore; the
# pure-Python fallback and ``glob`` walk the tree themselves and do not.
_NOISE_DIRS = frozenset({
    '.git', '.agentica', '__pycache__', 'node_modules', '.venv', 'venv',
    '.idea', '.pytest_cache',
})


def _nested_checkouts(base: "Path") -> tuple:
    """Worktrees of this repository that live under ``base``, from git itself.

    A worktree inside the checkout is a second copy of every file, so searches
    from the repository root skip it — see ``agentica.git.worktree.nested_worktrees``
    for why this is asked of git instead of matched by name. Never the base
    itself (a session or call pointed at that worktree must see its own files),
    and never when ``base`` is the worktrees container directory itself
    (e.g. ``path=".worktrees"`` or ``path=".agentica/worktrees"``).
    """
    try:
        from agentica.git.worktree import nested_worktrees

        here = os.path.realpath(str(base))
        return tuple(
            path for path in nested_worktrees(str(base))
            if path.startswith(here + os.sep) and here != os.path.dirname(path)
        )
    except Exception:
        return ()


def _in_worktree_tree(base: "Path") -> bool:
    """True when ``base`` is inside a nested worktree or is its container dir."""
    try:
        from agentica.git.worktree import nested_worktrees

        here = os.path.realpath(str(base))
        for wt in nested_worktrees(str(base)):
            if here == wt or here.startswith(wt + os.sep) or here == os.path.dirname(wt):
                return True
        return False
    except Exception:
        return False


def _glob_pattern_base(base: "Path", pattern: str) -> "Path":
    """Deepest literal directory prefix in ``pattern`` below ``base``."""
    prefix_parts: List[str] = []
    for part in Path(pattern).parts:
        if any(ch in part for ch in ("*", "?", "[")):
            break
        prefix_parts.append(part)
    if not prefix_parts:
        return base
    candidate = base.joinpath(*prefix_parts)
    if candidate.is_dir():
        return candidate
    if candidate.parent.is_dir():
        return candidate.parent
    return base


def _in_noise_dir(
    path: "Path",
    base: "Path",
    noise: Optional[frozenset] = None,
    nested: tuple = (),
) -> bool:
    """Whether ``path`` sits inside a skipped directory *below* ``base``.

    Only the part below the search root counts. A session whose work_dir is
    itself inside one of these names — which is exactly what a worktree under
    ``.agentica/worktrees`` is — must still see its own files; matching against
    the whole absolute path made that session's ``glob`` return nothing at all.
    """
    try:
        relative = path.relative_to(base)
    except ValueError:
        relative = path
    if set(relative.parts).intersection(noise if noise is not None else _NOISE_DIRS):
        return True
    if nested:
        resolved = os.path.realpath(str(path))
        return any(resolved.startswith(root + os.sep) for root in nested)
    return False


def _cap_output_lines(output: str, limit: int) -> str:
    """Keep the first ``limit`` lines of a grep payload (global, not per-file)."""
    if not output or limit < 0:
        return output
    lines = output.split("\n")
    if len(lines) <= limit:
        return output
    omitted = len(lines) - limit
    return "\n".join(lines[:limit]) + f"\n... ({omitted} more results truncated)"


def _split_rg_line(
        raw: str, *, with_column: bool = False,
) -> Optional[Tuple[str, int, Optional[int], str]]:
    """Split ``path:line:content`` (or ``path:line:col:content``) from the left."""
    match = _RG_LINE_PREFIX.match(raw.rstrip("\r\n"))
    if not match:
        return None
    path, line_s, rest = match.group(1), match.group(2), match.group(3)
    col = None
    content = rest
    if with_column:
        column_match = _RG_COLUMN_PREFIX.match(rest)
        if column_match:
            col = int(column_match.group(1))
            content = column_match.group(2)
    return path, int(line_s), col, content


def _char_col_from_byte_col(content: str, byte_col: int) -> int:
    """Convert rg's 1-based *byte* column to a 1-based *character* column.

    ``rg --column`` counts bytes, but windows are cut with string slicing.
    Using the byte offset as a character index overshoots on any non-ASCII
    line: a CJK line would report ``col`` past ``line_len`` and the window
    would not contain the match at all.
    """
    if byte_col <= 1:
        return 1
    raw = content.encode("utf-8", errors="replace")
    if byte_col - 1 >= len(raw):
        return len(content) + 1
    return len(raw[: byte_col - 1].decode("utf-8", errors="ignore")) + 1


def _relativize(path: str, root: Path) -> str:
    """Drop the work-dir prefix from a match path.

    rg is given an absolute search root, so every one of its result lines
    repeats that root — on a 100-match search the prefix alone was ~30% of the
    output, paid again on every turn the result stays in context. Paths outside
    the work dir keep their absolute form: they are not reconstructable from a
    relative one, and the model needs to be able to feed them back to read_file.
    """
    if not path:
        return path
    root_str = str(root)
    try:
        rel = os.path.relpath(path, root_str)
        if rel != os.curdir and rel != os.pardir and not rel.startswith(os.pardir + os.sep):
            return Path(rel).as_posix()
    except (ValueError, OSError):
        return path
    try:
        rel_real = os.path.relpath(os.path.realpath(path), os.path.realpath(root_str))
        if (
            rel_real != os.curdir
            and rel_real != os.pardir
            and not rel_real.startswith(os.pardir + os.sep)
        ):
            return Path(rel_real).as_posix()
    except (ValueError, OSError):
        pass
    return path


def _match_end_at(content: str, pattern: str, start: int) -> int:
    """End offset of the match rg located at ``start``.

    The location stays rg's (authoritative); Python is only asked how wide the
    match is, so the window is the same size whether or not rg supplied a
    column. A hard-coded ``start + 1`` used to make the two paths disagree and
    truncated matches longer than one character.
    """
    try:
        match = re.compile(pattern).match(content, start)
    except re.error:
        match = None
    return match.end() if match else start + 1


def _format_grep_match(
        path: str, line_num: int, line: str, pattern: str,
        start: Optional[int] = None,
) -> str:
    """Bound long matching lines while retaining the match location."""
    content = line.rstrip("\r\n")
    if len(content) <= _GREP_LONG_LINE_THRESHOLD:
        return f"{path}:{line_num}:{content}"
    end = None
    if start is None:
        try:
            match = re.search(pattern, content)
        except re.error:
            match = None
        if match:
            start, end = match.start(), match.end()
        else:
            start, end = 0, min(len(content), _GREP_CONTEXT_CHARS)
    else:
        start = max(0, min(start, len(content)))
        # ``start`` came from rg's --column and is authoritative for *where*
        # the match is. Python is consulted only for how long it is.
        end = _match_end_at(content, pattern, start)
    left = max(0, start - _GREP_CONTEXT_CHARS)
    right = min(len(content), end + _GREP_CONTEXT_CHARS)
    prefix = "..." if left else ""
    suffix = "..." if right < len(content) else ""
    window = f"{prefix}{content[left:right]}{suffix}"
    return (
        f"{path}:{line_num}: col={start + 1}, line_len={len(content)}: {window}"
    )


def _format_rg_line(
        raw: str, pattern: str, *, with_column: bool = False,
        root: Optional[Path] = None,
) -> str:
    parsed = _split_rg_line(raw, with_column=with_column)
    if parsed is None:
        return raw.rstrip("\r\n")
    path, line_num, col, content = parsed
    start = (
        _char_col_from_byte_col(content, col) - 1 if col is not None else None
    )
    if root is not None:
        path = _relativize(path, root)
    return _format_grep_match(path, line_num, content, pattern, start=start)


def _format_rg_output(
        output: str, pattern: str, *, with_column: bool = False,
        root: Optional[Path] = None,
) -> str:
    return "\n".join(
        _format_rg_line(raw, pattern, with_column=with_column, root=root)
        for raw in output.splitlines()
    )


async def _read_rg_line(stream: asyncio.StreamReader) -> bytes:
    """Read one newline-terminated line of any length, or b"" at EOF.

    ``StreamReader.readline()`` cannot do this: it raises ``ValueError`` once a
    line exceeds the stream buffer (64 KiB by default), and that error aborted
    the entire grep — every other match in the file included. A single long
    JSONL record was enough to make grep look like "no matches".

    Bytes past ``_RG_MAX_LINE_BYTES`` are consumed but dropped, so a file with
    no newline at all cannot be buffered whole.
    """
    parts: List[bytes] = []
    total = 0
    truncated = False

    def keep(chunk: bytes) -> None:
        """Accumulate up to the ceiling, clipping the chunk that crosses it."""
        nonlocal total, truncated
        room = _RG_MAX_LINE_BYTES - total
        if room <= 0:
            truncated = bool(chunk)
            return
        if len(chunk) > room:
            parts.append(chunk[:room])
            total += room
            truncated = True
            return
        parts.append(chunk)
        total += len(chunk)

    while True:
        try:
            chunk = await stream.readuntil(b"\n")
        except asyncio.LimitOverrunError as e:
            # Separator exists but sits past the buffer: take what is buffered
            # and keep going.
            keep(await stream.readexactly(e.consumed))
            continue
        except asyncio.IncompleteReadError as e:
            # EOF with no trailing newline.
            keep(e.partial)
            break
        keep(chunk)
        break
    if truncated:
        # Keep the line newline-terminated: b"" means EOF to the caller, and a
        # missing newline would run two results together.
        if parts and parts[-1].endswith(b"\n"):
            return b"".join(parts)
        parts.append(b"\n")
    return b"".join(parts)


async def _collect_rg_output(
    proc: asyncio.subprocess.Process,
    max_lines: Optional[int],
    pattern: Optional[str] = None,
    *,
    with_column: bool = False,
    root: Optional[Path] = None,
    sink: Optional[List[bytes]] = None,
) -> Tuple[bytes, bytes, bool]:
    """Read rg stdout until EOF or ``max_lines``, then reap the process.

    A global cap that only ran after ``communicate()`` still let rg walk the
    whole tree and buffer every match. Stopping the read and killing rg is
    what makes ``limit`` bound I/O, not just the string we return. Reads one
    line past ``max_lines`` so a result set that ends exactly at the cap is
    not reported as truncated; the lookahead line is dropped.
    Lines also land in ``sink`` as they arrive, so a caller whose timeout
    cancels this still has the matches found before it.
    Returns ``(stdout, stderr, hit_cap)``.
    """
    chunks: List[bytes] = sink if sink is not None else []
    hit_cap = False
    max_chunks = max_lines + 1 if max_lines is not None else None
    out_stream = proc.stdout
    assert out_stream is not None, "rg must be spawned with stdout=PIPE"
    while True:
        line = await _read_rg_line(out_stream)
        if not line:
            break
        if pattern is not None:
            text = _format_rg_line(
                line.decode("utf-8", errors="replace"),
                pattern,
                with_column=with_column,
                root=root,
            )
            line = (text + "\n").encode("utf-8")
        chunks.append(line)
        if max_chunks is not None and len(chunks) >= max_chunks:
            hit_cap = True
            break
    stdout = b"".join(chunks)
    if hit_cap:
        stdout = stdout[: sum(len(c) for c in chunks[:max_lines])]
        await terminate_subprocess(proc)
        return stdout, b"", True
    stderr = await proc.stderr.read() if proc.stderr is not None else b""
    await proc.wait()
    return stdout, stderr, False

_BLOCKED_DEVICE_PATHS = frozenset({
    "/dev/zero", "/dev/random", "/dev/urandom", "/dev/full",
    "/dev/stdin", "/dev/tty", "/dev/console",
    "/dev/stdout", "/dev/stderr",
    "/dev/fd/0", "/dev/fd/1", "/dev/fd/2",
})

# Sensitive system paths that file tools should refuse to write to
_SENSITIVE_PATH_PREFIXES = ("/etc/", "/boot/", "/usr/lib/systemd/", "/private/etc/", "/private/var/run/")


def _is_blocked_device(filepath: str) -> bool:
    """Return True if the path would hang the process."""
    normalized = os.path.expanduser(filepath)
    if normalized in _BLOCKED_DEVICE_PATHS:
        return True
    # /proc/self/fd/0-2 and /proc/<pid>/fd/0-2 are Linux aliases for stdio
    if normalized.startswith("/proc/") and normalized.endswith(
        ("/fd/0", "/fd/1", "/fd/2")
    ):
        return True
    return False


# Header slice inspected to classify a file as text or binary.
_BINARY_SNIFF_BYTES = 8192


def _binary_refusal(path: Path) -> Optional[str]:
    """Return why ``path`` cannot be read as text, or None when it is text.

    ``read_file`` decodes with ``errors='ignore'``, so without this a PNG came
    back as ~500 numbered lines of ``IHDR``/``iCCP`` mojibake: it burns context
    (measured: 1593 tokens on one screenshot) and invites the model to reason
    over chunk names as if they were content. Failing loudly is strictly better
    than returning garbage that looks like a successful read.

    Classified by content, never by suffix: a ``.txt`` full of NULs is binary,
    and a text file misnamed ``.png`` still reads. Two signals, in order —
    the image magic bytes (so the message can name the format, and so a JPEG
    whose header happens to hold no NUL is still caught), then NUL, which
    cannot occur in valid UTF-8 text.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(_BINARY_SNIFF_BYTES)
    except OSError:
        return None

    from agentica.model.media import get_image_type

    image_type = get_image_type(head)
    if image_type is not None:
        return (
            f"This is a {image_type.upper()} image, not text. read_file cannot "
            "show you pixels — use analyze_image(image_path_or_url=...) to look "
            "at it, optionally with a question about what you need from it."
        )
    if b"\x00" in head:
        return (
            "This is a binary file, not text. read_file would only return "
            "unreadable decoded bytes. Use a tool that understands its format."
        )
    return None


def _path_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _check_sensitive_write_path(filepath: str) -> Optional[str]:
    """Return an error message if the path targets a sensitive system location."""
    try:
        resolved = str(Path(filepath).expanduser().resolve())
    except (OSError, ValueError):
        resolved = filepath
    for prefix in _SENSITIVE_PATH_PREFIXES:
        if resolved.startswith(prefix):
            return (
                f"Refusing to write to sensitive system path: {filepath}"
            )
    # Home-directory sensitive locations
    home = str(Path.home())
    for sensitive in ("/.ssh/", "/.gnupg/", "/.aws/credentials"):
        if resolved.startswith(home + sensitive):
            return (
                f"Refusing to write to sensitive path: {filepath}\n"
                "This could compromise system security."
            )
    return None


def is_sensitive_write_path(filepath: str) -> bool:
    """True if a write to ``filepath`` hits a sensitive system/credentials location."""
    return _check_sensitive_write_path(filepath) is not None


@dataclass
class _PreparedPatchFile:
    """One file change that passed preflight and is ready to commit."""

    operation: FilePatch
    path: Path
    old_content: Optional[str]
    new_content: Optional[str]
    result_path: str
    added: int
    removed: int
    move_path: Optional[Path] = None
    move_result_path: str = ""


class BuiltinFileTool(Tool):
    """
    Built-in file system tool providing read_file, write_file, apply_patch,
    glob, and grep. Session path grants go through ``grant_path_access``.
    """

    def __init__(
            self,
            work_dir: Optional[str] = None,
            max_read_lines: int = 500,
            max_line_length: int = 2000,
            sandbox_config=None,
            diagnostics_checker=None,
            permission_mode: str = "allow-all",
    ):
        """
        Initialize BuiltinFileTool.

        Args:
            work_dir: Work directory for file operations, defaults to current working directory
            max_read_lines: Maximum number of lines to read by default
            max_line_length: Maximum length per line, longer lines will be truncated
            sandbox_config: SandboxConfig instance for path restriction enforcement
            diagnostics_checker: Optional LspDiagnosticsChecker. When set, file
                edits append newly-introduced LSP diagnostics to the tool result.
            permission_mode: Current permission tier. An Agent holding this
                tool overwrites it with its own tier at wiring time; this
                argument only matters when the tool is used standalone.
        """
        super().__init__(name="builtin_file_tool")
        self.work_dir = Path(work_dir) if work_dir else Path.cwd()
        self.max_read_lines = max_read_lines
        self.max_line_length = max_line_length
        self._file_locks: Dict[str, asyncio.Lock] = {}
        self._sandbox_config = sandbox_config
        self.diagnostics_checker = diagnostics_checker
        # Paths the user has explicitly approved via grant_path_access,
        # overriding sandbox writable_dirs / blocked_paths / sensitive-path
        # guards for the rest of this session. Not persisted across restarts.
        self._escalated_paths: List[str] = []
        self._permission_mode = permission_mode
        # Files this tool has shown the model (read, written, patched), with
        # the (mtime_ns, size) seen then, oldest first. Lets the runner tell
        # the model when one changed on disk behind its back.
        self._seen_stamps: "OrderedDict[str, Tuple[int, int]]" = OrderedDict()

        # Register all file operation functions.
        # Read-only tools are concurrency_safe (can run in parallel with each other).
        # Write tools stay serialised.
        self.register(self.read_file, concurrency_safe=True, is_read_only=True)
        self.register(self.write_file, is_destructive=True)
        self.register(self.apply_patch, is_destructive=True)
        for name in ("write_file", "apply_patch"):
            self.functions[name].file_edit_scope_allowed = self._file_edit_scope_allowed
        self.register(self.glob, concurrency_safe=True, is_read_only=True)
        self.register(self.grep, concurrency_safe=True, is_read_only=True)
        # glob and grep enforce their own hardcoded timeouts on both fast
        # (rg / native pathlib.glob) and fallback paths, so skip the outer
        # 120s executor wrapper — otherwise a bare ``**/*.log`` walk from
        # ``$HOME`` or a stuck network mount used to hang for the full 120s.
        self.functions["glob"].manages_own_timeout = True
        self.functions["grep"].manages_own_timeout = True

    def clone_for_background(self) -> "BuiltinFileTool":
        """Return a fresh BuiltinFileTool with independent per-loop locks."""
        cloned = BuiltinFileTool(
            work_dir=str(self.work_dir),
            max_read_lines=self.max_read_lines,
            max_line_length=self.max_line_length,
            sandbox_config=self._sandbox_config,
            permission_mode=self._permission_mode,
        )
        if set(cloned.functions) != set(self.functions):
            cloned.functions = OrderedDict(
                (name, cloned.functions[name])
                for name in self.functions
                if name in cloned.functions
            )
        return cloned

    def _note_seen(self, path: Path) -> None:
        """Record ``path`` as matching what the model now knows of it."""
        key = str(path.resolve())
        try:
            st = os.stat(key)
        except OSError:
            self._seen_stamps.pop(key, None)
            return
        self._seen_stamps[key] = (st.st_mtime_ns, st.st_size)
        self._seen_stamps.move_to_end(key)
        while len(self._seen_stamps) > EXTERNAL_CHANGE_TRACK_LIMIT:
            self._seen_stamps.popitem(last=False)

    def take_external_changes(self) -> List[str]:
        """Seen files whose mtime or size changed since, each reported once.

        Covers anything this tool did not do itself: the user's editor, a
        formatter, git, another process, or the agent's own shell commands.
        Only ``stat`` is used, never the content. A deleted file is reported
        with a ``(deleted)`` suffix and dropped from tracking.
        """
        changed: List[str] = []
        for key, stamp in list(self._seen_stamps.items()):
            try:
                st = os.stat(key)
            except OSError:
                changed.append(f"{key} (deleted)")
                del self._seen_stamps[key]
                continue
            now = (st.st_mtime_ns, st.st_size)
            if now != stamp:
                changed.append(key)
                self._seen_stamps[key] = now
        return changed

    def _call_root(self, work_dir: str = "") -> Path:
        """Session work_dir, or the directory this call asked to use."""
        raw = (work_dir or "").strip()
        if not raw:
            return self.work_dir
        root = Path(raw).expanduser()
        if not root.is_absolute():
            root = self.work_dir / root
        root = Path(os.path.abspath(root))
        if not root.is_dir():
            raise FileNotFoundError(
                f"work_dir is not a directory: {work_dir}\nResolved path: {root}"
            )
        return root

    def set_permission_mode(self, mode: str) -> None:
        """Record the agent's permission tier (sandbox still reads SandboxConfig)."""
        self._permission_mode = mode

    def grant_path_access(self, path: str, *, prefix: bool) -> None:
        """Whitelist ``path`` for the rest of this session.

        Sensitive paths (``_check_sensitive_write_path``) always grant the
        exact file, never the parent directory — ``_is_escalated`` also
        bypasses the sensitive-path guard, so prefixing ``~/.ssh`` would
        unlock the whole tree.
        """
        resolved = str(self._resolve_path(path).resolve())
        sensitive = _check_sensitive_write_path(path) is not None
        if sensitive or not prefix:
            grant = resolved
        else:
            grant = resolved if Path(resolved).is_dir() else str(Path(resolved).parent)
        if grant not in self._escalated_paths:
            self._escalated_paths.append(grant)

    def _escalation_hint(self, path_expr: str) -> str:
        """Say what to do about a sandbox refusal. Parking happens before execute."""
        return " This path is blocked until the user grants access."

    def _resolve_path(self, path: str, *, root: Optional[Path] = None) -> Path:
        """Resolve path, supporting absolute, relative, and ~ paths.

        - ~ paths are expanded to user home directory
        - Absolute paths are used directly
        - Relative paths are resolved relative to ``root`` or the session work_dir

        Deterministic: a relative path is never re-read against another base.
        When it does not exist, ``_missing_path_error`` names both readings so
        the model corrects the call instead of this method guessing which one
        it meant.
        """
        base = root if root is not None else self.work_dir
        if path.startswith("~"):
            return Path(path).expanduser()
        p = Path(path)
        if p.is_absolute():
            return p
        return base / p

    def _lexical_abs_path(self, path: Path) -> Path:
        """Return an absolute path without requiring the target to exist."""
        return Path(os.path.abspath(path.expanduser()))

    def _nearest_existing_parent(self, path: Path) -> Optional[Path]:
        """Find the nearest existing parent for a possibly missing path."""
        current = self._lexical_abs_path(path)
        if current.exists():
            return current if current.is_dir() else current.parent
        for parent in current.parents:
            if parent.exists():
                return parent
        return None

    def _missing_path_error(
        self, kind: str, raw_path: str, path: Path, *, root: Optional[Path] = None
    ) -> str:
        """Build a missing-path error that exposes real path state.

        With a per-call ``work_dir``, a relative path is resolved against that
        directory only. When the same path does exist from the session
        directory — typically the worktree prefix repeated in both ``work_dir``
        and ``file_path`` — say so, and let the model fix the call.
        """
        resolved = self._lexical_abs_path(path)
        nearest_parent = self._nearest_existing_parent(path)

        lines = [
            f"{kind} not found: {raw_path}",
            f"Resolved path: {resolved}",
        ]
        if nearest_parent is not None:
            lines.append(f"Nearest existing parent: {nearest_parent}")
        else:
            lines.append("Nearest existing parent: <none>")
        raw = Path(raw_path)
        if root is not None and root != self.work_dir and not raw.is_absolute() and not raw_path.startswith("~"):
            from_session = self._lexical_abs_path(self.work_dir / raw)
            if from_session.exists():
                lines.append(
                    f"Relative paths resolve against work_dir ({root}). The same path from "
                    f"the session directory exists: {from_session} — pass it as an absolute "
                    "path, or make file_path relative to work_dir."
                )
        return "\n".join(lines)

    def _result_path(self, raw_path: str, *, root: Optional[Path] = None) -> str:
        """Return the lexical tool path relative to the call's work directory."""
        base = root if root is not None else self.work_dir
        path = self._resolve_path(raw_path, root=root)
        lexical_path = Path(os.path.abspath(path))
        work_roots = (
            Path(os.path.abspath(base.expanduser())),
            base.expanduser().resolve(),
        )
        for work_root in work_roots:
            try:
                return lexical_path.relative_to(work_root).as_posix()
            except ValueError:
                continue
        return lexical_path.as_posix()

    def _get_file_lock(self, path: str) -> asyncio.Lock:
        """Get or create a per-file asyncio.Lock to serialize concurrent edits."""
        return self._file_locks.setdefault(path, asyncio.Lock())

    async def _diagnostics_snapshot(self, path: "Path") -> None:
        """Capture a pre-edit diagnostics baseline (off the event loop).

        No-op when no checker is attached. Cheap on repeat edits (the checker
        caches the baseline per file).
        """
        if self.diagnostics_checker is None:
            return
        await run_in_tool_pool(self.diagnostics_checker.snapshot_before, str(path))

    async def _diagnostics_after(self, path: "Path") -> str:
        """Return formatted newly-introduced diagnostics (off the event loop)."""
        if self.diagnostics_checker is None:
            return ""
        try:
            return await run_in_tool_pool(self.diagnostics_checker.report_after, str(path))
        except Exception as e:
            logger.warning(f"Diagnostics check failed for {path}: {e}")
            return ""

    def _is_escalated(self, resolved: str) -> bool:
        """Whether `resolved` was previously approved via grant_path_access."""
        for granted in self._escalated_paths:
            if resolved == granted:
                return True
            prefix = granted.rstrip("/\\")
            if resolved.startswith(prefix + "/") or resolved.startswith(prefix + os.sep):
                return True
        return False

    def _file_edit_scope_allowed(self, resolved: str) -> bool:
        path = Path(resolved)
        if resolved in self.BLOCKED_DEVICE_FILES or is_sensitive_write_path(resolved):
            return False
        if path.exists() and not path.is_file():
            return False
        if self._sandbox_config is not None and self._sandbox_config.enabled:
            if any(part in path.parts for part in self._sandbox_config.blocked_paths):
                return False
            _, read_only = self._policy_paths()
            if any(_path_within(resolved, root) for root in read_only):
                return False
        return True

    def _component_blocked(self, resolved: str) -> bool:
        """Whether `resolved` has a path component matching sandbox_config.blocked_paths
        (e.g. `.ssh`, `.env`) and hasn't already been approved via grant_path_access."""
        if self._sandbox_config is None or not self._sandbox_config.enabled:
            return False
        if self._is_escalated(resolved):
            return False
        resolved_parts = set(Path(resolved).parts)
        return any(blocked in resolved_parts for blocked in self._sandbox_config.blocked_paths)

    def _validate_path(self, path: str, *, root: Optional[Path] = None) -> str:
        """Validate path against sandbox restrictions and blocked device files.

        Always checks:
        - Path must not resolve to a known device file (/dev/zero, etc.) — this
          is a crash/hang guard, not a permission decision, so it is NOT
          escalatable via grant_path_access.

        When sandbox is enabled, also checks:
        - Path components do not match any blocked_paths entries, unless the
          path was already approved via grant_path_access.
        - Uses path component matching (not substring) to avoid false positives
        - For write operations, caller should use _validate_write_path instead

        Raises:
            PermissionError: If path is blocked by sandbox config or is a device file
        """
        resolved = self._resolve_path(path, root=root).resolve()

        self._validate_resolved_path(path, resolved)
        return path

    def _validate_resolved_path(self, path: str, resolved: Path, *, approved_write: bool = False) -> None:
        # Device-file guard: always active regardless of sandbox setting.
        # Reading /dev/zero or /dev/random hangs indefinitely or exhausts memory.
        if str(resolved) in self.BLOCKED_DEVICE_FILES:
            raise PermissionError(
                f"Reading device file '{path}' is blocked for safety. "
                f"Resolved path: {resolved}"
            )

        if self._sandbox_config is None or not self._sandbox_config.enabled:
            return
        if not approved_write and self._component_blocked(str(resolved)):
            matched = next(
                b for b in self._sandbox_config.blocked_paths if b in set(resolved.parts)
            )
            raise PermissionError(
                f"Sandbox: access to path containing '{matched}' is blocked."
                + self._escalation_hint("<the path>")
            )

    def _is_write_allowed(
        self, resolved: str, policy: Optional[Tuple[List[str], Tuple[str, ...]]] = None,
    ) -> bool:
        """Whether `resolved` (an absolute path string) is inside a writable root.

        The roots come from trusted state only: ``writable_dirs``, the session
        work_dir, the git dir and worktrees of the session's repository, the
        platform temp areas, the package caches, and paths the user granted. A
        call's ``work_dir`` argument picks where a relative path resolves; it
        never adds a root — otherwise one string from the model would make any
        existing directory writable.

        The git dir's ``hooks`` and ``config`` are subtracted even though the
        git dir is a root: a hook written there runs as the user, outside any
        sandbox, at the next ``git commit``. Granting such a path explicitly
        still works.

        Same sets as ``execute``'s OS sandbox
        (:func:`agentica.tools.os_sandbox.resolve_policy_paths`), from the same
        parser (:func:`agentica.tools.os_sandbox.repository_paths`): the shell
        and the file tools must agree, or a file one may write the other refuses.
        """
        if self._is_escalated(resolved):
            return True
        writable, read_only = policy or self._policy_paths()
        if any(_path_within(resolved, path) for path in read_only):
            return False
        return any(_path_within(resolved, root) for root in writable)

    def _policy_paths(self) -> Tuple[List[str], Tuple[str, ...]]:
        """``(writable_roots, read_only_paths)`` as real paths, read now.

        Worktrees come from git: one created mid-session is writable without
        a restart. :func:`repository_paths` caches them and revalidates with a
        few stats, so this spawns git only after a worktree changed.
        """
        roots = [str(Path(wd).expanduser().resolve()) for wd in self._sandbox_config.writable_dirs]
        session = str(self.work_dir.resolve())
        roots.append(session)
        repo_writable, read_only = repository_paths(session)
        roots.extend(repo_writable)
        roots.extend(writable_temp_roots())
        roots.extend(cache_roots())
        return roots, read_only

    def _sensitive_write_guard(self, filepath: str) -> Optional[str]:
        """Return an error message if `filepath` targets a sensitive system/credentials
        location and hasn't already been approved via grant_path_access.

        Wraps the stateless `_check_sensitive_write_path()` with per-instance
        escalation so a user-approved path bypasses the guard.
        """
        try:
            resolved = str(Path(filepath).expanduser().resolve())
        except (OSError, ValueError):
            resolved = filepath
        if self._is_escalated(resolved):
            return None
        err = _check_sensitive_write_path(filepath)
        if err is None:
            return None
        return err + self._escalation_hint(repr(filepath))

    def _validate_write_path(
        self,
        path: str,
        *,
        root: Optional[Path] = None,
        policy: Optional[Tuple[List[str], Tuple[str, ...]]] = None,
        canonical: bool = False,
    ) -> Path:
        """Validate that a write operation is allowed under sandbox restrictions.

        Checks blocked_paths and the writable roots (see ``_is_write_allowed``).
        ``root`` only decides where a relative path resolves. ``policy`` is
        :meth:`_policy_paths` already read, for a caller checking many paths.

        Raises:
            PermissionError: If write is not allowed
        """
        from agentica.agent.approvals import approved_file_write

        target = self._resolve_path(path, root=root)
        resolved = target.resolve()
        if canonical:
            target = resolved
        approval = approved_file_write.get()
        approved = approval is not None
        if approval is not None and not approval(str(resolved)):
            raise PermissionError(f"Write no longer matches an active approved target: {path}")
        self._validate_resolved_path(path, resolved, approved_write=approved)
        if approved:
            return resolved  # Use the same target that was approved, not the symlink spelling.
        if self._sandbox_config is None or not self._sandbox_config.enabled:
            return target
        if self._sandbox_config.writable_dirs and not self._is_write_allowed(str(resolved), policy):
            raise PermissionError(
                f"Sandbox: write to '{path}' is not allowed in the current permission mode. "
                f"Writable dirs: {self._sandbox_config.writable_dirs}; the platform temp "
                f"directories are always writable."
                + self._escalation_hint("<the directory>")
            )
        sensitive_err = self._sensitive_write_guard(str(target))
        if sensitive_err:
            raise PermissionError(sensitive_err)
        return target

    @staticmethod
    def _recheck_approved_write(path: Path) -> None:
        from agentica.agent.approvals import approved_file_write

        approval = approved_file_write.get()
        if approval is not None and (path != path.resolve() or not approval(str(path))):
            raise PermissionError(f"Write no longer matches an active approved target: {path}")

    # Maximum size (bytes) of what one front-paged read_file returns.
    # Mirrors CC's FileReadTool maxSizeBytes (256KB).
    MAX_FILE_SIZE_BYTES = 256_000
    # read_file content cache: each entry is inherently bounded by
    # MAX_FILE_SIZE_BYTES; this caps the entry count (LRU eviction).
    # Device files that must never be read: reading /dev/zero or /dev/random
    # hangs indefinitely or exhausts memory.  Absolute paths only — checked
    # after resolving the input path so symlinks cannot bypass the guard.
    BLOCKED_DEVICE_FILES: frozenset = frozenset({
        "/dev/zero", "/dev/random", "/dev/urandom", "/dev/full",
        "/dev/tty", "/dev/stdin", "/dev/stdout", "/dev/stderr",
        "/dev/mem", "/dev/kmem", "/dev/port",
    })

    async def read_file(
            self,
            file_path: str,
            offset: int = 0,
            limit: Optional[int] = 500,
            work_dir: str = "",
            *,
            tail: Optional[int] = None,
    ) -> str:
        """Reads a file from the filesystem. A missing file returns an error.

        Two ways to page — pick one:

        - From the start (default): omit ``tail`` (or pass ``tail=0``).
          ``offset`` is 0-based (0 = first line). ``limit`` is how many
          lines (default 500). Next page: offset=500, limit=500. To read
          700 lines from the top, use ``limit=700``, not ``tail=700``.
        - From the end: ``tail=N`` with N>=1 is the last N lines. A file
          shorter than N returns the whole file. ``offset=-N`` is the same
          window; ``limit`` then keeps the oldest lines of it
          (offset=-50, limit=10 → lines N-49..N-40).

        A tail scan of a huge file times out after 20 seconds.
        file_path may be absolute, relative to ``work_dir`` (or the session
        working directory), or `~`-prefixed. Lines longer than 2000 characters
        are truncated.
        Results have line-number prefixes. Prefer one larger read over
        many small slices.

        Text only. An image or other binary file is refused (detected by
        content, not extension) — attach an image to the conversation for a
        vision-capable model instead of reading its bytes here.

        Args:
            file_path: Path to the text file (absolute, `~`-prefixed, or relative to `work_dir`).
            offset: 0-based start line when paging from the top (default 0). Negative N opens a window of the last |N| lines.
            limit: Maximum number of lines to return from `offset` (default 500).
            tail: Read the last N lines (N >= 1). Omit or pass 0 to page from the start with `offset`/`limit`.
            work_dir: Working directory used to resolve a relative `file_path` (e.g. a worktree path). Omit to use the session directory.

        Returns:
            File content with line numbers
        """
        root = self._call_root(work_dir)
        self._validate_path(file_path, root=root)
        path = self._resolve_path(file_path, root=root)

        # ── Device path guard ─────────────────────────────────────
        if _is_blocked_device(str(path)):
            raise PermissionError(
                f"Cannot read '{file_path}': this is a device file "
                "that would block or produce infinite output."
            )

        if not path.exists():
            raise FileNotFoundError(self._missing_path_error("File", file_path, path, root=root))
        if not path.is_file():
            raise IsADirectoryError(f"Not a file: {file_path}")

        n_tail = _effective_tail(tail)
        if n_tail is not None:
            offset, limit = -n_tail, n_tail

        limit = limit if limit is not None else self.max_read_lines
        scan = self._read_window(path, file_path, offset, limit)
        if offset < 0:
            try:
                result, total_lines, start_shown, actual_end = await asyncio.wait_for(scan, timeout=_READ_TIMEOUT)
            except asyncio.TimeoutError:
                raise TimeoutError(
                    f"read_file timed out after {_READ_TIMEOUT} seconds while "
                    f"reading from the end of {file_path}. Use a smaller tail "
                    f"or a narrower file."
                ) from None
        else:
            result, total_lines, start_shown, actual_end = await scan
            # The guard bounds what enters the context, so it measures the
            # window, not the file: it used to refuse `limit=1` on any file
            # over 256KB — the first record of a big JSONL was unreadable,
            # while the same call with `tail` went through.
            window_bytes = len(result.encode("utf-8"))
            if window_bytes > self.MAX_FILE_SIZE_BYTES:
                raise ValueError(
                    f"Lines {start_shown}-{actual_end} of {file_path} are "
                    f"{window_bytes:,} bytes, over the {self.MAX_FILE_SIZE_BYTES:,}-byte "
                    f"read limit (the file has {total_lines:,} lines). "
                    f"Pass a smaller limit."
                )

        if total_lines == 0:
            result = f"File is empty: {path}"
        elif start_shown > 1 or actual_end < total_lines:
            result += (
                f"\n\n[Showing lines {start_shown}-{actual_end} of {total_lines} total lines]"
            )

        logger.debug(
            f"Read file {file_path}: lines {start_shown}-{actual_end}, "
            f"total {total_lines} lines"
        )
        self._note_seen(path)
        return result

    async def _read_window(self, path: Path, file_path: str, offset: int, limit: int) -> Tuple[str, int, int, int]:
        # One submission per file, not per line. A cancelled await cannot stop
        # a running thread, so long scans also observe cancellation between lines.
        stop = threading.Event()
        max_line_len = self.max_line_length

        def scan() -> Tuple[str, int, int, int]:
            refusal = _binary_refusal(path)
            if refusal is not None:
                raise ValueError(f"Cannot read '{file_path}': {refusal}")
            tail = offset < 0
            lines: deque[str] = deque(maxlen=-offset if tail else None)
            total = 0
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                for total, line in enumerate(handle, 1):
                    if stop.is_set():
                        break
                    if not tail and not offset < total <= offset + limit:
                        continue
                    text = line.rstrip('\n\r')
                    if len(text) > max_line_len:
                        text = text[:max_line_len] + "..."
                    lines.append(f"{total:6d}\t{text}")
            if tail:
                window = list(lines)[:limit]
                start = total - len(lines) + 1 if window else 1
                return "\n".join(window), total, start, start + len(window) - 1
            return "\n".join(lines), total, offset + 1, offset + len(lines)

        try:
            return await run_in_tool_pool(scan)
        finally:
            stop.set()

    async def write_file(self, file_path: str, content: str, work_dir: str = "") -> str:
        """Create or fully replace a UTF-8 text file.

        Provide ``file_path`` before ``content`` in the arguments. Prefer
        ``apply_patch`` for targeted edits to existing files; use ``write_file``
        for new standalone files or whole-file rewrites (including HTML reports
        with inline CSS). Parent directories are created automatically.
        Relative paths resolve against ``work_dir`` or the session directory.

        Args:
            file_path: Path to write (absolute, `~`-prefixed, or relative to `work_dir`). Provide `file_path` before `content` in the arguments.
            content: Full UTF-8 text content to write.
            work_dir: Working directory used to resolve a relative `file_path` (e.g. a worktree path). Omit to use the session directory.

        Returns:
            Operation result message containing the actual absolute path of the file
        """
        root = self._call_root(work_dir)
        path = self._validate_write_path(file_path, root=root)

        # Recheck after the diagnostic await, before any filesystem mutation.
        await self._diagnostics_snapshot(path)
        self._recheck_approved_write(path)

        # Ensure directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        action = "Created" if not path.exists() else "Updated"
        old_content = None

        if path.exists() and path.is_file():
            try:
                old_content = await run_in_tool_pool(path.read_text, encoding="utf-8", errors="ignore")
            except OSError:
                pass

        # Atomic write: write to temp file then rename to avoid partial writes
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            os.close(tmp_fd)
            await run_in_tool_pool(Path(tmp_path).write_text, content, encoding="utf-8")
            # Atomic rename
            self._recheck_approved_write(path)
            os.replace(tmp_path, str(path))
        except Exception:
            # Clean up temp file on error
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        self._note_seen(path)
        # Return absolute path to help LLM use correct path in subsequent operations
        absolute_path = str(path.resolve())
        logger.debug(f"{action} file: {absolute_path}, file content length: {len(content)} characters")
        diag_text = await self._diagnostics_after(path)
        suffix = ("\n\n" + diag_text) if diag_text else ""
        return ToolDisplayOutput(
            f"{action} file, absolute path: {absolute_path}{suffix}",
            file_display_meta([
                file_change_meta(
                    absolute_path,
                    "add" if action == "Created" else "update",
                    old_content,
                    content,
                )
            ]),
        )

    async def apply_patch(self, patch: str, work_dir: str = "") -> str:
        """Create, update, or delete UTF-8 text files in one atomic patch.

        Prefer this over separate edits when a change spans multiple files or
        separated regions. Each site in a file is one ``@@`` under the same
        Update File, not another call. One Update File per path. The same
        substitution in several files is one patch with several Update
        File hunks, not a shell rewriter.
        Related edits: parallel read_file, then one patch — not
        read-then-patch one file at a time.
        Use ``*** Add File: <path>`` (``+`` lines) to create a file alongside
        related updates, ``*** Delete File: <path>`` to remove a file, or
        ``*** Move to: <path>`` right under an ``*** Update File:`` header to
        rename it (with or without a diff body), or
        ``write_file`` for a standalone whole-file write.
        Matching is per whole line, so this tool cannot edit one oversized
        line (a JSONL record); write a unique-literal replace for that case.

        After ``@@``, the first character of each line is a space (keep an
        existing line), ``-`` (delete), or ``+`` (insert); ``*** End of File``
        optionally anchors the last hunk to the end of the file. To add a
        comment, emit a ``+`` line; a spaced copy of the file is a no-op.

        *** Begin Patch
        *** Update File: app.py
        @@
        +# matching via BFS
         def run():
        -    timeout = 10
        +    timeout = 30
        @@
        -    retries = 1
        +    retries = 3
        *** Update File: tests/test_app.py
        @@
        -assert run() == 10
        +assert run() == 30
        *** End Patch

        Context is matched as written first; a block that differs only in
        trailing whitespace or in typographic quotes and dashes still applies.
        Indentation must match. Parallel ``read_file`` the files you will
        edit, then one patch covering all of them; do not reconstruct context
        from memory.
        The whole patch is preflight-checked (syntax, hunk matching, paths)
        before any file is modified, so a rejected patch changes nothing. A
        markdown fence, heredoc, or omitted Begin/End around a File header is
        accepted. A keep line that forgot its leading space is recovered when
        it uniquely matches the current file; other hunk lines still need
        ' ', '-', or '+'.

        Args:
            patch: Patch text: start with *** Begin Patch and end with *** End Patch. Use *** Add File: path with + lines; *** Update File: path with an optional *** Move to: new_path line followed by @@ hunks (space-prefixed context, - removed, + added, optional *** End of File anchor); *** Delete File: path to delete. Relative paths resolve against work_dir or the session directory.
            work_dir: Working directory for relative patch paths (e.g. a worktree path). Omit to use the session directory.

        Returns:
            Summary of files and line counts actually changed.
        """
        root = self._call_root(work_dir)
        operations = parse_patch_envelope(patch)

        resolved = []
        seen_paths = set()
        policy = (
            self._policy_paths()
            if self._sandbox_config is not None and self._sandbox_config.enabled
            else None
        )
        for operation in operations:
            path = self._validate_write_path(operation.path, root=root, policy=policy, canonical=True)
            path_key = str(path)
            if path_key in seen_paths:
                raise ValueError(
                    f"Patch paths resolve to the same file more than once: {operation.path!r}."
                )
            seen_paths.add(path_key)

            move_path = None
            if operation.move_path:
                move_path = self._validate_write_path(
                    operation.move_path, root=root, policy=policy, canonical=True
                )
                move_key = str(move_path)
                if move_key in seen_paths:
                    raise ValueError(
                        f"Patch paths resolve to the same file more than once: "
                        f"{operation.move_path!r}."
                    )
                seen_paths.add(move_key)

            resolved.append((operation, path, path_key, move_path))

        # Acquire every target lock in stable order so no same-tool edit can
        # change a file between preflight and commit.
        lock_keys = {path_key for _, _, path_key, _ in resolved}
        lock_keys.update(str(move_path) for _, _, _, move_path in resolved if move_path)
        lock_by_path = {path_key: self._get_file_lock(path_key) for path_key in lock_keys}
        async with AsyncExitStack() as stack:
            for path_key in sorted(lock_by_path):
                await stack.enter_async_context(lock_by_path[path_key])

            prepared = []
            preflight_errors = []
            for operation, path, path_key, move_path in resolved:
                result_path = self._result_path(operation.path, root=root)
                try:
                    if operation.action == "add":
                        if path.exists():
                            raise FileExistsError("Cannot add a file that already exists.")
                        old_content = None
                        new_content = apply_diff("", operation.diff, mode="create")
                    else:
                        if not path.exists():
                            raise FileNotFoundError(
                                self._missing_path_error("File", operation.path, path, root=root)
                            )
                        if not path.is_file():
                            raise IsADirectoryError("Path is not a file.")
                        old_content = await run_in_tool_pool(_read_patch_text, path)
                        if operation.action == "update":
                            new_content = (
                                apply_diff(old_content, operation.diff, mode="default")
                                if operation.diff else old_content
                            )
                            if new_content == old_content and move_path is None:
                                raise PatchNoChangeError(
                                    "Update does not change the file. "
                                    "A leading space keeps the line; "
                                    "to delete a line start it with '-'; "
                                    "to add a line start it with '+'."
                                )
                            if move_path is not None and move_path.exists():
                                raise FileExistsError(
                                    f"Cannot move {operation.path!r} onto an existing file "
                                    f"{operation.move_path!r}."
                                )
                        else:
                            new_content = None
                except (FileExistsError, FileNotFoundError, IsADirectoryError, PatchContextError, ValueError) as exc:
                    preflight_errors.append((result_path, exc))
                    continue

                added, removed = self._content_change_counts(old_content, new_content)
                prepared.append(_PreparedPatchFile(
                    operation=operation,
                    path=path,
                    old_content=old_content,
                    new_content=new_content,
                    result_path=result_path,
                    added=added,
                    removed=removed,
                    move_path=move_path,
                    move_result_path=(
                        self._result_path(operation.move_path, root=root)
                        if operation.move_path else ""
                    ),
                ))

            if preflight_errors:
                file_noun = "file" if len(preflight_errors) == 1 else "files"
                kinds = set()
                for _, error in preflight_errors:
                    if isinstance(error, PatchContextError):
                        kinds.add("context")
                    elif isinstance(error, PatchNoChangeError):
                        kinds.add("noop")
                    elif isinstance(error, (FileExistsError, FileNotFoundError, IsADirectoryError)):
                        kinds.add("fs")
                    else:
                        kinds.add("grammar")
                if kinds == {"grammar"}:
                    headline = (
                        f"Malformed patch for {len(preflight_errors)} {file_noun}; "
                        "no files were changed."
                    )
                elif kinds == {"noop"}:
                    headline = (
                        f"Patch does not change {len(preflight_errors)} {file_noun}; "
                        "no files were changed."
                    )
                elif kinds == {"context"}:
                    headline = (
                        f"Patch context not found for {len(preflight_errors)} {file_noun}; "
                        "no files were changed."
                    )
                else:
                    headline = (
                        f"Patch not applied for {len(preflight_errors)} {file_noun}; "
                        "no files were changed."
                    )
                error_lines = [headline]
                for result_path, error in preflight_errors:
                    error_lines.append(f"- {result_path}:")
                    error_lines.extend(f"  {line}" for line in str(error).splitlines())
                error_message = "\n".join(error_lines)
                if len(preflight_errors) == 1:
                    original_error = preflight_errors[0][1]
                    if isinstance(
                        original_error,
                        (FileExistsError, FileNotFoundError, IsADirectoryError),
                    ):
                        raise type(original_error)(error_message) from original_error
                raise ValueError(error_message) from preflight_errors[0][1]

            # Diagnostics snapshots are captured only after every file
            # and hunk has passed preflight.
            for item in prepared:
                await self._diagnostics_snapshot(item.path)
                if item.move_path is not None:
                    await self._diagnostics_snapshot(item.move_path)

            for item in prepared:
                self._recheck_approved_write(item.path)
                if item.move_path is not None:
                    self._recheck_approved_write(item.move_path)
            applied = []
            try:
                for item in prepared:
                    operation, path = item.operation, item.path
                    self._recheck_approved_write(path)
                    new_text = item.new_content or ""
                    if operation.action == "delete":
                        path.unlink()
                    else:
                        target = item.move_path or path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
                        try:
                            os.close(tmp_fd)
                            await run_in_tool_pool(Path(tmp_path).write_text, new_text, encoding="utf-8", newline="")
                            self._recheck_approved_write(target)
                            os.replace(tmp_path, str(target))
                        except Exception:
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
                            raise
                        if item.move_path is not None:
                            # Destination first: a failed unlink then leaves both
                            # files instead of losing content.
                            path.unlink()
                            self._note_seen(item.move_path)
                    applied.append(
                        f"{item.result_path} -> {item.move_result_path}"
                        if item.move_result_path else item.result_path
                    )
                    self._note_seen(path)
            except Exception as exc:
                applied_text = ", ".join(applied) if applied else "none"
                raise OSError(
                    f"Patch commit failed after changing {len(applied)} file(s) "
                    f"({applied_text}). The workspace may be partially modified: {exc}"
                ) from exc

        action_codes = {"add": "A", "update": "M", "delete": "D"}
        added_lines = sum(item.added for item in prepared)
        removed_lines = sum(item.removed for item in prepared)
        file_noun = "file" if len(prepared) == 1 else "files"
        result_lines = [
            f"Successfully applied patch to {len(prepared)} {file_noun} "
            f"(+{added_lines} -{removed_lines}):",
            *(
                f"{action_codes[item.operation.action]} {item.result_path}"
                + (f" -> {item.move_result_path}" if item.move_result_path else "")
                + f" (+{item.added} -{item.removed})"
                for item in prepared
            ),
        ]
        diagnostics = []
        for item in prepared:
            if item.operation.action != "delete":
                diag_text = await self._diagnostics_after(item.move_path or item.path)
                if diag_text:
                    diagnostics.append(
                        f"{item.move_result_path or item.result_path}:\n{diag_text}"
                    )
        if diagnostics:
            result_lines.extend(("", "\n\n".join(diagnostics)))
        display_changes = []
        for item in prepared:
            if item.move_result_path:
                display_changes.append(
                    file_change_meta(item.result_path, "delete", item.old_content, None)
                )
                display_changes.append(
                    file_change_meta(item.move_result_path, "add", None, item.new_content)
                )
            else:
                display_changes.append(file_change_meta(
                    item.result_path, item.operation.action, item.old_content, item.new_content
                ))
        return ToolDisplayOutput(
            "\n".join(result_lines),
            file_display_meta(display_changes),
        )


    @staticmethod
    def _content_change_counts(
            old_content: Optional[str], new_content: Optional[str]
    ) -> Tuple[int, int]:
        """Count added and removed content lines for one prepared file change."""
        old_text = old_content or ""
        new_text = new_content or ""
        added = 0
        removed = 0
        for line in difflib.unified_diff(
                old_text.splitlines(), new_text.splitlines(), lineterm=""
        ):
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        return added, removed

    async def glob(self, pattern: str, path: str = ".") -> str:
        """Find files by name pattern, anywhere in a tree.

        `*` matches within one directory only; `**` recurses through every level,
        so "*.py" and "**/*.py" give very different results. Noise directories
        (.git, __pycache__, node_modules, .venv, ...) are always excluded.
        Entries include subdirectories, so pattern "*" is how you list what a
        directory holds.

        Args:
            pattern: Glob pattern to match paths against (e.g. "*.py" in one directory, "**/*.py" or "src/**/*.ts" recursively). May be absolute or relative to `path`.
            path: Directory to search in. Defaults to "." (the session directory).

        Returns:
            JSON list of sorted absolute file paths, empty when nothing matches.
        """
        self._validate_path(path)
        base_path = self._resolve_path(path)

        if not base_path.exists():
            raise FileNotFoundError(self._missing_path_error("Directory", path, base_path))

        # The walk runs in a thread and fills `found` as it goes: a timeout on
        # a slow (network) mount then still reports what it reached, and
        # `stop` ends the thread at its next match instead of letting it walk
        # on behind the next call.
        found: List[str] = []
        stop = threading.Event()
        unreadable_count = 0
        unreadable_first = ""

        def _glob_sync():
            nonlocal unreadable_count, unreadable_first
            effective_base = _glob_pattern_base(base_path, pattern)
            nested = _nested_checkouts(effective_base)
            for m in base_path.glob(pattern):
                if stop.is_set():
                    return
                if not _in_noise_dir(m, effective_base, _NOISE_DIRS, nested):
                    found.append(str(m))
            if Path.glob is _ORIG_PATH_GLOB and not stop.is_set() and base_path.is_dir():
                unreadable_count, unreadable_first = _scan_unreadable_dirs(
                    effective_base, _NOISE_DIRS, nested, stop=stop,
                )

        try:
            await asyncio.wait_for(
                run_in_tool_pool(_glob_sync),
                timeout=_GLOB_TIMEOUT,
            )
        except asyncio.TimeoutError:
            stop.set()
            partial = sorted(found)
            reached = (
                f"{len(partial)} matches before it stopped (the walk is incomplete):\n"
                + truncate_if_too_long(json.dumps(partial, ensure_ascii=False, indent=2))
                + "\n"
                if partial else ""
            )
            raise TimeoutError(
                f"glob timed out after {_GLOB_TIMEOUT} seconds "
                f"(pattern={pattern!r}, path={path!r}). "
                f"{reached}"
                f"Narrow `path` or use a more specific pattern; "
                f"do not retry the same walk."
            ) from None

        filtered = sorted(found)
        logger.debug(f"Glob found {len(filtered)} files matching pattern '{pattern}' in directory '{path}'")
        # Convert to formatted JSON string
        result = json.dumps(filtered, ensure_ascii=False, indent=2)
        if unreadable_count > 0:
            result = (
                f"{result}\n[search incomplete: {unreadable_count} unreadable "
                f"path(s), e.g. {unreadable_first}]"
            )
        # Truncate if content exceeds the limit to avoid excessive output
        result = truncate_if_too_long(result)
        return str(result)

    async def grep(
            self,
            pattern: str,
            path: str = ".",
            *,
            limit: int = 100,
    ) -> str:
        """Search file contents for a regex pattern.

        Uses ripgrep (``rg``) when it is on PATH, otherwise a Python fallback.
        Output is matching lines as `file:line_number:content`. A line
        longer than 2000 characters is a window around the match:
        `file:line: col=N, line_len=M: ...window...`. The ellipsis is not
        in the file. To filter by filename, pass a tighter ``path``.

        Args:
            pattern: Regular expression to search for (ripgrep syntax).
            path: File or directory to search. Defaults to "." (the session directory); pass a narrower directory or file path to scope results.
            limit: Maximum number of matching lines to return (default 100).

        Returns:
            Search results as formatted string
        """
        self._validate_path(path)
        base_path = self._resolve_path(path)
        if not base_path.exists():
            raise FileNotFoundError(self._missing_path_error("Path", path, base_path))

        rg_path = shutil.which("rg")
        if rg_path is None:
            return await self._run_grep_fallback(pattern, path, limit)

        # --with-filename: rg omits the path when given a single file, which
        # made the output `line:col:content` — the parser then read the line
        # number as the path and the column as the line number. Forcing the
        # path on gives both modes one shape: `path:line:col:content`.
        cmd: List[str] = [
            rg_path, "--line-number", "--column", "--with-filename",
        ]
        if _in_worktree_tree(base_path):
            cmd.append("--no-ignore-parent")
        for d in sorted(_NOISE_DIRS - {'.git'}):
            cmd.extend(["--glob", f"!{d}/"])
        base_real = os.path.realpath(str(base_path))
        for wt_root in _nested_checkouts(base_path):
            cmd.extend(["--glob", f"!{os.path.relpath(wt_root, base_real)}/"])
        cmd.extend(["--", pattern, str(base_path)])

        proc = None
        drained = False
        hit_cap = False
        found: List[bytes] = []
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            max_lines = limit if limit >= 0 else None
            stdout, stderr, hit_cap = await asyncio.wait_for(
                _collect_rg_output(
                    proc, max_lines, pattern=pattern, with_column=True,
                    root=self.work_dir, sink=found,
                ),
                timeout=_GREP_TIMEOUT,
            )
            drained = True
        except asyncio.TimeoutError:
            partial = b"".join(found[:limit] if limit >= 0 else found)
            partial_text = partial.decode("utf-8", errors="replace").rstrip("\n")
            reached = (
                f" Matches before it stopped (the search is incomplete):\n"
                f"{truncate_if_too_long(partial_text)}\n"
                if partial_text else " "
            )
            raise TimeoutError(
                f"grep timed out after {_GREP_TIMEOUT} seconds."
                f"{reached}Narrow `path`."
            ) from None
        finally:
            if proc is not None and not drained:
                await terminate_subprocess(proc)
            if proc is not None:
                close_subprocess_transport(proc)

        output = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
        if hit_cap:
            output = _cap_output_lines(output, limit)
        if not output.strip():
            result = f"No matches found for '{pattern}'"
            if err:
                result = f"{result}\n{err}"
        else:
            result = output.rstrip("\n")
            if hit_cap:
                result = _cap_output_lines(result, limit)
            if err:
                first_err = err.splitlines()[0].strip()[:240]
                result = f"{result}\n[search incomplete: {first_err}]"
        result = truncate_if_too_long(result)
        logger.debug(f"Grep(rg) for '{pattern}': result length {len(result)} chars")
        return result

    async def _run_grep_fallback(
            self,
            pattern: str,
            path: str,
            limit: int,
    ) -> str:
        timeout = _GREP_TIMEOUT
        stop = threading.Event()
        try:
            return await asyncio.wait_for(
                run_in_tool_pool(self._grep_fallback, pattern, path, limit, stop),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            stop.set()
            raise TimeoutError(
                f"grep timed out after {timeout} seconds. "
                f"Narrow `path`."
            )

    def _grep_fallback(
            self,
            pattern: str,
            path: str,
            limit: int,
            stop: Optional[threading.Event] = None,
    ) -> str:
        base_path = self._resolve_path(path)
        try:
            regex_pattern = re.compile(pattern)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern '{pattern}': {e}") from e

        if base_path.is_file():
            files = [base_path]
            unreadable_count = 0
            unreadable_first = ""
        else:
            files = list(base_path.glob("**/*"))
            nested = _nested_checkouts(base_path)
            unreadable_count, unreadable_first = _scan_unreadable_dirs(
                base_path, _NOISE_DIRS, nested, stop=stop,
            )

        if base_path.is_file():
            nested = ()
        files = [
            f for f in files
            if f.is_file() and not _in_noise_dir(f, base_path, _NOISE_DIRS, nested)
        ]

        results = []
        n_emitted = 0
        for fp in files:
            if n_emitted >= limit:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as handle:
                    rel = _relativize(str(fp), self.work_dir)
                    for line_num, line in enumerate(handle, 1):
                        if regex_pattern.search(line):
                            results.append(
                                _format_grep_match(rel, line_num, line, pattern)
                            )
                            n_emitted += 1
                            if n_emitted >= limit:
                                break
            except OSError as exc:
                unreadable_count += 1
                if not unreadable_first:
                    unreadable_first = f"{_relativize(str(fp), self.work_dir)}: {exc.strerror or exc}"
                continue

        result = "\n".join(results) if results else f"No matches found for '{pattern}'"
        if unreadable_count > 0:
            result = (
                f"{result}\n[search incomplete: {unreadable_count} unreadable "
                f"path(s), e.g. {unreadable_first}]"
            )
        result = truncate_if_too_long(result)
        logger.debug(f"Grep(fallback) for '{pattern}': result length {len(result)} chars")
        return result

