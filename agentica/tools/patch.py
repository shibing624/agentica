# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: V4A patch envelope format shared by tools, agent core, and CLI.

Pure string-level library: parses the ``*** Begin Patch`` envelope into
FilePatch operations and applies update hunks to text. No disk I/O —
BuiltinFileTool.apply_patch adds path resolution, sandbox checks, locking,
atomic writes, and diagnostics on top. agent.approvals and the CLI display
reuse the parser to list which files a patch touches.

The envelope is extracted the way Codex (lenient) and OpenCode do: find
Begin/End anywhere, unwrap a markdown fence or heredoc, and wrap a bare
``*** Update/Add/Delete File:`` body. Hunk context matching follows Codex's
``seek_sequence`` minus its both-sides-trim pass: exact, then trailing
whitespace ignored, then typographic punctuation normalised to ASCII.
Indentation must match — a hunk that only matches once both sides are trimmed
would write the patch's own indentation into the file.
"""
import json
import re
from typing import List, Literal, Optional
from dataclasses import dataclass


ApplyDiffMode = Literal["default", "create"]


@dataclass
class Chunk:
    """Represents a chunk of changes in a diff."""
    orig_index: int
    del_lines: List[str]
    ins_lines: List[str]


@dataclass
class ParsedUpdateDiff:
    """Result of parsing an update diff."""
    chunks: List[Chunk]
    fuzz: int


@dataclass
class ReadSectionResult:
    """Result of reading a section from a diff."""
    next_context: List[str]
    section_chunks: List[Chunk]
    end_index: int
    eof: bool


@dataclass
class ParserState:
    """State of the diff parser."""
    lines: List[str]
    index: int = 0
    fuzz: int = 0


@dataclass
class ContextMatch:
    """Result of finding context in source."""
    new_index: int
    fuzz: int


class PatchContextError(ValueError):
    """Update hunks whose expected lines are not in the file.

    The message echoes the hunk's own lines — text the model wrote into the
    patch — and never the file's, so it cannot hand back a line the model has
    not read.
    """


class PatchNoChangeError(ValueError):
    """An update hunk matched the file but would write the same bytes back."""


PatchAction = Literal["add", "update", "delete"]


@dataclass(frozen=True)
class FilePatch:
    """One file operation parsed from an apply_patch envelope."""

    action: PatchAction
    path: str
    diff: str = ""
    move_path: Optional[str] = None


# V4A diff markers
BEGIN_PATCH = "*** Begin Patch"
END_PATCH = "*** End Patch"
END_FILE = "*** End of File"
SECTION_TERMINATORS = [
    END_PATCH,
    "*** Update File:",
    "*** Delete File:",
    "*** Add File:",
]
END_SECTION_MARKERS = [*SECTION_TERMINATORS, END_FILE]


_FILE_MARKER_RE = re.compile(
    r"^\*\*\*\s*(Add|Update|Delete)\s+File:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_MOVE_TO_RE = re.compile(r"^\*\*\*\s*Move\s+to:\s*(.*?)\s*$", re.IGNORECASE)
_BEGIN_RE = re.compile(r"^\*\*\*\s*Begin Patch\s*$", re.IGNORECASE)
_END_RE = re.compile(r"^\*\*\*\s*End Patch\s*$", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^```(?:patch|diff|apply_patch)?\s*$", re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"^```\s*$")
_HEREDOC_OPEN_RE = re.compile(r"^<<(['\"]?)(\w+)\1\s*$")
_UNIFIED_HUNK_HEADER_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@(?:\s.*)?$")


def _unwrap_json_patch(text: str) -> str:
    """Peel ``{"patch": "..."}`` / ``{"command":["apply_patch","..."]}`` wrappers."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return text
    try:
        data = json.loads(stripped)
    except ValueError:
        return text
    if not isinstance(data, dict):
        return text
    inner = data.get("patch")
    if isinstance(inner, str) and inner.strip():
        return inner
    command = data.get("command")
    if (
        isinstance(command, list)
        and len(command) >= 2
        and "apply_patch" in str(command[0])
        and isinstance(command[1], str)
    ):
        return command[1]
    return text


def _strip_markdown_fence(text: str) -> str:
    lines = text.strip("\n").split("\n")
    start = 0
    end = len(lines) - 1
    while start <= end and not lines[start].strip():
        start += 1
    while end >= start and not lines[end].strip():
        end -= 1
    if start >= end:
        return text
    if _FENCE_OPEN_RE.fullmatch(lines[start].strip()) and _FENCE_CLOSE_RE.fullmatch(
        lines[end].strip()
    ):
        return "\n".join(lines[start + 1:end])
    return text


def _strip_heredoc(text: str) -> str:
    """Codex lenient mode: ``<<EOF`` / ``<<'EOF'`` … ``EOF`` around the patch."""
    lines = text.strip("\n").split("\n")
    if len(lines) < 4:
        return text
    opener = _HEREDOC_OPEN_RE.fullmatch(lines[0].strip())
    if opener is None:
        return text
    token = opener.group(2)
    if lines[-1].strip() != token:
        return text
    return "\n".join(lines[1:-1])


def _file_marker(line: str) -> Optional[re.Match]:
    return _FILE_MARKER_RE.fullmatch(line.rstrip())


def _move_marker(line: str) -> Optional[re.Match]:
    return _MOVE_TO_RE.fullmatch(line.rstrip())


def _extract_envelope_lines(text: str) -> List[str]:
    """Return canonical ``Begin … End`` lines, or raise a model-facing error."""
    raw = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    raw = _unwrap_json_patch(raw)
    raw = _strip_markdown_fence(raw)
    raw = _strip_heredoc(raw)
    lines = raw.strip("\n").split("\n") if raw.strip() else []

    begin_idx = next((i for i, line in enumerate(lines) if _BEGIN_RE.fullmatch(line.strip())), None)
    end_idx = None
    if begin_idx is not None:
        for i in range(len(lines) - 1, begin_idx, -1):
            if _END_RE.fullmatch(lines[i].strip()):
                end_idx = i
                break
        inner = lines[begin_idx + 1:end_idx] if end_idx is not None else lines[begin_idx + 1:]
    else:
        file_idx = next((i for i, line in enumerate(lines) if _file_marker(line)), None)
        if file_idx is None:
            first = lines[0] if lines else ""
            raise ValueError(
                "Patch must contain '*** Begin Patch' / '*** End Patch', "
                "or start with '*** Update/Add/Delete File:'. "
                f"Got first line: {first!r}."
            )
        inner = lines[file_idx:]
        if inner and _END_RE.fullmatch(inner[-1].strip()):
            inner = inner[:-1]

    while inner and _file_marker(inner[0]) is None:
        inner = inner[1:]

    if not inner or _file_marker(inner[0]) is None:
        raise ValueError(
            "Patch contains no '*** Update/Add/Delete File:' operation."
        )
    return [BEGIN_PATCH, *inner, END_PATCH]


def parse_patch_envelope(patch: str) -> List[FilePatch]:
    """Parse a multi-file ``*** Begin Patch`` envelope.

    Envelope wrapping is lenient (fence / heredoc / preamble / omitted
    Begin-End around a File header). Per-file update bodies are validated
    later against current file content by ``apply_diff`` before any
    filesystem mutation occurs.
    """
    lines = _extract_envelope_lines(patch)

    operations: List[FilePatch] = []
    seen_paths = set()
    update_index_by_path: dict[str, int] = {}
    index = 1
    while index < len(lines) - 1:
        while index < len(lines) - 1 and not lines[index].strip():
            index += 1
        if index >= len(lines) - 1:
            break
        marker = _file_marker(lines[index])
        if marker is None:
            raise ValueError(f"Invalid patch line {index + 1}: {lines[index]!r}")

        action = marker.group(1).lower()
        path = marker.group(2).strip()
        if not path:
            raise ValueError(f"Missing file path on patch line {index + 1}.")

        index += 1
        move_path = None
        move_marker = _move_marker(lines[index]) if index < len(lines) - 1 else None
        if move_marker is not None:
            if action != "update":
                raise ValueError(f"Move to is only valid under Update File, not {path!r}.")
            move_path = move_marker.group(1).strip()
            if not move_path:
                raise ValueError(f"Missing file path on patch line {index + 1}.")
            if move_path in seen_paths:
                raise ValueError(f"Duplicate file operation for {move_path!r}.")
            index += 1

        body_start = index
        while index < len(lines) - 1 and _file_marker(lines[index]) is None:
            if _BEGIN_RE.fullmatch(lines[index].rstrip()):
                raise ValueError(f"Unexpected nested patch marker on line {index + 1}.")
            if _move_marker(lines[index]) is not None:
                raise ValueError(
                    f"Move to on patch line {index + 1} must come right after "
                    "its Update File header."
                )
            index += 1
        body = "\n".join(lines[body_start:index])

        if action == "delete":
            if body:
                raise ValueError(f"Delete File {path!r} must not contain a diff body.")
        elif not body and not move_path:
            raise ValueError(f"{action.title()} File {path!r} requires a diff body.")

        if path in seen_paths:
            existing_idx = update_index_by_path.get(path)
            if (
                action == "update"
                and existing_idx is not None
                and operations[existing_idx].move_path is None
                and move_path is None
            ):
                existing = operations[existing_idx]
                first_non_empty = next((ln for ln in body.split("\n") if ln.strip()), "")
                sep = "\n" if first_non_empty.startswith("@@") else "\n@@\n"
                merged_diff = f"{existing.diff}{sep}{body}" if existing.diff else body
                operations[existing_idx] = FilePatch(
                    action="update",
                    path=path,
                    diff=merged_diff,
                    move_path=None,
                )
                continue
            raise ValueError(f"Duplicate file operation for {path!r}.")

        seen_paths.add(path)
        if move_path is not None:
            seen_paths.add(move_path)
        if action == "update":
            update_index_by_path[path] = len(operations)
        operations.append(FilePatch(action=action, path=path, diff=body, move_path=move_path))

    if not operations:
        raise ValueError("Patch contains no file operations.")
    return operations


def apply_diff(input_text: str, diff: str, mode: ApplyDiffMode = "default") -> str:
    """Apply a V4A diff to the provided text.

    This parser understands both the create-file syntax (only "+" prefixed
    lines) and the default update syntax that includes context hunks.

    Args:
        input_text: The original text content.
        diff: The diff to apply in V4A format.
        mode: "create" for new files, "default" for updates.

    Returns:
        The patched text content.
    """
    diff_lines = _normalize_diff_lines(diff)
    if mode == "create":
        return _parse_create_diff(diff_lines)

    # Preserve line endings for pure-CRLF files so inserted lines do not turn
    # them into mixed CRLF/LF. Mixed-ending files keep per-line \r untouched.
    use_crlf = "\r\n" in input_text and "\n" not in input_text.replace("\r\n", "")
    normalized_input = input_text.replace("\r\n", "\n") if use_crlf else input_text
    parsed = _parse_update_diff(diff_lines, normalized_input)
    result = _apply_chunks(normalized_input, parsed.chunks)
    return result.replace("\n", "\r\n") if use_crlf else result


def _normalize_diff_lines(diff: str) -> List[str]:
    """Normalize diff lines by removing carriage returns."""
    lines = [line.rstrip("\r") for line in re.split(r"\r?\n", diff)]
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _is_done(state: ParserState, prefixes: List[str]) -> bool:
    """Check if parser is done processing."""
    if state.index >= len(state.lines):
        return True
    if any(state.lines[state.index].startswith(prefix) for prefix in prefixes):
        return True
    return False


def _read_str(state: ParserState, prefix: str) -> str:
    """Read a string with the given prefix from current position."""
    if state.index >= len(state.lines):
        return ""
    current = state.lines[state.index]
    if current.startswith(prefix):
        state.index += 1
        return current[len(prefix):]
    return ""


def _parse_create_diff(lines: List[str]) -> str:
    """Parse a create-file diff (all lines start with +)."""
    parser = ParserState(lines=[*lines, END_PATCH])
    output: List[str] = []

    while not _is_done(parser, SECTION_TERMINATORS):
        if parser.index >= len(parser.lines):
            break
        line = parser.lines[parser.index]
        parser.index += 1
        # Models occasionally emit a leading hunk header (e.g. "@@" or
        # "@@ -0,0 +1,5 @@") right after "*** Add File:"; ignore it before
        # content lines begin.
        if not output and (line == "@@" or _UNIFIED_HUNK_HEADER_RE.fullmatch(line)):
            continue
        if not line.startswith("+"):
            raise ValueError(f"Invalid Add File Line: {line}")
        output.append(line[1:])

    return ("\n".join(output) + "\n") if output else ""


def _recover_unprefixed_keep_lines(
    diff_lines: List[str],
    input_lines: List[str],
) -> List[str]:
    """Treat an unprefixed line as keep when it uniquely matches the file.

    Exact file line → keep as written. Else one distinct line that matches
    after rstrip → keep using the file's bytes. Ambiguous or not in the
    file stays unprefixed so ``_read_section`` still raises Malformed.
    """
    exact = set(input_lines)
    rstrip_originals: dict[str, List[str]] = {}
    for line in input_lines:
        key = line.rstrip()
        seen = rstrip_originals.setdefault(key, [])
        if line not in seen:
            seen.append(line)

    recovered: List[str] = []
    for raw in diff_lines:
        if (
            not raw
            or raw.startswith(("+", "-", " ", "@@"))
            or raw.startswith("***")
        ):
            recovered.append(raw)
            continue
        if raw in exact:
            recovered.append(" " + raw)
            continue
        originals = rstrip_originals.get(raw.rstrip(), [])
        if len(originals) == 1:
            recovered.append(" " + originals[0])
            continue
        recovered.append(raw)
    return recovered


def _parse_update_diff(lines: List[str], input_text: str) -> ParsedUpdateDiff:
    """Parse an update diff with context hunks."""
    input_lines = input_text.split("\n")
    lines = _recover_unprefixed_keep_lines(lines, input_lines)
    parser = ParserState(lines=[*lines, END_PATCH])
    chunks: List[Chunk] = []
    failures: List[str] = []
    cursor = 0
    hunk_number = 0

    while not _is_done(parser, END_SECTION_MARKERS):
        hunk_number += 1
        anchor = _read_str(parser, "@@ ")
        has_bare_anchor = (
            anchor == "" and parser.index < len(parser.lines) and parser.lines[parser.index] == "@@"
        )
        if has_bare_anchor:
            parser.index += 1

        if not (anchor or has_bare_anchor or cursor == 0):
            current_line = parser.lines[parser.index] if parser.index < len(parser.lines) else ""
            raise ValueError(
                "Malformed patch: each hunk after the first must start with @@; "
                f"got {current_line!r}"
            )

        if anchor.strip():
            cursor = _advance_cursor_to_anchor(anchor, input_lines, cursor)

        section = _read_section(parser.lines, parser.index)
        find_result = _find_context(input_lines, section.next_context, cursor, section.eof)
        if find_result.new_index == -1 and not section.eof:
            # Hunks out of file order: the block is not after the previous
            # hunk, but the file has it verbatim exactly once, so where it goes
            # is not in doubt. Exact match only; ambiguity still fails.
            find_result = _find_unique_context(input_lines, section.next_context)
        parser.index = section.end_index
        if find_result.new_index == -1:
            failures.append(
                f"Hunk {hunk_number}: expected lines not found in the file:\n"
                + "\n".join(section.next_context)
            )
            continue

        cursor = max(cursor, find_result.new_index + len(section.next_context))
        parser.fuzz += find_result.fuzz

        for ch in section.section_chunks:
            chunks.append(
                Chunk(
                    orig_index=ch.orig_index + find_result.new_index,
                    del_lines=list(ch.del_lines),
                    ins_lines=list(ch.ins_lines),
                )
            )

    if failures:
        raise PatchContextError("\n\n".join(failures))
    chunks.sort(key=lambda chunk: chunk.orig_index)
    return ParsedUpdateDiff(chunks=chunks, fuzz=parser.fuzz)


def _advance_cursor_to_anchor(
    anchor: str,
    input_lines: List[str],
    cursor: int,
) -> int:
    """Advance the cursor past the first match of the ``@@`` anchor line.

    An anchor that already occurred above the cursor is left alone: the hunk
    body decides where the change goes.
    """
    first = _find_context_core(input_lines, [anchor], 0).new_index
    if first != -1 and first < cursor:
        return cursor
    found = _find_context_core(input_lines, [anchor], cursor).new_index
    return found + 1 if found != -1 else cursor


def _read_section(lines: List[str], start_index: int) -> ReadSectionResult:
    """Read a section of the diff."""
    context: List[str] = []
    del_lines: List[str] = []
    ins_lines: List[str] = []
    section_chunks: List[Chunk] = []
    mode: Literal["keep", "add", "delete"] = "keep"
    index = start_index
    orig_index = index

    while index < len(lines):
        raw = lines[index]
        if (
            raw.startswith("@@")
            or raw.startswith(END_PATCH)
            or raw.startswith("*** Update File:")
            or raw.startswith("*** Delete File:")
            or raw.startswith("*** Add File:")
            or raw.startswith(END_FILE)
        ):
            break
        if raw == "***":
            break
        if raw.startswith("***"):
            raise ValueError(f"Invalid Line: {raw}")

        index += 1
        last_mode = mode
        line = raw if raw else " "
        prefix = line[0]
        if prefix == "+":
            mode = "add"
        elif prefix == "-":
            mode = "delete"
        elif prefix == " ":
            mode = "keep"
        else:
            raise ValueError(
                "Malformed patch: each line after @@ must start with "
                f"' ' (keep), '-' (delete), or '+' (add); got {line!r}. "
                "Keep lines need a leading space."
            )

        line_content = line[1:]
        switching_to_context = mode == "keep" and last_mode != mode
        if switching_to_context and (del_lines or ins_lines):
            section_chunks.append(
                Chunk(
                    orig_index=len(context) - len(del_lines),
                    del_lines=list(del_lines),
                    ins_lines=list(ins_lines),
                )
            )
            del_lines = []
            ins_lines = []

        if mode == "delete":
            del_lines.append(line_content)
            context.append(line_content)
        elif mode == "add":
            ins_lines.append(line_content)
        else:
            context.append(line_content)

    if del_lines or ins_lines:
        section_chunks.append(
            Chunk(
                orig_index=len(context) - len(del_lines),
                del_lines=list(del_lines),
                ins_lines=list(ins_lines),
            )
        )

    if index < len(lines) and lines[index] == END_FILE:
        return ReadSectionResult(context, section_chunks, index + 1, True)

    if index == orig_index:
        next_line = lines[index] if index < len(lines) else ""
        raise ValueError(f"Nothing in this section - index={index} {next_line}")

    return ReadSectionResult(context, section_chunks, index, False)


def _find_context(lines: List[str], context: List[str], start: int, eof: bool) -> ContextMatch:
    """Find context lines in the source."""
    if eof:
        # input_text.split("\n") leaves a trailing "" sentinel when the file
        # ends with \n. Aim before that sentinel unless the hunk itself ends
        # with a blank line, and never jump backward before ``start``.
        has_trailing_sentinel = len(lines) > 0 and lines[-1] == ""
        if not context:
            eof_pos = len(lines) - 1 if has_trailing_sentinel else len(lines)
            return ContextMatch(new_index=max(start, eof_pos), fuzz=0)
        eof_end = (
            len(lines) - 1
            if has_trailing_sentinel and context[-1] != ""
            else len(lines)
        )
        end_start = max(start, eof_end - len(context))
        end_match = _find_context_core(lines, context, end_start)
        if end_match.new_index != -1:
            return end_match
        fallback = _find_context_core(lines, context, start)
        return ContextMatch(new_index=fallback.new_index, fuzz=fallback.fuzz + 10000)
    return _find_context_core(lines, context, start)


def _find_unique_context(lines: List[str], context: List[str]) -> ContextMatch:
    """The block's position if it occurs exactly once in ``lines``."""
    first = _find_context_core(lines, context, 0)
    if first.new_index == -1:
        return first
    if _find_context_core(lines, context, first.new_index + 1).new_index != -1:
        return ContextMatch(new_index=-1, fuzz=0)
    return first


_PUNCTUATION_TO_ASCII = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2015": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u00a0": " ", "\u2002": " ", "\u2003": " ", "\u2004": " ", "\u2005": " ",
    "\u2006": " ", "\u2007": " ", "\u2008": " ", "\u2009": " ", "\u200a": " ",
    "\u202f": " ", "\u205f": " ", "\u3000": " ",
}


def _normalise_punctuation(line: str) -> str:
    """Map typographic dashes, quotes and spaces to ASCII, indentation kept."""
    return "".join(_PUNCTUATION_TO_ASCII.get(char, char) for char in line.rstrip())


_MATCH_PASSES = (
    lambda line: line,
    lambda line: line.rstrip(),
    _normalise_punctuation,
)


def _find_context_core(lines: List[str], context: List[str], start: int) -> ContextMatch:
    """Find a context block at or after ``start``, Codex-style.

    Each pass runs over the whole remaining range before the next, more
    permissive one is tried: exact, then trailing whitespace ignored, then
    typographic punctuation normalised. The first match wins; a file that
    does not contain the block at all still fails.
    """
    if not context:
        return ContextMatch(new_index=start, fuzz=0)

    n = len(context)
    if n > len(lines):
        return ContextMatch(new_index=-1, fuzz=0)
    for fuzz, normalise in enumerate(_MATCH_PASSES):
        pattern = [normalise(line) for line in context]
        for i in range(start, len(lines) - n + 1):
            if all(normalise(lines[i + j]) == pattern[j] for j in range(n)):
                return ContextMatch(new_index=i, fuzz=fuzz)
    return ContextMatch(new_index=-1, fuzz=0)


def _apply_chunks(input_text: str, chunks: List[Chunk]) -> str:
    """Apply parsed chunks to the input text."""
    orig_lines = input_text.split("\n")
    dest_lines: List[str] = []
    cursor = 0

    for chunk in chunks:
        if chunk.orig_index > len(orig_lines):
            raise ValueError(
                f"applyDiff: chunk.origIndex {chunk.orig_index} > input length {len(orig_lines)}"
            )
        if cursor > chunk.orig_index:
            raise ValueError(
                f"applyDiff: overlapping chunk at {chunk.orig_index} (cursor {cursor})"
            )

        dest_lines.extend(orig_lines[cursor:chunk.orig_index])
        cursor = chunk.orig_index

        if chunk.ins_lines:
            dest_lines.extend(chunk.ins_lines)

        cursor += len(chunk.del_lines)

    dest_lines.extend(orig_lines[cursor:])
    return "\n".join(dest_lines)
