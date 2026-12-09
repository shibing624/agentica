# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
Pure/stateless experience compiler.

Transforms raw captured data (tool errors, user messages, success patterns)
into compiled experience cards. No I/O, no state — takes inputs, returns outputs.
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from agentica.utils.log import logger


# arch_v5 §8: title is the dedup key for `CompiledExperienceStore.write`.
# Letting the LLM freely name the title means semantically-equivalent rules
# end up as different files, so `repeat_count` never crosses the skill-spawn
# threshold. We derive the title deterministically from `rule` instead.
_RULE_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "be", "being", "been", "to", "of", "in",
    "on", "at", "for", "by", "with", "from", "as", "or", "and", "but", "not",
    "no", "always", "never", "should", "must", "when", "if", "then", "else",
    "this", "that", "you", "your", "please", "do", "does", "did", "make",
    "sure", "try", "use", "using", "used", "via",
    # Process / sequence noise that LLMs love to sprinkle in but that
    # carries no rule identity. Dropping these lets paraphrases like
    # "Step 1: check X before Y" and "always check X before Y" collapse
    # to the same dedup key.
    "step", "steps", "first", "second", "third", "fourth", "fifth",
    "follow", "follows", "following", "followed",
    "every", "any", "each", "all", "next", "once", "now", "again",
    "ensure", "ensures", "ensuring",
    "attempt", "attempts", "attempting", "attempted",
    "perform", "performs", "performing", "performed",
    "call", "calls", "calling", "called",
    "appear", "appears", "appearing", "appeared",
    "proceed", "proceeds", "proceeding", "proceeded",
    "remember", "remembers", "remembering", "remembered",
})

# Dedup-key budget. Only the first N stems form the filename — keep this
# small so different LLM rewordings of the same rule still collide.
# 4 stems is the sweet spot in practice: long enough to avoid false
# merges across distinct procedural rules, short enough that the
# common verb-object kernel survives noisy paraphrasing.
_TITLE_TOKEN_CAP = 4

# Chinese part of a correction key. Fillers are removed longest first;
# negations are folded to 不 before "要" is dropped, so 不要 survives as 不.
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_NEGATIONS = ("不要", "不许", "不能", "不准", "禁止", "不得", "别", "勿")
_CJK_FILLERS = (
    "一定要", "以后", "今后", "下次", "每次", "记住", "务必", "一定", "总是",
    "永远", "始终", "必须", "应该", "需要", "请", "都", "要", "的", "了",
)
_CJK_TITLE_CHARS = 12

# Cap on captured error text. Tool errors carry whole tracebacks and stderr
# dumps; the card they compile into is re-read into the system prompt on every
# later request, so an uncapped one is paid for indefinitely. Applied once, by
# the capture hook — this is not idempotent (the marker itself adds length),
# so downstream compilers must treat the text as already bounded.
_ERROR_LEN = 600
_MAX_CORRECTION_RULE_CHARS = 120
_MAX_CORRECTION_META_CHARS = 150
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# Reject ASCII controls (\n, \r, \t, NUL, DEL), C1 controls (\x80-\x9f), and Unicode line/para separators.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def truncate_error_text(error_msg: str) -> str:
    """Keep the head and tail of an over-long error message.

    Both ends carry signal and neither survives alone: the head has the
    exception class and the failing call, the tail has the assertion or errno
    that actually stopped the run. Mirrors the head+tail split that
    ``compression.tool_result_storage`` applies to oversized tool output.
    """
    if len(error_msg) <= _ERROR_LEN:
        return error_msg
    head = _ERROR_LEN * 2 // 5
    tail = _ERROR_LEN - head
    omitted = len(error_msg) - head - tail
    return (
        f"{error_msg[:head].rstrip()}\n"
        f"... [{omitted} chars omitted] ...\n"
        f"{error_msg[-tail:].lstrip()}"
    )


def _summarize_error_for_title(error_msg: str) -> str:
    """Derive a short, readable identifier for a tool_error title.

    Examples:
        "Skill 'paper-analysis' not found. Available skills: ..." -> "skill_not_found"
        "FileNotFoundError: [Errno 2] No such file: '/foo'"       -> "FileNotFoundError"
        "HTTP 500 Internal Server Error"                          -> "http_500"
        ""                                                        -> "unknown"

    Strategy: prefer the exception class (token before ':' if it looks like an
    error class), else strip quoted args and pick the first 3 meaningful words.
    Always returns a snake_case token <= 30 chars, word-boundary-safe.
    """
    if not error_msg:
        return "unknown"
    head = error_msg.split("\n", 1)[0].strip()
    # If it looks like "ExceptionName: details", keep just the class name.
    if ":" in head:
        prefix, _, _ = head.partition(":")
        prefix = prefix.strip()
        if prefix and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*Error", prefix):
            return prefix[:30]
    # Strip quoted user-supplied args ("'paper-analysis'", '"foo.txt"') which
    # would otherwise turn every distinct arg into a new dedup bucket.
    stripped = re.sub(r"['\"][^'\"]{1,80}['\"]", "", head)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9]*", stripped)
    # Keep error-meaningful stopwords like "not"/"no"/"never" — negation is
    # part of the error identity ("skill not found" != "skill found").
    _ERROR_TITLE_DROP = _RULE_STOPWORDS - {"not", "no", "never", "none"}
    keep = [t.lower() for t in tokens if t.lower() not in _ERROR_TITLE_DROP][:3]
    if not keep:
        return "unknown"
    return "_".join(keep)[:30]


def _stem(token: str) -> str:
    """Cheap suffix stripping so 'read' / 'reading' / 'reads' collide.

    Not a real stemmer — just trims the most common English inflections
    that flip an LLM's rewording into a different filename. Conservative:
    only strips when the surviving root is still >= 3 chars.
    """
    for suf in ("ings", "ing", "ies", "ied", "ed", "es", "s"):
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            base = token[: -len(suf)]
            if suf == "ies":
                base += "y"
            return base
    return token


def _cjk_key(rule: str) -> str:
    """Normalized Chinese part of a rule key, ``""`` when the rule has none.

    Negation is kept and folded to ``不`` ("不要用 pip" / "别用 pip" / "禁止用
    pip" all read ``不用``), so a rule and its reversal get different keys and
    are compared by the conflict check instead of one silently overwriting
    the other. Fillers that do not change what the rule says (以后, 务必,
    请, 一定要, 的, ...) are dropped so rewordings still collide.
    """
    text = "".join(_CJK_RUN_RE.findall(rule))
    for neg in _CJK_NEGATIONS:
        text = text.replace(neg, "不")
    for filler in _CJK_FILLERS:
        text = text.replace(filler, "")
    return text[:_CJK_TITLE_CHARS]


def _rule_to_title(rule: str) -> str:
    """Deterministic snake_case title derived from rule text.

    Stable across LLM rewordings: ``"Always check directory exists before
    reading"`` and ``"Check that the directory exists before you read"`` both
    collapse onto a token set close enough that the resulting filenames will
    bump each other's ``repeat_count``.

    A rule with Chinese text gets the English stems (if any) followed by the
    normalized Chinese (see ``_cjk_key``); a pure-English rule's title is
    unchanged by that, so existing cards keep their file names.

    Returns empty string when nothing meaningful survives stop-word filtering;
    callers should treat that as "give up on this rule".
    """
    cjk = _cjk_key(rule)
    if cjk:
        # Inside Chinese text an English word is almost always a name (uv,
        # go, pip, npm), so two-letter ones count here.
        return "_".join(_english_stems(rule, min_len=2)[:_TITLE_TOKEN_CAP] + [cjk])
    return "_".join(_english_stems(rule)[:_TITLE_TOKEN_CAP])


def _english_stems(rule: str, min_len: int = 3) -> list:
    """Distinct content stems of the rule's English words, in order."""
    tokens = re.findall(r"[a-z]+", rule.lower())
    seen: set = set()
    keep: list = []
    for raw in tokens:
        if raw in _RULE_STOPWORDS or len(raw) < min_len:
            continue
        stem = _stem(raw)
        if stem in _RULE_STOPWORDS or len(stem) < min_len:
            continue
        if stem in seen:
            continue
        seen.add(stem)
        keep.append(stem)
    return keep


def rule_terms(rule: str) -> set:
    """Content terms of a rule: the stems ``_rule_to_title`` keeps (uncapped)
    plus CJK character bigrams. Two rules sharing none are not compared for
    contradiction."""
    terms: set = set(_english_stems(rule, min_len=2 if _CJK_RUN_RE.search(rule) else 3))
    for run in _CJK_RUN_RE.findall(rule):
        terms.update(run[i:i + 2] for i in range(len(run) - 1))
    return terms


@dataclass(frozen=True)
class CompiledCard:
    """An experience card compiled from raw events.

    Attributes:
        title: Unique identifier for the experience (snake_case)
        content: Full experience text (what happened + lesson)
        experience_type: One of "tool_error", "correction", "success_pattern"
        tool_name: Tool that triggered this experience (empty if N/A)
        source_task: User-facing task that triggered this experience (empty
            if unknown). Carried through events.jsonl into the card's
            ``source_tasks`` frontmatter list and into the spawn prompt so
            generated skills can be grounded in the actual originating task.
        correction_key: Stable association key for ``correction``-type cards
            (empty for tool_error / success_pattern). Used to wire
            ``correction_classification`` events to the correct candidate
            in spawn-prompt evidence selection. Generated by
            ``ExperienceCompiler.correction_key_from_rule(rule)`` and
            persisted to frontmatter so it survives file round-trips.
        session_id: Originating session ID (empty if unknown). Persisted into
            the card's ``sessions`` frontmatter list so cross-session skill
            promotion gates can require evidence from multiple distinct
            sessions.
    """
    title: str
    content: str
    experience_type: str
    tool_name: str = ""
    source_task: str = ""
    correction_key: str = ""
    session_id: str = ""


class ExperienceCompiler:
    """Pure compiler: raw data -> compiled cards.

    No I/O, no mutable state, no model calls. All methods are static or
    class methods that take inputs and return outputs.

    Usage::

        cards = ExperienceCompiler.compile_tool_errors(errors)
        card = ExperienceCompiler.compile_success_pattern(successes)
        card = ExperienceCompiler.compile_correction(classification)
        key  = ExperienceCompiler.correction_key_from_rule(rule)
    """

    @staticmethod
    def correction_key_from_rule(rule: str) -> str:
        """Canonical, deterministic association key for a correction rule.

        Produced by the same normalization pipeline as the title (lower +
        word-tokens + stop-word filter + light suffix stemming + cap to
        ``_TITLE_TOKEN_CAP`` stems) so two LLM rewordings of the same rule
        collapse to the same key. Empty string means "rule was too vague /
        all stop-words" — caller must treat that as no-key.

        Exposed as a public static method so persistence layers
        (``CompiledExperienceStore``) and event writers (``hooks.py``) share
        one canonical implementation; never recompute this key by hand.
        """
        return _rule_to_title(rule)

    @staticmethod
    def compile_tool_errors(errors: List[Dict]) -> List[CompiledCard]:
        """Compile tool error dicts into experience cards.

        Each error produces one card. Dedup key is tool + error_type prefix,
        so different error types from the same tool remain separate.

        Args:
            errors: List of dicts with keys: tool, args, error, elapsed.

        Returns:
            List of CompiledCard, one per unique error.
        """
        cards = []
        for err in errors:
            tool = err.get("tool", "unknown")
            error_msg = err.get("error", "")
            error_type = _summarize_error_for_title(error_msg)
            title = f"{tool}_{error_type}"
            args_summary = str(err.get("args", {}))[:200]
            elapsed = err.get("elapsed", 0.0)

            content = (
                f"Tool `{tool}` failed.\n"
                f"Args: {args_summary}\n"
                f"Error: {error_msg}\n"
                f"Elapsed: {elapsed:.2f}s"
            )
            cards.append(CompiledCard(
                title=title,
                content=content,
                experience_type="tool_error",
                tool_name=tool,
                source_task=str(err.get("original_task", "") or "")[:500],
                session_id=str(err.get("session_id", "") or ""),
            ))
        return cards

    # Minimum number of DISTINCT tools required for a success pattern to be
    # worth remembering. Single-tool runs (e.g. 76× read_file) and 2-tool
    # combos provide no cross-tool insight and just inflate the prompt with
    # "this worked once" trivia.
    _SUCCESS_MIN_DISTINCT_TOOLS = 3

    @staticmethod
    def compile_success_pattern(successes: List[Dict]) -> Optional[CompiledCard]:
        """Compile a cross-tool success pattern.

        Only retained when the run actually demonstrates a non-trivial
        combination — at least ``_SUCCESS_MIN_DISTINCT_TOOLS`` distinct tools
        used together. Single-tool or 2-tool sequences are dropped because
        they teach the LLM nothing it doesn't already know from tool docs.

        Args:
            successes: List of dicts with keys: tool, elapsed.

        Returns:
            CompiledCard for cross-tool combos only; None for everything else.
        """
        if len(successes) < 3:
            return None

        tool_names = [s.get("tool", "unknown") for s in successes]
        distinct_tools = sorted(set(tool_names))
        if len(distinct_tools) < ExperienceCompiler._SUCCESS_MIN_DISTINCT_TOOLS:
            return None

        unique_tools = "_".join(distinct_tools)[:40]
        title = f"success_combo_{unique_tools}"

        # Order matters for cross-tool patterns: surface the dedupped order
        # the run actually used, not the raw repeat-heavy log.
        ordered_distinct: List[str] = []
        for tool in tool_names:
            if tool not in ordered_distinct:
                ordered_distinct.append(tool)

        content = (
            f"Successful tool combination ({len(successes)} calls across "
            f"{len(distinct_tools)} tools):\n"
            + "\n".join(f"- {t}" for t in ordered_distinct)
        )
        # All entries in `successes` come from the same run, so any of them
        # carries the same original_task. Take the first non-empty.
        source_task = ""
        session_id = ""
        for s in successes:
            if not source_task:
                t = str(s.get("original_task", "") or "")[:500]
                if t:
                    source_task = t
            if not session_id:
                sid = str(s.get("session_id", "") or "")
                if sid:
                    session_id = sid
            if source_task and session_id:
                break
        return CompiledCard(
            title=title,
            content=content,
            experience_type="success_pattern",
            source_task=source_task,
            session_id=session_id,
        )

    @staticmethod
    def is_valid_correction_rule(rule: object) -> bool:
        """True iff ``rule`` is a clean single-line rule <= 120 chars without control bytes."""
        if not isinstance(rule, str):
            return False
        cleaned = rule.strip()
        if not cleaned or len(cleaned) > _MAX_CORRECTION_RULE_CHARS:
            return False
        # _CONTROL_CHAR_RE covers \n (0x0a), \r (0x0d), \t, NUL, DEL, etc.
        if _ANSI_ESCAPE_RE.search(cleaned) or _CONTROL_CHAR_RE.search(cleaned):
            return False
        return True

    @staticmethod
    def _clean_correction_meta(value: object) -> str:
        """Normalize ``why`` / ``how_to_apply`` to a compact, control-free single line."""
        if not isinstance(value, str):
            return ""
        text = _ANSI_ESCAPE_RE.sub("", value)
        text = _CONTROL_CHAR_RE.sub(" ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:_MAX_CORRECTION_META_CHARS]

    @staticmethod
    def compile_correction(classification: Dict) -> Optional[CompiledCard]:
        """Compile a user correction from LLM classification output.

        Args:
            classification: Dict from LLM with keys: is_correction, confidence,
                title, rule, why, how_to_apply, category, scope, persist_target.

        Returns:
            CompiledCard if correction should be persisted as experience,
            None if not a correction or persist_target != "experience".
        """
        if not classification.get("is_correction", False):
            return None
        if not classification.get("should_persist", False):
            return None
        if classification.get("persist_target", "none") != "experience":
            return None
        scope = str(classification.get("scope", "cross_session") or "cross_session").strip()
        if scope != "cross_session":
            logger.debug(f"Skipping non-cross_session correction (scope={scope!r})")
            return None

        raw_rule = classification.get("rule")
        if not ExperienceCompiler.is_valid_correction_rule(raw_rule):
            # Reject empty, multi-line, >120-char, or control-char/ANSI-polluted rules
            # before they ever reach EXPERIENCE.md or the prompt.
            logger.debug("Skipping structurally invalid correction rule")
            return None
        rule = raw_rule.strip()
        correction_key = ExperienceCompiler.correction_key_from_rule(rule)
        if not correction_key:
            # Rule was all stop-words — refuse rather than bucket every
            # vague utterance under "user_correction".
            logger.debug(f"Skipping correction rule with empty key: {rule!r}")
            return None
        # title and correction_key are the same canonical string. Keeping
        # title aligned avoids file-name vs key drift; the dedicated
        # ``correction_key`` field is what downstream code matches on.
        title = correction_key
        why = ExperienceCompiler._clean_correction_meta(classification.get("why", ""))
        how_to_apply = ExperienceCompiler._clean_correction_meta(classification.get("how_to_apply", ""))
        category = str(classification.get("category", "") or "").strip()
        raw_conf = classification.get("confidence", 0.0)
        try:
            confidence = 0.0 if isinstance(raw_conf, bool) else float(raw_conf or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0

        content = (
            f"Rule: {rule}\n"
            f"Why: {why}\n"
            f"How to apply: {how_to_apply}\n"
            f"Category: {category}\n"
            f"Confidence: {confidence:.2f}\n"
            f"Scope: {scope}"
        )
        return CompiledCard(
            title=title,
            content=content,
            experience_type="correction",
            source_task=str(classification.get("original_task", "") or "")[:500],
            correction_key=correction_key,
            session_id=str(classification.get("session_id", "") or ""),
        )

    @staticmethod
    def build_raw_events(
        errors: List[Dict],
        user_msg: Optional[str],
        previous_assistant: Optional[str],
        successes: List[Dict],
        capture_corrections: bool = True,
    ) -> List[Dict]:
        """Build raw event dicts from captured data.

        Pure function: does not write anything, just constructs the event list.

        Args:
            errors: Tool error dicts.
            user_msg: Current user message (or None).
            previous_assistant: Previous assistant text (or None).
            successes: Successful tool call dicts.
            capture_corrections: Whether to include user message events.

        Returns:
            List of event dicts ready for ExperienceEventStore.append().
        """
        events = []

        for err in errors:
            events.append({
                "event_type": "tool_error",
                "tool": err.get("tool", ""),
                "args": str(err.get("args", {}))[:200],
                "error": err.get("error", ""),
                "elapsed": err.get("elapsed", 0.0),
            })

        if capture_corrections and user_msg:
            events.append({
                "event_type": "user_message",
                "user_message": user_msg[:500],
                "previous_assistant": (previous_assistant or "")[:500],
            })

        if len(successes) >= 3 and not errors:
            distinct = len({s.get("tool", "") for s in successes})
            # Only log success patterns that span multiple distinct tools.
            # Mirrors the gate inside compile_success_pattern so the raw event
            # log doesn't accumulate "read_file x76"-style entries we'd just
            # discard later.
            if distinct >= ExperienceCompiler._SUCCESS_MIN_DISTINCT_TOOLS:
                events.append({
                    "event_type": "success_pattern",
                    "tool_count": len(successes),
                    "tools": [s.get("tool", "") for s in successes],
                })

        return events
