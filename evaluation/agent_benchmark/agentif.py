# -*- coding: utf-8 -*-
"""AgentIF-OneDay evaluation runner for Agentica (DeepAgent).

Handles:
- Dataset loading & filtering (all / with-attachments / local-only / explicit IDs)
- Per-task isolated workspace preparation and attachment staging
- DeepAgent execution with configurable backbone + vision model (analyze_image)
- Artifact file collection into official AgentIF-OneDay ``answers.jsonl`` + ``Attachments/<agent>/``
- Token, cache-hit, wall-clock, tool-call, and USD cost tracking
- Comparison table against published baselines from JIT-Agent (arXiv:2608.25593 Table 3)
  and AgentIF-OneDay (arXiv:2601.20613 Table 1)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluation.code_benchmark.common import (
    ensure_dir,
    resolve_responses_reasoning,
    write_json,
)
from evaluation.code_benchmark.metrics import empty_metrics, usage_from_request_entries

from .download_data import DEFAULT_DATA_DIR, _convert_upstream_filename, load_raw_questions

DEFAULT_VENUS_BASE_URL = "http://v2.open.venus.oa.com/llmproxy/v1"
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_VISION_MODEL = "gemini-3.5-flash"

# Published baselines on AgentIF-OneDay (0-100 normalized rubric score)
# Source: JIT-Agent (arXiv:2608.25593, Table 3 — DeepSeek-V4-Flash controlled harness comparison)
PAPER_TABLE3_DS_V4_FLASH: List[Dict[str, Any]] = [
    {"harness": "Claude Code", "perf": 66.9, "tokens_k": 808.0, "cost_usd": 0.114},
    {"harness": "JIT-Agent", "perf": 63.8, "tokens_k": 476.0, "cost_usd": 0.097},
    {"harness": "Hermes", "perf": 60.3, "tokens_k": 1000.0, "cost_usd": 0.142},
    {"harness": "Codex", "perf": 58.5, "tokens_k": 870.0, "cost_usd": 0.123},
    {"harness": "NanoBot", "perf": 53.1, "tokens_k": 1034.0, "cost_usd": 0.147},
    {"harness": "OpenCode", "perf": 48.1, "tokens_k": 950.0, "cost_usd": 0.135},
]

# Source: AgentIF-OneDay (arXiv:2601.20613, Table 1 — Commercial General Agents)
PAPER_AGENTIF_PRODUCTS: List[Dict[str, Any]] = [
    {"agent": "Manus", "perf": 64.5, "avg_latency_s": 500.0},
    {"agent": "Genspark", "perf": 63.5, "avg_latency_s": 484.1},
    {"agent": "ChatGPT-Agent", "perf": 62.6, "avg_latency_s": 665.1},
    {"agent": "MiniMax-Agent", "perf": 56.2, "avg_latency_s": 1416.2},
]

# Heuristic to identify strictly local tasks (attachments provided, no external URL/search phrasing).
_WEB_TASK_RE = re.compile(
    r"http|search|look up|find online|research the|latest|website|annual report page|官网|搜索",
    re.IGNORECASE,
)

_IGNORED_ARTIFACT_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    ".agentica",
    "tmp",
    "_tmp",
    "temp",
    "scratch",
    "prev",
    "preview",
    "previews",
    "_preview",
    "debug",
    "cache",
    "logs",
}
_IGNORED_ARTIFACT_FILES = {".DS_Store", "Thumbs.db"}
_IGNORED_ARTIFACT_SUFFIXES = {".pyc", ".pyo", ".tmp", ".swp", ".log"}
_SCRATCH_NAME_PREFIXES = ("_", "probe", "shot_", "debug_", "tmp_", "temp_")
_DELIVERABLE_EXTENSIONS = {
    ".html", ".htm", ".pdf", ".xlsx", ".xls", ".docx", ".doc", ".pptx", ".ppt",
    ".csv", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".md", ".zip", ".ipynb",
}
_HELPER_SCRIPT_EXTENSIONS = {".py", ".sh", ".bash", ".js", ".ts", ".json", ".jsonl", ".txt", ".yaml", ".yml"}
MAX_COLLECTED_FILE_BYTES = 50 * 1024 * 1024  # 50 MB safety cap per deliverable file
MAX_UNMENTIONED_TXT_BYTES = 200 * 1024  # Avoid grabbing huge pdftotext dumps unless mentioned
MAX_COLLECTED_FILES = 12


@dataclass
class AgentIFRunConfig:
    model: str = DEFAULT_MODEL
    vision_model: Optional[str] = DEFAULT_VISION_MODEL
    base_url: str = DEFAULT_VENUS_BASE_URL
    api_key: str = ""
    wire_api: str = "chat_completions"
    reasoning_effort: str = "high"
    extra_body: Optional[Dict[str, Any]] = None
    http_timeout: float = 600.0
    task_timeout: float = 900.0
    tool_call_limit: Optional[int] = None
    max_turns: Optional[int] = 65
    compact_token_limit: Optional[int] = 160_000
    include_web_search: bool = True
    include_fetch_url: bool = True
    include_task: bool = True
    include_todos: bool = True
    agent_name: str = "agentica"
    debug: bool = False


@dataclass
class TaskRolloutResult:
    question_id: str
    title: str
    task_tag: str
    domain_tag: str
    has_attachment: bool
    agent_name: str
    response_text: str
    attachment_filenames: List[str] = field(default_factory=list)
    wall_clock_s: float = 0.0
    error: str = ""
    metrics: Dict[str, Any] = field(default_factory=empty_metrics)
    vision_metrics: Dict[str, Any] = field(default_factory=empty_metrics)

    def to_answer_record(self) -> Dict[str, Any]:
        """Official xbench-ai/AgentIF-OneDay answers.jsonl schema."""
        return {
            "question_id": self.question_id,
            "agent_name": self.agent_name,
            "content": {"text": self.response_text},
            "attachment_filenames": self.attachment_filenames,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_local_only_question(question: Dict[str, Any]) -> bool:
    """Return True when the question provides local attachments and needs no web lookup."""
    if not question.get("attachment_filenames"):
        return False
    return _WEB_TASK_RE.search(question.get("description") or "") is None


def stratified_sample_questions(
    questions: Sequence[Dict[str, Any]],
    n: int,
    *,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically draw ``n`` questions stratified by (task_tag, domain_tag, has_attachment).

    Uses largest-remainder quota allocation so every stratum keeps its exact
    dataset proportion and ``n`` is matched exactly (when ``n <= len(questions)``).
    """
    import random
    from collections import defaultdict

    items = list(questions)
    if n <= 0 or n >= len(items):
        return items

    buckets: Dict[Tuple[str, str, bool], List[Dict[str, Any]]] = defaultdict(list)
    for q in items:
        key = (
            str(q.get("task_tag") or "Unknown"),
            str(q.get("domain_tag") or "Unknown"),
            bool(q.get("attachment_filenames")),
        )
        buckets[key].append(q)

    rng = random.Random(seed)
    total = len(items)
    quotas: Dict[Tuple[str, str, bool], int] = {}
    remainders: List[Tuple[float, Tuple[str, str, bool]]] = []

    for key in sorted(buckets):
        rng.shuffle(buckets[key])
        exact = (len(buckets[key]) * n) / float(total)
        base = int(exact)
        quotas[key] = min(base, len(buckets[key]))
        remainders.append((exact - base, key))

    assigned = sum(quotas.values())
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, key in remainders:
        if assigned >= n:
            break
        if quotas[key] < len(buckets[key]):
            quotas[key] += 1
            assigned += 1

    sampled: List[Dict[str, Any]] = []
    for key in sorted(buckets):
        sampled.extend(buckets[key][: quotas[key]])

    # Preserve original dataset order for stable diffs and readable logs.
    original_pos = {q["question_id"]: idx for idx, q in enumerate(items)}
    sampled.sort(key=lambda q: original_pos[q["question_id"]])
    return sampled


def filter_questions(
    questions: Sequence[Dict[str, Any]],
    *,
    question_ids: Optional[Sequence[str]] = None,
    local_only: bool = False,
    with_attachments: bool = False,
    stratified: int = 0,
    seed: int = 42,
    offset: int = 0,
    max_samples: int = 0,
) -> List[Dict[str, Any]]:
    items = list(questions)
    if question_ids:
        order = {qid: idx for idx, qid in enumerate(question_ids)}
        items = [q for q in items if q.get("question_id") in order]
        items.sort(key=lambda q: order[q["question_id"]])
        return items
    if local_only:
        items = [q for q in items if is_local_only_question(q)]
    elif with_attachments:
        items = [q for q in items if q.get("attachment_filenames")]
    if stratified > 0:
        return stratified_sample_questions(items, stratified, seed=seed)
    if offset > 0:
        items = items[offset:]
    if max_samples > 0:
        items = items[:max_samples]
    return items


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_question_attachment(q_att_dir: Path, filename: str) -> Optional[Path]:
    direct = q_att_dir / filename
    if direct.exists() and direct.is_file():
        return direct
    alt = q_att_dir / _convert_upstream_filename(filename)
    if alt.exists() and alt.is_file():
        return alt
    return None


def stage_task_workspace(
    question: Dict[str, Any],
    *,
    work_dir: Path,
    question_attachments_dir: Path,
) -> Tuple[List[str], Dict[str, str]]:
    """Prepare a clean task working directory with question attachments copied in.

    Returns ``(staged_filenames, baseline_hashes)``.
    """
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    staged: List[str] = []
    baseline_hashes: Dict[str, str] = {}
    for fname in question.get("attachment_filenames") or []:
        src = _resolve_question_attachment(question_attachments_dir, fname)
        if src is None:
            continue
        dst = work_dir / fname
        shutil.copy2(src, dst)
        staged.append(fname)
        baseline_hashes[fname] = _sha256_file(dst)
    return staged, baseline_hashes


def _is_scratch_file(rel: Path, size_bytes: int, mentioned: bool) -> bool:
    """Return True for intermediate helper/preview artifacts that should not be graded."""
    lower_name = rel.name.lower()
    if any(part.lower() in _IGNORED_ARTIFACT_DIRS or part.startswith(".") for part in rel.parts[:-1]):
        return True
    if rel.name in _IGNORED_ARTIFACT_FILES or rel.name.startswith("."):
        return True
    if rel.suffix.lower() in _IGNORED_ARTIFACT_SUFFIXES:
        return True
    if mentioned:
        return False
    if any(lower_name.startswith(prefix) for prefix in _SCRATCH_NAME_PREFIXES):
        return True
    if rel.suffix.lower() == ".txt" and size_bytes > MAX_UNMENTIONED_TXT_BYTES:
        return True
    return False


def collect_deliverable_files(
    question_id: str,
    *,
    work_dir: Path,
    baseline_hashes: Dict[str, str],
    dest_dir: Path,
    response_text: str = "",
    max_files: int = MAX_COLLECTED_FILES,
) -> List[str]:
    """Copy deliverable files created or modified in ``work_dir`` into ``dest_dir``.

    Filters out temporary preview/scratch directories and unmentioned build scripts
    (e.g. ``build_*.py``, ``patch_*.py``, ``prev/p-01.png``, large ``pdftotext`` dumps)
    so the judge grades actual deliverables rather than intermediate scaffolding.
    Prefix filenames with ``<question_id>__`` so tasks never collide.
    """
    ensure_dir(dest_dir)
    resp_lower = (response_text or "").lower()

    primary_candidates: List[Tuple[int, str, Path]] = []
    fallback_candidates: List[Tuple[int, str, Path]] = []

    for path in sorted(work_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(work_dir)
        size = path.stat().st_size
        if size == 0 or size > MAX_COLLECTED_FILE_BYTES:
            continue

        rel_str = rel.as_posix()
        if rel_str in baseline_hashes and _sha256_file(path) == baseline_hashes[rel_str]:
            continue

        mentioned = bool(
            resp_lower and (rel_str.lower() in resp_lower or path.name.lower() in resp_lower)
        )
        if _is_scratch_file(rel, size, mentioned):
            continue

        ext = path.suffix.lower()
        is_root = len(rel.parts) == 1
        # Rank: mentioned deliverables first (0), then root deliverables (1), then nested deliverables (2).
        if ext in _DELIVERABLE_EXTENSIONS:
            rank = 0 if mentioned else (1 if is_root else 2)
            primary_candidates.append((rank, rel_str, path))
        elif mentioned:
            # Explicitly named scripts/data/code deliverables (e.g. coding or JSON tasks).
            primary_candidates.append((1, rel_str, path))
        elif ext in _HELPER_SCRIPT_EXTENSIONS and is_root:
            # Keep as fallback only if no primary deliverable was produced.
            fallback_candidates.append((3, rel_str, path))
        elif is_root:
            primary_candidates.append((2, rel_str, path))

    chosen = primary_candidates if primary_candidates else fallback_candidates
    chosen.sort(key=lambda item: (item[0], item[1]))

    collected: List[str] = []
    for _, rel_str, path in chosen[:max_files]:
        flat_name = f"{question_id}__{rel_str.replace('/', '__')}"
        shutil.copy2(path, dest_dir / flat_name)
        collected.append(flat_name)
    return collected


def build_task_prompt(question: Dict[str, Any], staged_files: Sequence[str]) -> str:
    """Format the AgentIF-OneDay prompt with staged workspace file paths."""
    title = (question.get("title") or "").strip()
    description = (question.get("description") or "").strip()

    parts: List[str] = []
    if title:
        parts.append(f"# Task: {title}")
    parts.append(description)

    if staged_files:
        file_lines = "\n".join(f"- `{name}`" for name in staged_files)
        parts.append(
            "\n## Provided Attachment Files (in your current working directory)\n"
            f"{file_lines}\n"
            "Inspect these files directly as needed (use `analyze_image` for image files)."
        )

    parts.append(
        "\n## Delivery Requirements\n"
        "- Save any requested output files (HTML, Excel, Word, PDF, PPTX, SVG, code, images, etc.) "
        "directly in the current working directory.\n"
        "- In your final response, provide the complete answer and list the exact filenames of any "
        "files you created or updated."
    )
    return "\n\n".join(parts)


def _build_eval_model(
    *,
    model_id: str,
    base_url: str,
    api_key: str,
    wire_api: str,
    reasoning_effort: str,
    extra_body: Optional[Dict[str, Any]],
    http_timeout: float,
    max_tokens: Optional[int] = None,
):
    from agentica.model.openai.chat import OpenAIChat
    from agentica.model.openai.responses import OpenAIResponses

    headers: Dict[str, str] = {}
    kwargs: Dict[str, Any] = {
        "id": model_id,
        "base_url": base_url,
        "api_key": api_key,
        "timeout": http_timeout,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    if wire_api == "responses":
        kwargs["reasoning"] = resolve_responses_reasoning(
            extra_body or {"reasoning": {"effort": reasoning_effort}}
        )
        return OpenAIResponses(**kwargs)

    if reasoning_effort and reasoning_effort != "default":
        kwargs["reasoning_effort"] = reasoning_effort
    if extra_body:
        kwargs["extra_body"] = extra_body
    if "venus." in base_url:
        kwargs["cache_control_session_header"] = "Venus-Session-Id"
    if headers:
        kwargs["extra_headers"] = headers
    return OpenAIChat(**kwargs)


def build_agentif_agent(
    config: AgentIFRunConfig,
    *,
    work_dir: Path,
    isolated_home_dir: Path,
    session_log_dir: Path,
    session_id: str,
):
    """Build a clean, isolated DeepAgent for one AgentIF-OneDay task."""
    from agentica.agent.deep import DeepAgent
    from agentica.model.openai.chat import OpenAIChat
    from agentica.workspace import Workspace
    from agentica.agent.config import PromptConfig, ToolConfig, WorkspaceMemoryConfig

    main_model = _build_eval_model(
        model_id=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        wire_api=config.wire_api,
        reasoning_effort=config.reasoning_effort,
        extra_body=config.extra_body,
        http_timeout=config.http_timeout,
    )

    vision_model = None
    if config.vision_model and config.vision_model.lower() not in ("none", "off", "false"):
        vision_model = OpenAIChat(
            id=config.vision_model,
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.http_timeout,
            max_tokens=4096,
        )

    workspace = Workspace(str(isolated_home_dir / "workspace"), user_id="eval")
    agent = DeepAgent(
        model=main_model,
        auxiliary_model=main_model,
        vision_model=vision_model,
        work_dir=str(work_dir),
        workspace=workspace,
        user_id="eval",
        session_id=session_id,
        session_base_dir=str(session_log_dir),
        enable_session_log=True,
        include_file_tools=True,
        include_execute=True,
        include_web_search=config.include_web_search,
        include_fetch_url=config.include_fetch_url,
        include_todos=config.include_todos,
        include_task=config.include_task,
        include_vision=vision_model is not None,
        include_skills=False,
        include_ask_user_question=False,
        enable_long_term_memory=False,
        enable_experience_capture=False,
        permission_mode="allow-all",
        debug=config.debug,
        long_term_memory_config=WorkspaceMemoryConfig(
            auto_archive=False,
            auto_extract_memory=False,
            load_workspace_context=False,
            load_workspace_memory=False,
        ),
        tool_config=ToolConfig(
            auto_load_mcp=False,
            permission_mode="allow-all",
            tool_call_limit=config.tool_call_limit,
            compact_token_limit=config.compact_token_limit,
        ),
        prompt_config=PromptConfig(
            markdown=True,
            enable_agentic_prompt=True,
            add_datetime_to_instructions=True,
            add_name_to_instructions=False,
        ),
    )
    return agent, main_model, vision_model


async def run_single_question(
    question: Dict[str, Any],
    config: AgentIFRunConfig,
    *,
    data_dir: Path,
    output_dir: Path,
) -> TaskRolloutResult:
    """Execute Agentica on one AgentIF-OneDay question and collect artifacts + metrics."""
    qid = question["question_id"]
    work_dir = output_dir / "workdirs" / qid
    q_att_dir = data_dir / "Attachments" / "Questions"
    ans_att_dir = output_dir / "Attachments" / config.agent_name
    session_log_dir = output_dir / "session_logs"
    iso_home_dir = output_dir / "isolated_home" / qid

    staged_files, baseline_hashes = stage_task_workspace(
        question,
        work_dir=work_dir,
        question_attachments_dir=q_att_dir,
    )
    prompt = build_task_prompt(question, staged_files)

    t0 = time.monotonic()
    response_text = ""
    error_text = ""
    metrics = empty_metrics()
    metrics["model"] = config.model
    vision_metrics = empty_metrics()
    if config.vision_model:
        vision_metrics["model"] = config.vision_model

    # Callers running concurrent tasks should set AGENTICA_HOME once at process level;
    # here we only fall back to setting it when not already isolated.
    if not os.environ.get("AGENTICA_HOME"):
        os.environ["AGENTICA_HOME"] = str(ensure_dir(output_dir / "isolated_home"))

    agent, main_model, vision_model = build_agentif_agent(
        config,
        work_dir=work_dir,
        isolated_home_dir=iso_home_dir,
        session_log_dir=session_log_dir,
        session_id=f"agentif-{qid}",
    )
    from agentica.run.config import RunConfig

    try:
        run_resp = await asyncio.wait_for(
            agent.run(
                prompt,
                config=RunConfig(
                    run_timeout=config.task_timeout,
                    max_turns=config.max_turns,
                ),
            ),
            timeout=config.task_timeout + 30.0,
        )
        response_text = (run_resp.content or "") if run_resp is not None else ""
        if response_text.startswith("Agent run timed out after"):
            error_text = response_text
            metrics["timed_out"] = True
            metrics["aborted"] = True
            metrics["abort_reason"] = "timeout"
    except asyncio.TimeoutError:
        error_text = f"timeout after {config.task_timeout}s"
        metrics["timed_out"] = True
        metrics["aborted"] = True
        metrics["abort_reason"] = "timeout"
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        metrics["crashed"] = True
        metrics["aborted"] = True
        metrics["abort_reason"] = error_text[:200]
    finally:
        wall = round(time.monotonic() - t0, 2)
        entries = list(main_model.usage.request_usage_entries)
        usage_stats = usage_from_request_entries(entries, model_id=config.model)
        usage_stats["wall_clock_s"] = wall
        usage_stats["crashed"] = metrics["crashed"]
        usage_stats["timed_out"] = metrics["timed_out"]
        usage_stats["aborted"] = metrics["aborted"]
        usage_stats["abort_reason"] = metrics["abort_reason"]
        if agent.working_memory is not None:
            usage_stats["tool_calls"] = len(agent.working_memory.get_tool_calls(num_calls=1000))
        metrics = usage_stats

        if vision_model is not None and vision_model.usage.request_usage_entries:
            vision_metrics = usage_from_request_entries(
                list(vision_model.usage.request_usage_entries),
                model_id=config.vision_model or "",
            )
        await main_model.close_client()
        if vision_model is not None:
            await vision_model.close_client()

    collected = collect_deliverable_files(
        qid,
        work_dir=work_dir,
        baseline_hashes=baseline_hashes,
        dest_dir=ans_att_dir,
        response_text=response_text,
    )

    return TaskRolloutResult(
        question_id=qid,
        title=question.get("title", ""),
        task_tag=question.get("task_tag", ""),
        domain_tag=question.get("domain_tag", ""),
        has_attachment=bool(question.get("attachment_filenames")),
        agent_name=config.agent_name,
        response_text=response_text,
        attachment_filenames=collected,
        wall_clock_s=metrics["wall_clock_s"],
        error=error_text,
        metrics=metrics,
        vision_metrics=vision_metrics,
    )


def aggregate_rollout_metrics(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-task rollout metrics for comparison with paper Table 3."""
    n = len(results)
    if n == 0:
        return {"count": 0}

    total_input = sum(int((r.get("metrics") or {}).get("input_tokens") or 0) for r in results)
    total_fresh = sum(int((r.get("metrics") or {}).get("fresh_input_tokens") or 0) for r in results)
    total_cached = sum(int((r.get("metrics") or {}).get("cached_input_tokens") or 0) for r in results)
    total_output = sum(int((r.get("metrics") or {}).get("output_tokens") or 0) for r in results)
    total_tokens = total_input + total_output
    total_cost = sum(float((r.get("metrics") or {}).get("cost_usd") or 0.0) for r in results)
    vision_cost = sum(float((r.get("vision_metrics") or {}).get("cost_usd") or 0.0) for r in results)
    vision_tokens = sum(
        int((r.get("vision_metrics") or {}).get("input_tokens") or 0)
        + int((r.get("vision_metrics") or {}).get("output_tokens") or 0)
        for r in results
    )
    total_wall = sum(float(r.get("wall_clock_s") or 0.0) for r in results)
    total_api_calls = sum(int((r.get("metrics") or {}).get("api_calls") or 0) for r in results)
    total_tool_calls = sum(int((r.get("metrics") or {}).get("tool_calls") or 0) for r in results)
    crashed = sum(1 for r in results if (r.get("metrics") or {}).get("crashed"))
    timed_out = sum(1 for r in results if (r.get("metrics") or {}).get("timed_out"))
    with_files = sum(1 for r in results if r.get("attachment_filenames"))

    # Paper Table 3 reference cost uses uncached DS-V4-Flash blended pricing (~$0.14/M tokens).
    uncached_ref_cost = (total_input * 0.14 + total_output * 0.28) / 1_000_000.0

    return {
        "count": n,
        "avg_wall_clock_s": round(total_wall / n, 2),
        "total_wall_clock_s": round(total_wall, 2),
        "avg_api_calls": round(total_api_calls / n, 2),
        "avg_tool_calls": round(total_tool_calls / n, 2),
        "avg_input_tokens": round(total_input / n, 1),
        "avg_output_tokens": round(total_output / n, 1),
        "avg_total_tokens_k": round((total_tokens / n) / 1000.0, 1),
        "cache_hit_rate": round(total_cached / total_input, 4) if total_input else None,
        "avg_cost_usd": round(total_cost / n, 4),
        "avg_cost_usd_uncached_ref": round(uncached_ref_cost / n, 4),
        "total_cost_usd": round(total_cost, 4),
        "vision_tokens_k": round(vision_tokens / 1000.0, 1),
        "vision_cost_usd": round(vision_cost, 4),
        "crashed": crashed,
        "timed_out": timed_out,
        "tasks_with_deliverable_files": with_files,
        "total_input_tokens": total_input,
        "total_fresh_input_tokens": total_fresh,
        "total_cached_input_tokens": total_cached,
        "total_output_tokens": total_output,
    }


def format_pk_markdown(
    *,
    model: str,
    judge_model: str,
    rollout_agg: Dict[str, Any],
    judge_agg: Optional[Dict[str, Any]],
) -> str:
    """Render a side-by-side Markdown PK report against JIT-Agent Table 3 baselines."""
    n = rollout_agg.get("count", 0)
    score = judge_agg["overall_score"] if judge_agg else None
    tokens_k = rollout_agg.get("avg_total_tokens_k", 0.0)
    cost_actual = rollout_agg.get("avg_cost_usd", 0.0)
    cost_ref = rollout_agg.get("avg_cost_usd_uncached_ref", 0.0)
    cache_hit = rollout_agg.get("cache_hit_rate")
    cache_str = f"{cache_hit * 100:.1f}%" if cache_hit is not None else "n/a"

    lines = [
        f"# AgentIF-OneDay PK Report (n={n})",
        "",
        f"- **Agentica Backbone**: `{model}`",
        f"- **Judge Model**: `{judge_model}` (official AgentIF-OneDay rubric formula)",
        f"- **Avg Wall-Clock / Task**: `{rollout_agg.get('avg_wall_clock_s', 0.0)}s` "
        f"| **Avg Tool Calls**: `{rollout_agg.get('avg_tool_calls', 0.0)}` "
        f"| **Cache Hit**: `{cache_str}`",
        f"- **Crash / Timeout**: `{rollout_agg.get('crashed', 0)} / {rollout_agg.get('timed_out', 0)}` "
        f"| **Tasks Producing Files**: `{rollout_agg.get('tasks_with_deliverable_files', 0)}/{n}`",
        "",
        "## Controlled Harness Comparison (DS-V4-Flash, JIT-Agent Table 3 Reference)",
        "",
        "| Harness | Source | AgentIF Perf (↑) | #Tokens (K) (↓) | Cost / Case (↓) |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    rows: List[Tuple[float, str]] = []
    score_str = f"**{score:.1f}**" if score is not None else "pending"
    agentica_row = (
        f"| **Agentica (ours, n={n})** | local eval | {score_str} | "
        f"**{tokens_k:.1f}** | **${cost_actual:.3f}** |"
    )
    rows.append((score if score is not None else 999.0, agentica_row))

    for base in PAPER_TABLE3_DS_V4_FLASH:
        rows.append(
            (
                float(base["perf"]),
                f"| {base['harness']} | JIT-Agent Table 3 | {base['perf']:.1f} | "
                f"{base['tokens_k']:.0f} | ${base['cost_usd']:.3f} |",
            )
        )
    rows.sort(key=lambda item: -item[0])
    lines.extend(r for _, r in rows)

    if judge_agg:
        lines.extend(
            [
                "",
                "## Breakdown by Dimension (AgentIF-OneDay Table 1 Format)",
                "",
                f"- **With Attachments** (n={judge_agg['with_attachment_count']}): "
                f"`{judge_agg['with_attachment_score']}`",
                f"- **Without Attachments** (n={judge_agg['without_attachment_count']}): "
                f"`{judge_agg['without_attachment_score']}`",
                "",
                "| Category | Type | Score | Count |",
                "| :--- | :--- | ---: | ---: |",
            ]
        )
        for tag, info in judge_agg.get("by_task_tag", {}).items():
            lines.append(f"| Task Type | {tag} | {info['score']} | {info['count']} |")
        for tag, info in judge_agg.get("by_domain_tag", {}).items():
            lines.append(f"| Domain | {tag} | {info['score']} | {info['count']} |")

    return "\n".join(lines) + "\n"


def save_run_summary(
    output_dir: Path,
    *,
    config: AgentIFRunConfig,
    judge_model: str,
    rollouts: Sequence[Dict[str, Any]],
    judge_agg: Optional[Dict[str, Any]],
    judge_usage: Optional[Dict[str, int]] = None,
    summary_tag: str = "",
) -> Dict[str, Any]:
    rollout_agg = aggregate_rollout_metrics(rollouts)
    report_md = format_pk_markdown(
        model=config.model,
        judge_model=judge_model,
        rollout_agg=rollout_agg,
        judge_agg=judge_agg,
    )
    summary = {
        "bench": "agentif_oneday",
        "agent_name": config.agent_name,
        "model": config.model,
        "vision_model": config.vision_model,
        "wire_api": config.wire_api,
        "reasoning_effort": config.reasoning_effort,
        "judge_model": judge_model,
        "rollout_metrics": rollout_agg,
        "judge_summary": judge_agg,
        "judge_usage": judge_usage or {},
        "paper_baselines": {
            "jit_agent_table3_ds_v4_flash": PAPER_TABLE3_DS_V4_FLASH,
            "agentif_oneday_table1_products": PAPER_AGENTIF_PRODUCTS,
        },
    }
    suffix = f"_{summary_tag}" if summary_tag else ""
    write_json(output_dir / f"summary{suffix}.json", summary)
    (output_dir / f"summary{suffix}.md").write_text(report_md, encoding="utf-8")
    return summary
