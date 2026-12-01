#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI entrypoint for AgentIF-OneDay evaluation on Agentica.

Examples:
  # 1) Download dataset + attachments (gitignored under evaluation/data/agentif_oneday/)
  python evaluation/agent_benchmark/run.py --download-only

  # 2) Dry-run pipeline check (no LLM calls)
  python evaluation/agent_benchmark/run.py --dry-run

  # 3) Smoke test on 3 representative tasks (rollout + multimodal judge)
  python evaluation/agent_benchmark/run.py --question-ids taskif_2,taskif_10,taskif_1

  # 4) Full 104-task benchmark with concurrency & checkpoint resume
  python evaluation/agent_benchmark/run.py --max-samples 0 --concurrency 3 --resume \\
      --output-dir evaluation/agent_benchmark/outputs/ds-v4-flash-full

  # 5) Re-judge existing rollout answers with a different judge model
  python evaluation/agent_benchmark/run.py --judge-only \\
      --output-dir evaluation/agent_benchmark/outputs/ds-v4-flash-full \\
      --judge-model gemini-3.1-pro
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.agent_benchmark.agentif import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_VENUS_BASE_URL,
    DEFAULT_VISION_MODEL,
    AgentIFRunConfig,
    collect_deliverable_files,
    filter_questions,
    format_pk_markdown,
    run_single_question,
    save_run_summary,
    stage_task_workspace,
)
from evaluation.agent_benchmark.download_data import (  # noqa: E402
    DEFAULT_DATA_DIR,
    download_agentif_dataset,
    load_raw_questions,
)
from evaluation.agent_benchmark.judge import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    AgentIFJudge,
    JudgeConfig,
    aggregate_judge_scores,
    compute_question_score,
)

OUTPUT_ROOT = HERE / "outputs"


def _resolve_api_key(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    return (
        os.environ.get("VENUS_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AgentIF-OneDay benchmark runner for Agentica")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--download-only", action="store_true", help="Only download data & attachments")
    parser.add_argument("--no-download", action="store_true", help="Do not auto-download missing attachments")
    parser.add_argument("--dry-run", action="store_true", help="Validate staging, artifact capture & scoring math")

    # Task selection
    parser.add_argument("--question-ids", default="", help="Comma-separated question_ids (e.g. taskif_2,taskif_10)")
    parser.add_argument("--local-only", action="store_true", help="Only strictly local tasks with attachments (38 tasks)")
    parser.add_argument("--with-attachments", action="store_true", help="Only tasks that have attachments (62 tasks)")
    parser.add_argument("--stratified", type=int, default=0, help="Draw N stratified tasks by (task_tag, domain_tag, has_attachment)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --stratified sampling")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=3, help="0 = all matching questions (default: 3)")
    parser.add_argument("--summary-tag", default="", help="Optional suffix for summary_<tag>.json/.md")

    # Agentica rollout config
    parser.add_argument("--model", default=os.environ.get("AGENTIF_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--vision-model",
        default=os.environ.get("AGENTIF_VISION_MODEL", DEFAULT_VISION_MODEL),
        help="Vision model for analyze_image (set 'none' to disable)",
    )
    parser.add_argument("--base-url", default=os.environ.get("AGENTIF_BASE_URL", DEFAULT_VENUS_BASE_URL))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--wire-api", default="chat_completions", choices=("chat_completions", "responses"))
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--extra-body", default=None, help="Optional JSON extra_body for backbone model")
    parser.add_argument("--http-timeout", type=float, default=600.0)
    parser.add_argument("--task-timeout", type=float, default=900.0)
    parser.add_argument("--tool-call-limit", type=int, default=0, help="0 = unlimited (matches DeepAgent default)")
    parser.add_argument("--max-turns", type=int, default=65, help="Max agentic loop turns per task (0 = unlimited)")
    parser.add_argument("--compact-token-limit", type=int, default=160000, help="Working context token cap for Layer 1/2 compression (0 = model window)")
    parser.add_argument("--no-web-search", action="store_true", help="Disable web_search builtin tool")
    parser.add_argument("--no-fetch-url", action="store_true", help="Disable fetch_url builtin tool")
    parser.add_argument("--agent-name", default="agentica")
    parser.add_argument("--concurrency", type=int, default=2, help="Parallel task rollouts")
    parser.add_argument("--resume", action="store_true", help="Resume existing output_dir, skipping completed tasks")
    parser.add_argument("--debug", action="store_true")

    # Judge config
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--judge-only", action="store_true", help="Only run judge on existing answers.jsonl")
    parser.add_argument("--judge-model", default=os.environ.get("AGENTIF_JUDGE_MODEL", DEFAULT_JUDGE_MODEL))
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-api-key", default=None)
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument("--no-html-render", action="store_true", help="Disable Playwright HTML screenshots in judge")
    return parser.parse_args()


def _run_dry(data_dir: Path) -> int:
    import tempfile

    sample_q = {
        "question_id": "dry_task_1",
        "title": "Dry Run Check",
        "description": "Modify input.txt and generate report.md",
        "attachment_filenames": ["input.txt"],
        "score_criteria": [
            {"criterion_id": "1", "content": "Creates report.md", "score": 3},
            {"criterion_id": "2", "content": "Includes summary", "score": 2},
            {"criterion_id": "3", "content": "Fabricates data (penalty)", "score": -2},
        ],
    }
    with tempfile.TemporaryDirectory(prefix="agentif_dry_") as tmp:
        root = Path(tmp)
        q_att = root / "Questions"
        q_att.mkdir()
        (q_att / "input.txt").write_text("hello", encoding="utf-8")

        work = root / "work"
        staged, hashes = stage_task_workspace(sample_q, work_dir=work, question_attachments_dir=q_att)
        assert staged == ["input.txt"], f"unexpected staged files: {staged}"
        (work / "report.md").write_text("# Report\nDone", encoding="utf-8")

        dest = root / "out_att"
        collected = collect_deliverable_files(
            "dry_task_1", work_dir=work, baseline_hashes=hashes, dest_dir=dest
        )
        assert collected == ["dry_task_1__report.md"], f"unexpected collected: {collected}"

        score_ok = compute_question_score(
            [
                {"criterion_score": 3, "satisfied": True},
                {"criterion_score": 2, "satisfied": True},
                {"criterion_score": -2, "satisfied": False},
            ]
        )
        score_penalized = compute_question_score(
            [
                {"criterion_score": 3, "satisfied": True},
                {"criterion_score": 2, "satisfied": False},
                {"criterion_score": -2, "satisfied": True},
            ]
        )
        assert score_ok["score"] == 100.0
        assert score_penalized["score"] == 20.0

    print("[DRY-RUN OK] Staging, artifact collection, and Eq.1/Eq.2 rubric math verified.")
    if (data_dir / "data.jsonl").exists():
        rows = load_raw_questions(data_dir)
        print(f"[DRY-RUN OK] Local dataset present: {len(rows)} questions at {data_dir}")
    else:
        print(f"[DRY-RUN INFO] Dataset not downloaded yet at {data_dir} (run with --download-only).")
    return 0


async def _run_async(args: argparse.Namespace) -> int:
    if args.dry_run:
        return _run_dry(args.data_dir)

    qids = [x.strip() for x in args.question_ids.split(",") if x.strip()] or None

    if args.download_only:
        stats = download_agentif_dataset(args.data_dir, question_ids=qids)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    all_questions = load_raw_questions(args.data_dir)
    selected = filter_questions(
        all_questions,
        question_ids=qids,
        local_only=args.local_only,
        with_attachments=args.with_attachments,
        stratified=args.stratified,
        seed=args.seed,
        offset=args.offset,
        max_samples=args.max_samples,
    )
    if not selected:
        print("No questions matched the given filters.")
        return 1

    if not args.no_download:
        target_ids = [q["question_id"] for q in selected]
        dl_stats = download_agentif_dataset(args.data_dir, question_ids=target_ids)
        if dl_stats["downloaded"] > 0 or dl_stats["failed"] > 0:
            print(f"[Download] {json.dumps(dl_stats, ensure_ascii=False)}")

    tag = time.strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_dir or (OUTPUT_ROOT / f"{tag}-{args.model}-n{len(selected)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Isolate AGENTICA_HOME once for the whole process before concurrent tasks start.
    os.environ["AGENTICA_HOME"] = str((output_dir / "isolated_home").resolve())

    api_key = _resolve_api_key(args.api_key)
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    run_cfg = AgentIFRunConfig(
        model=args.model,
        vision_model=None if args.vision_model.lower() in ("none", "off", "false") else args.vision_model,
        base_url=args.base_url,
        api_key=api_key,
        wire_api=args.wire_api,
        reasoning_effort=args.reasoning_effort,
        extra_body=extra_body,
        http_timeout=args.http_timeout,
        task_timeout=args.task_timeout,
        tool_call_limit=args.tool_call_limit if args.tool_call_limit > 0 else None,
        max_turns=args.max_turns if args.max_turns > 0 else None,
        compact_token_limit=args.compact_token_limit if args.compact_token_limit > 0 else None,
        include_web_search=not args.no_web_search,
        include_fetch_url=not args.no_fetch_url,
        agent_name=args.agent_name,
        debug=args.debug,
    )

    rollouts_file = output_dir / "rollouts.jsonl"
    answers_file = output_dir / "answers.jsonl"
    judge_file = output_dir / f"judge_{args.judge_model.replace('/', '_')}.jsonl"

    rollouts: List[Dict[str, Any]] = []
    answers: List[Dict[str, Any]] = []

    if args.judge_only:
        rollouts = _load_jsonl(rollouts_file)
        answers = _load_jsonl(answers_file)
        if not answers:
            print(f"No answers.jsonl found in {output_dir}")
            return 1
    else:
        if not api_key:
            print("ERROR: Set VENUS_API_KEY or OPENAI_API_KEY (or pass --api-key).")
            return 1

        completed_ids = set()
        if args.resume:
            rollouts = _load_jsonl(rollouts_file)
            answers = _load_jsonl(answers_file)
            completed_ids = {r["question_id"] for r in rollouts}
            if completed_ids:
                print(f"[Resume] Skipping {len(completed_ids)} completed question(s).")
        else:
            for p in (rollouts_file, answers_file):
                if p.exists():
                    p.unlink()

        pending = [q for q in selected if q["question_id"] not in completed_ids]
        print(
            f"[Rollout] model={run_cfg.model} vision={run_cfg.vision_model} "
            f"tasks={len(pending)}/{len(selected)} concurrency={args.concurrency} "
            f"out={output_dir}"
        )

        sem = asyncio.Semaphore(max(1, args.concurrency))
        write_lock = asyncio.Lock()
        done_n = len(completed_ids)
        total_n = len(selected)

        async def _run_one(q: Dict[str, Any]) -> None:
            nonlocal done_n
            async with sem:
                res = await run_single_question(
                    q, run_cfg, data_dir=args.data_dir, output_dir=output_dir
                )
                r_dict = res.to_dict()
                a_dict = res.to_answer_record()
                async with write_lock:
                    with rollouts_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r_dict, ensure_ascii=False) + "\n")
                    with answers_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(a_dict, ensure_ascii=False) + "\n")
                    rollouts.append(r_dict)
                    answers.append(a_dict)
                    done_n += 1
                    m = res.metrics
                    tok_k = ((m.get("input_tokens") or 0) + (m.get("output_tokens") or 0)) / 1000.0
                    status = f"ERR({res.error[:60]})" if res.error else "OK"
                    print(
                        f"  [{done_n}/{total_n}] {res.question_id} | {status} | "
                        f"{res.wall_clock_s:.1f}s | tools={m.get('tool_calls', 0)} | "
                        f"tok={tok_k:.1f}K | files={len(res.attachment_filenames)}"
                    )

        if pending:
            await asyncio.gather(*(_run_one(q) for q in pending))

    judge_agg: Optional[Dict[str, Any]] = None
    judge_usage: Dict[str, int] = {}

    if not args.skip_judge:
        judge_api_key = _resolve_api_key(args.judge_api_key or args.api_key)
        judge_base_url = args.judge_base_url or args.base_url
        judge_cfg = JudgeConfig(
            model=args.judge_model,
            base_url=judge_base_url,
            api_key=judge_api_key,
            max_concurrent=args.judge_concurrency,
            render_html=not args.no_html_render,
        )
        judge = AgentIFJudge(
            judge_cfg,
            question_attachments_dir=args.data_dir / "Attachments" / "Questions",
            answer_attachments_root=output_dir / "Attachments",
            reference_attachments_dir=args.data_dir / "Attachments" / "Reference_answer",
        )
        print(
            f"[Judge] model={judge_cfg.model} answers={len(answers)} "
            f"concurrency={judge_cfg.max_concurrent}"
        )

        def _on_judge_progress(done: int, total: int, qid: str, score: float) -> None:
            print(f"  [Judge {done}/{total}] {qid} -> {score:.2f}/100")

        score_rows, judge_usage = await judge.score_all(
            all_questions,
            answers,
            judge_file,
            resume=args.resume or args.judge_only,
            on_progress=_on_judge_progress,
        )
        judge_agg = aggregate_judge_scores(all_questions, score_rows)

    save_run_summary(
        output_dir,
        config=run_cfg,
        judge_model=args.judge_model,
        rollouts=rollouts,
        judge_agg=judge_agg,
        judge_usage=judge_usage,
        summary_tag=args.summary_tag,
    )
    suffix = f"_{args.summary_tag}" if args.summary_tag else ""
    print("\n" + (output_dir / f"summary{suffix}.md").read_text(encoding="utf-8"))
    print(f"Saved summary to: {output_dir / f'summary{suffix}.json'}")
    return 0


def main() -> None:
    args = parse_args()
    raise SystemExit(asyncio.run(_run_async(args)))


if __name__ == "__main__":
    main()
