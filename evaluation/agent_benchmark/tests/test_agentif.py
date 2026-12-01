# -*- coding: utf-8 -*-
"""Unit tests for AgentIF-OneDay benchmark runner and judge (fully offline/mocked)."""
from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from evaluation.agent_benchmark.agentif import (
    aggregate_rollout_metrics,
    build_task_prompt,
    collect_deliverable_files,
    filter_questions,
    format_pk_markdown,
    is_local_only_question,
    stage_task_workspace,
)
from evaluation.agent_benchmark.attachments import parse_attachment
from evaluation.agent_benchmark.judge import (
    AgentIFJudge,
    JudgeConfig,
    aggregate_judge_scores,
    build_batch_score_prompt,
    compute_question_score,
    parse_judge_json,
)


def test_compute_question_score_official_formula():
    # Positive + negative criteria, clamped at 0 and normalized by max positive.
    full = compute_question_score(
        [
            {"criterion_score": 3, "satisfied": True},
            {"criterion_score": 2, "satisfied": True},
            {"criterion_score": -2, "satisfied": False},
        ]
    )
    assert full["score"] == 100.0
    assert full["earned_positive"] == 5
    assert full["triggered_penalty"] == 0
    assert full["max_positive"] == 5

    penalized = compute_question_score(
        [
            {"criterion_score": 3, "satisfied": True},
            {"criterion_score": 2, "satisfied": False},
            {"criterion_score": -2, "satisfied": True},
        ]
    )
    assert penalized["score"] == 20.0
    assert penalized["triggered_penalty"] == 2

    clamped = compute_question_score(
        [
            {"criterion_score": 2, "satisfied": False},
            {"criterion_score": -5, "satisfied": True},
        ]
    )
    assert clamped["score"] == 0.0


def test_parse_judge_json_variants():
    fenced = 'Some preamble\n```json\n{"criteria_results": [{"criterion_id": "1", "satisfied": true, "reasoning": "ok"}]}\n```\n'
    assert len(parse_judge_json(fenced)["criteria_results"]) == 1

    raw = '{"criteria_results": [{"criterion_id": "2", "satisfied": false, "reasoning": "no"}]}'
    assert parse_judge_json(raw)["criteria_results"][0]["criterion_id"] == "2"

    assert parse_judge_json("not json") == {"criteria_results": []}


def test_aggregate_judge_scores_breakdowns():
    questions = [
        {
            "question_id": "q1",
            "title": "T1",
            "task_tag": "Iterative Refinement",
            "domain_tag": "Life",
            "attachment_filenames": ["a.html"],
        },
        {
            "question_id": "q2",
            "title": "T2",
            "task_tag": "Open Workflow Execution",
            "domain_tag": "Work",
            "attachment_filenames": [],
        },
    ]
    rows = [
        {"question_id": "q1", "criterion_score": 4, "satisfied": True},
        {"question_id": "q1", "criterion_score": -1, "satisfied": False},
        {"question_id": "q2", "criterion_score": 2, "satisfied": True},
        {"question_id": "q2", "criterion_score": 2, "satisfied": False},
    ]
    agg = aggregate_judge_scores(questions, rows)
    assert agg["scored_questions"] == 2
    assert agg["overall_score"] == 75.0
    assert agg["with_attachment_score"] == 100.0
    assert agg["without_attachment_score"] == 50.0
    assert agg["by_task_tag"]["Iterative Refinement"]["score"] == 100.0
    assert agg["by_domain_tag"]["Work"]["score"] == 50.0


def test_stage_and_collect_deliverables(tmp_path: Path):
    q_att = tmp_path / "Questions"
    q_att.mkdir()
    (q_att / "orig.txt").write_text("v1", encoding="utf-8")
    (q_att / "untouched.txt").write_text("same", encoding="utf-8")

    question = {
        "question_id": "taskif_99",
        "title": "Demo",
        "description": "Edit orig.txt and create sub/out.md",
        "attachment_filenames": ["orig.txt", "untouched.txt"],
    }
    work = tmp_path / "work"
    staged, hashes = stage_task_workspace(question, work_dir=work, question_attachments_dir=q_att)
    assert staged == ["orig.txt", "untouched.txt"]

    # Modify one staged file, create deliverable + scratch/preview/helper files.
    (work / "orig.txt").write_text("v2", encoding="utf-8")
    (work / "sub").mkdir()
    (work / "sub" / "out.md").write_text("# Result", encoding="utf-8")
    (work / "build_report.py").write_text("print('helper')", encoding="utf-8")
    (work / "probe.html").write_text("<html>probe</html>", encoding="utf-8")
    (work / "prev").mkdir()
    (work / "prev" / "p-01.png").write_bytes(b"png")
    (work / "wef_dump.txt").write_text("x" * 300_000, encoding="utf-8")
    (work / "__pycache__").mkdir()
    (work / "__pycache__" / "x.pyc").write_bytes(b"123")

    dest = tmp_path / "collected"
    files = collect_deliverable_files(
        "taskif_99",
        work_dir=work,
        baseline_hashes=hashes,
        dest_dir=dest,
        response_text="Updated orig.txt and generated sub/out.md",
    )
    assert set(files) == {"taskif_99__orig.txt", "taskif_99__sub__out.md"}
    assert (dest / "taskif_99__orig.txt").read_text(encoding="utf-8") == "v2"
    assert "untouched.txt" not in " ".join(files)
    assert "build_report.py" not in " ".join(files)
    assert "p-01.png" not in " ".join(files)
    assert "wef_dump.txt" not in " ".join(files)


def test_stratified_sample_preserves_proportions():
    from evaluation.agent_benchmark.agentif import stratified_sample_questions

    items = []
    for i in range(60):
        items.append({"question_id": f"w_{i}", "task_tag": "Open Workflow Execution", "domain_tag": "Work", "attachment_filenames": ["a.pdf"]})
    for i in range(40):
        items.append({"question_id": f"l_{i}", "task_tag": "Iterative Refinement", "domain_tag": "Life", "attachment_filenames": []})

    sampled = stratified_sample_questions(items, 20, seed=42)
    assert len(sampled) == 20
    work_n = sum(1 for x in sampled if x["domain_tag"] == "Work")
    life_n = sum(1 for x in sampled if x["domain_tag"] == "Life")
    assert work_n == 12
    assert life_n == 8
    # Deterministic with same seed.
    assert [x["question_id"] for x in sampled] == [x["question_id"] for x in stratified_sample_questions(items, 20, seed=42)]


def test_filter_questions_local_and_ids():
    rows = [
        {"question_id": "q1", "description": "Visit https://example.com", "attachment_filenames": []},
        {"question_id": "q2", "description": "Edit the provided spreadsheet", "attachment_filenames": ["a.xlsx"]},
        {"question_id": "q3", "description": "Search online and update doc", "attachment_filenames": ["b.docx"]},
    ]
    assert is_local_only_question(rows[1]) is True
    assert is_local_only_question(rows[0]) is False
    assert is_local_only_question(rows[2]) is False
    assert [q["question_id"] for q in filter_questions(rows, local_only=True)] == ["q2"]
    assert [q["question_id"] for q in filter_questions(rows, question_ids=["q3", "q1"])] == ["q3", "q1"]


def test_parse_attachment_text_csv_zip(tmp_path: Path):
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    parsed_csv = asyncio.run(parse_attachment(csv_path))
    assert "1 | 2" in parsed_csv.text_content

    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("notes.md", "hello zip")
    parsed_zip = asyncio.run(parse_attachment(zip_path))
    assert "hello zip" in parsed_zip.text_content


def test_judge_score_one_with_mocked_openai(tmp_path: Path):
    q_dir = tmp_path / "Questions"
    a_root = tmp_path / "Answers"
    (a_root / "agentica").mkdir(parents=True)
    q_dir.mkdir()
    (a_root / "agentica" / "taskif_1__report.md").write_text("Revenue grew 120%.", encoding="utf-8")

    question = {
        "question_id": "taskif_1",
        "title": "Growth Check",
        "description": "Write report.md",
        "attachment_filenames": [],
        "score_criteria": [
            {"criterion_id": "c1", "content": "Mentions 120% growth", "score": 3},
            {"criterion_id": "c2", "content": "Contains hallucinated numbers", "score": -1},
        ],
    }
    answer = {
        "question_id": "taskif_1",
        "agent_name": "agentica",
        "content": {"text": "Done, see report.md"},
        "attachment_filenames": ["taskif_1__report.md"],
    }

    cfg = JudgeConfig(model="gemini-3.1-pro", api_key="test-key", render_html=False)
    judge = AgentIFJudge(cfg, question_attachments_dir=q_dir, answer_attachments_root=a_root)

    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "criteria_results": [
                            {"criterion_id": "c1", "satisfied": True, "reasoning": "found 120%"},
                            {"criterion_id": "c2", "satisfied": False, "reasoning": "accurate"},
                        ]
                    }
                )
            )
        )
    ]
    fake_resp.usage = MagicMock(prompt_tokens=100, completion_tokens=50)
    judge._client.chat.completions.create = AsyncMock(return_value=fake_resp)

    rows, usage = asyncio.run(judge.score_one(question, answer))
    assert len(rows) == 2
    assert compute_question_score(rows)["score"] == 100.0
    assert usage == {"prompt_tokens": 100, "completion_tokens": 50}


def test_format_pk_markdown_and_prompt():
    prompt = build_task_prompt(
        {"title": "T", "description": "Do X"},
        ["file1.pdf"],
    )
    assert "`file1.pdf`" in prompt
    assert "analyze_image" in prompt

    rollouts = [
        {
            "wall_clock_s": 30.0,
            "attachment_filenames": ["a.html"],
            "metrics": {
                "input_tokens": 200_000,
                "fresh_input_tokens": 50_000,
                "cached_input_tokens": 150_000,
                "output_tokens": 10_000,
                "cost_usd": 0.015,
                "api_calls": 6,
                "tool_calls": 10,
                "crashed": False,
                "timed_out": False,
            },
            "vision_metrics": {},
        }
    ]
    agg = aggregate_rollout_metrics(rollouts)
    assert agg["avg_total_tokens_k"] == 210.0
    assert agg["cache_hit_rate"] == 0.75

    md = format_pk_markdown(
        model="deepseek-v4-flash-official",
        judge_model="gemini-3.1-pro",
        rollout_agg=agg,
        judge_agg={
            "overall_score": 71.5,
            "with_attachment_count": 1,
            "with_attachment_score": 71.5,
            "without_attachment_count": 0,
            "without_attachment_score": None,
            "by_task_tag": {},
            "by_domain_tag": {},
        },
    )
    assert "Claude Code" in md
    assert "JIT-Agent" in md
    assert "**71.5**" in md
    assert build_batch_score_prompt("Q", answer_text="A", score_criteria=[{"criterion_id": "1", "content": "C", "score": 1}])
