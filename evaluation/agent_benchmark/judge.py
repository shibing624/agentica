# -*- coding: utf-8 -*-
"""Official-aligned LLM-as-a-Judge for AgentIF-OneDay.

Faithfully implements:
1. Official batch scoring prompt from xbench-ai/AgentIF-OneDay
   (llm_as_judge_script/llm_score/llm/prompts/batch_score/prompt_template.py).
2. Official normalized weighted rubric score from AgentIF-OneDay (arXiv:2601.20613, Eq. 1-2):
       s_i = max(0, S_i^+ - S_i^-) / S_i^max
       Score_final = (1 / N) * sum(s_i) * 100
3. Multimodal judging via OpenAI-compatible Chat Completions (Venus / OpenRouter / OpenAI),
   defaulting to ``gemini-3.1-pro`` (aligned with the paper's Gemini-3-Pro judge).
"""
from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from openai import AsyncOpenAI

from .attachments import ImagePayload, ParsedAttachment, parse_attachment
from .download_data import _convert_upstream_filename

DEFAULT_JUDGE_MODEL = "gemini-3.1-pro"
MAX_JUDGE_IMAGES = 10


def build_batch_score_prompt(
    question_text: str,
    question_attachments: Optional[List[Dict[str, str]]] = None,
    answer_text: str = "",
    answer_attachments: Optional[List[Dict[str, str]]] = None,
    score_criteria: Optional[List[Dict[str, Any]]] = None,
    reference_answer_text: str = "",
    reference_answer_attachments: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Build the official AgentIF-OneDay batch scoring prompt."""
    parts: List[str] = [
        """# LLM Auto Scoring System

## Role
You are a professional scoring expert. You need to objectively and fairly score answers based on question requirements, answer content, and scoring criteria.

## Scoring Principles
- Score strictly according to the scoring criteria
- Provide a clear pass/fail judgment for each scoring criterion
- Provide clear scoring reasons
- Maintain objectivity and fairness"""
    ]

    parts.append(f"\n## Question Content\n{question_text}")

    if question_attachments:
        parts.append("\n## Question Attachments")
        for i, att in enumerate(question_attachments, 1):
            parts.append(
                f"\n### Attachment {i}: {att.get('filename', f'Attachment{i}')}\n"
                f"{att.get('content', '')}"
            )

    parts.append(f"\n## Answer to be Scored\n{answer_text}")

    if answer_attachments:
        parts.append("\n## Answer Attachments")
        for i, att in enumerate(answer_attachments, 1):
            parts.append(
                f"\n### Attachment {i}: {att.get('filename', f'Attachment{i}')}\n"
                f"{att.get('content', '')}"
            )

    if reference_answer_text or reference_answer_attachments:
        parts.append(
            "\n## Reference Answer\n"
            "The reference answer is the standard answer used to help judge whether the answer "
            "to be scored is correct. When scoring, compare the answer to be scored with the "
            "reference answer."
        )
        if reference_answer_text:
            parts.append(f"\n### Reference Answer Description\n{reference_answer_text}")
        if reference_answer_attachments:
            parts.append("\n### Reference Answer Attachments")
            for i, att in enumerate(reference_answer_attachments, 1):
                parts.append(
                    f"\n#### Reference Attachment {i}: {att.get('filename', f'Attachment{i}')}\n"
                    f"{att.get('content', '')}"
                )

    if score_criteria:
        parts.append("\n## Scoring Criteria")
        for i, criterion in enumerate(score_criteria, 1):
            parts.append(
                f"\n### Criterion {i} (ID: {criterion.get('criterion_id', '')}, "
                f"Score: {criterion.get('score', 0)})\n"
                f"{criterion.get('content', '')}"
            )

    parts.append(
        """
## Scoring Requirements
Please score the above answer according to each scoring criterion, providing for each criterion:
1. **Judgment Result**: Return True when the answer matches the scoring criterion description (add or deduct points); Return False when it does not match (no points added or deducted)
2. **Scoring Reason**: Explain in detail why this judgment was made

## Output Format
Please strictly follow the JSON format below for scoring results:

```json
{
  "criteria_results": [
    {
      "criterion_id": "1",
      "satisfied": true,
      "reasoning": "Detailed scoring reason..."
    },
    {
      "criterion_id": "2",
      "satisfied": false,
      "reasoning": "Detailed scoring reason..."
    }
  ]
}
```

Notes:
- Strictly use JSON format for output
- The satisfied field can only be true or false
- The reasoning must provide specific and detailed reasons
- Ensure criterion_id corresponds to the scoring criterion ID
- If the scoring criterion includes requirements for answer attachments but the answer has no attachments, return false
- Questions and answers may contain both Chinese and English. Pay attention to language conversion. For example, if the scoring criterion requires the date to be "Sunday" but the answer says "星期日" (Sunday in Chinese), it should still be considered as meeting the requirement
- If a reference answer is provided, compare the answer to be scored with the reference answer to determine if it meets the scoring criteria. The reference answer serves as the standard for correctness
"""
    )
    return "\n".join(parts)


def parse_judge_json(response_text: str) -> Dict[str, Any]:
    """Extract the JSON object returned by the judge model."""
    text = (response_text or "").strip()
    if not text:
        return {"criteria_results": []}

    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [c.strip() for c in fenced] + [text]

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and "criteria_results" in parsed:
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"criteria_results": []}


def compute_question_score(criteria_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute official AgentIF-OneDay normalized score for one question (0-100)."""
    max_pos = sum(
        int(item["criterion_score"])
        for item in criteria_results
        if int(item["criterion_score"]) > 0
    )
    earned_pos = sum(
        int(item["criterion_score"])
        for item in criteria_results
        if int(item["criterion_score"]) > 0 and bool(item.get("satisfied"))
    )
    penalty_neg = sum(
        abs(int(item["criterion_score"]))
        for item in criteria_results
        if int(item["criterion_score"]) < 0 and bool(item.get("satisfied"))
    )
    net = max(0.0, float(earned_pos - penalty_neg))
    normalized = (net / max_pos) if max_pos > 0 else 0.0
    return {
        "score": round(normalized * 100.0, 2),
        "normalized": round(normalized, 6),
        "earned_positive": earned_pos,
        "triggered_penalty": penalty_neg,
        "max_positive": max_pos,
        "criteria_total": len(criteria_results),
        "criteria_satisfied": sum(1 for c in criteria_results if c.get("satisfied")),
    }


def aggregate_judge_scores(
    questions: Sequence[Dict[str, Any]],
    score_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate criterion-level judge rows into overall and breakdown metrics."""
    q_by_id = {q["question_id"]: q for q in questions}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in score_rows:
        grouped[row["question_id"]].append(row)

    per_question: List[Dict[str, Any]] = []
    by_task_tag: Dict[str, List[float]] = defaultdict(list)
    by_domain_tag: Dict[str, List[float]] = defaultdict(list)
    with_att_scores: List[float] = []
    without_att_scores: List[float] = []

    for qid, rows in grouped.items():
        q = q_by_id.get(qid, {})
        q_score = compute_question_score(rows)
        has_att = bool(q.get("attachment_filenames"))
        task_tag = q.get("task_tag") or "Unknown"
        domain_tag = q.get("domain_tag") or "Unknown"

        entry = {
            "question_id": qid,
            "title": q.get("title", ""),
            "task_tag": task_tag,
            "domain_tag": domain_tag,
            "has_attachment": has_att,
            **q_score,
        }
        per_question.append(entry)
        by_task_tag[task_tag].append(q_score["score"])
        by_domain_tag[domain_tag].append(q_score["score"])
        if has_att:
            with_att_scores.append(q_score["score"])
        else:
            without_att_scores.append(q_score["score"])

    def _mean(vals: Sequence[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 2) if vals else None

    all_scores = [p["score"] for p in per_question]
    return {
        "scored_questions": len(per_question),
        "overall_score": _mean(all_scores) or 0.0,
        "with_attachment_score": _mean(with_att_scores),
        "with_attachment_count": len(with_att_scores),
        "without_attachment_score": _mean(without_att_scores),
        "without_attachment_count": len(without_att_scores),
        "by_task_tag": {
            tag: {"score": _mean(vals), "count": len(vals)}
            for tag, vals in sorted(by_task_tag.items())
        },
        "by_domain_tag": {
            tag: {"score": _mean(vals), "count": len(vals)}
            for tag, vals in sorted(by_domain_tag.items())
        },
        "per_question": sorted(per_question, key=lambda x: x["question_id"]),
    }


def _resolve_attachment_file(base_dir: Path, filename: str) -> Optional[Path]:
    direct = base_dir / filename
    if direct.exists() and direct.is_file():
        return direct
    alt = base_dir / _convert_upstream_filename(filename)
    if alt.exists() and alt.is_file():
        return alt
    return None


@dataclass
class JudgeConfig:
    model: str = DEFAULT_JUDGE_MODEL
    base_url: str = "http://v2.open.venus.oa.com/llmproxy/v1"
    api_key: str = ""
    max_concurrent: int = 4
    max_retries: int = 3
    timeout: float = 240.0
    max_tokens: int = 16384
    render_html: bool = True


class AgentIFJudge:
    """Async multimodal LLM-as-a-Judge for AgentIF-OneDay."""

    def __init__(
        self,
        config: JudgeConfig,
        *,
        question_attachments_dir: Path,
        answer_attachments_root: Path,
        reference_attachments_dir: Optional[Path] = None,
    ):
        self.config = config
        self.question_attachments_dir = question_attachments_dir
        self.answer_attachments_root = answer_attachments_root
        self.reference_attachments_dir = reference_attachments_dir
        self._client = AsyncOpenAI(
            api_key=config.api_key or "EMPTY",
            base_url=config.base_url,
            timeout=config.timeout,
        )

    async def _load_attachments(
        self,
        folder: Optional[Path],
        filenames: Sequence[str],
        *,
        render_html: bool,
        include_images: bool,
    ) -> Tuple[List[Dict[str, str]], List[ImagePayload]]:
        text_items: List[Dict[str, str]] = []
        images: List[ImagePayload] = []
        if folder is None or not filenames:
            return text_items, images

        seen = set()
        for name in filenames:
            if name in seen:
                continue
            seen.add(name)
            path = _resolve_attachment_file(folder, name)
            if path is None:
                text_items.append({"filename": name, "content": f"[Attachment not found: {name}]"})
                continue
            try:
                parsed: ParsedAttachment = await parse_attachment(
                    path,
                    render_html=render_html,
                    include_images=include_images,
                )
                text_items.append({"filename": name, "content": parsed.text_content})
                images.extend(parsed.images)
            except Exception as exc:
                text_items.append({"filename": name, "content": f"[Attachment parse error: {exc}]"})
        return text_items, images

    async def score_one(
        self,
        question: Dict[str, Any],
        answer: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Score one (question, answer) pair. Returns (criterion_rows, judge_usage)."""
        q_texts, q_images = await self._load_attachments(
            self.question_attachments_dir,
            question.get("attachment_filenames") or [],
            render_html=False,
            include_images=True,
        )
        agent_name = answer.get("agent_name", "agentica")
        ans_texts, ans_images = await self._load_attachments(
            self.answer_attachments_root / agent_name,
            answer.get("attachment_filenames") or [],
            render_html=self.config.render_html,
            include_images=True,
        )
        ref_texts, _ = await self._load_attachments(
            self.reference_attachments_dir,
            question.get("reference_answer_attachment_filenames") or [],
            render_html=False,
            include_images=False,
        )

        raw_criteria = question.get("score_criteria") or []
        criteria_payload = [
            {
                "criterion_id": str(c.get("criterion_id") or idx),
                "content": c.get("content", ""),
                "score": int(c.get("score", 0)),
            }
            for idx, c in enumerate(raw_criteria, 1)
        ]

        content_obj = answer.get("content")
        answer_text = (
            content_obj.get("text", "") if isinstance(content_obj, dict) else str(content_obj or "")
        )

        prompt = build_batch_score_prompt(
            question_text=question.get("description") or question.get("title") or "",
            question_attachments=q_texts,
            answer_text=answer_text,
            answer_attachments=ans_texts,
            score_criteria=criteria_payload,
            reference_answer_text=question.get("reference_answer_description") or "",
            reference_answer_attachments=ref_texts,
        )

        all_images = (ans_images + q_images)[:MAX_JUDGE_IMAGES]
        if all_images:
            user_content: Any = [{"type": "text", "text": prompt}]
            for img in all_images:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{img.mime_type};base64,{img.base64_data}"},
                    }
                )
        else:
            user_content = prompt

        last_exc: Optional[Exception] = None
        response_text = ""
        usage_info: Dict[str, Any] = {"prompt_tokens": 0, "completion_tokens": 0}

        for attempt in range(self.config.max_retries):
            try:
                resp = await self._client.chat.completions.create(
                    model=self.config.model,
                    messages=[{"role": "user", "content": user_content}],
                    temperature=0.1,
                    max_tokens=self.config.max_tokens,
                )
                response_text = (resp.choices[0].message.content or "") if resp.choices else ""
                if resp.usage is not None:
                    usage_info = {
                        "prompt_tokens": int(resp.usage.prompt_tokens or 0),
                        "completion_tokens": int(resp.usage.completion_tokens or 0),
                    }
                if response_text.strip():
                    break
                raise RuntimeError("Judge model returned empty response")
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self.config.max_retries:
                    raise RuntimeError(
                        f"Judge failed for {question['question_id']} after "
                        f"{self.config.max_retries} attempts: {exc}"
                    ) from exc
                await asyncio.sleep(2 ** (attempt + 1))

        parsed = parse_judge_json(response_text)
        returned_list = parsed.get("criteria_results") or []
        by_id = {
            str(item.get("criterion_id", "")).strip(): item
            for item in returned_list
            if isinstance(item, dict)
        }

        rows: List[Dict[str, Any]] = []
        for idx, crit in enumerate(criteria_payload):
            cid = crit["criterion_id"]
            matched = by_id.get(cid)
            if matched is None and idx < len(returned_list) and isinstance(returned_list[idx], dict):
                matched = returned_list[idx]
            rows.append(
                {
                    "question_id": question["question_id"],
                    "agent_name": agent_name,
                    "method": self.config.model,
                    "criterion_id": cid,
                    "criterion_content": crit["content"],
                    "criterion_score": crit["score"],
                    "satisfied": bool(matched.get("satisfied", False)) if matched else False,
                    "reasoning": str(matched.get("reasoning", "")) if matched else "",
                }
            )
        return rows, usage_info

    async def score_all(
        self,
        questions: Sequence[Dict[str, Any]],
        answers: Sequence[Dict[str, Any]],
        output_jsonl: Path,
        *,
        resume: bool = True,
        on_progress: Optional[Callable[[int, int, str, float], None]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Score all answers concurrently with checkpointing to ``output_jsonl``."""
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing_rows: List[Dict[str, Any]] = []
        completed_qids = set()

        if resume and output_jsonl.exists():
            with output_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    existing_rows.append(row)
                    completed_qids.add((row.get("question_id"), row.get("agent_name")))
        elif output_jsonl.exists():
            output_jsonl.unlink()

        q_by_id = {q["question_id"]: q for q in questions}
        pending: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for ans in answers:
            qid = ans.get("question_id")
            agent_name = ans.get("agent_name", "agentica")
            if qid not in q_by_id:
                continue
            if resume and (qid, agent_name) in completed_qids:
                continue
            pending.append((q_by_id[qid], ans))

        sem = asyncio.Semaphore(max(1, self.config.max_concurrent))
        write_lock = asyncio.Lock()
        all_rows = list(existing_rows)
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0}
        done_count = len(answers) - len(pending)
        total_count = len(answers)

        async def _worker(q: Dict[str, Any], a: Dict[str, Any]) -> None:
            nonlocal done_count
            async with sem:
                rows, usage = await self.score_one(q, a)
                async with write_lock:
                    with output_jsonl.open("a", encoding="utf-8") as fh:
                        for r in rows:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    all_rows.extend(rows)
                    usage_totals["prompt_tokens"] += usage["prompt_tokens"]
                    usage_totals["completion_tokens"] += usage["completion_tokens"]
                    done_count += 1
                    q_score = compute_question_score(rows)["score"]
                    if on_progress:
                        on_progress(done_count, total_count, q["question_id"], q_score)

        if pending:
            await asyncio.gather(*(_worker(q, a) for q, a in pending))

        return all_rows, usage_totals
