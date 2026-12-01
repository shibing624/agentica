# AgentIF-OneDay Benchmark (`evaluation/agent_benchmark`)

Evaluates Agentica (`DeepAgent`) on [AgentIF-OneDay](https://arxiv.org/abs/2601.20613) (104 real-world tasks, 767 weighted rubrics) and compares performance, token usage, and per-case API cost directly against published harness baselines from [JIT-Agent](https://arxiv.org/abs/2608.25593) (Table 3: Claude Code, Codex, OpenCode, Hermes, NanoBot, JIT-Agent).

## Directory Layout

- `evaluation/data/agentif_oneday/` (**gitignored**) — `data.jsonl` and Hugging Face attachments (`Attachments/Questions/`, `Attachments/Reference_answer/`).
- `evaluation/agent_benchmark/outputs/` (**gitignored**) — per-run task workdirs, collected deliverable files, `answers.jsonl`, `rollouts.jsonl`, `judge_*.jsonl`, `summary.json`, `summary.md`.
- `evaluation/agent_benchmark/results/` — lightweight published summary copies (`summary.json` / `summary.md`) if you choose to commit them.

## Alignment with Papers

- **Scoring formula** (`judge.py`): exact Eq. (1)–(2) from AgentIF-OneDay (arXiv:2601.20613):
  \[
  s_i = \frac{\max(0, S_i^+ - S_i^-)}{S_i^{\max}}, \qquad \text{Score}_{\text{final}} = \frac{100}{N}\sum_{i=1}^{N} s_i
  \]
- **Judge prompt & model**: official batch-scoring rubric prompt from `xbench-ai/AgentIF-OneDay` with multimodal file/HTML screenshot parsing, defaulting to `gemini-3.1-pro` (aligned with the paper's `Gemini-3-Pro` judge).
- **Backbone & Vision**: defaults to `deepseek-v4-flash` on Venus (`http://v2.open.venus.oa.com/llmproxy/v1`) plus `gemini-3.5-flash` for `analyze_image` (configurable via `--vision-model`, e.g., `gpt-4o`, `doubao-seed-2-0-lite-260428`, or `none`).

## Quick Start

```bash
# 1. Dry-run pipeline verification (no API calls)
python evaluation/agent_benchmark/run.py --dry-run

# 2. Download full AgentIF-OneDay dataset + attachments into evaluation/data/agentif_oneday/
python evaluation/agent_benchmark/run.py --download-only

# 3. Smoke run (3 tasks, rollout + multimodal judge)
python evaluation/agent_benchmark/run.py --question-ids taskif_2,taskif_10,taskif_1

# 4. Pure-local attachment subset (38 tasks, zero web-search variance)
python evaluation/agent_benchmark/run.py --local-only --max-samples 0 --concurrency 3 \
  --resume --output-dir evaluation/agent_benchmark/outputs/ds-v4-flash-local38

# 5. Full 104-task run (with checkpoint resume)
python evaluation/agent_benchmark/run.py --max-samples 0 --concurrency 3 \
  --resume --output-dir evaluation/agent_benchmark/outputs/ds-v4-flash-full104

# 6. Re-score existing answers with another judge model
python evaluation/agent_benchmark/run.py --judge-only \
  --output-dir evaluation/agent_benchmark/outputs/ds-v4-flash-full104 \
  --judge-model gemini-3.1-pro
```
