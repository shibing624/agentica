# 评测

Agentica 与 Codex CLI 在同一套题目、同一套 pytest 上的对照。底模都是 `deepseek-v4-flash-official`，题集是 [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) 的 **Python 全量 34 题**（官方全榜 225 题含其它语言；本仓库 runner 只跑 Python 子集）。

判分在 harness 外面跑：对错、墙钟、crash、误报完成、误改文件都不读对方 TUI。原始机器输出仍在本地 `evaluation/code_benchmark/outputs/`（含 workdir，不入库）；GitHub 上只放 `summary.json` 和 `predictions.jsonl`。

![Agentica vs Claude Code & OpenAI Codex](https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/benchmark-agentica-vs-codex.png)

## Agentica vs Codex（coding）

两边质量打平：全对、0 crash、0 误报、0 误改。差距在效率——同一模型下 Agentica 更快、更少工具、更少 token，更省钱。

| 指标 | Agentica | Codex | 对比 |
|---|---|---|---|
| 准确率 | **34/34（100%）** | **34/34（100%）** | 平 |
| 平均墙钟 / 题 | **43.7s** | 68.6s | Agentica 快，Codex 慢 **1.57×** |
| 总墙钟 | **1486s** | 2332s | 25 min vs 39 min |
| tool calls | **139**（均 4.1） | 168（均 4.9） | Codex 多 **1.21×** |
| 输入 token | **1,236,109** | 2,848,928 | Codex 多 **2.30×** |
| 输出 token | **172,705** | 201,421 | Codex 多 **1.17×** |
| crash / timeout | **0/34** | **0/34** | 平 |
| 误报完成（声称 done 但 pytest 红） | **0/34** | **0/34** | 平 |
| 误改文件 | **0** | **0** | 平 |
| cache hit | 80.4% | 86.8% | 平 |

| 产品 | 跑次 | summary | predictions |
|---|---|---|---|
| **Agentica** | `20260819-195326-polyglot` | [summary.json](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260819-195326-polyglot/summary.json) | [predictions.jsonl](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260819-195326-polyglot/predictions.jsonl) |
| **Codex CLI** | `20260817-215956-polyglot` | [summary.json](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260817-215956-polyglot/summary.json) | [predictions.jsonl](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260817-215956-polyglot/predictions.jsonl) |

仓库内路径：`evaluation/code_benchmark/results/<run-id>/`。`summary.json` 的 `metrics` 与上表对应；`predictions.jsonl` 一行一题，含通过与否、墙钟、工具次数、token 和模型输出。

## 设定

- 模型：`deepseek-v4-flash-official`（思考开：Agentica `reasoning.effort=high`，Codex `model_reasoning_effort=high`）
- 题集：`--bench polyglot --language python --max-samples 0`（34 题）
- 裁判：题目目录里的 pytest（`--rootdir=. --noconftest`），两边同一条命令
- Agentica：`run.py --agent agentica`（默认 `--wire-api responses`；`agentica.presets.deep_agent()` 文件读写 + `execute`）
- Codex：`--agent codex --agent-timeout 600`（`codex exec --json`，隔离 `CODEX_HOME`）
- 串行、同一兼容端点；评测把 `AGENTICA_HOME` 指到输出目录，不写 `~/.agentica`

复现（key / base-url 自己导出，不要写进命令行）：

```bash
python evaluation/code_benchmark/run.py \
  --bench polyglot --max-samples 0 --language python \
  --agent agentica --model deepseek-v4-flash-official \
  --extra-body '{"reasoning": {"effort": "high"}}'

python evaluation/code_benchmark/run.py \
  --bench polyglot --max-samples 0 --language python \
  --agent codex --agent-timeout 600 --model deepseek-v4-flash-official
```

评测入口说明见 [`evaluation/code_benchmark/README.md`](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/README.md)。

## Data analysis（InfiAgent-DABench）

[InfiAgent-DABench](https://github.com/InfiAgent/InfiAgent) 的 DAEval **validation** 封闭题：给 CSV，agent 用 pandas / sklearn 算出 `@name[value]`。判分是精确匹配（浮点 1e-6），与官方 `eval_closed_form.py` 同口径。这是 **data analysis** 类别，不是 Polyglot 那种改代码 + pytest。

全量 **257 题**，同一模型、同一 Responses 接口、思考都是 `high`。Agentica 评测 agent 与 Polyglot 同一套；prompt 点名 CSV、禁止题面没要求的清洗、算出 `@tag` 立刻停。Agentica 更准、更快、更省钱。

| 指标 | Agentica | Codex CLI | 对比 |
|---|---|---|---|
| 准确率 | **220/257（85.6%）** | 215/257（83.66%） | Agentica +5 题 |
| 平均墙钟 / 题 | **12.6s** | 25.7s | Codex 慢 **2.04×** |
| 总墙钟 | **3241s** | 6609s | 54 min vs 110 min |
| crash / timeout | **0/257** | **0/257** | 平 |
| tool calls | **499**（均 1.9） | 861（均 3.4） | Codex 多 **1.73×** |
| 输入 token | **3,872,210** | 13,022,389 | Codex 多 **3.36×** |
| 输出 token | **277,427** | 420,075 | Codex 多 **1.51×** |
| cache hit | 77.5% | 90.5% | Codex 更高 |

| 产品 | 跑次 | summary | predictions |
|---|---|---|---|
| **Agentica** | `20260820-153724-dabench` | [summary.json](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260820-153724-dabench/summary.json) | [predictions.jsonl](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260820-153724-dabench/predictions.jsonl) |
| **Codex CLI** | `20260820-134628-dabench` | [summary.json](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260820-134628-dabench/summary.json) | [predictions.jsonl](https://github.com/shibing624/agentica/blob/main/evaluation/code_benchmark/results/20260820-134628-dabench/predictions.jsonl) |

```bash
python evaluation/code_benchmark/run.py \
  --bench dabench --max-samples 0 --agent agentica --wire-api responses \
  --model deepseek-v4-flash-official \
  --extra-body '{"reasoning": {"effort": "high"}}'

python evaluation/code_benchmark/run.py \
  --bench dabench --max-samples 0 --agent codex --agent-timeout 600 \
  --model deepseek-v4-flash-official \
  --extra-body '{"reasoning": {"effort": "high"}}'
```

## 真实开放任务（AgentIF-OneDay）

[AgentIF-OneDay](https://arxiv.org/abs/2601.20613) 全量 **104 题**（767 条加权评分项，覆盖办公、研究与日常生活中的文件交付、数据分析、检索与多步工作流）。按 [JIT-Agent](https://arxiv.org/abs/2608.25593) Table 3 的同底模对照口径，固定 `deepseek-v4-flash`（`reasoning_effort=high`），配合 `gemini-3.5-flash` 视觉回退与官方 `xbench-ai/AgentIF-OneDay` 多模态 Rubric 评分公式（`gemini-3.1-pro` 裁判，Eq.(1)–(2)）。

| Harness | 来源 | AgentIF-OneDay (↑) | 平均 Token / 题 (K) | 单题费用 (↓) |
|---|---|---|---|---|
| **Agentica (`deep_agent()`, n=104)** | 本机全量实测 | **67.1** | **1124.3**（中位数 498.3） | **$0.033** |
| Claude Code | JIT-Agent Table 3 | 66.9 | 808 | $0.114 |
| JIT-Agent | JIT-Agent Table 3 | 63.8 | 476 | $0.097 |
| Hermes | JIT-Agent Table 3 | 60.3 | 1000 | $0.142 |
| Codex | JIT-Agent Table 3 | 58.5 | 870 | $0.123 |
| NanoBot | JIT-Agent Table 3 | 53.1 | 1034 | $0.147 |
| OpenCode | JIT-Agent Table 3 | 48.1 | 950 | $0.135 |

- **运行统计（n=104）**：平均墙钟 `332.2s` | 平均工具调用 `40.7` 次 | **Prompt Cache 命中率 `93.0%`** | **0 crash / 1 timeout** | 有效文件交付 `86/104`
- **分维度成绩**：
  - 附件任务（n=62）：`65.35` ｜ 无附件任务（n=42）：`69.67`
  - Latent Instruction Inference（26）：`72.56` ｜ Open Workflow Execution（56）：`70.69` ｜ Iterative Refinement（22）：`51.49`
  - Life（18）：`79.71` ｜ Work（62）：`68.60` ｜ Study（24）：`53.74`
- **Token 构成与优化说明**：全量均值 `1124.3K` 主要受尾部超长任务拉高（中位数仅 `498.3K`，与 JIT-Agent 的 `476K` 接近）；因 `deepseek-v4-flash` 拥有 1M 窗口且前缀严格只追加，Cache 命中率高达 `93.0%`，实测单题费用仅 `$0.033`。对 1M 窗口模型开启 `compact_token_limit=160000`、`max_turns=65` 及预算耗尽前优雅收尾提示后，全量均值较无上限基线（`1485.7K`）下降 **24.3%**，超时题从 10 道降至 1 道，总分从 `64.1` 提升至 **`67.1`**。

结果归档：[summary_full104.json](https://github.com/shibing624/agentica/blob/main/evaluation/agent_benchmark/results/ds-v4-flash-full104/summary_full104.json) · [summary_full104.md](https://github.com/shibing624/agentica/blob/main/evaluation/agent_benchmark/results/ds-v4-flash-full104/summary_full104.md) · 评测入口见 [`evaluation/agent_benchmark/README.md`](https://github.com/shibing624/agentica/blob/main/evaluation/agent_benchmark/README.md)。

```bash
python evaluation/agent_benchmark/run.py --download-only
python evaluation/agent_benchmark/run.py \
  --max-samples 0 --concurrency 6 --resume \
  --model deepseek-v4-flash --vision-model gemini-3.5-flash \
  --judge-model gemini-3.1-pro \
  --task-timeout 1500 --max-turns 65 --compact-token-limit 160000 \
  --summary-tag full104 \
  --output-dir evaluation/agent_benchmark/outputs/ds-v4-flash-full104
```


