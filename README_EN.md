<p align="center">
  <a href="https://github.com/shibing624/agentica">
    <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/logo.png" height="150" alt="Agentica Logo">
  </a>
</p>

<h1 align="center">Agentica</h1>

<p align="center"><b>Your all-in-one AI workspace running on your own machine.</b><br />Work from the Desktop App, CLI Terminal, Local Web, or Mobile IM — with memory and skills that get sharper the more you use them, plus Python & TypeScript SDKs.</p>

<h3 align="center">
  <a href="https://shibing624.github.io/agentica/desktop/">⬇️ Download Desktop App</a>
  &nbsp;·&nbsp;
  <a href="https://shibing624.github.io/agentica">📖 Documentation</a>
</h3>

<p align="center">Ready to run on macOS · Windows · Linux — your data and memory stay on your machine</p>

<p align="center">
  <a href="https://badge.fury.io/py/agentica"><img src="https://badge.fury.io/py/agentica.svg" alt="PyPI version" /></a>
  <a href="https://github.com/shibing624/agentica"><img src="https://img.shields.io/github/stars/shibing624/agentica?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/shibing624/agentica/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License Apache 2.0" /></a>
  <a href="#community--support"><img src="https://img.shields.io/badge/wechat-group-green.svg?logo=wechat" alt="Wechat Group" /></a>
</p>

<p align="center"><a href="https://github.com/shibing624/agentica/blob/main/README.md">简体中文</a> | English</p>

https://github.com/user-attachments/assets/39fb961e-3979-4629-a87d-81dce9196597

---

## Pick How You Work

Every surface shares the same local memory, skills, and session history on your machine.

| Product | Best for | Get started |
|---|---|---|
| **🖥️ Desktop App** | Standalone native window, zero environment setup | [Download the Desktop App](https://shibing624.github.io/agentica/desktop/) |
| **⌨️ CLI Terminal** | Coding, debugging, and running parallel sessions in the terminal | [CLI installation & terminal guide](https://shibing624.github.io/agentica/getting-started/terminal) |
| **🌐 Local Web** | Browser workspaces and multiple accounts | [Web & Desktop](https://shibing624.github.io/agentica/advanced/gateway) |
| **📱 WeChat / IM** | Control this machine from WeChat, Feishu, WeCom, or Telegram | [WeChat & IM](https://shibing624.github.io/agentica/advanced/im) |
| **🐍 Python SDK v2 & 📦 npm SDK** | Four-layer Python SDK (`create_model`, `run`/`stream`/`Event`, `Middleware`, `Toolsets`, `Presets`, `agentica-contrib-tools`) or TypeScript client | [Python Quickstart](https://shibing624.github.io/agentica/getting-started/quickstart) · [SDK v2 Spec](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md) · [TypeScript SDK (`@agentica-ai/sdk`)](https://shibing624.github.io/agentica/advanced/gateway) |

<p align="center">
  <a href="https://shibing624.github.io/agentica/desktop/">
    <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/agentica-web.png" width="820" alt="Agentica Desktop & Web UI" />
  </a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/cli_snap.png" width="820" alt="Agentica CLI Terminal" />
</p>

---

## Why Agentica

### 1. 🏆 Same model, higher accuracy, half the time

Deeply tuned for open and frontier models alike — DeepSeek, OpenAI, Claude, Gemini, ZhipuAI, Qwen, Kimi, Volcengine Ark, and local Ollama — swappable mid-session. Head-to-head against OpenAI Codex on the same model and public benchmarks:

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/benchmark-agentica-vs-codex.png" width="880" alt="Benchmark: Agentica vs Claude Code & OpenAI Codex" />
</p>

See the [Benchmark Report](https://shibing624.github.io/agentica/guides/benchmark).

### 2. 🤝 Parallel work that stays out of your way

Delegate research into parallel subtasks, run long commands in the background with automatic progress reports, monitor multi-day experiments with `agentica watch --structured` + `supervise` instead of waking a model every hour, and isolate branches when working across multiple windows on the same repo. See [Subagent](https://shibing624.github.io/agentica/multi-agent/subagent) and [Long-running task monitoring](https://shibing624.github.io/agentica/guides/long_running_tasks).

### 3. 🧬 Learns your habits, never loses the plot

Your preferences, project context, and hard-won workflows are saved into long-term memory and reusable skills, while long tasks automatically summarize and hand over across context windows without losing progress. See [Memory](https://shibing624.github.io/agentica/concepts/memory) · [Skills](https://shibing624.github.io/agentica/advanced/skills) · [Context Management](https://shibing624.github.io/agentica/advanced/compression).

### 4. 📱 Keep directing from your phone away from your desk

Link WeChat with a QR code (plus Feishu, WeCom, Telegram, QQ, DingTalk, and Slack) to check running tasks and message your local machine from anywhere. See [WeChat & IM](https://shibing624.github.io/agentica/advanced/im).

---

## How It Compares

| | Agentica | Claude Code | Codex CLI |
|---|---|---|---|
| **Surfaces** | ✅ Desktop App + CLI + Local Web + Mobile IM | CLI / IDE | CLI |
| **Models** | ✅ Any provider, switch anytime (cloud or local Ollama) | Claude only | OpenAI only |
| **Multi-session teamwork** | ✅ Subagents + background commands + long-running supervision + worktree branch isolation | ❌ | ❌ |
| **Long-term memory & evolving skills** | ✅ Auto memory + experience compiled into Skills | ❌ | ❌ |
| **SDKs for developers** | ✅ Python SDK (`agentica`) + npm (`@agentica-ai/sdk`) | Partial (Claude-only) | ❌ |
| **Open source** | ✅ Apache 2.0 | ❌ | ✅ |

---

## Python SDK v2 at a Glance

Lean core with zero heavy eager imports, cleanly layered (`agentica.llm` → `agentica.run` → `middleware`/`toolsets`/`sessions`/`sandbox` → `presets`), plus optional third-party tools in `agentica-contrib-tools`:

```python
import asyncio
from agentica import Agent, run, stream, RunOptions
from agentica.presets import coding_agent
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent

async def main():
    # 1) Minimal Agent + run()
    res = await run(
        Agent(model="openai:gpt-4o-mini", instructions="Be concise."),
        "Explain prompt caching in one sentence.",
        options=RunOptions(max_turns=5),
    )
    print(res.content)

    # 2) Composable preset + typed Event stream
    coder = coding_agent(model="deepseek:deepseek-chat", work_dir=".", permission="auto")
    async for ev in stream(coder, "Summarize the repository layout"):
        match ev:
            case TextDeltaEvent(delta=t):
                print(t, end="", flush=True)
            case ToolCallStartEvent(name=n):
                print(f"\n[tool] {n}")

asyncio.run(main())
```

See the single-page spec in [`docs/SDK_V2_SPEC.md`](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md) and optional integrations in [`contrib-tools/README.md`](https://github.com/shibing624/agentica/blob/main/contrib-tools/README.md).

---

## Documentation & Examples

- **Documentation site**: **https://shibing624.github.io/agentica**
- **Popular guides**: [Download the Desktop App](https://shibing624.github.io/agentica/desktop/) · [Installation & Configuration](https://shibing624.github.io/agentica/getting-started/installation) · [Web & IM](https://shibing624.github.io/agentica/advanced/gateway) · [CLI Terminal](https://shibing624.github.io/agentica/getting-started/terminal) · [Long-running tasks](https://shibing624.github.io/agentica/guides/long_running_tasks) · [Python SDK v2 Quickstart](https://shibing624.github.io/agentica/getting-started/quickstart) · [SDK v2 Spec](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md)
- **Runnable examples**: [examples/](https://github.com/shibing624/agentica/tree/main/examples) (basics, middleware/toolsets, multi-agent patterns, MCP, and end-to-end applications)
- **Developer internals**: [Architecture & Execution Engine](https://shibing624.github.io/agentica/introduction/architecture) · [Public API Contract](https://github.com/shibing624/agentica/blob/main/docs/API.md)

---

## 🔥 News

- [2026/12/28] **v1.7.1**: Native Gemini protocol support (`GeminiModel`), multi-image `analyze_image`, and MCP import from Claude Code, Codex, Kimi Code, ZCode, and Antigravity. Web and Desktop add multi-turn subagent threads, full-text search across thinking and tool records, a CodeMirror source preview, and multi-image lightbox navigation. Also fixes a path traversal in `AirflowTool`. See [Release-v1.7.1](https://github.com/shibing624/agentica/releases/tag/v1.7.1)
- [2026/12/25] **v1.7.0**: Layered SDK v2 built around `create_model`, `run` / `stream`, typed `Event`s, `Middleware`, and `Toolset`s. CLI, Gateway, ACP, and Cron move to v2, and third-party tools now ship in `agentica-contrib-tools`. See [Release-v1.7.0](https://github.com/shibing624/agentica/releases/tag/v1.7.0)
- [2026/12/16] **v1.6.6**: `task` now starts a writable `worker` by default, with background runs, `send_input` follow-ups, and `report_to_parent`. Each parent session allows 8 concurrent subagents by default, up to 16. Long-running work uses `supervise` and `agentica watch --structured` instead of hourly model wakeups. Web and Desktop add workspace pinning, unchanged-line expansion in diffs, and links between background-terminal reports and subagent details. See [Release-v1.6.6](https://github.com/shibing624/agentica/releases/tag/v1.6.6)
- [2026/11/19] **v1.6.1**: A browser tab in the right panel, uploads up to 1GB of any file type, one session catalog and one log reader, and compaction that prunes once at the window line. See [Release-v1.6.1](https://github.com/shibing624/agentica/releases/tag/v1.6.1)
- [2026/11/12] **v1.5.2**: Web and Desktop background jobs and automations, a shared question card with live thinking, and `agentica watch` for long jobs outside this process. See [Release-v1.5.2](https://github.com/shibing624/agentica/releases/tag/v1.5.2)
- [2026/11/04] **v1.5.1**: Standalone `agentica-gateway` package released in lockstep with `agentica`; updated macOS / Windows / Linux Desktop installers, PyPI packages, and npm `@agentica-ai/sdk`. See [Release-v1.5.1](https://github.com/shibing624/agentica/releases/tag/v1.5.1)
- [2026/10/22] **v1.5.0**: Langfuse 5 request tracing, full-window history replay, cross-provider fallback with tool history intact, and provider-calibrated context compression. See [Release-v1.5.0](https://github.com/shibing624/agentica/releases/tag/v1.5.0)
- [2026/10/15] **v1.4.17**: Built-in image analysis, automatic retry on empty gateway replies, and cleaner internal package layout. See [Release-v1.4.17](https://github.com/shibing624/agentica/releases/tag/v1.4.17)
- [2026/09/15] **v1.4.16**: Zero-cost context window rollover with full-session search and optional CLI hooks. See [Release-v1.4.16](https://github.com/shibing624/agentica/releases/tag/v1.4.16)
- Earlier releases: [GitHub Releases](https://github.com/shibing624/agentica/releases) · [CHANGELOG.md](https://github.com/shibing624/agentica/blob/main/CHANGELOG.md)

---

## Community & Support

> If Agentica helps you, please give it a ⭐ Star so more people can find it!

- **Issues & Feature Requests** — [GitHub Issues](https://github.com/shibing624/agentica/issues)
- **WeChat Group** — Add `xuming624` on WeChat with note `llm` to join the community group

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="WeChat group QR code" />

## Citation

If you use Agentica's self-evolution or skill admission in research, please cite:

> Shang, L., Xu, M., Sun, Y., Xia, T., Hu, L., Xu, L., & Zheng, N. (2026). *When Self-Evolution Backfires: Pre-Commit Gating against Skill Contamination in LLM Agents*. arXiv:2608.05810. https://arxiv.org/abs/2608.05810

BibTeX:

```bibtex
@misc{shang2026selfevolution,
  title         = {When Self-Evolution Backfires: Pre-Commit Gating against Skill Contamination in LLM Agents},
  author        = {Shang, Linfang and Xu, Ming and Sun, Yiding and Xia, Tianle and Hu, Lingxiang and Xu, Lan and Zheng, Ning},
  year          = {2026},
  eprint        = {2608.05810},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2608.05810}
}
```

The software itself. One agent harness: the local workspace (Desktop, CLI, Web, IM) and the Python and TypeScript SDKs embedded in a service:

> Xu, M. (2026). Agentica: An Agent Harness and All-in-One AI Workspace. GitHub. https://github.com/shibing624/agentica

```bibtex
@misc{xu2026agentica,
  author    = {Xu, Ming},
  title     = {Agentica: An Agent Harness and All-in-One AI Workspace},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/shibing624/agentica}
}
```

A [CITATION.cff](https://github.com/shibing624/agentica/blob/main/CITATION.cff) is also available in the repo root.

## License

[Apache License 2.0](https://github.com/shibing624/agentica/blob/main/LICENSE)

## Contributing

Contributions welcome! See [CONTRIBUTING.md](https://github.com/shibing624/agentica/blob/main/CONTRIBUTING.md).

## Acknowledgements

- [phidatahq/phidata](https://github.com/phidatahq/phidata)
- [openai/openai-agents-python](https://github.com/openai/openai-agents-python)
