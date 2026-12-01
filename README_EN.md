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
| **🖥️ Desktop App** | Standalone native window, zero environment setup | [Download the Desktop App](https://shibing624.github.io/agentica/desktop/) (Homebrew recommended on macOS) |
| **⌨️ CLI Terminal** | Coding, debugging, and running parallel sessions in the terminal | [CLI installation & terminal guide](https://shibing624.github.io/agentica/getting-started/terminal) |
| **🌐 Local Web** | Browser workspaces and multiple accounts | [Web & Desktop](https://shibing624.github.io/agentica/advanced/gateway) |
| **📱 WeChat / IM** | Control this machine from WeChat, Feishu, WeCom, or Telegram | [WeChat & IM](https://shibing624.github.io/agentica/advanced/im) |
| **🐍 Python SDK & 📦 npm SDK** | Embedding agents in Python services or calling the gateway from Node / TypeScript | [Python Quickstart](https://shibing624.github.io/agentica/getting-started/quickstart) · [TypeScript SDK (`@agentica-ai/sdk`)](https://shibing624.github.io/agentica/advanced/gateway) |

macOS Homebrew one-line install (recommended — automatically clears quarantine, no manual `xattr` needed):

```bash
brew install --cask shibing624/tap/agentica
```

For model API keys, free starter models, and Docker self-hosting, see the **[Installation & Configuration Guide](https://shibing624.github.io/agentica/getting-started/installation)**.

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/agentica-web.png" width="820" alt="Agentica Desktop & Web UI" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/cli_snap.png" width="820" alt="Agentica CLI Terminal" />
</p>

---

## Why Agentica

### 1. 🏆 Same model, higher accuracy, half the time

Deeply tuned for open and frontier models alike — DeepSeek, OpenAI, Claude, ZhipuAI, Qwen, Kimi, Volcengine Ark, and local Ollama — swappable mid-session. Head-to-head against OpenAI Codex on the same model and public benchmarks:

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/benchmark-agentica-vs-codex.png" width="880" alt="Benchmark: Agentica vs Claude Code & OpenAI Codex" />
</p>

**A clean sweep on coding (Polyglot) and higher accuracy on data analysis (DABench) — in roughly half the wall-clock time and a third of the input tokens; on open-ended real-world tasks ([AgentIF-OneDay](https://arxiv.org/abs/2601.20613), 104 tasks, same `deepseek-v4-flash` backbone), Agentica scores `67.1` (0 crashes, 93.0% cache hit, `$0.033`/task), ahead of Claude Code (`66.9`), JIT-Agent (`63.8`), and Codex (`58.5`).** See the [Benchmark Report](https://shibing624.github.io/agentica/guides/benchmark).

### 2. 🤝 Coordinate multiple agents like a team

An agent can spin up fast read-only subagents to search code. `task` returns `run_id`, `child_session_id`, `transcript_path` and tool-output locators; use `get_task_result(run_id)` or `read_file(output_path)` later instead of stuffing the whole child transcript back into the main context. Long commands run with `execute(background=True)` and are inspected or awaited with `/ps` and `wait`. `/worktree` isolates branches when several terminals edit the same repository — with nothing extra to deploy. See [Subagent](https://shibing624.github.io/agentica/multi-agent/subagent).

### 3. 🧬 Learns your habits and your codebase

Your preferences and project facts are saved to long-term memory, and proven workflows are compiled into reusable `SKILL.md` playbooks so you never have to repeat the same instructions. See [Memory](https://shibing624.github.io/agentica/concepts/memory) and [Skills](https://shibing624.github.io/agentica/advanced/skills).

### 4. 🧠 Built for long sessions that never lose the plot

Large outputs automatically spill to disk. At the single trigger line `min(compact_token_limit, window × 95%)`, old tool results are pruned to head and tail; the current window is kept only if that drops usage below 50%, otherwise Agentica writes handover notes and opens a clean window. The full history stays searchable. See [Context Management](https://shibing624.github.io/agentica/advanced/compression).

### 5. 📱 Step away from your desk and keep directing from your phone

Link WeChat (scan a QR code), Feishu, WeCom, Telegram, QQ, DingTalk, or Slack with no public IP required. Check running terminal sessions, send instructions into any window, or ask your assistant to coordinate them for you. See the [Gateway & IM Guide](https://shibing624.github.io/agentica/advanced/gateway).

---

## How It Compares

| | Agentica | Claude Code | Codex CLI |
|---|---|---|---|
| **Surfaces** | ✅ Desktop App + CLI + Local Web + Mobile IM | CLI / IDE | CLI |
| **Models** | ✅ Any provider, switch anytime (cloud or local Ollama) | Claude only | OpenAI only |
| **Multi-session teamwork** | ✅ Subagents + background commands + worktree branch isolation | ❌ | ❌ |
| **Long-term memory & evolving skills** | ✅ Auto memory + experience compiled into Skills | ❌ | ❌ |
| **SDKs for developers** | ✅ Python SDK (`agentica`) + npm (`@agentica-ai/sdk`) | Partial (Claude-only) | ❌ |
| **Open source** | ✅ Apache 2.0 | ❌ | ✅ |

---

## Documentation & Examples

- **Documentation site**: **https://shibing624.github.io/agentica**
- **Popular guides**: [Download the Desktop App](https://shibing624.github.io/agentica/desktop/) · [Installation & Configuration](https://shibing624.github.io/agentica/getting-started/installation) · [Web & IM](https://shibing624.github.io/agentica/advanced/gateway) · [CLI Terminal](https://shibing624.github.io/agentica/getting-started/terminal) · [Python SDK Quickstart](https://shibing624.github.io/agentica/getting-started/quickstart)
- **Runnable examples**: [examples/](https://github.com/shibing624/agentica/tree/main/examples) (basics, multi-agent patterns, MCP, and end-to-end applications)
- **Developer internals**: [Architecture & Execution Engine](https://shibing624.github.io/agentica/introduction/architecture)

---

## 🔥 News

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
