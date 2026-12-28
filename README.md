<p align="center">
  <a href="https://github.com/shibing624/agentica">
    <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/logo.png" height="150" alt="Agentica Logo">
  </a>
</p>

<h1 align="center">Agentica</h1>

<p align="center"><b>跑在你自己电脑上的全能 AI 工作台。</b><br />桌面端、CLI 终端、本地网页、手机微信随时开干，记忆与技能越用越熟 —— 同时提供 Python & TypeScript SDK。</p>

<h3 align="center">
  <a href="https://shibing624.github.io/agentica/desktop/">⬇️ 下载桌面版 Desktop App</a>
  &nbsp;·&nbsp;
  <a href="https://shibing624.github.io/agentica">📖 使用文档</a>
</h3>

<p align="center">macOS · Windows · Linux 开箱即用，数据与记忆留在你自己的电脑上</p>

<p align="center">
  <a href="https://badge.fury.io/py/agentica"><img src="https://badge.fury.io/py/agentica.svg" alt="PyPI version" /></a>
  <a href="https://github.com/shibing624/agentica"><img src="https://img.shields.io/github/stars/shibing624/agentica?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/shibing624/agentica/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License Apache 2.0" /></a>
  <a href="#社区与支持"><img src="https://img.shields.io/badge/wechat-group-green.svg?logo=wechat" alt="Wechat Group" /></a>
</p>

<p align="center">简体中文 | <a href="https://github.com/shibing624/agentica/blob/main/README_EN.md">English</a></p>

https://github.com/user-attachments/assets/39fb961e-3979-4629-a87d-81dce9196597

---

## 选择你的使用方式

同一套本地记忆、技能和会话记录，在哪一端打开都能接着聊。

| 产品 | 适合谁 | 立即开始 |
|---|---|---|
| **🖥️ Desktop App（桌面端）** | 想要独立窗口应用，零环境配置、打开即用 | [下载桌面版](https://shibing624.github.io/agentica/desktop/) |
| **⌨️ CLI 终端** | 在终端里写代码、查 Bug、开多个窗口并行干活 | [CLI 安装与终端指南](https://shibing624.github.io/agentica/getting-started/terminal) |
| **🌐 本地 Web** | 浏览器里管多工作区、多账号 | [Web 与桌面端](https://shibing624.github.io/agentica/advanced/gateway) |
| **📱 手机微信 / IM** | 用微信、飞书、企微、Telegram 远程指挥本机 | [微信与 IM](https://shibing624.github.io/agentica/advanced/im) |
| **🐍 Python SDK v2 & 📦 npm SDK** | 四层正交 Python SDK（`create_model`、`run`/`stream`/`Event`、`Middleware`、`Toolsets`、`Presets`、`agentica-contrib-tools`）或 TypeScript 客户端 | [Python SDK 快速上手](https://shibing624.github.io/agentica/getting-started/quickstart) · [SDK v2 规范](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md) · [TypeScript SDK (`@agentica-ai/sdk`)](https://shibing624.github.io/agentica/advanced/gateway) |

<p align="center">
  <a href="https://shibing624.github.io/agentica/desktop/">
    <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/agentica-web.png" width="820" alt="Agentica Desktop & Web UI" />
  </a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/cli_snap.png" width="820" alt="Agentica CLI 终端" />
</p>

---

## 为什么选 Agentica

### 1. 🏆 同一个模型，更准、更快、更省钱

对 DeepSeek、智谱、通义千问、Kimi、豆包以及 OpenAI、Claude、Gemini 等模型深度适配，会话中随时切换。和 OpenAI Codex 用同一个模型跑同一批公开题库：

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/benchmark-agentica-vs-codex.png" width="880" alt="Benchmark: Agentica vs Claude Code & OpenAI Codex" />
</p>

详见 [评测报告](https://shibing624.github.io/agentica/guides/benchmark)。

### 2. 🤝 多任务并行，不卡住你的主对话

复杂调研可以分派子任务并行推进，长命令放到后台跑并自动汇报结果，多天实验可用 `agentica watch --structured` + `supervise` 做事件驱动监控而不是每小时唤醒模型，多窗口同时改同一个仓库还能自动隔离分支，互不干扰。详见 [Subagent](https://shibing624.github.io/agentica/multi-agent/subagent) 与 [长程任务监控](https://shibing624.github.io/agentica/guides/long_running_tasks)。

### 3. 🧬 越用越懂你，聊再久也不忘事

你的习惯、项目背景和踩过的坑会自动沉淀为长期记忆与可复用技能（Skill）；长对话与超长输出也会自动交接和检索，换窗不丢进度。详见 [记忆系统](https://shibing624.github.io/agentica/concepts/memory) · [Skills](https://shibing624.github.io/agentica/advanced/skills) · [上下文管理](https://shibing624.github.io/agentica/advanced/compression)。

### 4. 📱 人离开电脑，手机微信接着管

个人微信扫码即连（也支持飞书、企业微信、Telegram、QQ、钉钉、Slack），出门在外也能用手机查看任务进展并远程指挥本机。详见 [微信与 IM](https://shibing624.github.io/agentica/advanced/im)。

---

## 和其它工具对比

| | Agentica | Claude Code | Codex CLI |
|---|---|---|---|
| **产品形态** | ✅ Desktop App + CLI + 本地 Web + 手机 IM | CLI / IDE | CLI |
| **模型选择** | ✅ 多厂商自由切换（国产 / 海外 / 本地 Ollama） | 仅 Claude | 仅 OpenAI |
| **多会话组队协作** | ✅ 子任务 + 后台进程 + 长程监控 + Worktree 分支隔离 | ❌ | ❌ |
| **长期记忆与自进化技能** | ✅ 自动记忆 + 经验沉淀为 Skill | ❌ | ❌ |
| **SDK 二次开发** | ✅ Python SDK (`agentica`) + npm (`@agentica-ai/sdk`) | 部分（绑定 Claude） | ❌ |
| **开源协议** | ✅ Apache 2.0 | ❌ | ✅ |

---

## Python SDK v2 速览

核心包极简零重依赖，四层正交（`agentica.llm` → `agentica.run` → `middleware`/`toolsets`/`sessions`/`sandbox` → `presets`），第三方集成工具独立为可选包 `agentica-contrib-tools`：

```python
import asyncio
from agentica import Agent, run, stream, RunOptions
from agentica.presets import coding_agent
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent

async def main():
    # 1) 轻量 Agent + run()
    res = await run(
        Agent(model="openai:gpt-4o-mini", instructions="Be concise."),
        "用一句话解释 Prompt Caching",
        options=RunOptions(max_turns=5),
    )
    print(res.content)

    # 2) 开箱即用的 Preset + 强类型 Event 流
    coder = coding_agent(model="deepseek:deepseek-chat", work_dir=".", permission="auto")
    async for ev in stream(coder, "总结当前仓库的目录结构"):
        match ev:
            case TextDeltaEvent(delta=t):
                print(t, end="", flush=True)
            case ToolCallStartEvent(name=n):
                print(f"\n[tool] {n}")

asyncio.run(main())
```

完整单页契约见 [`docs/SDK_V2_SPEC.md`](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md)，第三方工具见 [`contrib-tools/README.md`](https://github.com/shibing624/agentica/blob/main/contrib-tools/README.md)。

---

## 文档与示例

- **完整文档站**：**https://shibing624.github.io/agentica**
- **快速入口**：[下载桌面版](https://shibing624.github.io/agentica/desktop/) · [安装与配置](https://shibing624.github.io/agentica/getting-started/installation) · [Web 与桌面端](https://shibing624.github.io/agentica/advanced/gateway) · [微信与 IM](https://shibing624.github.io/agentica/advanced/im) · [CLI 终端](https://shibing624.github.io/agentica/getting-started/terminal) · [长程任务监控](https://shibing624.github.io/agentica/guides/long_running_tasks) · [Python SDK v2 快速上手](https://shibing624.github.io/agentica/getting-started/quickstart) · [SDK v2 速查规范](https://github.com/shibing624/agentica/blob/main/docs/SDK_V2_SPEC.md)
- **代码示例库**：[examples/](https://github.com/shibing624/agentica/tree/main/examples)（基础用法、Middleware/Toolsets、多智能体编排、MCP 与完整行业应用）
- **开发者选读**：[架构设计与内部实现](https://shibing624.github.io/agentica/introduction/architecture) · [Public API 合约](https://github.com/shibing624/agentica/blob/main/docs/API.md)

---

## 🔥 News

- [2026/12/28] **v1.7.1**：新增原生 Gemini 协议（`GeminiModel`）；`analyze_image` 支持一次分析多张图片；MCP 可从 Claude Code、Codex、Kimi Code、ZCode、Antigravity 导入。Web / Desktop 新增子智能体多轮对话、覆盖思考与工具记录的全文搜索、CodeMirror 源码预览和多图切换预览，并修复 `AirflowTool` 路径穿越。详见 [Release-v1.7.1](https://github.com/shibing624/agentica/releases/tag/v1.7.1)
- [2026/12/25] **v1.7.0**：SDK v2 分层架构，统一使用 `create_model`、`run` / `stream`、强类型 `Event`、`Middleware` 与 `Toolset`；CLI、Gateway、ACP 和 Cron 同步迁移，第三方工具拆分到 `agentica-contrib-tools`。详见 [Release-v1.7.0](https://github.com/shibing624/agentica/releases/tag/v1.7.0)
- [2026/12/16] **v1.6.6**：`task` 默认启动可写的 `worker`，支持后台执行、`send_input` 追问和 `report_to_parent` 汇报；每个父会话并发默认 8、最高 16。长程任务用 `supervise` 与 `agentica watch --structured` 做事件驱动监控。Web / Desktop 补齐工作区置顶、Diff 展开未变更行，以及后台终端和子代理详情的互相跳转。详见 [Release-v1.6.6](https://github.com/shibing624/agentica/releases/tag/v1.6.6)
- [2026/11/19] **v1.6.1**：右侧栏浏览器标签、上传放宽到 1GB 且不限类型、会话目录与日志读法收敛到一处、压缩只在换窗线上修剪一次。详见 [Release-v1.6.1](https://github.com/shibing624/agentica/releases/tag/v1.6.1)
- [2026/11/12] **v1.5.2**：Web / Desktop 后台任务与自动化任务、提问卡与实时思考，以及用 `agentica watch` 跟踪本机之外的长任务。详见 [Release-v1.5.2](https://github.com/shibing624/agentica/releases/tag/v1.5.2)
- [2026/11/04] **v1.5.1**：Web 与桌面端后端独立为 `agentica-gateway` 包并与 `agentica` 同版本发布；桌面端 macOS / Windows / Linux 安装包、PyPI 与 npm `@agentica-ai/sdk` 同步更新。详见 [Release-v1.5.1](https://github.com/shibing624/agentica/releases/tag/v1.5.1)
- [2026/10/22] **v1.5.0**：Langfuse 5 全链路追踪升级；长会话历史完整重放与跨模型切换保留工具记录；按模型实测 token 校准上下文压缩。详见 [Release-v1.5.0](https://github.com/shibing624/agentica/releases/tag/v1.5.0)
- [2026/10/15] **v1.4.17**：内置看图工具；网关空回复自动重试；目录结构收敛，公开导入保持兼容。详见 [Release-v1.4.17](https://github.com/shibing624/agentica/releases/tag/v1.4.17)
- [2026/09/15] **v1.4.16**：上下文满窗改为零成本换窗并保留全文检索；CLI 支持外部 Hooks。详见 [Release-v1.4.16](https://github.com/shibing624/agentica/releases/tag/v1.4.16)
- 更早版本记录见 [Releases](https://github.com/shibing624/agentica/releases) 与 [CHANGELOG.md](https://github.com/shibing624/agentica/blob/main/CHANGELOG.md)。

---

## 社区与支持

> 如果 Agentica 帮到了你，欢迎点个 ⭐ Star，让更多人看到！

- **问题反馈与建议** — [GitHub Issues](https://github.com/shibing624/agentica/issues)
- **微信交流群** — 添加微信号 `xuming624`，备注 `llm` 加入技术交流群

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="微信群二维码" />

## 引用

如果您在研究中使用了 Agentica 的自进化与 skill 准入，请引用：

> Shang, L., Xu, M., Sun, Y., Xia, T., Hu, L., Xu, L., & Zheng, N. (2026). *When Self-Evolution Backfires: Pre-Commit Gating against Skill Contamination in LLM Agents*. arXiv:2608.05810. https://arxiv.org/abs/2608.05810

BibTeX：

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

软件本身。同一套 agent harness，既是本机工作台（Desktop、CLI、Web、IM），也是可嵌入线上服务的 Python 与 TypeScript SDK：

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

仓库根目录也提供了 [CITATION.cff](https://github.com/shibing624/agentica/blob/main/CITATION.cff)。

## 许可证

[Apache License 2.0](https://github.com/shibing624/agentica/blob/main/LICENSE)

## 贡献

欢迎贡献！请查看 [CONTRIBUTING.md](https://github.com/shibing624/agentica/blob/main/CONTRIBUTING.md)。

## 致谢

- [phidatahq/phidata](https://github.com/phidatahq/phidata)
- [openai/openai-agents-python](https://github.com/openai/openai-agents-python)
