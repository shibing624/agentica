# Agentica 是什么

**Agentica** 是一套开箱即用的本地 AI 智能体工作台：CLI 终端、本地 Web、桌面 App、手机微信/IM。嵌进自己的 Python 项目见「开发」里的 [5 分钟上手 (SDK)](../getting-started/quickstart.md)。

## 怎么用

| 使用方式 | 适合谁 | 怎么启动 |
|---|---|---|
| **CLI 终端 (`agentica`)** | 日常写代码、查 Bug、重构、跑测试 | `uv tool install agentica` → `agentica` |
| **本地 Web / 桌面端 (`agentica-gateway`)** | 喜欢图形界面、查看可视化执行轨迹、多账号管理 | `uv tool install "agentica[gateway]"` → `agentica-gateway`（或直接装 Desktop App）。见 [Web 与桌面端](../advanced/gateway.md) |
| **手机微信 / IM** | 出门后在微信、飞书、企微或 Telegram 里接着管本机上的会话 | 网关跑起来后按 [微信与 IM](../advanced/im.md) 接入 |
| **Python SDK** | 在自己的服务或脚本里构建智能体 | [5 分钟上手 (SDK)](../getting-started/quickstart.md) |

在默认配置下，CLI、Web 和桌面端共用同一个 `~/.agentica` 目录：你在终端里配好的模型（`config.yaml`）、积累的长期记忆（`MEMORY.md` / `AGENTS.md`）、安装的技能（`skills/`）和聊过的会话历史，打开网页或桌面端都在。

## 为什么选择 Agentica？

- **不绑定单一模型厂商** — 支持 OpenAI、Claude、Gemini、DeepSeek、智谱（含免费模型 `glm-4.7-flash`）、通义千问、Kimi、火山引擎豆包、Ollama 本地模型等，终端里敲 `/model` 随时切换，还能给子任务单配便宜的 `auxiliary_model`，给线上配 `fallback_models` 自动容灾。
- **长对话不失忆、不爆窗口** — 超大命令输出自动存文件，窗口吃紧时自动清理早期工具结果，满窗时自动把目标和进度整理进 `<session>.notes.md` 并开启新窗口，原始对话随时可通过 `search_session` 查回。
- **多会话像团队一样配合** — `task` 默认启动可写的 `worker`，继承当前主模型和可隔离的工具；`task(background=True)` 立即返回，用 `send_input(agent_id, message)` 中途纠偏或结束后追问，用 `get_task_result` / `stop_task` 取结果和停止。轻量只读调查显式选 `subagent_type="explore"`。必须活过当前进程的命令用 `execute(background=True)`，多天实验用 `supervise` 与 `agentica watch --structured`。共用同一个仓库时用 `/worktree` 隔离分支。详见 [Subagent](../multi-agent/subagent.md)。
- **人离开电脑也能管** — 开启 Gateway 后，在微信、飞书、企微或 Telegram 里直接发指令就会落到本机绑定的项目会话：会话正开在终端里就注入那个终端跑，没开就由网关在后台跑并写进同一份会话日志；`/session` 换会话（`/session all` 看较早/归档）、`/project` 换项目、`/cancel` 中止，审批和追问会推一张免登录的 `/c/<token>` 卡片到手机。

## 与其他工具/框架的对比

| 特性 | Agentica | Claude Code / Codex CLI | LangChain / CrewAI |
|------|----------|-------------------------|--------------------|
| **模型选择** | 多厂商自由切换 + 本地 Ollama | 绑定单一厂商 | 多厂商 |
| **开箱即用 CLI + Web + Desktop** | ✅ 三端共用本地状态 | 仅 CLI / 专属客户端 | ❌ 需自行开发前端 |
| **微信 / 飞书 / 企微手机直连** | ✅ 内置 Gateway，无需公网 IP | ❌ | ❌ |
| **跨终端多会话协作** | ✅ 可写 `worker`、后台子代理、`supervise`、`/worktree` | 仅会话内子任务 | 仅代码内编排 |
| **Python SDK 可嵌入** | ✅ 原生 async/sync，极简面向对象 API | 部分或无 | ✅（但抽象层较重） |
| **开源协议** | Apache 2.0 | 部分开源 | MIT / Apache |

## 下一步

- [安装与配置](../getting-started/installation.md) — 安装 CLI 或 Web，配好第一个 API Key
- [CLI 终端指南](../getting-started/terminal.md) — 终端交互、斜杠命令与多任务用法
- [Web 与桌面端](../advanced/gateway.md) — 本地网页与桌面应用
- [架构与内部实现（开发者选读）](architecture.md) — 深入了解执行循环与上下文压缩的底层机制
