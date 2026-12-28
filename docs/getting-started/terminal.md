# CLI 终端指南 (`agentica`)

`agentica` 是开箱即用的交互式 AI 编程与研究终端。它默认挂载了文件读写、代码搜索、Shell 执行、联网搜索、长期记忆与子任务委派等全套工具。

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/cli_snap.png" width="700" alt="CLI Screenshot" />

---

## 一、快速启动

```bash
# 1. 在当前项目目录下进入交互模式（最常用）
cd /path/to/your-project
agentica

# 2. 单次提问，执行完直接退出（适合写进脚本）
agentica --query "用 Python 写一个快速排序"
agentica --query "检查当前目录的 git diff 有没有明显 bug" --print

# 3. 恢复上一次的会话（统一为 s_* ID 格式；支持传入序号、会话名或 ID 前缀，兼容历史 uuid4）
agentica resume s_a8c3f217

# 4. 临时指定某个已配置的模型 profile 启动
agentica --profile deepseek_pro

# 5. 查看或导入外部 MCP 服务（claude-code / codex / kimi-code / zcode / antigravity / all）
agentica mcp list
agentica mcp import --dry-run
agentica mcp import claude-code --defer-loading
```

---

## 二、日常交互技巧

### 1. 用 `@文件名` 把文件带进对话

在输入框中敲 `@`，按 `Tab` 键即可自动补全当前目录下的文件路径：

```text
> @main.py 这段代码有什么性能问题？
> @tests/test_agent.py 为什么这个测试会失败？帮我修好并跑通
```

### 2. 多行输入与常用快捷键

| 快捷键 | 作用 |
|--------|------|
| `Esc + Enter` | 换行（适合直接粘贴多行代码或报错栈） |
| `Tab` | 补全 `@文件路径` 或 `/斜杠命令` |
| `Ctrl+C` | 中止当前正在生成的回复；输入框为空时连按两次退出 |
| `Ctrl+D` | 连按两次退出 CLI（第一次只在状态栏提示，0.8 秒内再按一次才离开；退出时会打印本次会话的恢复命令 `agentica resume <id>`） |
| `↑` / `↓` / `Ctrl+R` | 浏览或搜索历史输入 |

---

## 三、斜杠命令速查

在交互终端里输入 `/` 即可看到命令提示，按常用场景分类如下：

### 会话与上下文管理

| 命令 | 用途 |
|---|---|
| `/new`（或 `/clear`） | 开启一个全新会话（旧会话自动保存，随时可 `/resume`） |
| `/rename <名称>` | 给当前会话起个好记的名字（如 `/rename 登录页重构`） |
| `/resume [名称\|序号\|all]` | 恢复历史会话；`/resume all` 可跨本机所有项目查找并恢复会话 |
| `/compact` | 手动将会话切换到一个干净的新上下文窗口，并自动将当前进度整理进 `<session>.notes.md` |
| `/history [tools [轮次]]` | 查看当前会话的问答记录；加 `tools` 可在分页器中查看完整的工具调用参数与输出 |
| `/trace [轮次]` | 查看每轮对话的耗时、Token 用量与工具调用统计 |
| `/export [analysis\|messages] [路径]` | 导出当前会话的完整 JSONL 日志、分析报告或纯问答 JSON |

### 模型、权限与配置

| 命令 | 用途 |
|---|---|
| `/model` / `/model <profile>` | 查看所有模型配置，或将当前项目切换到指定 profile（`/model --clear` 恢复默认） |
| `/permissions [read-only\|auto\|allow-all]` | 切换工具执行权限档位：`read-only`（读和联网直接跑，写文件/改状态的命令先询问）、`auto`（工作区内直接放行，其余先由模型审查、没把握再问你）、`allow-all`（全部放行） |
| `/config` / `/config set <k> <v>` | 查看或直接修改配置文件中的参数（如 `/config set compact_token_limit 300000`） |
| `/status` / `/usage` | 查看当前会话的模型、工作目录、日志路径与上下文 Token 占用明细 |
| `/debug [on\|off]` | 开关终端详细调试日志 |

### 长任务、多会话与后台进程

| 命令 | 用途 |
|---|---|
| `/goal <目标>` / `/subgoal <条件>` | 开启自动持续推进的长任务循环（详见 [长任务循环](../advanced/goals.md)） |
| `/steer <指令>` / `/queue <指令>` | 运行中途立刻纠偏当前轮次（`/steer`），或把新任务排进下一轮队列（`/queue`） |
| `/worktree [new\|merge\|remove] <名>` | 为任务创建独立的 Git 分支与目录，改完一键合回（详见 [Worktree](../multi-agent/worktrees.md)） |
| `/list-agents`（或 `/peers`） | 查看本机正在运行的其他 CLI 会话、所在分支与正在修改的文件 |
| `/ps [all]` / `/stop <id\|all>` | 默认查看**当前会话**的后台命令、子代理（`sa_…`）与长程监督任务；`/ps all` 跨会话查看并给其他会话条目加 `[other session: <id>]` 标签。`/stop <id>` 或 `/stop all` 也默认仅作用当前会话 |
| `/supervise [all]`（或 `/sv`） | 只读长程监督面板：列出监督任务、查看单个任务监控器与最近事件（`/supervise <task_id>`），或按类型/关键词查事件（`/supervise events <task_id> [--kind K] [--search "S"]`）；`/supervise all` 包含已结束与其他会话任务 |

### 后台命令完成后怎么通知

后台命令结束时，终端会打印一行完成提示（状态、耗时、日志路径，失败的带输出尾部）。
同时会把结果交给模型继续处理，这个交接有两种档位，在 `config.yaml` 里选：

```yaml
settings:
  background_report_mode: quiet   # 默认 wakeup
```

| 档位 | 行为 |
|---|---|
| `wakeup`（默认） | 会话空闲时也会为这次完成开启一轮，模型可以直接接着做下一步 |
| `quiet` | 仍然打印每一行完成提示、运行中的轮次也仍然插话；但**空闲会话不会被唤醒**，报告攒着，跟在你下一次真正提问前一起送进上下文 |

同一批完成的多个命令会合并成**一次**交接（`quiet` 下则合并成一段挂着），
而不是每个命令各开一轮。无论哪个档位，每行终端提示都照常显示。

`background_report_max_wakes` 给「空闲时被唤醒」再加一道上限（可选，默认不设＝不限）：

```yaml
settings:
  background_report_max_wakes: 3   # 连续由回报唤醒的轮数上限
```

回报连续唤醒空闲会话的轮数用完之后，后面的报告不再唤醒，改为攒到下一次真正提问前
（与 `quiet` 一样）。只要有人开口提问，这个计数就清零。适合「一批任务互相触发、
可能无限接力」的场景；不设则保持原行为，模型可以一直靠后台结果接着干。

`deliver_background_results: false` 是更早的更粗粒度的开关：它直接关掉整个交接，
模型永远收不到后台结果，只有你能看到提示。

### 技能、子智能体与定时任务

| 命令 | 用途 |
|---|---|
| `/skills` / `/reload-skills` | 查看已加载的 `SKILL.md` 技能，或热重载磁盘上的技能文件 |
| `/extensions install <仓库或路径>` | 从 GitHub 仓库或本地目录安装外部技能包（如 `obra/superpowers`） |
| `/agents [create\|reload\|remove]` | 查看或创建自定义 Markdown Subagent（`.agentica/agents/*.md`） |
| `/cron` | 管理定时自动运行的 Agent 任务（详见 [定时任务](../guides/cron_scheduler.md)） |

---

## 四、多任务与多会话协作

在 CLI 中，你可以根据任务大小选择以下协作方式：

| 方式 | 适用场景 | 怎么触发 |
|---|---|---|
| **`task`（进程内子任务）** | 默认 `worker` 继承主模型，在父会话权限内执行任务；轻量只读调查选 `explore`。主代理用 `send_input(agent_id, message)` 纠偏或追问，`get_task_result(agent_id, run_id)` 取回指定结果 | 对 Agent 说「并行 3 个子代理，分别实现、测试和核对接口」；`/ps` 查看，`/stop sa_…` 停止 |
| **后台独立进程** | 需要独立上下文窗口、换到另一个仓库目录、或要动手改文件的**大型独立任务** | 对 Agent 说「在后台起一个 `agentica --query` 进程做 service-a 的升级」，Agent 会用 `execute(background=True)` 启动；用 `/ps` 查看进度、`/stop <id>` 停止 |
| **查看其它终端（`/list-agents`）** | 你自己开了多个终端窗口，想知道各自在哪个分支、改哪些文件 | 你敲 `/list-agents`（或 `/peers`） |

---

## 五、系统沙箱（`--sandbox workspace-write`）

如果你希望限制 `execute` 工具能读写的目录和网络访问，可以开启系统级沙箱（macOS 基于 Seatbelt `sandbox-exec`，Linux 基于 bubblewrap `bwrap`）：

```bash
agentica --sandbox workspace-write
```

也可以写进 `~/.agentica/config.yaml` 默认开启：

```yaml
settings:
  sandbox: workspace-write
  sandbox_network_access: false   # 设为 true 则允许沙箱内命令联网
```

开启后：
- **写入限制**：只允许写当前工作目录（及同仓库的 worktree）、系统临时目录与常用包缓存目录；`.git/hooks` 与 `.git/config` 保护为只读。
- **读取限制**：自动屏蔽 `~/.ssh`、`~/.aws`、`~/.gnupg`、`.env` 等敏感路径。
- **需要临时突破沙箱时**：如果某条命令确实需要写工作区外，在 `read-only` / `auto` 权限档下会弹出审批卡（`auto` 下先由模型审查，它放行就不打扰你）。沙箱里的网络默认关闭；不需要沙箱时不要传 `--sandbox` 即可。

---

## 六、命令行启动参数一览

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--query` / `-q` | — | 单次提问，执行完直接退出 |
| `--print` | 关 | 配合 `--query` 使用，只向标准输出打印最终回答正文（方便脚本管道调用） |
| `--profile` | — | 本次会话使用 `~/.agentica/config.yaml` 中的指定 profile |
| `--model_provider` / `--model_name` | `zhipuai` / `glm-4.7-flash` | 直接指定提供商与模型名 |
| `--work_dir` | 当前目录 | 文件读写与命令执行的基准目录 |
| `--worktree <名称>` | — | 启动在独立的 `.worktrees/<名称>` 分支目录中 |
| `--permissions` | `allow-all` | 初始权限档位：`read-only` / `auto` / `allow-all` |
| `--sandbox` | `off` | 设为 `workspace-write` 开启系统级沙箱 |
| `--compact-token-limit` | 自动解析 | 设置当前会话的上下文压缩工作上限（1M 及以上窗口默认 `400000`，传 `off` / `max` / `unlimited` 可关闭软上限） |
| `--no-evict` / `--no-auto-compact` | — | 关闭「到换窗线先修剪旧工具结果」/「修剪不够时空窗换窗」 |
| `--tools` | — | 追加额外工具（如 `--tools duckduckgo arxiv wikipedia`） |
| `--enable-diagnostics` | 开 | 编辑文件后自动运行 Pyright/LSP 语法诊断（`--no-enable-diagnostics` 关闭） |
| `--debug` | `0` | 设为 `1` 打印详细调试日志 |

---

## 下一步

- [Web 与桌面端](../advanced/gateway.md) — 本地网页与桌面应用
- [微信与 IM](../advanced/im.md) — 在手机微信里遥控本机会话
- [长任务循环 (/goal)](../advanced/goals.md) — 让 Agent 自动迭代直到任务完成
- [统一配置文件 (config.yaml)](../guides/config.md) — 管理多个模型 Profile 与全局设置
