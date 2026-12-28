# 长程任务监控

长程任务是已经离开当前回合继续运行的工作：本机后台命令、`tmux` / `nohup`、远程 GPU 训练、评测队列或多天实验。Agentica 把它拆成三层：

| 场景 | 工具 | 是否消耗模型 Token | 做什么 |
|---|---|---:|---|
| 单次本机短时命令（分钟级，随会话结束无妨） | `execute(background=True)` | 否 | 启动本机会随会话登记的命令，完成后回报。 |
| 单个独立外部任务（只需等它结束并通知） | `agentica watch` | 否 | 通过退出码探针观察已经独立运行的任务（Gateway 重启可自动重连）。 |
| 多阶段 / 多路 / 跨多小时~多天目标（**哪怕当前只有一个汇总 Watch**） | `supervise` + `watch`/`term_N`/`sa_...` | 仅模型调用工具时 | 被动状态账本：持久化目标、监控项、结构化事件和 `.events.jsonl`，跨 compact/重启不丢。**不是定时器**，不会按 `review_interval_seconds` 自动唤醒模型。 |

不要把 `task` 或 `write_todos` 当长程监控用：`task` 是进程内子 Agent 委派，`write_todos` 只是当前会话 checklist。多小时 / 多天的任务用 `supervise`。

---

## 单个任务：`agentica watch`

外部任务必须留下可检查的结束标记，即使失败也写退出码：

```bash
tmux new-session -d -s train 'python train.py > train.log 2>&1; echo $? > train.exit'
```

在 Agentica 里挂一个 Watch：

```python
execute(
    description="跟踪训练结束",
    command="agentica watch --done 'test -f train.exit' --progress 'tail -n 3 train.log' --result 'tail -n 30 train.log; exit $(cat train.exit)'",
    background=True,
)
```

`--done` 的退出码约定：

| 退出码 | 含义 |
|---:|---|
| `0` | 已完成，随后执行 `--result`。 |
| `1` | 仍在运行。 |
| 其它 | 探针失败，任务状态未知；连续失败到上限后 Watch 以 75 退出。 |

停止 Watch 只停止监控，不会杀掉训练本身。真正停止任务要执行对应的 `tmux kill-session`、远程 kill 或队列取消命令。

---

## 结构化进度：`--structured`

普通 `--progress 'tail ...'` 适合给人看日志。若要让 Web/Desktop 的「长程监控」卡片知道进度、停滞和资源事件，让进度探针输出一个 JSON 对象：

```bash
agentica watch \
  --structured \
  --interval 300 \
  --stall-seconds 1800 \
  --done 'ssh gpu "test -f /w/run.exit && exit 0; exit 1"' \
  --progress 'ssh gpu "cat /w/progress.json"' \
  --result 'ssh gpu "tail -n 30 /w/run.log; exit $(cat /w/run.exit)"'
```

`progress.json` 示例：

```json
{
  "completed": 320,
  "total": 1000,
  "metrics": {"pass_at_32": 0.621},
  "event": "resource_available",
  "event_id": "gpu0-1-free-after-m5"
}
```

字段规则：

| 字段 | 必填 | 说明 |
|---|---:|---|
| `completed` | 是 | 单调递增的完成量。 |
| `total` | 否 | 总量，用于进度和 ETA。 |
| `eta_seconds` | 否 | 任务自己估计的剩余秒数；不填时 Agentica 会按推进速度估。 |
| `metrics` | 否 | 最多 16 个数值指标。 |
| `event` | 否 | `milestone`、`resource_available`、`metric_anomaly` 或 `blocked`。 |
| `event_id` | 有 `event` 时必填 | 稳定 ID，用于重试去重。 |

结构化 Watch 在停滞或短暂失联时继续观察并把事件写入 compact telemetry；只有 `--done` 完成时才产生终端后台回报。

---

## 多路任务：`supervise`

边界按**目标跨度**而非当前 `term_N` 数量划分：哪怕当前只起了一个汇总 Watch，只要它属于多阶段、多小时/多天、需要跨 compact 或重启保留总目标与里程碑的工作，就建一个 `supervise` 持久任务并把后台 id 挂上去（`create` 时可直接传 `monitor_ids`）：

```python
created = supervise(
    action="create",
    name="correction_learnability 两天实验",
    goal="完成训练、评测、结果汇总和论文草稿",
    monitor_ids=["term_83"],
)

# 后续再启动后台任务/Watch/子代理时，可批量挂载：
supervise(action="attach", task_id="sv_abc123def456", monitor_ids=["term_84", "term_85"])
```

常用动作：

| 动作 | 何时用 |
|---|---|
| `create` | 创建长程任务，写清目标和完成定义；可用 `monitor_ids` 同时挂载已有监控项。 |
| `attach` | 用 `monitor_id` 或 `monitor_ids` 把 `term_N` 后台命令/Watch 或后台子代理（`sa_...` / `r_...`）加入任务，自动推断类型并同步状态；单个挂载时可用 `label` 标注。 |
| `detach` | 移除已失效、过期或被替代的监控项。 |
| `event` | 手动记录 `milestone`、`blocked`、`resource_available` 等事件。 |
| `list` / `get` | 查看紧凑摘要（活跃优先、最新优先，支持 `monitor_filter="active"\|"failed"\|"all"`，附带可 `grep` 的状态与 `.events.jsonl` 路径）。 |
| `events` | 按 `kind`、`monitor_id`、`search`、`limit` 倒序检索完整历史事件日志（`.events.jsonl`）。 |
| `update` | 调整状态或下次复查时间。 |
| `complete` / `fail` | 整体目标完成或失败时收尾。 |

`notify`、`review_interval_seconds`、`budget` 仅作展示和元数据记录：**`supervise` 本身不按时唤醒模型，也不拦截/静默通知**；真正需要定时兜底巡检时，另配低频 `cronjob`。

`notify` 可取：

| 值 | 行为建议 |
|---|---|
| `silent` | 只更新任务状态，不主动打扰。 |
| `exception` | 默认；异常、阻塞、失败和完成时通知。 |
| `milestone` | 关键阶段也通知。 |
| `digest` | 适合多天任务，配合低频总结。 |

Web / Desktop 会话标题栏的后台任务区域会单独展示「长程监控」卡片。它和终端后台任务列表不同：终端列表关心命令和日志，长程监控关心目标、事件和整体状态。

Shell、Cron 或 Watch 需要读取长程状态时，使用公开 CLI，不要在命令里 import 内部 Python 模块：

```sh
agentica supervise status sv_abc123def456 --json
agentica supervise done sv_abc123def456
agentica watch --done 'agentica supervise done sv_abc123def456' --progress '...'
```

`done` 返回 0 表示任务已结束，不等于成功。任务未结束返回 1，找不到任务返回 2。`status` 默认终态集合是 `completed,failed,stopped,killed`，可用 `--exit-when` 指定子集：

| 状态 | 含义 |
|---|---|
| `completed` | 正常完成（退出码 0）。 |
| `stopped` | 已确认停止请求，或收到 SIGINT / SIGTERM（-2、-15，或 shell 约定的 130、143）。 |
| `killed` | 无停止请求的 SIGKILL（-9 或 137）。仅凭退出码无法判断是人为强制终止还是系统内存不足。 |
| `failed` | 其他非零退出或崩溃，例如退出码 1、SIGSEGV。 |

只停止或强制终止本地 Watch 时，监控项暂停，不能据此判断远端程序已经结束。失联、停滞和结果未知也不等于程序失败。查看 `status --json` 中事件的 `payload.exit_code` 可核对退出码。

---

## Cron 的位置

Cron 适合按时钟重复发生的任务：每天汇总、工作日巡检、每小时抓取新内容。它不适合每几分钟轮询一个训练是否结束，因为每次 tick 都是完整 agent 运行，会消耗 token 并污染会话历史。

推荐组合：

1. Watch 每 1-10 分钟做零 token 探针。
2. Structured progress 更新 `supervise` 状态。
3. 关键事件或终态触发模型决策。
4. Cron 只做 6-12 小时一次的兜底复查，或做真正周期性的摘要。

这能做到持续监控、按需推理、最少打扰。
