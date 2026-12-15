# RFC: 可持续交互的 Subagent — 上下文恢复、后台执行与双向 Steer

状态：已实施（Implemented）。改造前代码基线：`41a4eb63`；主实现合入提交：`c6c0dce1`，后续运行时/网关/Web 加固：`4627319f`、`ae291595`。§2 描述改造前的基线状态，§3–§6 对应已落地实现与验收入口。

## 1. 要解决什么问题

主代理让一个子代理调查记忆检索，自己继续分析调用链。子代理发现召回正常、排序异常，主动汇报；主代理让它缩小范围，只看排序。调查结束后，用户追问「去掉时间衰减会怎样」，主代理把问题发给**刚才那个子代理**。它能利用已经读过的代码回答，无需重新探索仓库。

这需要三个独立能力：

1. **可唤醒**：子代理结束执行后，保留会话，不保留运行中的模型客户端。
2. **可并行推进**：主代理提交后台任务后可以继续推理，结束当前轮也不会取消后台任务。
3. **可纠偏**：父子可以在运行中交换信息。发送者无需猜测接收方是否刚结束。

核心决策：**一个子会话可以有多次执行，同一时刻最多一个执行者。** `send_input` 统一中途纠偏与空闲唤醒；等待只由 `get_task_result` 负责。

非目标：不恢复通用 `delegate` / `send_message` / `list_agents`，不做兄弟代理互发、独立守护进程、分布式调度或新数据库。不扩大内置子代理的只读权限，不承诺进程退出后任务仍在运行。

`task(background=True)` 管理进程内的子会话。后台命令仍用 `execute(background=True)`，需要跨进程存活的外部作业独立托管并由 `watch` / `supervise` 跟踪。子代理不是子进程，不向命令的 `wait` 传子代理 ID。

## 2. 改造前基线（`41a4eb63`）与可复用部分

> 本节记录改造前的基线行为及当时决定复用的组件；下列限制（`await spawn()` 阻塞整批、`resume_from_run_id` 拼接、未开启 `add_history_to_context`）均已在 `c6c0dce1` 中替换。

- [`BuiltinTaskTool.task`](../../agentica/tools/builtin_task_tool.py) 已注册 `concurrency_safe=True`，同批最多 3 个任务并行，但内部仍 `await spawn()`。主代理要等整个工具批次返回，无法同时发起下一次推理。
- [`SubagentRegistry.spawn`](../../agentica/subagents/runtime.py) 每次生成新的 `run_id`，由它派生 `child_session_id`。`resume_from_run_id` 只把旧结果和工具摘要拼进新 prompt。`child`、`partial_sink` 都是局部变量，结束后关闭子代理。
- [`HandoffContext.render`](../../agentica/subagents/handoff.py) 把任务放进 `instructions`，`_run_child_streaming` 又把同一任务传给 `run_stream`。子代理未开启 `add_history_to_context`。
- [`Runner`](../../agentica/runner/loop.py) 已支持封口中断轮、读取 JSONL、重建 `WorkingMemory.runs` 和恢复当前窗口的 prelude。复用这条路径，不写第二套历史拼装器。
- [`Agent.steer`](../../agentica/agent/base.py) 支持跨线程投递；[`_inject_steering`](../../agentica/runner/steer.py) 在推理前消费。现有 `_wrap_up_after` 已用它催子代理收尾。`steer()` 返回 `True` 表示进入缓冲区，不代表模型已经读到。
- [`SubagentRegistry`](../../agentica/subagents/runtime.py) 的 `_runs` 只在进程内。当前注册时若积累超过 100 条记录，会尝试回收超过 24 小时的已结束记录及其文件。仅保留 JSONL 路径，无法满足长期恢复。

## 3. 工具契约

父代理侧四个工具，后台子代理侧一个工具。以下示例省略已有的 `timeout`、`max_turns`、`model_tier` 等启动参数。

```python
task(description="调查检索排序", prompt="比较召回和排序结果", subagent_type="explore", background=True)
# {"agent_id": "A", "run_id": "R1", "status": "queued", "background": true}

send_input(agent_id="A", message="只看排序，重点分析时间衰减")
# {"agent_id": "A", "run_id": "R1", "message_id": "M1", "delivery": "steered"}

get_task_result(agent_id="A", run_id="R1", wait=True, timeout=60)
# {"agent_id": "A", "run_id": "R1", "status": "completed", "result": "..."}

send_input(agent_id="A", message="沿用之前读过的代码，解释移除时间衰减的影响")
# {"agent_id": "A", "run_id": "R2", "delivery": "resumed"}

stop_task(agent_id="A", run_id="R2")
# {"agent_id": "A", "run_id": "R2", "status": "stopping"}
```

`A`、`R1`、`R2` 是示意值。模型只需保存 `agent_id` 即可继续对话；需要等待、取消或核对特定执行时再指定 `run_id`。

### 3.1 `task(..., background=False)`

- 默认前台等待，保留同批并行、部分结果、输出文件定位和成本字段；成功及中断结果都返回两个 ID。
- `background=True` 在登记并成功提交后立即返回 `queued` 或 `running`。返回值说明宿主是否会自动通知；不能把「已提交」报告为「已完成」。
- 删除工具和 SDK `spawn()` 的 `resume_from_run_id` 参数及 `[RESUME]` 拼接逻辑。同步更新 `next_action`、工具提示、CLI 格式化、Trace 和测试，不留第二套恢复入口。

### 3.2 `send_input(agent_id, message)`

- 运行中返回 `steered`；排队、启动或收尾中返回 `queued`；空闲时分配新 `run_id`，返回 `resumed`。只确认接收，不等待回答。
- 如果消息落在最后一次推理期间，可能由下一轮处理。回执中的 `run_id` 是接收时的执行，**不是对消费轮次的承诺**。保留 `message_id`，在实际注入或转入下一轮时记录关联事件。
- 非空文本即可；不允许借消息改模型、工具权限、工作目录或重置本轮超时。`stopping` 期间明确拒绝。显式停止完成后，只有新的 `send_input` 才能再次唤醒。

### 3.3 `get_task_result(agent_id, run_id=None, wait=False, timeout=300)`

- 不指定 `run_id` 时查询当前执行，空闲时查询最近一次。指定时必须归属于该子会话。`wait=True` 在调用开始时固定目标执行，不能因为随后启动 R2 就把等待 R1 的调用转去等 R2。
- 运行中返回 `status`、耗时、当前工具、已完成工具数、最近工具摘要及最近主动汇报。返回有界快照，不暴露原始工具参数、思维链或完整流式输出。
- 等待期间有新汇报可提前返回 `running` 和 `reports` 列表，让主代理有机会纠偏；同一汇报不能反复打断等待。非阻塞查询通过 `latest_report` 查看最近一条。等待超时返回当前快照和 `wait_timed_out=true`，**不能取消子任务**。子任务自身到期才是 `status=timeout`。
- `get_task_result` 设置 `manages_own_timeout=True`，默认等待 300 秒（单次上限 `MAX_WAIT_SECONDS = 3600`）。R1 因迟到输入续跑时，先登记 R2 再唤醒等待者；返回 R1 的 `continued_by_run_id`，同时给出会话的 `active_run_id`、`pending_input_count`。后续显式唤醒不算 R1 的自动续跑。
- 终态沿用已有 `completed`、`cancelled`、`timeout`、`max_turns`、`tool_call_limit`、`truncated`、`error`。保留 `partial`、工具证据和本轮用量；大结果沿用 `maybe_persist_result` 与 `can_recover_spill`。

### 3.4 `stop_task(agent_id, run_id=None)` 与 `report_to_parent(message)`

- `stop_task` 取消指定或当前执行。旧 `run_id` 不得误停新一轮；重复停止已结束的执行只返回其终态。排队中的直接移出队列，运行中的等清理完成后才转为 `cancelled`。
- `report_to_parent` 只给后台执行的子代理注册，收件人由运行时绑定，不接受目标 ID。仅用于重要发现、阻塞或方向偏差。普通工具进度由框架采集，不要求模型反复汇报。每轮最多 8 条不重复的汇报，不限制字数（超过 2,000 字符在向父代理注入通知时自动经 `maybe_persist_result` 落盘为可读文件并附带预览）；汇报不会自动重置超时。
- `send_input`、`stop_task` 是状态变更，按序执行。注意当前工具执行器先跑并发安全调用、再跑串行调用：不能让同批 `get_task_result(wait=True)` 抢在 `send_input` / `stop_task` 前阻塞。首版将控制和查询按序执行，保留 `task` 的并行能力。等待自行管理超时，避免被外层工具默认超时截断。

## 4. 身份、归属与存储

### 4.1 子会话与执行记录分离

在 `agentica/subagents/session.py` 新增 `SubagentSession`，由现有 Registry 管理，不再新增全局注册表。

- **`SubagentSession`**：稳定短 ID `sa_<随机 hex>`，执行 ID `r_<随机 hex>`，生成时检测碰撞。由 `<safe_parent_prefix>.subagent.<agent_id>` 派生 `child_session_id`；恢复时校验 ID 格式并在可信目录精确定位，不用模型输入做通配搜索。保存归属、类型、模型选择、当前/最近执行 ID、待处理输入及运行时句柄。仅运行期间持有 `child`、进度和执行句柄。
- **`SubagentRun`**：每次执行生成新的 `run_id`，记录所属子会话、触发它的 `parent_run_id`、时间、状态、结果、工具摘要和用量。结束后不再覆盖。中途 Steer 不创建新执行。
- **Trace 关联**：现有 Registry 和 Runner 各自生成 UUID。模型看到的 `run_id` 固定为 Registry 执行 ID；记录本轮实际 `child.run_context.run_id` 与它的对应关系，不假设二者相等，不为此修改所有 Runner 的 ID 生成规则。

所有查询、发送、停止和恢复均校验 `owner_user_id + 项目 + parent_session_id`。无父会话 ID 的 SDK 只允许原父 Agent 实例访问。不能只检查 `user_id`，也不能要求跨进程恢复后父 Agent 的临时 `agent_id` 不变。未找到与无权访问对模型返回同一结果。`/fork` 不隐式继承原父会话的控制权。

### 4.2 有日志：复用 SessionLog

沿用父日志目录下的 `subagents/<child_session_id>.jsonl`、`.meta.json` 和已有工具输出路径。

1. 首次启动时写入最小恢复元数据：来源、归属、子代理类型、profile 或 tier、实际模型标识、执行预算和最近执行 ID。模型对象、密钥、回调、工具实例不落盘。按轮的起止状态、用量与结果定位写入 `SessionLog.append_event`，不把整份回答再复制进 meta。
2. 唤醒时从可信的父日志目录解析子会话，校验 ID、归属和配置。按当前工具策略重建子代理；不得恢复已撤销的权限。指定 profile 已失效或运行时自定义模型无法重建时，明确返回不可恢复原因，不静默换模型。
3. 使用同一 `session_id`、`session_base_dir` 和 `add_history_to_context=True` 构造新 Agent。让 Runner 对空 WorkingMemory 执行 `seal_incomplete_turn()`、`load()`、`hydrate_runs_from_history()`、`_restore_prelude_from_session_log()`。
4. 仅恢复普通 `/resume` 可见的有效窗口，尊重 `compact_boundary`、Session Notes、历史轮数及模型兼容逻辑。不要把旧摘要再次作为用户输入，也不承诺恢复已被压缩掉的原文。
5. 内存记录按现有策略回收，但回收某轮不能删除共享的子会话文件。父会话真正删除时再清理所属子日志、meta、notes 和工具输出；归档、切换会话、缓存淘汰不等于删除。有排队或运行中的子任务时，Gateway 拒绝删除并返回 HTTP 409，先停止再重试。

跨进程恢复是**接续已停止的会话**，不是接管另一个进程中的活任务。写入前取得子会话独占写权，覆盖封口、回放、执行及最终写入；使用独立锁文件的非阻塞系统文件锁，不锁会被 `os.replace` 替换的 meta 文件。已有写者时返回 `busy`，不得先封口。崩溃释放写权后，下次显式恢复将没有结束记录的旧轮标为中断，不自动重跑。

### 4.3 无日志：只支持进程内唤醒

父 Agent 没有 `session_log` 时，明确给子代理传 `enable_session_log=False`。现在仅传 `session_base_dir=None` 但仍给子代理设置 `session_id`，可能意外启用默认日志。

保留该子会话的 `WorkingMemory` 和恢复有效窗口所需的固定提示、工具顺序等状态；关闭模型和工具资源。父实例关闭或记录被回收后，返回 `context_unavailable`，不偷偷创建文件或从摘要伪恢复。日志禁用和工具自身的输出落盘策略是两个独立契约。

每个父实例按 LRU 最多保留 16 个空闲无日志子会话的上下文。只淘汰空闲项，留下轻量归属和结果记录；被淘汰的上下文不可自动重建。

### 4.4 提示词与权限

`instructions` 只放稳定的角色和执行约束。首次 handoff 的任务、父级背景及额外上下文作为首轮输入传一次；后续只传新增消息。避免把第一轮目标固定在每一轮系统提示里。

保留模型选择优先级、工具筛选、`execute_policy`、深度和预算限制。控制工具默认不向子代理继承；自定义类型若明确允许嵌套，也只能管理自己的直接下级。恢复时不得因为旧提示记录了某工具就重新授予该工具。

## 5. 执行与投递

### 5.1 后台任务不属于父代理某一轮的事件循环

[`run_stream_sync`](../../agentica/runner/stream.py) 的生产线程通过 `asyncio.run()` 驱动一次调用，返回时关闭循环。裸 `asyncio.create_task()` 无法保证后台任务跨轮存活。

- 前台调用保留当前执行循环。后台使用 [`background_loop.submit`](../../agentica/utils/background_loop.py) 提交完整执行，Registry 持有线程安全 Future。跨循环等待使用 `asyncio.wrap_future`，隔离等待方取消；停止通过执行所属循环发起，不能从别的线程直接操作 `asyncio.Task`。
- 创建时捕获父会话、项目、用户、发起轮次和必要配置。子代理独立创建模型客户端。后台只继承已验证可独立克隆的工具；未验证的 MCP、绑定父循环的工具和未知自定义工具默认剥离。显式允许列表要求不安全的工具时，提交前拒绝并指出工具名，提示使用前台。不能只按函数名判定安全。
- 将 `BuiltinTaskTool._free_slot()` 的按循环限流移到统一执行入口。父会话的 `ToolConfig.max_concurrent_subagents` 默认 **8**，CLI / Gateway 从 `settings.max_concurrent_subagents` 读取 1–16 的整数；工具提示使用同一值。前台、后台、唤醒共享 FIFO 队列，`spawn_batch(max_concurrent=...)` 只能收紧批内并发。队列非空期间固定上限，排空后按下一次提交的配置重新建立。排队不占执行槽，最多排队 32 个，满时明确拒绝。
- **类型数、会话数和并发数彼此独立**。内置、Markdown 和 SDK 注册的类型走相同路径；同类型也可以有多个独立 `agent_id`。CLI 和 Web 按 ID 展示所有活跃执行，Web 最近完成列表只保留 16 条，不限制活跃数量和历史结果查询。
- 槽位从实际启动持有到清理完成，超时从获得槽位开始计。构造失败、取消、异常都必须释放。正常父轮结束不取消后台工作；用户取消本轮时终止本轮发起的未完成任务。宿主销毁会话或 SDK `Agent.close()` 时停止并等待其拥有的任务，不能只取消 Future 就认为资源已回收。
- CLI `/ps` 列出当前会话仍在执行或排队的子代理，`/stop sa_…` 可跨轮人工停止。沿用同一归属校验，不影响原有命令作业。

### 5.2 单一执行者与最后一次推理竞态

会话状态与执行结果分开：会话可以是 `idle`，最近一次执行结果可以是 `timeout`。同一会话的状态变更由一处串行处理。

1. **`idle`**：接收输入，先原子地登记新执行并置为 `queued`，再提交。两个同时到达的输入不能各自启动一个 Runner。
2. **`queued` / `starting`**：输入按到达顺序排队，启动时一次领取。若领取后、Steer 窗口打开前又收到消息，仍由当前执行者负责转交。
3. **`running`**：调用 `child.steer(..., automated=True)`。返回 `False` 时入队，不直接启动第二个 Runner。返回 `True` 后由 Runner 在下一次推理前消费，不打断已经发出的推理或正在执行的工具。
4. **`finishing`**：关闭 Steer 窗口后收集 `pop_undelivered_steer()`。为 `SteerItem` 保留结构化来源和消息 ID；只将未消费的父代理输入按原顺序并回队列。框架 `_WRAP_UP_MESSAGE` 不能触发新一轮，不能靠文本匹配判断来源。
5. **提交终态**：完成日志、成本和资源清理后，在同一次状态变更中决定转为 `idle` 还是领取下一轮。正常结束且有迟到输入才自动续跑；超时、预算耗尽或异常后保留待处理状态并通知父代理，由它显式决定是否继续。
6. **`stopping`**：拒收新输入，撤销待执行消息并记录取消，不因迟到的 Steer 或回调自动重启。停止完成后回到 `idle`。

目标是进程存活期间不因窗口切换静默丢消息、不重复启动。首版不提供崩溃后未消费消息的可靠重投；已落入历史的消息随会话恢复。

`SteerItem` 尾部增加带默认值的 `source`、`message_id`；对 `parent`、`subagent`、`wrap_up` 结构化标记，沿即时写入与延后补写两条路径透传到 JSONL 和 Trace。

### 5.3 子代理向父代理汇报

- **普通进度**只更新状态和展示事件。**重要汇报**先记录，再尝试 `parent.steer(..., automated=True)`；父代理空闲时留待查询或下一轮消费，不为每条中间消息单独唤醒。按执行限制长度、频率并去重。
- 每轮 `report_seq` 从 1 递增，只有 `report_seq > seen_report_seq` 才可打断等待。已有等待者时只通过工具结果投递，否则才尝试 Steer；领取汇报与推进游标互斥，避免同一内容既进工具正文又进 Steer。显式状态查询仍可见最近汇报。
- **最终结果**先提交，再发一次有界通知，携带 `agent_id`、`run_id`、状态和结果摘要。用执行 ID 协调显式等待与自动通知，已由等待者取得的结果不再自动开一轮。主动停止只更新状态。
- 自动消息带明确来源，说明不代表用户、不授权、不审批。晚到重排也保留 `automated` / `relayed`，不得进入用户命令分发。父代理收到的子代理报告也不能被误当作用户插话。
- CLI 对接 [`hand_to_agent` / `promote_late_steer`](../../agentica/cli/interactive/btw.py)（队列满时有界丢弃）。Gateway 的 [`SubagentFeed`](../../gateway/src/agentica_gateway/services/agent_service/subagents.py) 按原 owner 和 session 路由，复用后台报告的 quiet 模式与唤醒上限，并在缓存淘汰/配置刷新/空闲销毁时固定活跃子代理所属会话（`_has_active_subagents`）、对投递失败的报告做重试与 quiet 兜底落盘。`take_undelivered_steer` 只交还未投递的人类输入，自动报告保留来源单独投递。
- SDK 无宿主回调时只提供查询和等待，不擅自调用 `parent.run()`。宿主的 UI 事件不是结果存储；不能长期持有已结束父轮的 `_event_callback`。

### 5.4 成本与可观测性

改造前 `spawn()` 直接在 `finally` 合并到 `parent_agent.run_response`，在后台跨轮完成时会污染新请求统计；现实现已按轮次严格隔离：

- 启动时固定 `parent_run_id`。每个子执行只结算一次增量，合并到父会话专用 `_subagent_cost_tracker`，不混入主模型统计。仅在父轮仍匹配时更新该轮 `RunResponse`；迟到费用按原父轮关联到执行记录，不能改写新一轮响应。
- 保留 `subagent.start`、工具进度和 `subagent.end`，补充排队、输入投递、主动汇报事件。每条事件携带稳定 `agent_id` 和本次 `run_id`；结束事件在终态确定后统一发出，覆盖正常、超时、取消和异常。
- CLI 与 Web 展示当前状态、最近工具、重要汇报和最终结果（Web 监控面板收口到顶部入口，自动报告使用 [`AutomatedNotice`](../../web/src/components/AutomatedNotice.tsx) 卡片呈现）。Gateway 在父轮存活时通过 SSE 转发后台子代理事件，父轮结束后由会话级快照（`/api/sessions/{id}/background`）提供进度。

## 6. 已落地阶段与验收清单

### Phase 1：可唤醒子会话与持久历史（已完成）

已拆出单轮执行并新增 [`SubagentSession`](../../agentica/subagents/session.py)；调整 handoff、日志继承、归属校验、跨进程 `writer_lock` 文件锁和会话删除清理；删除 `resume_from_run_id` 与 `[RESUME]` 拼接。已覆盖验证：

- 第一轮通过真实 `read_file` 读取随机标识，最终摘要刻意省略它。第二轮只问标识，断言模型请求确有旧工具结果、未再次读文件、`agent_id` 不变、`run_id` 改变、R1 结果仍可查。
- 重建父代理并清空进程内 Registry 后可恢复；覆盖实际进程重启、压缩后恢复、中断封口、同一会话两个写者冲突、跨用户/项目/父会话拒绝访问。
- 关闭日志时同实例可追问，不创建子日志。验证稳定配置下系统提示与工具顺序不因换任务而改变，不把 Provider 的缓存命中率当作单测断言。

### Phase 2：后台执行、等待、停止与完成通知（已完成）

已接入 `background_loop`、统一 FIFO 槽位（默认 8 并发 + 32 排队上限）、实时快照、`stop_task` 取消清理（含 `/ps`、`/stop sa_…`）和按 `parent_run_id` 隔离计费；前台与后台共用同一单轮执行入口。已覆盖验证：

- 使用同步屏障让子代理保持运行，证明父代理能在它完成前执行另一个工具；父 `run_sync()` 返回后，下一轮仍能查询并等待。
- 混合提交前台、后台和唤醒任务，实测峰值达到且不超过配置值；覆盖默认 8、显式缩到 3 和扩到 12、队列满与排队取消、等待超时不取消执行、旧 ID 不误停新轮、`close()` 后无孤儿任务。
- 子代理跨父轮完成，验证费用不串轮、不重计，主动等待与完成通知不会重复唤醒。

### Phase 3：双向 Steer、宿主展示与网关加固（已完成）

已补齐运行中 `send_input`、`report_to_parent`、最后一次推理竞态（`continued_by_run_id` / `SteerItem.source`）、Gateway 投递与缓存固定、CLI / Web 事件与报告卡片展示。已覆盖验证：

- 在工具执行中、最后一次推理中、资源清理中分别注入消息；用可控事件固定时序，验证每条输入只消费一次、同一会话从不并发写入。收尾提醒和用户停止均不能自动续跑。
- 子代理汇报偏差，父代理收到后调整方向，子代理下一次推理看到新指令。覆盖父代理正在等待、已空闲、切换会话、quiet 模式和纯 SDK。

### 验收与回归入口

- 离线端到端 smoke：[`tmp/smoke_persistent_subagents.py`](../../tmp/smoke_persistent_subagents.py)（隔离 `AGENTICA_HOME`，串联冷启动恢复、压缩/中断封口、并发/超时/取消、12 任务共享 8 槽位及运行中汇报+纠偏）。
- 核心单测与端到端回归：[`tests/agent/test_persistent_subagents_e2e.py`](../../tests/agent/test_persistent_subagents_e2e.py)、[`tests/agent/test_subagent_lifecycle.py`](../../tests/agent/test_subagent_lifecycle.py)、[`tests/agent/test_subagent.py`](../../tests/agent/test_subagent.py)、[`tests/agent/test_subagent_cost_accounting.py`](../../tests/agent/test_subagent_cost_accounting.py)、[`tests/agent/test_steer.py`](../../tests/agent/test_steer.py)、[`tests/tools/test_builtin_task_state.py`](../../tests/tools/test_builtin_task_state.py)。
- CLI / Gateway / Trace / Web 验收：[`tests/cli/test_persistent_subagents.py`](../../tests/cli/test_persistent_subagents.py)、[`tests/gateway/test_subagent_delivery.py`](../../tests/gateway/test_subagent_delivery.py)、[`tests/session/test_trace_analysis.py`](../../tests/session/test_trace_analysis.py)、[`web/src/lib/workActivity.test.mjs`](../../web/src/lib/workActivity.test.mjs)、[`web/src/lib/automatedReport.test.mjs`](../../web/src/lib/automatedReport.test.mjs)。
- 用户侧 SDK 与配置说明：[子代理指南](../multi-agent/subagent.md)。
