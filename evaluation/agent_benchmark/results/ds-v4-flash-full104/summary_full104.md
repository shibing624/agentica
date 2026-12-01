# AgentIF-OneDay PK Report (n=104)

- **Agentica Backbone**: `deepseek-v4-flash`
- **Judge Model**: `gemini-3.1-pro` (official AgentIF-OneDay rubric formula)
- **Avg Wall-Clock / Task**: `332.23s` | **Avg Tool Calls**: `40.67` | **Cache Hit**: `93.0%`
- **Crash / Timeout**: `0 / 1` | **Tasks Producing Files**: `86/104`

## Controlled Harness Comparison (DS-V4-Flash, JIT-Agent Table 3 Reference)

| Harness | Source | AgentIF Perf (↑) | #Tokens (K) (↓) | Cost / Case (↓) |
| :--- | :--- | ---: | ---: | ---: |
| **Agentica (ours, n=104)** | local eval | **67.1** | **1124.3** | **$0.033** |
| Claude Code | JIT-Agent Table 3 | 66.9 | 808 | $0.114 |
| JIT-Agent | JIT-Agent Table 3 | 63.8 | 476 | $0.097 |
| Hermes | JIT-Agent Table 3 | 60.3 | 1000 | $0.142 |
| Codex | JIT-Agent Table 3 | 58.5 | 870 | $0.123 |
| NanoBot | JIT-Agent Table 3 | 53.1 | 1034 | $0.147 |
| OpenCode | JIT-Agent Table 3 | 48.1 | 950 | $0.135 |

## Breakdown by Dimension (AgentIF-OneDay Table 1 Format)

- **With Attachments** (n=62): `65.35`
- **Without Attachments** (n=42): `69.67`

| Category | Type | Score | Count |
| :--- | :--- | ---: | ---: |
| Task Type | Iterative Refinement | 51.49 | 22 |
| Task Type | Latent Instruction Inference | 72.56 | 26 |
| Task Type | Open Workflow Execution | 70.69 | 56 |
| Domain | Life | 79.71 | 18 |
| Domain | Study | 53.74 | 24 |
| Domain | Work | 68.6 | 62 |
