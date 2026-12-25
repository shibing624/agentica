# Skills System（`SkillToolset`）

Skills 是 Agentica 的"提示即能力"系统——通过 Markdown 文件定义的指令，按需注入到 Agent 的 System Prompt 中，赋予 Agent 特定领域的专业知识和工作流程。

**核心理念**：Skills 是**用户自定义内容**，不是框架内置的。框架只提供加载机制，你来定义能力。对 Agentica 来说，框架负责运行时、工具链和记忆基础设施，Skill 则负责把特定 workflow 注入进去，例如代码评审、研究流程，或 `learn-from-experience` 这类 self-learn 策略。

经验卡片可以自动编译为可跨会话复用的 `SKILL.md`（自进化）：

<div align="center">
  <img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/evo_pipeline.png" width="900" alt="Agentica 自进化流程图" />
</div>

## 核心概念

- Skill = 一个包含 `SKILL.md` 的目录
- `SKILL.md` = YAML frontmatter（元数据）+ Markdown body（指令内容）
- 运行时由 `SkillToolset`（`agentica.toolsets`）按需发现与加载，注入到 System Prompt
- 模型无关——纯文本指令，适用于所有 LLM

## SKILL.md 格式

```markdown
---
name: code-reviewer
description: "代码审查专家，检查安全性、性能和可读性"
trigger: /review          # 可选：触发命令（用于 CLI 斜杠命令）
requires:                 # 可选：前置依赖
  - git
allowed-tools:            # 可选：限制可用工具
  - read_file
  - grep
metadata:
  emoji: "🔍"             # 可选：CLI 显示图标
---

# Code Reviewer

你是一个代码审查专家。审查代码时遵循以下原则：

## 审查重点

1. **安全性** — 检查潜在的安全漏洞（SQL 注入、XSS、硬编码密钥等）
2. **性能** — 识别性能瓶颈（N+1 查询、不必要的循环、内存泄漏）
3. **可读性** — 代码是否易于理解，命名是否清晰
4. **最佳实践** — 是否遵循语言惯用法和项目规范

## 输出格式

对每个问题提供：
- **严重程度**: Critical / Warning / Info
- **位置**: 文件名 + 行号
- **问题描述**: 具体说明问题
- **修复建议**: 附带修复代码示例
```

### Frontmatter 字段

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `name` | `str` | ✓ | Skill 唯一标识，小写加连字符 |
| `description` | `str` | ✓ | 简短描述（LLM 用于决策是否激活） |
| `trigger` | `str` | — | CLI 斜杠命令（如 `/review`） |
| `requires` | `List[str]` | — | 前置依赖（命令行工具等） |
| `allowed-tools` | `List[str]` | — | 限制可用工具白名单 |
| `metadata.emoji` | `str` | — | CLI 显示图标 |

## Skill 目录结构与搜索优先级

```text
.agentica/skills/              # 项目级 skills（推荐）
  code-reviewer/
    SKILL.md                   # 必须
    scripts/                   # 可选：辅助脚本
    references/                # 可选：参考文档
    assets/                    # 可选：图片、数据等

~/.agentica/skills/            # 用户级 skills（跨项目共用）
  git-commit/
    SKILL.md
```

**搜索路径（优先级从高到低）**：

1. `.claude/skills/`（项目级）
2. `.agentica/skills/`（项目级）
3. `AGENTICA_EXTRA_SKILL_PATH` 指定的外部目录（支持 `:` 分隔多个路径，或指向单个 skill 目录）
4. `~/.claude/skills/`（用户级）
5. `~/.agentica/skills/`（用户级）
6. 包内 `agentica/skills/bundled/`（CLI 和网页默认加载；SDK 中需显式挂载 `SkillToolset`）

同名 Skill 按优先级覆盖。内置 skill 直接从包内目录原位加载，升级即随包更新；要覆盖内置 skill，在 `~/.agentica/skills/<name>/` 放置同名目录即可。

## 在 Python SDK 中使用（`SkillToolset`）

```python
import asyncio
from agentica import Agent, run
from agentica.toolsets import SkillToolset

async def main():
    agent = Agent(
        model="openai:gpt-4o",
        tools=[
            SkillToolset(custom_skill_dirs=["./team-skills/data-engineering"]),
        ],
    )
    res = await run(agent, "用 data-engineering skill 帮我设计数据管道")
    print(res.content)

asyncio.run(main())
```

在预设中，`coding_agent(..., include_skills=True)` 与 `deep_agent()` 默认已挂载 `SkillToolset`；也可以配合 `SkillMiddleware`（`agentica.middleware`）做统一配置。

## CLI 与扩展安装

外部目录不用复制进项目，直接通过环境变量指向：

```bash
export AGENTICA_EXTRA_SKILL_PATH="/home/user/skills/learn-from-experience:/opt/shared/skills"
```

安装外部 skill 集合：

```bash
agentica extensions install https://github.com/obra/superpowers
agentica extensions install /path/to/skill-repo --target-dir ~/.agentica/skills
```

交互式 CLI 内直接管理，无需退出会话：

```text
> /skills                              # 列出所有可用 skills
> /extensions install <repo-or-path>   # 安装并刷新当前 session
> /extensions list                     # 查看已安装扩展
> /extensions remove <skill-name>      # 删除已安装 skill
> /extensions reload                   # 重新扫描磁盘并刷新当前 session
> 用 code-reviewer skill 审查 @main.py
> /review @authentication.py           # 用 trigger 激活
```

## 示例 Skill：Git Commit（规范提交）

```markdown
---
name: git-commit
description: "创建符合 Conventional Commits 规范的 git commit。自动分析变更，生成格式正确的提交信息。"
trigger: /commit
requires:
  - git
---

# Git Commit Skill

1. 运行 `git diff --staged` 查看已暂存变更
2. 分析变更内容，确定 type (`feat`/`fix`/`docs`/`refactor`/`test`/`chore`) 和 scope
3. 生成简洁的单行 subject（不超过 50 字符，动词原形开头）
4. 执行 `git commit -m "type(scope): subject"`
```

## 编写高质量 Skill 的三要素

1. **精确的 `description`**：LLM 依靠它判断是否激活该 Skill，写明具体适用场景。
2. **结构化的步骤与约束**：明确"什么时候用 / 操作步骤 / 禁止事项 / 输出格式"。
3. **具体示例**：给出 1–2 个输入与期望动作示例，比泛泛而谈更有效。

## 下一步

- [CLI 终端](../getting-started/terminal.md) -- CLI 中使用 Skills
- [Tools 与 Toolsets](../concepts/tools.md) -- `SkillToolset` 与工具组合
- [Middleware & Hooks](hooks.md) -- `SkillMiddleware`
