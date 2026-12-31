# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Prompt building methods for Agent
"""

import asyncio
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from agentica.agent.goals import is_goal_generated_prompt
from agentica.agent.history_filter import apply_history_pipeline
from agentica.compression.token_budget import (
    fold_window_preamble,
    is_pending_window_preamble,
)
from agentica.memory.recall import build_recall
from agentica.memory.session_recall import RELATED_LIMIT, draft_session_recall_safe
from agentica.utils.git_snapshot import build_git_snapshot
from agentica.model.message import Message, VOLATILE_SYSTEM_MARKER
from agentica.prompts.base.heartbeat import get_heartbeat_prompt
from agentica.prompts.base.soul import get_soul_prompt
from agentica.prompts.builder import PromptBuilder
from agentica.run.input import build_user_message_from_sequence
from agentica.run.response import RunResponseExtraData
from agentica.runner.multimodal_fallback import has_fallback_vision_model
from agentica.shell_hooks.prompt import collect_prompt_context
from agentica.tools.base import Tool
from agentica.utils.log import logger

# tools.md is only about the file-tool family. Injected when any of these
# names is registered. An SDK agent can have files without execute / task;
# the guide must not name tools that are not in this set.
_FILE_TOOL_NAMES = frozenset({
    "read_file", "write_file",
    "apply_patch", "glob", "grep",
})

def _join_prefix(parts: Sequence[Optional[str]], tail: str) -> str:
    body = [part for part in parts if part]
    if not body:
        return tail
    return "\n\n".join([*body, tail])


def _insert_request_only(content: str, blocks: Sequence[str]) -> str:
    """Put this request's blocks first; the user's question stays last."""
    return "\n\n".join([*blocks, content])


def _wrap_dynamic_zone(blocks: Sequence[str]) -> str:
    """Wrap per-turn dynamic tail blocks in a bounded dynamic-zone marker."""
    body = "\n\n".join(b for b in blocks if b)
    if not body:
        return ""
    return f"<!-- agentica:dynamic-zone -->\n{body}\n<!-- /agentica:dynamic-zone -->"


class PromptsMixin:
    """Mixin class containing prompt building methods for Agent."""

    def get_json_output_prompt(self) -> str:
        """Return the JSON output prompt for the Agent."""
        from pydantic import BaseModel

        json_output_prompt = ""
        if self.response_model is not None:
            if isinstance(self.response_model, str):
                json_output_prompt += "Respond with a JSON object containing the following fields:\n"
                json_output_prompt += f"{self.response_model}\n"
            elif isinstance(self.response_model, list):
                json_output_prompt += "Respond with a JSON object containing the following fields:\n"
                json_output_prompt += f"{json.dumps(self.response_model, ensure_ascii=False)}\n"
            elif issubclass(self.response_model, BaseModel):
                json_schema = self.response_model.model_json_schema()
                if json_schema is not None:
                    response_model_properties = {}
                    json_schema_properties = json_schema.get("properties")
                    if json_schema_properties is not None:
                        for field_name, field_properties in json_schema_properties.items():
                            formatted_field_properties = {
                                prop_name: prop_value
                                for prop_name, prop_value in field_properties.items()
                                if prop_name != "title"
                            }
                            response_model_properties[field_name] = formatted_field_properties
                    json_schema_defs = json_schema.get("$defs")
                    if json_schema_defs is not None:
                        response_model_properties["$defs"] = {}
                        for def_name, def_properties in json_schema_defs.items():
                            def_fields = def_properties.get("properties")
                            formatted_def_properties = {}
                            if def_fields is not None:
                                for field_name, field_properties in def_fields.items():
                                    formatted_field_properties = {
                                        prop_name: prop_value
                                        for prop_name, prop_value in field_properties.items()
                                        if prop_name != "title"
                                    }
                                    formatted_def_properties[field_name] = formatted_field_properties
                            if len(formatted_def_properties) > 0:
                                response_model_properties["$defs"][def_name] = formatted_def_properties

                    if len(response_model_properties) > 0:
                        field_names = [key for key in response_model_properties.keys() if key != '$defs']
                        json_output_prompt += "Respond with a JSON object containing these exact fields:\n"
                        json_output_prompt += f"{json.dumps(field_names, ensure_ascii=False)}\n\n"
                        json_output_prompt += "Field schemas:\n"
                        json_output_prompt += f"{json.dumps(response_model_properties, indent=2, ensure_ascii=False)}\n"
            else:
                logger.warning(f"Could not build json schema for {self.response_model}")
        else:
            json_output_prompt += "Respond with a JSON object.\n"

        json_output_prompt += (
            "\nIMPORTANT JSON formatting rules:\n"
            "- Output ONLY the JSON object, nothing else.\n"
            "- Start with { and end with }.\n"
            "- Use the EXACT field names shown above (snake_case).\n"
            "- Escape special characters in string values properly "
            '(e.g. use \\" for quotes, \\n for newlines inside strings).\n'
            "- Do NOT wrap the JSON in markdown code blocks.\n"
            "- Your output will be parsed by json.loads(), so it must be valid JSON."
        )
        return json_output_prompt

    # ──────────────────────────────────────────────────────────────────
    # TaskAnchor helpers (arch_v5.md Phase 1 — long-task drift defense)
    # ──────────────────────────────────────────────────────────────────

    def _get_anchor_query(self) -> str:
        """Pick the most stable query string for memory / experience retrieval.

        Order of preference:
        1. The session-scoped TaskAnchor.source_query — pinned on the *first*
           run of the session and reused for every subsequent turn so retrieval
           stays bound to the user's *original* goal, not the latest message.
        2. Current `run_input` (latest turn) — only used before any anchor
           exists (e.g. tests that build prompts without going through Runner).
        3. Empty string.
        """
        anchor = self.task_anchor
        if anchor is not None and anchor.source_query:
            return anchor.source_query
        if isinstance(self.run_input, str):
            return self.run_input
        return ""

    def _get_task_anchor_block(self) -> str:
        """Render the session-scoped TaskAnchor as a system-prompt block."""
        anchor = self.task_anchor
        if anchor is None:
            return ""
        return anchor.to_prompt_block()

    def _get_instructions_list(self) -> List[str]:
        """Parse self.instructions into a flat list of strings."""
        if self.instructions is None:
            return []
        _instructions = self.instructions
        if callable(self.instructions):
            _instructions = self.instructions(agent=self)
        if isinstance(_instructions, str):
            return [_instructions]
        elif isinstance(_instructions, list):
            return list(_instructions)
        return []

    def _has_file_tools(self) -> bool:
        """Whether any tool `tools.md` talks about is actually registered."""
        for tool in self.tools or []:
            if isinstance(tool, Tool) and _FILE_TOOL_NAMES & set(tool.functions):
                return True
        return False

    def _get_tool_policy_prompts(self) -> List[str]:
        """Return static tool-usage policy prompts collected from tools."""
        return list(self._tool_policy_prompts)

    def _get_session_guidance_block(self) -> str:
        """Return the rendered session-guidance (skills) block.

        Prefers the session-start snapshot so a mid-session skill re-rank or
        upgrade cannot rewrite the cached stable prefix; falls back to the live
        list when nothing was frozen (no Runner, e.g. a direct
        get_system_message call). See Agent.freeze_session_guidance.
        """
        if self._session_guidance_snapshot is not None:
            return self._session_guidance_snapshot
        return "\n\n---\n\n".join(self._session_guidance_prompts)

    @staticmethod
    def _render_xml_cdata_block(tag: str, content: str) -> str:
        """Render a labelled markdown block.

        Historically wrapped in ``<tag><![CDATA[...]]></tag>`` so XML parsers
        could safely round-trip markdown. Nothing on the read side parses
        the wrapping anymore (LLMs read it as opaque text), and the CDATA
        bookends just burn tokens, so we now emit a thin markdown comment
        marker instead. The ``tag`` is preserved as the marker name so any
        existing tooling that greps for ``<workspace_context>`` keeps working.
        """
        return f"<!-- {tag} -->\n{content}\n<!-- /{tag} -->"

    def _get_config_directives(self) -> List[str]:
        """Return prompt directives from prompt_config flags.

        The date is never in the system prompt: it rides the session's first
        user message (``_get_date_block``), where it cannot void the prefix.
        """
        pc = self.prompt_config
        directives: List[str] = []
        if pc.markdown and self.response_model is None:
            directives.append("Use markdown to format your answers.")
        if self.name is not None and pc.add_name_to_instructions:
            directives.append(f"Your name is: {self.name}.")
        if pc.output_language is not None:
            directives.append(f"Regardless of the input language, you must output text in {pc.output_language}.")
        return directives

    def _can_pin_system_prompt(self) -> bool:
        """True when ``messages[0]`` should stay byte-frozen across turns in this window."""
        pc = self.prompt_config
        if callable(pc.system_prompt) or callable(self.instructions):
            return False
        return True

    def _get_enabled_skills_reminder(self) -> Optional[str]:
        """Surface per-run ``enabled_skills`` whitelist without mutating ``messages[0]``."""
        if self._enabled_skills is None:
            return None
        if self._enabled_skills:
            listed = ", ".join(f"`{name}`" for name in self._enabled_skills)
            return (
                "<system-reminder>\n"
                f"Per-run skill whitelist active for this turn: only these skills are enabled: {listed}. "
                "Disregard other skills listed in your instructions for this turn and do not call `get_skill_info` on them.\n"
                "</system-reminder>"
            )
        return (
            "<system-reminder>\n"
            "Per-run skill whitelist active for this turn: no skills are enabled. "
            "Do not call `get_skill_info` on any skill during this turn.\n"
            "</system-reminder>"
        )

    def _current_runtime_state(self) -> Dict[str, str]:
        """Snapshot of volatile runtime facts that may drift across turns."""
        channel_val = str(self._run_channel) if self._run_channel else ""
        summary_val = (
            self.working_memory.summary.model_dump_json(indent=2)
            if self.working_memory.create_session_summary and self.working_memory.summary is not None
            else ""
        )
        return {
            "channel": channel_val,
            "summary": summary_val,
        }

    def _loads_agents_md(self) -> bool:
        workspace = self.workspace
        return (
            workspace is not None
            and self.long_term_memory_config.load_workspace_context
            and workspace.exists()
        )

    def _bind_system_pin(self, prompt: str) -> None:
        self._pinned_system_prompt = prompt
        self._pinned_runtime_state = self._current_runtime_state()
        self._pinned_tool_policies = list(self._tool_policy_prompts)
        self._agents_md_known_digest = None
        if self._loads_agents_md():
            workspace = self.workspace
            frozen = workspace.get_frozen_context()
            # The digest of the rules this prompt actually carries: the frozen
            # snapshot when there is one, otherwise what was just read live.
            self._agents_md_known_digest = (
                workspace.context_digest(frozen) if frozen is not None else workspace.agents_md_digest()
            )

    def _take_agents_md_reminder(self) -> Optional[str]:
        """Deliver an AGENTS.md change without touching the pinned ``messages[0]``.

        The chain is part of the cached system prompt; re-rendering it would
        re-price the whole conversation behind it. The full new chain is
        appended once instead and declared to supersede the pinned copy. The
        next window (after compaction) renders it into ``messages[0]`` again.
        """
        if self._pinned_system_prompt is None or not self._loads_agents_md():
            return None
        workspace = self.workspace
        current = workspace.agents_md_digest()
        if current == self._agents_md_known_digest:
            return None
        self._agents_md_known_digest = current
        workspace.refresh_context_snapshot()
        chain = workspace.agents_md_chain()
        if not chain:
            return (
                "<system-reminder>\n"
                "AGENTS.md changed during this session and now contains no rules. "
                "Disregard the AGENTS.md chain in your instructions.\n"
                "</system-reminder>"
            )
        return (
            "<system-reminder>\n"
            "AGENTS.md changed during this session. The rules below replace the "
            "AGENTS.md chain in your instructions; where they differ, follow these.\n\n"
            f"{chain}\n"
            "</system-reminder>"
        )

    def _take_tool_policy_reminder(self) -> Optional[str]:
        """Surface a tool guide that arrived after ``messages[0]`` was pinned.

        The guide is part of the system prompt, which stays byte-stable for the
        window. A tool registered later still has to reach the model, so its
        policy text is appended once, the same way a date rollover is.
        """
        if self._pinned_system_prompt is None:
            return None
        known = set(self._pinned_tool_policies)
        fresh = [prompt for prompt in self._tool_policy_prompts if prompt and prompt not in known]
        if not fresh:
            return None
        self._pinned_tool_policies.extend(fresh)
        body = "\n\n---\n\n".join(fresh)
        return (
            "<system-reminder>\n"
            "Tool guidance added during this session:\n\n"
            f"{body}\n"
            "</system-reminder>"
        )

    def _take_removed_pinned_tools_reminder(self) -> Optional[str]:
        """Name tools the restored prompt documents but this session no longer has.

        A resumed log restores ``messages[0]`` verbatim to preserve the cache
        prefix, so guidance for a tool that has since been deleted (1.5.x logs
        after the 1.6.0 removals) or simply not mounted in this rebuild stays in
        front of the model while the tool table does not contain it. The model
        then calls an unknown tool. State the mismatch once; the pinned prompt
        itself is left untouched so the rest of the cached prefix survives.
        """
        if self._pinned_system_prompt is None or not self._pinned_logged_tools:
            return None
        if self.model is None:
            return None
        current = set(self.model.functions or {})
        removed = list(dict.fromkeys(
            name for name in self._pinned_logged_tools if name and name not in current
        ))
        self._pinned_logged_tools = []
        if not removed:
            return None
        listed = ", ".join(f"'{name}'" for name in removed)
        return (
            "<system-reminder>\n"
            f"These tools are no longer available in this session: {listed}. "
            "Ignore any guidance about them in your instructions and do not call them.\n"
            "</system-reminder>"
        )

    def _take_runtime_context_reminder(self) -> Optional[str]:
        """Emit an in-history ``<system-reminder>`` only when volatile facts changed.

        Mirrors dsh ``RuntimeContextProjection``: ``messages[0]`` stays frozen so
        the cached conversation prefix remains valid; changed runtime facts are
        appended once at the tail and supersede earlier snapshots.
        """
        if self._pinned_system_prompt is None or self._pinned_runtime_state is None:
            return None
        current = self._current_runtime_state()
        prev = self._pinned_runtime_state
        if current == prev:
            return None

        sections: List[str] = []
        if current["channel"] != prev.get("channel", ""):
            if current["channel"]:
                sections.append(
                    f"This turn came in over the `{current['channel']}` IM channel: "
                    "your reply is delivered as chat messages."
                )
            else:
                sections.append(
                    "This turn came in over a direct interactive client (no longer via an IM channel)."
                )
        if current["summary"] != prev.get("summary", "") and current["summary"]:
            sections.append(
                "## Summary of Previous Interactions\n"
                f"{current['summary']}\n"
                "This summary may be outdated; prefer this conversation where they differ."
            )

        self._pinned_runtime_state = current
        if not sections:
            return None
        body = "\n\n".join(sections)
        return (
            "<system-reminder>\n"
            "The following information describes your current session. "
            "It replaces earlier versions of this context:\n\n"
            f"{body}\n"
            "</system-reminder>"
        )

    def _take_refinement_notice_reminder(self) -> Optional[str]:
        """Drain pending self-evolution notices into a ``<refinement_notice>`` block.

        Appended to the next user turn rather than editing ``messages[0]``, so
        newly captured rules or spawned/revised/rolled-back skills take effect
        in the same session while keeping the system prompt prefix cache intact.
        """
        if not self._pending_refinement_notices:
            return None
        notices = list(self._pending_refinement_notices)
        self._pending_refinement_notices.clear()
        if not self.experience_config.inject_experiences:
            return None
        lines = "\n".join(f"- {n}" for n in notices)
        return (
            "<refinement_notice>\n"
            "Self-evolution updates recorded since the previous turn (messages[0] stays frozen for cache stability):\n"
            f"{lines}\n"
            "</refinement_notice>"
        )

    async def get_system_message(self) -> Optional[Message]:
        """Return the system message for the Agent, keeping ``messages[0]`` pinned mid-window."""
        pc = self.prompt_config
        can_pin = self._can_pin_system_prompt()
        has_active_history = bool(self.working_memory.runs)

        # Every reader goes through the logged prompt first, not only the
        # runner: a gateway rebuild hydrates history and the page's usage poll
        # asks for the system message before the next turn. Rendering fresh
        # there pinned a prompt the provider never cached, and the resumed
        # turn paid the whole window uncached.
        if can_pin and has_active_history:
            self._restore_prelude_from_session_log()
        if can_pin and has_active_history and self._pinned_system_prompt is not None:
            return Message(role=pc.system_message_role, content=self._pinned_system_prompt)

        rendered = await self._render_system_message_raw()
        if can_pin and rendered is not None and isinstance(rendered.content, str):
            self._bind_system_pin(rendered.content)
        return rendered

    async def _render_system_message_raw(self) -> Optional[Message]:
        """Render a fresh system message from the Agent's current state."""
        pc = self.prompt_config

        # 0. Minimal mode: one-line system prompt, skip all section assembly.
        # Mirrors CC's CLAUDE_CODE_SIMPLE for minimum token consumption.
        # Activated by PromptConfig(minimal=True) or env AGENTICA_SIMPLE=1.
        if pc.minimal or os.environ.get("AGENTICA_SIMPLE"):
            name = self.name or "Agent"
            content = (
                f"You are {name}, an AI assistant."
                f"\n\nCWD: {os.getcwd()}"
            )
            return Message(role=pc.system_message_role, content=content)

        # 1. Custom system_prompt
        if pc.system_prompt is not None:
            sys_message = ""
            if isinstance(pc.system_prompt, str):
                sys_message = pc.system_prompt
            elif callable(pc.system_prompt):
                sys_message = pc.system_prompt(agent=self)
                if not isinstance(sys_message, str):
                    raise Exception("System prompt must return a string")

            if pc.enable_agentic_prompt:
                sys_message = self._enhance_with_prompt_builder(sys_message)

            if self.response_model is not None and not self.use_structured_outputs:
                sys_message += f"\n{self.get_json_output_prompt()}"

            return Message(role=pc.system_message_role, content=sys_message)

        # 2. Template-based system prompt
        if pc.system_prompt_template is not None:
            system_prompt_kwargs = {"agent": self}
            system_prompt_from_template = pc.system_prompt_template.get_prompt(**system_prompt_kwargs)

            if pc.enable_agentic_prompt:
                system_prompt_from_template = self._enhance_with_prompt_builder(system_prompt_from_template)

            if self.response_model is not None and self.use_structured_outputs is False:
                system_prompt_from_template += f"\n{self.get_json_output_prompt()}"

            return Message(role=pc.system_message_role, content=system_prompt_from_template)

        # 3. No custom prompt → build default
        if self.model is None:
            raise Exception("model not set")

        # 4. PromptBuilder enhanced
        if pc.enable_agentic_prompt:
            return await self._build_enhanced_system_message()

        # 5. Default system message
        #
        # Structure optimised for prefix cache (OpenAI / Anthropic / vLLM):
        #
        #   ┌─ STATIC ZONE ──────────────────────────────────┐
        #   │ description, task, role, instructions,          │  ← never changes
        #   │ guidelines, expected_output, additional_context │     between runs
        #   ├─ SEMI-STATIC ZONE ─────────────────────────────┤
        #   │ workspace context (AGENTS.md etc.)               │  ← frozen once
        #   │ model system message, session guidance (skills) │     per session
        #   ├─ VOLATILE ZONE (after VOLATILE_SYSTEM_MARKER) ─┤
        #   │ workspace memory (frozen),                      │  ← frozen per
        #   │ session summary, json output prompt             │     window
        #   └────────────────────────────────────────────────┘
        #
        # The marker splits the system message into two cache blocks, so churn
        # below it costs only the tail. That is a fallback, not a licence: the
        # tail is still in the prefix of every *message* breakpoint, so anything
        # that changes per turn re-prices the conversation history too. Hence
        # memory / skills are session snapshots, and runtime experiences /
        # refinement notices / clock readings ride the user-turn dynamic zone
        # instead of messages[0].

        instructions = self._get_instructions_list()

        model_instructions = self.model.get_instructions_for_model()
        if model_instructions is not None:
            instructions.extend(model_instructions)
        instructions.extend(self._get_config_directives())

        # ── STATIC ZONE ──────────────────────────────────────────────
        system_message_lines: List[str] = []
        if self.description is not None:
            system_message_lines.append(f"{self.description}\n")
        if pc.task is not None:
            system_message_lines.append(f"Your task is: {pc.task}\n")
        if pc.role is not None:
            system_message_lines.append(f"Your role is: {pc.role}\n")
        if len(instructions) > 0:
            system_message_lines.append("## Instructions")
            if len(instructions) > 1:
                system_message_lines.extend([f"- {instruction}" for instruction in instructions])
            else:
                system_message_lines.append(instructions[0])
            system_message_lines.append("")

        tool_policy_prompts = self._get_tool_policy_prompts()
        if tool_policy_prompts:
            system_message_lines.append("## Tool Usage Guide")
            system_message_lines.append("\n\n---\n\n".join(tool_policy_prompts))
            system_message_lines.append("")

        # Tool use enforcement: instruct the model to call tools instead of
        # describing intended actions in plain text.  Only injected when the
        # agent actually has tools available.
        if self.tools:
            system_message_lines.append(
                "To take an action, call the tool for it; do not describe the call in text instead."
            )
            system_message_lines.append("")

        if pc.guidelines is not None and len(pc.guidelines) > 0:
            system_message_lines.append("## Guidelines")
            if len(pc.guidelines) > 1:
                system_message_lines.extend(pc.guidelines)
            else:
                system_message_lines.append(pc.guidelines[0])
            system_message_lines.append("")

        if pc.expected_output is not None:
            system_message_lines.append(f"## Expected output\n{pc.expected_output}\n")
        if pc.additional_context is not None:
            system_message_lines.append(f"{pc.additional_context}\n")

        # ── SEMI-STATIC ZONE ─────────────────────────────────────────
        workspace_context = await self.get_workspace_context_prompt()
        if workspace_context:
            system_message_lines.append("## Workspace Context")
            system_message_lines.append(self._render_xml_cdata_block("workspace_context", workspace_context))
            system_message_lines.append("")

        system_message_from_model = self.model.get_system_message_for_model()
        if system_message_from_model is not None:
            system_message_lines.append(system_message_from_model)

        # ── DYNAMIC ZONE (at the very end for prefix-cache friendliness) ──
        # Anchor priority order (arch_v5.md §"Lightweight Anchors"):
        # original task -> session guidance -> workspace memory -> experience.
        # The TaskAnchor block is injected first so the original goal stays
        # visible even after compression drops earlier user turns.
        anchor_block = self._get_task_anchor_block()
        if anchor_block:
            system_message_lines.append("## Original Task")
            system_message_lines.append(anchor_block)
            system_message_lines.append("")

        session_guidance = self._get_session_guidance_block()
        if session_guidance:
            system_message_lines.append("## Session Guidance")
            system_message_lines.append(
                self._render_xml_cdata_block("session_guidance", session_guidance)
            )
            system_message_lines.append("")

        # Cache boundary: everything below (workspace memory /
        # session summary / channel) sits below the marker. The marker lets the
        # model layer keep the cache breakpoint on the stable prefix above, so
        # tail differences never invalidate the cached tools+system prefix.
        system_message_lines.append(VOLATILE_SYSTEM_MARKER)
        system_message_lines.extend(await self._volatile_system_tail())

        if len(system_message_lines) > 0:
            return Message(role=pc.system_message_role, content=("\n".join(system_message_lines)).strip())
        return None

    def _enhance_with_prompt_builder(self, base_prompt: str) -> str:
        """Enhance an existing prompt with PromptBuilder modules."""
        sections = [base_prompt]
        sections.append(get_soul_prompt())
        sections.append(get_heartbeat_prompt())
        return "\n\n---\n\n".join(sections)

    async def _build_enhanced_system_message(self) -> Optional[Message]:
        """Build an enhanced system message using PromptBuilder."""
        pc = self.prompt_config

        identity = None
        if self.description:
            identity = self.description
        elif self.name:
            identity = f"You are {self.name}, an AI agent."

        workspace_context = await self.get_workspace_context_prompt()

        base_prompt = PromptBuilder.build_system_prompt(
            identity=identity,
            workspace_context=None,
            enable_heartbeat=True,
            enable_soul=True,
            enable_tools_guide=self._has_file_tools(),
        )

        system_message_lines: List[str] = [base_prompt]

        if self.environment_context:
            system_message_lines.append("\n## Environment & Capabilities")
            system_message_lines.append(
                self._render_xml_cdata_block("environment", self.environment_context)
            )

        user_instructions = self._get_instructions_list()

        tool_policy_prompts = self._get_tool_policy_prompts()
        if tool_policy_prompts:
            system_message_lines.append("\n## Tool Usage Guide")
            system_message_lines.append("\n\n---\n\n".join(tool_policy_prompts))

        if user_instructions:
            system_message_lines.append("\n# User Instructions")
            for instruction in user_instructions:
                system_message_lines.append(f"- {instruction}")

        if self.model is not None:
            model_instructions = self.model.get_instructions_for_model()
            if model_instructions:
                system_message_lines.append("\n## Model Instructions")
                for instruction in model_instructions:
                    system_message_lines.append(f"- {instruction}")

        if pc.task is not None:
            system_message_lines.append(f"\n## Current Task\n{pc.task}")
        if pc.role is not None:
            system_message_lines.append(f"\n## Your Role\n{pc.role}")

        if pc.guidelines and len(pc.guidelines) > 0:
            system_message_lines.append("\n## Guidelines")
            for guideline in pc.guidelines:
                system_message_lines.append(f"- {guideline}")

        if pc.expected_output is not None:
            system_message_lines.append(f"\n## Expected Output\n{pc.expected_output}")
        if pc.additional_context is not None:
            system_message_lines.append(f"\n## Additional Context\n{pc.additional_context}")

        if workspace_context:
            system_message_lines.append("\n## Workspace Context")
            system_message_lines.append(
                self._render_xml_cdata_block("workspace_context", workspace_context)
            )

        # Config directives. Soul already asks for markdown, and the identity
        # line already carries the name when there is no description; skip
        # those two directives here instead of saying them twice.
        directives = [
            d for d in self._get_config_directives()
            if d != "Use markdown to format your answers."
            and not (self.name and not self.description and d == f"Your name is: {self.name}.")
        ]
        if directives:
            system_message_lines.append("\n## Directives")
            for d in directives:
                system_message_lines.append(f"- {d}")

        work_dir = self.work_dir
        if work_dir:
            resolved_work_dir = os.path.abspath(work_dir)
            system_message_lines.append(f"\n**Working directory:** `{resolved_work_dir}`\n")

        anchor_block = self._get_task_anchor_block()
        if anchor_block:
            system_message_lines.append("\n## Original Task")
            system_message_lines.append(anchor_block)

        session_guidance = self._get_session_guidance_block()
        if session_guidance:
            system_message_lines.append("\n## Session Guidance")
            system_message_lines.append(
                self._render_xml_cdata_block("session_guidance", session_guidance)
            )

        # Cache boundary: everything below (workspace memory /
        # session summary / channel) sits below the marker. The marker lets the
        # model layer keep the cache breakpoint on the stable prefix above, so
        # tail differences never invalidate the cached tools+system prefix.
        system_message_lines.append(VOLATILE_SYSTEM_MARKER)
        system_message_lines.extend(await self._volatile_system_tail())

        final_prompt = "\n".join(system_message_lines)
        return Message(role=pc.system_message_role, content=final_prompt.strip())

    async def _volatile_system_tail(self) -> List[str]:
        """Sections below ``VOLATILE_SYSTEM_MARKER``, shared by both system-prompt paths.

        Order: workspace memory, session summary, JSON output instructions, IM
        channel note. Learned experiences are never placed in ``messages[0]``;
        they are injected per turn at the tail of the user message's dynamic
        zone so ``messages[0]`` remains shareable and byte-frozen across turns
        and sessions.
        """
        lines: List[str] = []
        _query = self._get_anchor_query()
        workspace_memory = await self.get_workspace_memory_prompt(query=_query)
        if workspace_memory:
            lines.append("\n## Workspace Memory")
            lines.append(self._render_xml_cdata_block("workspace_memory", workspace_memory))
        if self.working_memory.create_session_summary and self.working_memory.summary is not None:
            lines.append("\n## Summary of Previous Interactions")
            lines.append(self.working_memory.summary.model_dump_json(indent=2))
            lines.append("This summary may be outdated; prefer this conversation where they differ.")

        if self.response_model is not None and not self.use_structured_outputs:
            lines.append("\n" + self.get_json_output_prompt())

        # Per run, so below the cache marker: the same session is reached from
        # the web page, the CLI and IM channels turn by turn. It only names the
        # channel; how a channel renders Markdown is not ours to assert (WeChat
        # renders it, and telling the model otherwise made it hand-roll
        # pseudo-tables out of spaces and symbols).
        if self._run_channel:
            lines.append(
                f"\nThis turn came in over the `{self._run_channel}` IM channel: your reply is "
                "delivered as chat messages."
            )

        return lines

    def convert_context_to_string(self, context: Any) -> str:
        """Convert the context to a string representation.

        ``context`` is typed as Any because it may be a dict, string, callable,
        or any already-resolved object (see Agent._resolve_context).
        """
        try:
            return json.dumps(context, indent=2, default=str, ensure_ascii=False)
        except (TypeError, ValueError, OverflowError) as e:
            logger.warning(f"Failed to convert context to JSON: {e}")
            if not isinstance(context, dict):
                return str(context)
            sanitized_context = {}
            for key, value in context.items():
                try:
                    json.dumps({key: value}, default=str, ensure_ascii=False)
                    sanitized_context[key] = value
                except Exception:
                    sanitized_context[key] = str(value)
            try:
                return json.dumps(sanitized_context, indent=2, ensure_ascii=False)
            except Exception as e:
                logger.error(f"Failed to convert sanitized context to JSON: {e}")
                return str(context)

    async def get_user_message(
            self,
            *,
            message: Optional[Union[str, List]],
            audio: Optional[Any] = None,
            images: Optional[Sequence[Any]] = None,
            videos: Optional[Sequence[Any]] = None,
            **kwargs: Any,
    ) -> Optional[Message]:
        """Return the user message for the Agent."""
        pc = self.prompt_config

        if pc.user_prompt_template is not None:
            user_prompt_kwargs = {"agent": self, "message": message}
            user_prompt_from_template = pc.user_prompt_template.get_prompt(**user_prompt_kwargs)
            return Message(
                role=pc.user_message_role, content=user_prompt_from_template,
                audio=audio, images=images, videos=videos, **kwargs,
            )

        if message is None:
            return None

        if isinstance(message, list):
            return build_user_message_from_sequence(
                message,
                role=pc.user_message_role,
                audio=audio,
                images=images,
                videos=videos,
                **kwargs,
            )

        user_prompt = message
        if self.context is not None:
            user_prompt += "\n\n<context>\n"
            user_prompt += self.convert_context_to_string(self.context) + "\n"
            user_prompt += "</context>"

        return Message(
            role=pc.user_message_role, content=user_prompt,
            audio=audio, images=images, videos=videos, **kwargs,
        )

    def _get_date_block(self) -> Optional[str]:
        """A fresh clock reading on this turn only; earlier readings never change."""
        if not self.prompt_config.add_datetime_to_instructions:
            return None
        pc = self.prompt_config
        now = datetime.now(ZoneInfo(pc.time_zone)) if pc.time_zone else datetime.now().astimezone()
        last = self._last_clock_at
        if last is not None:
            elapsed = now.timestamp() - last.timestamp()
            if now.date() == last.date() and 0 <= elapsed < pc.clock_refresh_seconds:
                return None
        self._last_clock_at = now
        zone = pc.time_zone or f"process timezone {now.tzname()}"
        return f"<session_date>{now.isoformat(timespec='seconds')}[{zone}] ({now.strftime('%A')})</session_date>"

    def _get_git_snapshot_block(self) -> Optional[str]:
        """``<git_snapshot>`` of ``work_dir`` for a session's first turn, if enabled."""
        if not self.prompt_config.add_git_snapshot or not self.work_dir:
            return None
        return build_git_snapshot(os.path.abspath(self.work_dir))

    async def _get_recall_blocks(self, query: str, context: List[Message]) -> Tuple[Optional[str], Optional[str]]:
        """``(<session_recall>, <memory_recall>)`` for a human message, each if enabled.

        One auxiliary call ("memory_recall" task) picks both the MEMORY.md
        entries and the earlier work of any project this message needs.
        ``context`` is what is about to be sent before this turn's message;
        entries and lines already recalled there are skipped. On a session's
        first turn (no user message in ``context``) the session block also
        carries this project's open items and the last asks of recent sessions.
        """
        cfg = self.long_term_memory_config
        slog = self._session_log
        draft = None
        if cfg.recall_sessions and slog is not None and slog.search_index is not None:
            draft = await draft_session_recall_safe(
                slog.search_index,
                self.resolve_auxiliary_model("intent_track"),
                work_dir=slog.cwd,
                session_id=slog.session_id,
                first_turn=not any(m.role == "user" for m in context),
                context=context,
                timeout=cfg.recall_timeout,
            )
        recall_memories = self.enable_long_term_memory and self.workspace is not None and cfg.recall_memories
        work = draft.selector_items() if draft else ()
        if not recall_memories and not work:
            return (draft.render([]) if draft else None), None
        memory_block, picked_work = await build_recall(
            self.workspace if recall_memories else None,
            self.resolve_auxiliary_model("memory_recall"),
            query,
            context,
            limit=cfg.max_memory_entries,
            timeout=cfg.recall_timeout,
            breaker=self._recall_breaker,
            session_id=self.session_id,
            work=work,
            work_limit=RELATED_LIMIT if work else 0,
            work_dir=draft.work_dir if draft else "",
        )
        return (draft.render(picked_work) if draft else None), memory_block

    def _is_human_turn(self, query: str) -> bool:
        """Is this turn's message something a person asked?

        Recall and ``UserPromptSubmit`` both exist for a person's question.
        Not one: a subagent's task (the parent model wrote it, and the shell
        hooks are process-wide, so the parent's consumers would see it with a
        fallback session id), a run marked ``automated_input`` (peer message,
        job report, background-command completion), and the prompts the
        standing-goal loop feeds itself.
        """
        if self._parent_run_id is not None or self._run_automated_input:
            return False
        return not is_goal_generated_prompt(query)

    async def _get_prompt_hook_block(self, query: str) -> Optional[str]:
        """Context ``UserPromptSubmit`` adds: in-process hooks, then shell hooks.

        Both are the same contract on two transports (Python ``RunHooks`` and
        Claude Code's command wire), and both add beside built-in recall.
        ``PromptBlocked`` from a shell hook propagates: refusing the prompt is
        the one thing a consumer here may decide.
        """
        timeout = self.long_term_memory_config.recall_timeout or None
        slog = self._session_log
        shell = asyncio.to_thread(
            collect_prompt_context,
            query,
            session_id=self.session_id,
            work_dir=self.work_dir,
            transcript_path=str(slog.path) if slog is not None else None,
            timeout=timeout,
        )
        parts: List[str] = []
        run_hooks = self._run_hooks
        if run_hooks is not None:
            try:
                local = await asyncio.wait_for(
                    self._runner._dispatch_user_prompt_hook(query), timeout
                )
            except Exception as exc:
                # A broken in-process provider costs this turn its context only.
                logger.warning(f"on_user_prompt hook error: {exc}")
                local = None
            if local:
                parts.append(local)
        external = await shell
        if external:
            parts.append(external)
        return "\n\n".join(parts) or None

    async def get_messages_for_run(
            self,
            *,
            message: Optional[Union[str, List, Dict, Message]] = None,
            audio: Optional[Any] = None,
            images: Optional[Sequence[Any]] = None,
            videos: Optional[Sequence[Any]] = None,
            messages: Optional[Sequence[Union[Dict, Message]]] = None,
            **kwargs: Any,
    ) -> Tuple[Optional[Message], List[Message], List[Message]]:
        """Build and return ``(system_message, user_messages, messages_for_model)``.

        ``user_messages`` is this turn's input exactly as sent, and history
        keeps it that way: the next request must repeat these bytes or the
        provider's prefix cache breaks at this message. Its last user message
        is a copy that also carries this turn's recall, hook context and
        file-change note, recorded on ``_request_only_blocks`` so readers that
        want what the person typed use ``durable_content()``.

        ``messages_for_model`` is the request: system prompt, replayed history
        and ``user_messages``.
        """
        # Popped before anything else: kwargs flows on to get_user_message and
        # must not carry recall-only keys there.
        explicit_recall_query = str(kwargs.pop("recall_query", "") or "").strip()
        pc = self.prompt_config
        messages_for_model: List[Message] = []

        system_message = await self.get_system_message()
        if system_message is not None:
            messages_for_model.append(system_message)

        pending_preamble: Optional[str] = None
        if messages is None and self.add_history_to_context:
            history: List[Message] = self.working_memory.get_messages_from_last_n_runs(
                last_n=self.num_history_turns, skip_role=pc.system_message_role
            )
            history = apply_history_pipeline(
                history,
                config=self.history_config,
                user_filter=self.history_filter,
            )
            if history:
                last = history[-1]
                if is_pending_window_preamble(last):
                    pending_preamble = last.content if isinstance(last.content, str) else None
                    history = history[:-1]
            if len(history) > 0:
                logger.debug(f"Adding {len(history)} messages from history")
                if self.run_response.extra_data is None:
                    self.run_response.extra_data = RunResponseExtraData(history=history)
                else:
                    if self.run_response.extra_data.history is None:
                        self.run_response.extra_data.history = history
                    else:
                        self.run_response.extra_data.history.extend(history)
                messages_for_model += history

        user_messages: List[Message] = []
        if message is not None:
            if isinstance(message, Message):
                user_messages.append(message)
            elif isinstance(message, str) or isinstance(message, list):
                user_message: Optional[Message] = await self.get_user_message(
                    message=message, audio=audio, images=images, videos=videos, **kwargs
                )
                if user_message is not None:
                    user_messages.append(user_message)
            elif isinstance(message, dict):
                user_messages.append(Message.model_validate(message))
            else:
                logger.warning(f"Invalid message type: {type(message)}")
        elif messages is not None and len(messages) > 0:
            for _m in messages:
                if isinstance(_m, Message):
                    user_messages.append(_m)
                elif isinstance(_m, dict):
                    user_messages.append(Message.model_validate(_m))
                else:
                    raise ValueError(f"Invalid messages item type: {type(_m)}")

        if any(user_message.images for user_message in user_messages):
            if not self.model.supports_images and not has_fallback_vision_model(self):
                self.model.validate_image_input()

        # Per-turn recall fires for both entry styles:
        # - ``message=str``: the string is the query.
        # - ``messages=list``: callers that rebuild history every turn (e.g. IM
        #   adapters) pass [history..., this turn's user message]; the last
        #   user message is the query and the block is prepended to it. History
        #   items themselves are never modified.
        # Dedup sees everything sent before this turn's message — the system
        # prompt, replayed history, and the earlier items of a ``messages=``
        # list — so a block the caller carried over is not recalled twice.
        # The block goes *before* the user's question: long-context models pay
        # least attention to the middle, so the fresh question sits at the
        # very bottom where it is read last and weighs most.
        # ``recall_query`` (via run(**kwargs)) lets a caller that wraps the
        # user's ask in bulky instructions — e.g. an IM gateway prepending a
        # SOP to every message — name the bare ask, so recall matches on what
        # the user actually said instead of the wrapper's high-frequency terms.
        recall_query: Optional[str] = explicit_recall_query or None
        if recall_query is None:
            if isinstance(message, str):
                recall_query = message
            elif message is None and messages is not None and user_messages:
                last_msg = user_messages[-1]
                if last_msg.role == "user" and isinstance(last_msg.content, str):
                    recall_query = last_msg.content
        # Recall, hook context and the file-change note go on the request copy
        # of the last user message only; see the docstring.
        request_only: List[str] = []
        if (
            recall_query
            and user_messages
            and isinstance(user_messages[-1].content, str)
            and self._is_human_turn(recall_query)
        ):
            prior = messages_for_model + user_messages[:-1]
            first_turn = not any(m.role == "user" for m in prior)
            # Built-in recall and the UserPromptSubmit hooks run side by side;
            # each adds its own block, neither replaces the other.
            (session_block, memory_block), hook_block = await asyncio.gather(
                self._get_recall_blocks(recall_query, prior),
                self._get_prompt_hook_block(recall_query),
            )
            git_block = self._get_git_snapshot_block() if first_turn else None
            original = user_messages[-1].content
            stored = _join_prefix([git_block], original)
            if stored != original:
                # A ``messages=`` item may be the caller's own Message object,
                # kept in its history and passed again next turn; rewrite a
                # copy so the block never leaks into the caller's state.
                last = user_messages[-1]
                user_messages[-1] = last.model_copy(update={"content": stored})
            request_only = [block for block in (session_block, memory_block, hook_block) if block]

        # Clock context is runtime-authored, even for automated inputs and
        # subagents. Save its wire bytes, but keep the human transcript clean.
        if user_messages and user_messages[-1].role == "user" and isinstance(user_messages[-1].content, str):
            clock = self._get_date_block()
            if clock:
                last = user_messages[-1]
                user_messages[-1] = last.model_copy(update={"content": f"{clock}\n\n{last.content}"})
                user_messages[-1]._request_only_blocks = [*last._request_only_blocks, clock]

        # Files the model read in earlier turns may have been edited between
        # turns (the user's editor, git). The note is for this request only.
        if user_messages and isinstance(user_messages[-1].content, str):
            note = self.take_external_file_change_note()
            if note:
                request_only.insert(0, note)

        # Append volatile runtime deltas (IM channel switch, updated session
        # summary) in-history rather than mutating messages[0].
        # The reminder stays in history: the next live turn and /resume must
        # both still see it.
        if (
            self.add_history_to_context
            and len(self.working_memory.runs) > 0
            and self._can_pin_system_prompt()
            and user_messages
            and isinstance(user_messages[-1].content, str)
        ):
            pieces = [
                piece
                for piece in (
                    self._take_removed_pinned_tools_reminder(),
                    self._take_agents_md_reminder(),
                    self._take_tool_policy_reminder(),
                    self._take_runtime_context_reminder(),
                )
                if piece
            ]
            if pieces:
                reminder = "\n\n".join(pieces)
                last = user_messages[-1]
                user_messages[-1] = last.model_copy(
                    update={"content": f"{reminder}\n\n{last.content}"}
                )

        if pending_preamble and user_messages:
            fold_window_preamble(user_messages[0], pending_preamble)
            self.working_memory.drop_pending_window_preamble()

        if request_only:
            durable = user_messages[-1]
            sent = durable.model_copy(update={"content": _insert_request_only(durable.content, request_only)})
            sent._request_only_blocks = [*durable._request_only_blocks, *request_only]
            user_messages[-1] = sent

        if user_messages and user_messages[-1].role == "user" and isinstance(user_messages[-1].content, (str, list)):
            last_content = user_messages[-1].content
            if recall_query:
                exp_query = recall_query
            elif isinstance(last_content, list):
                text_parts = [
                    str(part.get("text") or "")
                    for part in last_content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                exp_query = " ".join(p for p in text_parts if p.strip()) or self._get_anchor_query()
            else:
                exp_query = self._get_anchor_query()
            tail_blocks = [
                b
                for b in (
                    await self.render_experience_dynamic_block(query=exp_query),
                    self._take_refinement_notice_reminder(),
                    self._get_enabled_skills_reminder(),
                )
                if b
            ]
            dz_wrapped = _wrap_dynamic_zone(tail_blocks)
            if dz_wrapped:
                cur = user_messages[-1]
                if isinstance(cur.content, list):
                    new_content = [*cur.content, {"type": "text", "text": dz_wrapped}]
                else:
                    new_content = f"{cur.content}\n\n{dz_wrapped}" if cur.content else dz_wrapped
                sent = cur.model_copy(update={"content": new_content})
                sent._request_only_blocks = [*cur._request_only_blocks, dz_wrapped]
                user_messages[-1] = sent
        messages_for_model.extend(user_messages)
        self.run_response.messages = messages_for_model
        return system_message, user_messages, messages_for_model

    async def get_messages_for_notes(self) -> List[Message]:
        """System prompt + replayed history: the prefix the last request sent.

        ``get_messages_for_run`` without a new user message and without its
        side effects on ``run_response``. Used by the idle ``/compact`` notes
        pass, which must send the same prefix to hit the prompt cache.
        """
        pc = self.prompt_config
        messages: List[Message] = []
        system_message = await self.get_system_message()
        if system_message is not None:
            messages.append(system_message)
        if self.add_history_to_context:
            history = self.working_memory.get_messages_from_last_n_runs(
                last_n=self.num_history_turns, skip_role=pc.system_message_role
            )
            messages += apply_history_pipeline(
                history,
                config=self.history_config,
                user_filter=self.history_filter,
            )
        return messages

