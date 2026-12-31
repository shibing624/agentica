# -*- coding: utf-8 -*-
"""Tests for P1-1: skill version archiving/rollback, audit log, cross-session gate, ablation & refinement_notice."""
import json
from types import SimpleNamespace

import pytest

from agentica.agent import Agent
from agentica.agent.config import ExperienceConfig, SkillUpgradeConfig
from agentica.experience.compiled_store import CompiledExperienceStore
from agentica.experience.compiler import CompiledCard, ExperienceCompiler
from agentica.experience.skill_upgrade import SkillEvolutionManager
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.workspace import Workspace


class _DummyModel(Model):
    id: str = "dummy-model"
    name: str = "DummyModel"
    provider: str = "openai"

    @property
    def request_kwargs(self):
        return {}

    async def invoke(self, *args, **kwargs):
        return None

    async def invoke_stream(self, *args, **kwargs):
        if False:
            yield None

    def parse_provider_response(self, response, **kwargs):
        return ModelResponse(content="ok")

    def parse_provider_response_delta(self, response_delta):
        return ModelResponse(content="")

    async def response(self, messages, **kwargs):
        return ModelResponse(content="ok")

    async def response_stream(self, messages, **kwargs):
        yield ModelResponse(content="ok")


class _FakeLLM:
    def __init__(self, reply: str):
        self._reply = reply

    async def response(self, messages):
        return SimpleNamespace(content=self._reply)


VALID_SKILL_V1 = """---
name: parser-safety
description: Avoid silent UTF-8 decode bugs
---

Handle non-UTF-8 inputs safely.

## Gotchas
- ⚠️ Always pass errors="replace" when decoding untrusted bytes.
"""

VALID_SKILL_V2 = """---
name: parser-safety
description: Avoid silent UTF-8 decode bugs (v2)
---

Handle non-UTF-8 inputs safely and validate BOM headers.

## Gotchas
- ⚠️ Always pass errors="replace" when decoding untrusted bytes.
- ⚠️ Strip UTF-8 BOM before JSON parsing.
"""


@pytest.mark.asyncio
async def test_skill_revise_archives_version_logs_audit_and_supports_rollback(tmp_path):
    gen_dir = tmp_path / "generated_skills"
    mgr = SkillEvolutionManager()

    # 1. Spawn v1
    spawn_payload = json.dumps({
        "action": "install_shadow",
        "skill_name": "parser-safety",
        "source_experience": "utf8_decode",
        "skill_md": VALID_SKILL_V1,
    })
    slug = await mgr.maybe_spawn_skill(
        model=_FakeLLM(spawn_payload),
        candidates=[{"title": "utf8_decode", "content": "Always decode safely", "repeat_count": 3, "type": "correction"}],
        existing_skills=[],
        generated_skills_dir=gen_dir,
    )
    assert slug == "parser-safety"
    skill_dir = gen_dir / slug
    audit = mgr.read_refinement_audit(skill_dir)
    assert len(audit) == 1
    assert audit[0]["action"] == "spawn"
    assert audit[0]["version_before"] == 0
    assert audit[0]["version_after"] == 1

    # 2. Record 5 episodes to hit checkpoint, then revise -> v2
    for i in range(5):
        mgr.record_episode(skill_dir / "episodes.jsonl", outcome="success", query=f"q{i}")
        mgr.update_meta_after_episode(skill_dir / "meta.json", outcome="success")

    revise_payload = json.dumps({
        "decision": "revise",
        "reason": "Add BOM gotcha",
        "revised_skill_md": VALID_SKILL_V2,
    })
    decision = await mgr.maybe_update_skill_state(
        model=_FakeLLM(revise_payload),
        skill_dir=skill_dir,
        checkpoint_interval=5,
    )
    assert decision == "revise"
    assert mgr.read_meta(skill_dir / "meta.json")["version"] == 2
    assert (skill_dir / "history" / "v1.md").exists()
    assert "Strip UTF-8 BOM" in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "Strip UTF-8 BOM" not in (skill_dir / "history" / "v1.md").read_text(encoding="utf-8")

    # 3. Roll back to v1
    restored = mgr.rollback_skill_version(skill_dir, reason="regression in v2")
    assert restored == 1
    assert (skill_dir / "history" / "v2.md").exists()
    assert mgr.list_skill_versions(skill_dir) == [1, 2]
    assert "Strip UTF-8 BOM" not in (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    meta = mgr.read_meta(skill_dir / "meta.json")
    assert meta["version"] == 3
    assert meta["restored_from_version"] == 1

    audit = mgr.read_refinement_audit(skill_dir)
    assert [e["action"] for e in audit] == ["spawn", "revise", "restore"]
    assert audit[-1]["rollback_of"] == 2


@pytest.mark.asyncio
async def test_min_distinct_sessions_blocks_single_session_candidate(tmp_path):
    exp_dir = tmp_path / "experiences"
    index_path = tmp_path / "EXPERIENCE.md"
    store = CompiledExperienceStore(exp_dir=exp_dir, index_path=index_path)

    # 3 repeats all inside session-A
    for _ in range(3):
        await store.write(
            CompiledCard(
                title="use_uv_run",
                content="Rule: Always use uv run",
                experience_type="correction",
                correction_key="use_uv_run",
                session_id="sess-A",
            )
        )

    # Default min_distinct_sessions=1 passes
    c1 = SkillEvolutionManager.get_candidate_cards(exp_dir, min_repeat_count=3, min_distinct_sessions=1)
    assert len(c1) == 1
    assert c1[0]["sessions"] == ["sess-A"]

    # min_distinct_sessions=2 blocks single-session candidate
    c2 = SkillEvolutionManager.get_candidate_cards(exp_dir, min_repeat_count=3, min_distinct_sessions=2)
    assert c2 == []

    # One more occurrence in session-B unlocks cross-session promotion
    await store.write(
        CompiledCard(
            title="use_uv_run",
            content="Rule: Always use uv run",
            experience_type="correction",
            correction_key="use_uv_run",
            session_id="sess-B",
        )
    )
    c3 = SkillEvolutionManager.get_candidate_cards(exp_dir, min_repeat_count=3, min_distinct_sessions=2)
    assert len(c3) == 1
    assert set(c3[0]["sessions"]) == {"sess-A", "sess-B"}


@pytest.mark.asyncio
async def test_inject_experiences_ablation_and_refinement_notice_keeps_system_prompt_frozen(tmp_path):
    ws = Workspace(path=str(tmp_path / "ws"))
    ws.initialize()
    store = ws.get_compiled_experience_store()
    await store.write(
        CompiledCard(
            title="prefer_pytest",
            content="Rule: Always run pytest instead of unittest",
            experience_type="correction",
            correction_key="prefer_pytest",
            session_id="sess-1",
        )
    )

    # 1. Ablation: inject_experiences=False suppresses experience prompt AND refinement notices
    agent_off = Agent(
        workspace=ws,
        enable_experience_capture=True,
        experience_config=ExperienceConfig(inject_experiences=False),
        enable_session_log=False,
    )
    assert await agent_off.get_experience_prompt("pytest") is None
    agent_off.queue_refinement_notice("New generated skill `foo` is available.")
    assert agent_off._take_refinement_notice_reminder() is None

    # 2. Normal mode: refinement_notice lands in next user message, NOT messages[0]
    agent_on = Agent(
        model=_DummyModel(),
        workspace=ws,
        enable_experience_capture=True,
        experience_config=ExperienceConfig(inject_experiences=True),
        enable_session_log=False,
    )
    assert await agent_on.get_experience_prompt("pytest") is not None

    sys_msg_1, _, _ = await agent_on.get_messages_for_run(message="turn 1")
    agent_on.queue_refinement_notice("Recorded user correction rule: Always use ruff.")
    sys_msg_2, user_msgs_2, _ = await agent_on.get_messages_for_run(message="turn 2")

    # System prompt stays byte-identical (cache safe)
    assert (sys_msg_1.content if sys_msg_1 else "") == (sys_msg_2.content if sys_msg_2 else "")
    assert "<refinement_notice>" in user_msgs_2[-1].content
    assert "Always use ruff." in user_msgs_2[-1].content

    # Drained after one delivery (not repeated on turn 3)
    _, user_msgs_3, _ = await agent_on.get_messages_for_run(message="turn 3")
    assert "<refinement_notice>" not in user_msgs_3[-1].content


@pytest.mark.asyncio
async def test_experience_dynamic_zone_respects_session_scope_cap_3_and_cross_session_prefix(tmp_path):
    ws = Workspace(path=str(tmp_path / "ws"))
    ws.initialize()
    store = ws.get_compiled_experience_store()
    for word in ("alpha", "beta", "gamma", "delta"):
        await store.write(
            ExperienceCompiler.compile_correction({
                "is_correction": True,
                "should_persist": True,
                "persist_target": "experience",
                "rule": f"Use {word} tooling for python",
                "why": "useful",
                "how_to_apply": "apply always",
                "category": "workflow",
                "confidence": 0.95,
                "scope": "cross_session",
                "session_id": "sess-other",
            })
        )
    # Legacy on-disk session card belonging to sess-A must be visible in sess-A
    # and never leak into sess-B's frozen snapshot.
    sess_a_card = CompiledCard(
        title="sess_a_secret_python",
        content="Rule: Session only rule for python\nHow to apply: only in sess-A\nScope: session",
        experience_type="correction",
        correction_key="sess_a_secret_python",
        session_id="sess-A",
    )
    await store.write(sess_a_card)
    await store.write(sess_a_card)  # higher frequency so it enters sess-A's top-3

    agent_a = Agent(
        model=_DummyModel(),
        workspace=ws,
        session_id="sess-A",
        enable_experience_capture=True,
        enable_session_log=False,
    )
    agent_b = Agent(
        model=_DummyModel(),
        workspace=ws,
        session_id="sess-B",
        enable_experience_capture=True,
        enable_session_log=False,
    )
    sys_a, user_a, _ = await agent_a.get_messages_for_run(message="python")
    sys_b, user_b, _ = await agent_b.get_messages_for_run(message="python")

    # Cross-session messages[0] is byte-identical even with different session experiences!
    assert sys_a is not None and sys_b is not None
    assert sys_a.content == sys_b.content
    assert "## Learned Experiences" not in sys_a.content
    assert "Session only rule" in user_a[-1].content
    assert "Session only rule" not in user_b[-1].content
    assert user_b[-1].content.count("### ") == 3
    assert user_a[-1].durable_content() == "python"
