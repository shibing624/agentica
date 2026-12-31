# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Tests for ImBotController, capability-URL card pages (/c/<token>),
deliverable file auto-push, and live CLI AttachServer integration.
"""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

pytest.importorskip("fastapi", reason="gateway tests require fastapi")
pytest.importorskip("agentica_gateway", reason="requires agentica_gateway")

from fastapi.testclient import TestClient

from agentica import live as peers
from agentica.agent.base import SteerItem
from agentica.live.attach import AttachServer
from agentica.session.log import SessionLog
from agentica_gateway import deps
from agentica_gateway.card_page import (
    PAGE_HEADERS,
    STYLE_SHA,
    CardRegistry,
    card_page,
    credential,
)
from agentica_gateway.channels.base import Channel, ChannelType, Message
from agentica_gateway.main import app
from agentica_gateway.services.agent_service import ChatResult
from agentica_gateway.services import im_bot as im_bot_mod
from agentica_gateway.services.im_bot import (
    ImBotController,
    normalize_im_command_text,
    parse_im_command,
)
from agentica_gateway.services.im_files import (
    collect_auto_push_files,
    extract_output_file_references,
    format_file_size,
)
from agentica.agent.approvals import approval_decision_from_key
from agentica.session.catalog import LiveState
from agentica_gateway.services.im_bot import menus as im_menus_mod


class FakeChannel(Channel):
    """In-memory IM channel recording outbound texts and files."""

    def __init__(self) -> None:
        super().__init__()
        self._connected = True
        self.sent: List[Tuple[str, str]] = []
        self.files: List[Tuple[str, str, bytes, str]] = []

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.WECHAT

    async def connect(self) -> bool:
        self._connected = True
        return True

    async def disconnect(self) -> None:
        self._connected = False

    async def send(self, channel_id: str, content: str, **kwargs) -> bool:
        self.sent.append((channel_id, content))
        return True

    async def send_file(
        self,
        channel_id: str,
        data: bytes,
        filename: str,
        mime_type: str = "application/octet-stream",
    ) -> bool:
        self.files.append((channel_id, filename, data, mime_type))
        return True


class FakeChannelManager:
    def __init__(self, channel: FakeChannel) -> None:
        self._channel = channel

    def get_channel(self, channel_type: ChannelType):
        return self._channel

    async def send(self, channel_type: ChannelType, channel_id: str, content: str, **kwargs) -> bool:
        return await self._channel.send(channel_id, content, **kwargs)

    async def send_file(
        self,
        channel_type: ChannelType,
        channel_id: str,
        data: bytes,
        filename: str,
        mime_type: str = "application/octet-stream",
    ) -> bool:
        return await self._channel.send_file(
            channel_id, data, filename=filename, mime_type=mime_type,
        )


class FakeAgentService:
    """Stub AgentService recording chat calls and supporting work_dir/profile/cancel."""

    def __init__(self, default_work_dir: str) -> None:
        self.work_dirs: Dict[str, str] = {}
        self.profiles: Dict[str, str] = {}
        self.approval_modes: Dict[str, str] = {}
        self.active_sessions: set = set()
        self.cancelled_sessions: List[str] = []
        self.steered: List[Tuple[str, str]] = []
        self.undelivered_steer: Dict[str, List[SteerItem]] = {}
        self.chat_calls: List[Tuple[str, str, str]] = []
        self.chat_channels: List[Optional[str]] = []
        self.bg_jobs: Dict[str, List[dict]] = {}
        self.subagent_runs: Dict[str, List[dict]] = {}
        self.pending_switches: Dict[str, dict] = {}
        self.chat_handler = None
        self.default_work_dir = default_work_dir

    def set_session_work_dir(self, session_id: str, work_dir: str, owner=None) -> None:
        self.work_dirs[session_id] = work_dir

    def get_session_work_dir(self, session_id: str, owner=None) -> str:
        return self.work_dirs.get(session_id, self.default_work_dir)

    def session_log_for(self, session_id: str, owner=None) -> SessionLog:
        wd = self.get_session_work_dir(session_id, owner)
        return SessionLog(session_id=session_id, work_dir=wd, user_id=owner or "default")

    def session_profile_name(self, session_id: str, owner=None) -> str:
        return self.profiles.get(session_id, "")

    def session_model_config(self, session_id: str, owner=None) -> dict:
        prof = self.profiles.get(session_id, "default")
        return {
            "profile": prof,
            "model_provider": "openai",
            "model_name": "gpt-4o",
        }

    async def set_session_profile(self, session_id: str, name: str, owner=None) -> dict:
        self.profiles[session_id] = name
        return self.session_model_config(session_id, owner)

    def set_session_approval_mode(self, session_id: str, mode: str, owner=None) -> None:
        self.approval_modes[session_id] = mode

    def seed_session_approval_mode(self, session_id: str, mode, owner=None) -> None:
        if mode and session_id not in self.approval_modes:
            self.approval_modes[session_id] = mode

    def get_session_approval_mode(self, session_id: str, owner=None) -> str:
        return self.approval_modes.get(session_id, "auto")

    def is_session_active(self, session_id: str, owner=None) -> bool:
        return session_id in self.active_sessions

    def live_state(self, owner=None) -> LiveState:
        return LiveState(running=set(self.active_sessions))

    def has_cached_session(self, session_id: str, owner=None) -> bool:
        return True

    def cancel_session(self, session_id: str, owner=None) -> bool:
        self.cancelled_sessions.append(session_id)
        if session_id in self.active_sessions:
            self.active_sessions.discard(session_id)
            return True
        return False

    def steer_session(self, session_id: str, text: str, owner=None) -> bool:
        if session_id in self.active_sessions:
            self.steered.append((session_id, text))
            return True
        return False

    def take_undelivered_steer(self, session_id: str, owner=None) -> List[SteerItem]:
        return self.undelivered_steer.pop(session_id, [])

    def list_background_jobs(self, session_id: str, owner=None) -> List[dict]:
        return list(self.bg_jobs.get(session_id, []))

    def list_all_background_jobs(self, owner=None) -> List[dict]:
        out: List[dict] = []
        for sid, jobs in self.bg_jobs.items():
            for j in jobs:
                row = dict(j)
                row.setdefault("session_id", sid)
                out.append(row)
        return out

    def list_subagent_runs(self, session_id: str, owner=None) -> List[dict]:
        return [dict(r) for r in self.subagent_runs.get(session_id, [])]

    def list_all_subagent_runs(self, owner=None) -> List[dict]:
        out: List[dict] = []
        for sid, rows in self.subagent_runs.items():
            for r in rows:
                row = dict(r)
                row.setdefault("session_id", sid)
                out.append(row)
        return out

    def pending_model_switch(self, session_id: str, owner=None):
        return self.pending_switches.get(session_id)

    def _cached_agent_for_owner(self, session_id: str, owner=None):
        return None

    def background_job_output(self, session_id: str, job_id: str, owner=None, max_lines: int = 400, max_chars: int = 20000):
        for j in self.bg_jobs.get(session_id, []):
            if job_id in {j.get("id"), str(j.get("num")), f"#{j.get('num')}", str(j.get("pid"))}:
                return {**j, "output": j.get("output", ""), "log_path": j.get("log_path", "")}
        return None

    async def stop_background_job(self, session_id: str, job_id: str, owner=None):
        for j in self.bg_jobs.get(session_id, []):
            if job_id in {j.get("id"), str(j.get("num")), f"#{j.get('num')}", str(j.get("pid"))}:
                j["status"] = "stopped"
                j["finished_at_ms"] = j.get("started_at_ms", 0) + 1000
                return j
        return None

    async def stop_all_session_background_jobs(self, session_id: str, owner=None) -> List[dict]:
        stopped = []
        for j in self.bg_jobs.get(session_id, []):
            if j.get("status") == "running":
                j["status"] = "stopped"
                j["finished_at_ms"] = j.get("started_at_ms", 0) + 1000
                stopped.append(j)
        return stopped

    async def chat(
        self,
        message: str,
        session_id: str,
        user_id: str = "default",
        owner=None,
        media=None,
        channel=None,
    ) -> ChatResult:
        wd = self.get_session_work_dir(session_id, owner)
        self.chat_calls.append((session_id, wd, message))
        self.chat_channels.append(channel)
        if self.chat_handler is not None:
            return await self.chat_handler(message, session_id, wd)
        return ChatResult(
            content=f"done: {message}",
            tool_calls=1,
            session_id=session_id,
            user_id=user_id,
        )


def _msg(text: str, chat_id: str = "wx-chat-1", sender: str = "user-1") -> Message:
    return Message(
        channel=ChannelType.WECHAT,
        channel_id=chat_id,
        sender_id=sender,
        sender_name="Alice",
        content=text,
        message_id=f"msg-{text[:10]}",
    )


class TestCardPageAndRoutes:
    """Zero-JS capability-URL card page (/c/<token>) modeled on agent-autoloop."""

    def test_credential_is_deterministic_and_tamper_evident(self):
        t1 = credential("secret-a", "card", "id1", "100.0")
        t2 = credential("secret-a", "card", "id1", "100.0")
        t3 = credential("secret-b", "card", "id1", "100.0")
        assert t1 == t2
        assert t1 != t3
        assert "=" not in t1

    def test_card_page_renders_two_forms_and_strict_csp(self):
        reg = CardRegistry(secret_provider=lambda: "s3cr3t")
        card = reg.create(
            kind="ask",
            title="Select deployment target <prod>?",
            text="Line 1 & Line 2",
            options=["Staging (recommended)", "Production"],
            recommend=0,
        )
        html = card_page(card)
        assert f"sha256-{STYLE_SHA}" in PAGE_HEADERS["content-security-policy"]
        assert "default-src 'none'" in PAGE_HEADERS["content-security-policy"]
        assert "&lt;prod&gt;" in html
        assert "Line 1 &amp; Line 2" in html
        assert html.count('<form method="post">') == 2
        assert '<button name="choice" value="0" class="best" autofocus>Staging (recommended)</button>' in html
        assert '<input name="text" placeholder="别的想法" aria-label="别的想法" required>' in html

    def test_http_get_and_post_card_prg_without_login(self, monkeypatch):
        reg = CardRegistry(secret_provider=lambda: "test-secret")
        resolved = []
        card = reg.create(
            kind="approval",
            title="Allow command?",
            text="$ git push origin main",
            options=["允许一次 (Allow)", "拒绝 (Deny)"],
            values=["allow", "deny"],
            on_resolve=lambda c: resolved.append(c.selected_value),
        )
        monkeypatch.setattr(deps, "card_registry", reg)
        client = TestClient(app)

        # GET /c/<token> works without any auth cookie/token
        r_get = client.get(f"/c/{card.token}")
        assert r_get.status_code == 200
        assert "Allow command?" in r_get.text
        assert r_get.headers["content-security-policy"] == PAGE_HEADERS["content-security-policy"]

        # POST /c/<token> answers and returns 303 See Other
        r_post = client.post(
            f"/c/{card.token}",
            content="choice=0",
            headers={"content-type": "application/x-www-form-urlencoded"},
            follow_redirects=False,
        )
        assert r_post.status_code == 303
        assert r_post.headers["location"] == f"/c/{card.token}"
        assert resolved == ["allow"]

        # Subsequent GET shows read-only settled outcome
        r_after = client.get(f"/c/{card.token}")
        assert r_after.status_code == 200
        assert "你选了「允许一次 (Allow)」" in r_after.text
        assert "<form" not in r_after.text

        # Second POST is a no-op
        client.post(
            f"/c/{card.token}",
            content="choice=1",
            headers={"content-type": "application/x-www-form-urlencoded"},
            follow_redirects=False,
        )
        assert resolved == ["allow"]
        assert card.selected_value == "allow"

        # Unknown token returns 404
        assert client.get("/c/nonexistent-token").status_code == 404


class TestImFileExtraction:
    """Deliverable file extraction modeled on OpenBitFun bot/mod.rs."""

    def test_extracts_deliverables_and_skips_code_or_fenced_blocks(self, tmp_path):
        chart = tmp_path / "chart.png"
        chart.write_bytes(b"\x89PNG\r\n")
        report = tmp_path / "report.pdf"
        report.write_bytes(b"%PDF-1.4")
        code_file = tmp_path / "main.py"
        code_file.write_text("print(1)\n", encoding="utf-8")

        md = (
            "已完成分析，图表见 ![Chart](chart.png) 和报告 [PDF](report.pdf)。\n"
            f"源码在 [main.py]({code_file})。\n"
            "```markdown\n"
            "![Fake](fake.png)\n"
            "```\n"
            "行内示例 `[ign](ignore.pdf)` 不应触发上传。"
        )
        refs = extract_output_file_references(md)
        assert "chart.png" in refs
        assert "report.pdf" in refs
        assert "fake.png" not in refs
        assert "ignore.pdf" not in refs

        files = collect_auto_push_files(md, str(tmp_path))
        names = [f.name for f in files]
        assert names == ["chart.png", "report.pdf"]
        assert format_file_size(1024 * 1024 * 2) == "2.0MB"
        assert format_file_size(2048) == "2KB"

    def test_blocks_path_traversal_outside_work_dir(self, tmp_path):
        outside = tmp_path / "secret.pdf"
        outside.write_bytes(b"%PDF")
        sub = tmp_path / "sub"
        sub.mkdir()
        md = "Here is [escape](../secret.pdf)"
        assert collect_auto_push_files(md, str(sub)) == []


class TestCommandParsing:
    """Command parsing with Chinese aliases and full-width digit normalization."""

    def test_parses_commands_and_aliases(self):
        assert parse_im_command("/menu").kind == "menu"
        assert parse_im_command("菜单").kind == "menu"
        assert parse_im_command("/project").kind == "project"
        assert parse_im_command("项目").kind == "project"
        assert parse_im_command("切换项目").kind == "project"
        assert parse_im_command("切换工作区").kind == "project"
        assert parse_im_command("/new 帮我跑测试") == parse_im_command("/n 帮我跑测试")
        assert parse_im_command("/new 帮我跑测试").arg == "帮我跑测试"
        assert parse_im_command("/session").kind == "session"
        assert parse_im_command("会话").kind == "session"
        assert parse_im_command("切换会话").kind == "session"
        # Old `/switch` and `/resume` were removed in favour of `/project` and `/session`
        assert parse_im_command("/switch").kind == "chat"
        assert parse_im_command("/resume").kind == "chat"
        assert parse_im_command("/cancel").kind == "cancel"
        assert parse_im_command("停止").kind == "cancel"
        assert parse_im_command("/ps").kind == "ps"
        assert parse_im_command("后台").kind == "ps"
        assert parse_im_command("后台任务").kind == "ps"
        assert parse_im_command("/stop term_1") == im_bot_mod.ImCommand(kind="stop_bg", arg="term_1")
        assert parse_im_command("/stop all") == im_bot_mod.ImCommand(kind="stop_bg", arg="all")
        assert parse_im_command("/verbose").arg == "on"
        assert parse_im_command("简洁").arg == "off"
        assert parse_im_command("/history") == im_bot_mod.ImCommand(kind="history", arg="")
        assert parse_im_command("/recent 5") == im_bot_mod.ImCommand(kind="history", arg="5")
        assert parse_im_command("历史").kind == "history"
        assert parse_im_command("最近对话").kind == "history"
        # Keep `/h` bound to `/help`.
        assert parse_im_command("/h").kind == "help"

    def test_parses_fullwidth_and_suffixed_numbers(self):
        assert normalize_im_command_text("１２") == "12"
        cmd1 = parse_im_command("１。")
        assert cmd1.kind == "number" and cmd1.number == 1
        cmd2 = parse_im_command("2)")
        assert cmd2.kind == "number" and cmd2.number == 2
        assert parse_im_command("100").kind == "chat"


class TestImBotControllerFlows:
    """End-to-end controller state machine, shared SessionLog, and CLI attach."""

    @pytest.fixture(autouse=True)
    def isolated_env(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        proj_root = home / "projects"
        cache_dir = home / "cache"
        short_attach = tempfile.mkdtemp(prefix="ag-im-")
        monkeypatch.setenv("AGENTICA_HOME", str(home))
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(proj_root))
        monkeypatch.setenv("AGENTICA_ATTACH_DIR", short_attach)
        monkeypatch.setattr(peers, "AGENTICA_CACHE_DIR", str(cache_dir))
        monkeypatch.setattr(im_menus_mod, "is_system_temp_path", lambda p: Path(str(p)).name == "sys_tmp")
        yield tmp_path
        shutil.rmtree(short_attach, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_menu_workspace_switch_session_resume_and_chat_with_auto_push(self, tmp_path):
        proj_a = tmp_path / "proj_a"
        proj_b = tmp_path / "proj_b"
        proj_a.mkdir()
        proj_b.mkdir()

        # Pre-populate a CLI session in proj_b
        log_b = SessionLog(session_id="sess-b-11111111", work_dir=str(proj_b), user_id="default")
        log_b.set_source("cli")
        log_b.set_name("修复缓存命中率")
        log_b.append("user", "分析一下缓存命中率")
        log_b.append("assistant", "已经定位到问题")

        ch = FakeChannel()
        cm = FakeChannelManager(ch)
        svc = FakeAgentService(default_work_dir=str(proj_a))
        bot = ImBotController(
            channel_manager=cm,
            agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )

        # 1. /menu opens menu and sets pending options
        await bot.handle(_msg("菜单"))
        assert "回复数字选择操作" in ch.sent[-1][1]

        # 2. Reply '3' (selects /project from menu) -> opens workspace picker
        await bot.handle(_msg("３"))
        assert "选择要控制的项目工作区" in ch.sent[-1][1]
        assert "proj_b" in ch.sent[-1][1]
        # Every choice is a single line carrying its full path: an indented
        # continuation line under "N." gets folded into the next list item by
        # WeChat's Markdown and glued to the next project's name.
        picker_lines = ch.sent[-1][1].splitlines()[1:]
        assert picker_lines and all(line.lstrip()[0].isdigit() for line in picker_lines)
        assert any(line.endswith(f"· {proj_b.resolve()}") for line in picker_lines)

        # Find which index proj_b is in the workspace picker
        state = bot.state_for(_msg("noop"))
        idx_b = [ Path(p).name for p in state.pending.options ].index("proj_b") + 1

        # 3. Reply with proj_b's number -> switches to proj_b and binds its session
        await bot.handle(_msg(f"{idx_b}。"))
        assert "已切换项目" in ch.sent[-1][1]
        assert "分析一下缓存命中率" in ch.sent[-1][1]
        assert "已经定位到问题" in ch.sent[-1][1]
        assert state.work_dir == str(proj_b.resolve())
        assert state.session_id == "sess-b-11111111"

        # 4. /session lists sessions in proj_b
        await bot.handle(_msg("/session"))
        assert "修复缓存命中率" in ch.sent[-1][1]
        await bot.handle(_msg("1"))
        assert "已挂载会话" in ch.sent[-1][1]

        # 5. Without pending menu, sending a bare number '1' goes to the agent as chat
        plot_path = proj_b / "result.png"
        plot_path.write_bytes(b"\x89PNG\r\n\x1a\n")

        async def _handler(message, sid, wd):
            return ChatResult(
                content=f"收到指令({message})，生成图表 ![图](result.png)",
                tool_calls=2,
                session_id=sid,
            )

        svc.chat_handler = _handler
        await bot.handle(_msg("1"))
        # Wait for the background session queue task to finish
        task = bot._turn_tasks.get("sess-b-11111111")
        if task:
            await task

        assert svc.chat_calls[-1] == ("sess-b-11111111", str(proj_b.resolve()), "1")
        assert "收到指令(1)" in ch.sent[-1][1]
        # Deliverable image was automatically pushed over the channel!
        assert len(ch.files) == 1
        assert ch.files[0][1] == "result.png"
        assert ch.files[0][3] == "image/png"
        # The turn is recorded under the channel it came in through.
        assert svc.chat_channels[-1] == "wechat"

    @pytest.mark.asyncio
    async def test_gateway_turn_approval_resolved_via_card_link(self, tmp_path, monkeypatch):
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        cm = FakeChannelManager(ch)
        svc = FakeAgentService(default_work_dir=str(proj))
        reg = CardRegistry(secret_provider=lambda: "card-sec")
        monkeypatch.setattr(deps, "card_registry", reg)
        monkeypatch.setenv("AGENTICA_PUBLIC_URL", "http://192.168.1.20:8881")
        bot = ImBotController(
            channel_manager=cm,
            agent_service=svc,
            card_registry=reg,
            state_file=tmp_path / "im_state.json",
        )

        from agentica.agent.approvals import PendingApproval
        from agentica_gateway.services import live_turn

        async def _chat_needing_approval(message, sid, wd):
            turn = live_turn.active(sid, "default")
            assert turn is not None
            pending = PendingApproval(
                tool_call_id="tc-deploy-1",
                name="execute",
                arguments={"command": "git push origin main"},
                question="Would you like to run the following command?",
                preview="git push origin main",
                options=("allow", "deny"),
            )
            fut = turn.approvals.wait(pending)
            turn.publish(live_turn.approval_event(pending))
            decision = await asyncio.wait_for(fut, timeout=5.0)
            return ChatResult(content=f"approval={decision}", tool_calls=1, session_id=sid)

        svc.chat_handler = _chat_needing_approval
        await bot.handle(_msg("部署上线"))
        state = bot.state_for(_msg("noop"))

        # Wait until the approval card is published to IM
        for _ in range(50):
            if state.has_active_pending() and state.pending.kind == "interaction":
                break
            await asyncio.sleep(0.02)

        assert state.pending is not None
        card_token = state.pending.card_token
        assert f"http://192.168.1.20:8881/c/{card_token}" in ch.sent[-1][1]

        # User clicks "允许一次 (Allow)" (choice=0) on the mobile webview /c/<token>
        client = TestClient(app)
        resp = client.post(
            f"/c/{card_token}",
            content="choice=0",
            headers={"content-type": "application/x-www-form-urlencoded"},
            follow_redirects=False,
        )
        assert resp.status_code == 303

        task = bot._turn_tasks.get(state.session_id)
        if task:
            await task
        assert "approval=allow" in ch.sent[-1][1]

    @pytest.mark.asyncio
    async def test_ps_distinguishes_force_kill_from_failure(self, tmp_path, monkeypatch):
        ch, svc, bot = self._question_bot(tmp_path, monkeypatch)
        sid = bot.state_for(_msg('/ps')).session_id
        svc.bg_jobs[sid] = [dict(id='term_1', num=1, status='killed', exit_code=137, label='train')]
        for text in ('/ps', '1'):
            await bot.handle(_msg(text))
            reply = ch.sent[-1][1]
            assert '强制终止' in reply and 'SIGKILL' in reply and '137' in reply
            assert '失败' not in reply

    def _question_bot(self, tmp_path, monkeypatch):
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        svc = FakeAgentService(default_work_dir=str(proj))
        reg = CardRegistry(secret_provider=lambda: "card-sec")
        monkeypatch.setattr(deps, "card_registry", reg)
        monkeypatch.setenv("AGENTICA_PUBLIC_URL", "https://cards.example.com")
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch), agent_service=svc,
            card_registry=reg, state_file=tmp_path / "im_state.json",
        )
        return ch, svc, bot

    @pytest.mark.asyncio
    async def test_steer_ack_only_for_accepted_followups(self, tmp_path, monkeypatch):
        from agentica_gateway.services.im_bot import turns as im_turns_mod

        monkeypatch.setattr(im_turns_mod, "ACK_DELAY_SECS", 0.02)
        ch, svc, bot = self._question_bot(tmp_path, monkeypatch)
        msg = _msg("补充一个条件")
        state = bot.state_for(msg)
        state.work_dir = svc.default_work_dir
        sid = state.session_id
        svc.active_sessions.add(sid)
        await bot.handle(msg)
        assert svc.steered == [(sid, msg.content)]
        assert ch.sent == [(
            msg.channel_id,
            "⚡ 插话已发送，已插入 [proj] 当前执行中的轮次（发 /status 查实时步骤，/cancel 中止）",
        )]
        assert not svc.chat_calls

        # The run closes its steering window before the next line is accepted.
        monkeypatch.setattr(svc, "steer_session", lambda *a, **kw: False)
        async def _slow_chat(message, sid_arg, wd):
            await asyncio.sleep(0.06)
            return ChatResult(content=f"done: {message}", tool_calls=1, session_id=sid_arg)

        svc.chat_handler = _slow_chat
        await bot.handle(_msg("下一轮"))
        svc.active_sessions.clear()
        await bot._turn_tasks[sid]
        assert len(ch.sent) == 3
        assert ch.sent[1] == (
            msg.channel_id,
            "⏳ 消息已正常发送，已在 [proj] 启动执行，跑完自动通知你（发 /status 查实时步骤，/ps 查后台任务，/cancel 中止）",
        )
        assert "done: 下一轮" in ch.sent[-1][1]

    @pytest.mark.asyncio
    async def test_fallback_steer_ack(self, tmp_path, monkeypatch):
        from agentica_gateway import main

        ch, svc, _ = self._question_bot(tmp_path, monkeypatch)
        monkeypatch.setattr(deps, "channel_manager", FakeChannelManager(ch))
        monkeypatch.setattr(deps, "agent_service", svc)
        monkeypatch.setitem(main._channel_workers, "sid", asyncio.current_task())
        msg = _msg("补充一个条件")
        assert not await main._steer_running_turn("sid", msg)
        assert not ch.sent
        svc.active_sessions.add("sid")
        assert await main._steer_running_turn("sid", msg)
        assert ch.sent == [(msg.channel_id, "⚡ 插话已发送，已插入当前执行中的轮次。")]

    @pytest.mark.asyncio
    async def test_attached_steer_ack_precedes_final_answer(self, tmp_path, monkeypatch):
        ch, svc, bot = self._question_bot(tmp_path, monkeypatch)
        peer = peers.PeerSession(name="busy", cwd=svc.default_work_dir, session_id="cli-busy")
        peer.publish()
        running = True
        server = AttachServer(
            peer.peer_id, inject=lambda *a, **kw: "steered", is_running=lambda: running,
            session_id=lambda: "cli-busy", answer=lambda: "最终答复", grace=5, settle=0,
        )
        assert server.start()
        peer.publish(attach_socket=str(server.path))
        try:
            msg = _msg("补充一个条件")
            await bot.handle(msg)
            task = bot._turn_tasks["cli-busy"]
            for _ in range(100):
                if ch.sent:
                    break
                await asyncio.sleep(0.02)
            assert not task.done()
            assert ch.sent == [(
                msg.channel_id,
                "⚡ 插话已发送，已插入终端 [busy] 当前执行中的轮次（发 /cancel 可中止）",
            )]
            running = False
            await task
            assert ch.sent[1:] == [(msg.channel_id, "最终答复")]
        finally:
            running = False
            server.stop()
            peer.unpublish()

    @pytest.mark.asyncio
    async def test_attached_normal_slow_ack_distinguished_from_steer(self, tmp_path, monkeypatch):
        from agentica_gateway.services.im_bot import turns as im_turns_mod
        import threading
        import time as _t

        monkeypatch.setattr(im_turns_mod, "ACK_DELAY_SECS", 0.02)
        ch, svc, bot = self._question_bot(tmp_path, monkeypatch)
        peer = peers.PeerSession(name="idle-cli", cwd=svc.default_work_dir, session_id="cli-idle")
        peer.publish()
        running = False
        observed_running = threading.Event()

        def _inject(*_a, **_kw):
            def _start():
                nonlocal running
                _t.sleep(0.01)
                running = True
            threading.Thread(target=_start, daemon=True).start()
            return "queued"

        def _is_running():
            if running:
                observed_running.set()
            return running

        server = AttachServer(
            peer.peer_id, inject=_inject, is_running=_is_running,
            session_id=lambda: "cli-idle", answer=lambda: "终端完成", grace=5, settle=0,
        )
        assert server.start()
        peer.publish(attach_socket=str(server.path))
        try:
            msg = _msg("跑一下脚本")
            await bot.handle(msg)
            task = bot._turn_tasks["cli-idle"]
            for _ in range(100):
                if ch.sent and observed_running.is_set():
                    break
                await asyncio.sleep(0.02)
            assert not task.done()
            assert ch.sent == [(
                msg.channel_id,
                "⏳ 消息已正常发送，已转至终端 [idle-cli] 执行中，跑完自动汇报（发 /cancel 可中止）",
            )]
            running = False
            await task
            assert ch.sent[1:] == [(msg.channel_id, "终端完成")]
        finally:
            running = False
            server.stop()
            peer.unpublish()

    @staticmethod
    def _asking_turn(answers: list):
        """A turn that asks the way the gateway's ask_user_question does: through the live turn."""
        from agentica_gateway.services import live_turn

        async def handler(message, sid, wd):
            turn = live_turn.active(sid, "default")
            question, future = turn.open_question("部署到哪？", ["staging（推荐）", "prod"])
            await turn.question_notifier(question)
            answers.append(await asyncio.wait_for(future, timeout=5.0))
            return ChatResult(content=f"answer={answers[-1]}", tool_calls=1, session_id=sid)

        return handler

    @pytest.mark.asyncio
    async def test_ask_user_question_goes_out_as_a_card_and_the_tap_answers_it(self, tmp_path, monkeypatch):
        ch, svc, bot = self._question_bot(tmp_path, monkeypatch)
        answers: list = []
        svc.chat_handler = self._asking_turn(answers)
        await bot.handle(_msg("上线"))
        state = bot.state_for(_msg("noop"))
        for _ in range(100):
            if state.has_active_pending() and state.pending.kind == "interaction":
                break
            await asyncio.sleep(0.02)

        sent = ch.sent[-1][1]
        assert "部署到哪？" in sent and "1. staging（推荐）" in sent and "2. prod" in sent
        assert f"https://cards.example.com/c/{state.pending.card_token}" in sent

        resp = TestClient(app).post(
            f"/c/{state.pending.card_token}", content="choice=1",
            headers={"content-type": "application/x-www-form-urlencoded"}, follow_redirects=False,
        )
        assert resp.status_code == 303
        await bot._turn_tasks[state.session_id]
        assert answers == ["prod"]
        assert "answer=prod" in ch.sent[-1][1]

    @pytest.mark.asyncio
    async def test_answering_on_the_web_closes_the_im_card(self, tmp_path, monkeypatch):
        from agentica_gateway.services import live_turn

        ch, svc, bot = self._question_bot(tmp_path, monkeypatch)
        answers: list = []
        svc.chat_handler = self._asking_turn(answers)
        await bot.handle(_msg("上线"))
        state = bot.state_for(_msg("noop"))
        for _ in range(100):
            if state.has_active_pending() and state.pending.kind == "interaction":
                break
            await asyncio.sleep(0.02)
        token = state.pending.card_token
        turn = live_turn.active(state.session_id, "default")
        qid = turn.open_questions[0].question_id

        assert turn.answer_question(qid, "staging（推荐）", by="Web")
        await bot._turn_tasks[state.session_id]
        assert answers == ["staging（推荐）"]
        # The phone's card and the numbered reply no longer take an answer.
        assert bot._cards.get_by_token(token).state == "expired"
        assert not state.has_active_pending()

    @pytest.mark.asyncio
    async def test_loopback_gateway_sends_no_card_link_the_phone_cannot_open(self, tmp_path, monkeypatch):
        """A 127.0.0.1 link opens the phone itself; offer numbered replies only."""
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        svc = FakeAgentService(default_work_dir=str(proj))
        monkeypatch.delenv("AGENTICA_PUBLIC_URL", raising=False)
        monkeypatch.delenv("PUBLIC_URL", raising=False)
        monkeypatch.setattr(im_bot_mod.settings, "host", "127.0.0.1")
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch), agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        await bot._publish_interaction(
            state, interaction_kind="approval", title="允许执行 execute？", text="$ git push",
            options=["允许一次 (Allow)", "拒绝 (Deny)"], values=["allow", "deny"],
            session_id=state.session_id, request_id="tc-1", resolve_fn=lambda _v: True,
        )
        sent = ch.sent[-1][1]
        assert "/c/" not in sent
        assert "1. 允许一次 (Allow)" in sent and "回复数字" in sent
        await bot.handle(_msg("/status"))
        assert "审批卡片链接：不发" in ch.sent[-1][1]

    @pytest.mark.asyncio
    async def test_a_card_that_failed_to_send_leaves_nothing_pending(self, tmp_path):
        """The user never saw it, so their next message must not answer it, and its link is dead."""
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=FakeAgentService(default_work_dir=str(proj)),
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        answers = []

        async def broken_reply(_state, _text):
            raise RuntimeError("im down")

        bot._reply = broken_reply
        with pytest.raises(RuntimeError):
            await bot._publish_interaction(
                state, interaction_kind="ask", title="部署到哪？", text="",
                options=["staging", "prod"], values=["staging", "prod"],
                session_id=state.session_id, request_id="q-1", resolve_fn=lambda v: answers.append(v) or True,
            )
        assert not state.has_active_pending()
        assert bot._cards.find_open(request_id="q-1") is None
        assert answers == []

    @pytest.mark.asyncio
    async def test_help_and_status_show_the_session_model(self, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=FakeAgentService(default_work_dir=str(proj)),
            state_file=tmp_path / "im_state.json",
        )
        await bot.handle(_msg("/help"))
        assert "模型：openai/gpt-4o (profile: default)" in ch.sent[-1][1]
        assert "/project" in ch.sent[-1][1] and "/session" in ch.sent[-1][1] and "self_manage" in ch.sent[-1][1]
        await bot.handle(_msg("/status"))
        assert "模型：openai/gpt-4o" in ch.sent[-1][1]

    @pytest.mark.asyncio
    async def test_live_cli_attach_turn_and_interaction_bridge(self, tmp_path):
        """When the bound session is open in a local CLI terminal, IM attaches directly to it."""
        proj = tmp_path / "cli_proj"
        proj.mkdir()

        injected: List[str] = []
        running = [False]
        last_ans = [""]
        pending_inter: List[dict] = [None]  # type: ignore[list-item]
        answered_inter: List[Tuple[str, str]] = []

        peer_session = peers.PeerSession(
            name="cli-proj-01",
            cwd=str(proj),
            session_id="cli-live-sess-9999",
        )
        peer_session.publish()

        def _inject(text: str, automated=False, ticket_id=None) -> str:
            injected.append(text)

            def _sim_cli_run():
                import time as _t
                _t.sleep(0.03)
                running[0] = True
                _t.sleep(0.05)
                # Simulate CLI parking on ask_user_question mid-run
                pending_inter[0] = {
                    "requestId": "req-cli-ask-1",
                    "kind": "ask",
                    "prompt": "用哪个分支发布？",
                    "options": ["main (推荐)", "release"],
                }
                deadline = _t.monotonic() + 5.0
                while pending_inter[0] is not None and _t.monotonic() < deadline:
                    _t.sleep(0.03)
                last_ans[0] = f"已在终端完成({text})，分支选择={answered_inter[-1][0] if answered_inter else 'none'}"
                running[0] = False

            import threading
            threading.Thread(target=_sim_cli_run, daemon=True).start()
            return "queued"

        def _answer_inter(ans: str, req_id):
            answered_inter.append((ans, req_id or ""))
            pending_inter[0] = None
            return True

        server = AttachServer(
            peer_session.peer_id,
            inject=_inject,
            is_running=lambda: running[0],
            session_id=lambda: "cli-live-sess-9999",
            answer=lambda: last_ans[0],
            answer_interaction=_answer_inter,
            grace=5.0,
            snapshot=lambda: {
                "cwd": str(proj),
                "busy": running[0],
                "pendingInteraction": pending_inter[0],
            },
        )
        assert server.start()
        peer_session.publish(attach_socket=str(server.path))

        try:
            ch = FakeChannel()
            cm = FakeChannelManager(ch)
            svc = FakeAgentService(default_work_dir=str(proj))
            bot = ImBotController(
                channel_manager=cm,
                agent_service=svc,
                state_file=tmp_path / "im_state.json",
            )

            # First message auto-binds to the live CLI session in proj
            await bot.handle(_msg("开始构建发布"))
            state = bot.state_for(_msg("noop"))
            assert state.session_id == "cli-live-sess-9999"

            # Wait for _watch_interactions to surface the CLI's ask_user_question to IM
            for _ in range(60):
                if state.has_active_pending() and state.pending.kind == "interaction":
                    break
                await asyncio.sleep(0.05)

            assert state.pending is not None
            assert "用哪个分支发布？" in ch.sent[-1][1]

            # User replies '1' in IM -> forwarded via session/answer to the live CLI!
            await bot.handle(_msg("1"))

            task = bot._turn_tasks.get("cli-live-sess-9999")
            if task:
                await task

            assert injected == ["开始构建发布"]
            # A question's answer is free text handed to the model, so picking
            # "1" in IM must send the option's text, not the literal "1".
            assert answered_inter == [("main (推荐)", "req-cli-ask-1")]
            assert "已在终端完成(开始构建发布)" in ch.sent[-1][1]
            # AgentService.chat was NOT called because the live CLI handled the turn!
            assert svc.chat_calls == []
        finally:
            server.stop()
            peer_session.unpublish()

    @pytest.mark.asyncio
    async def test_shell_hook_endpoint_forwards_to_im_and_resolves(self, tmp_path):
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        cm = FakeChannelManager(ch)
        svc = FakeAgentService(default_work_dir=str(proj))
        reg = CardRegistry(secret_provider=lambda: "hook-sec")
        bot = ImBotController(
            channel_manager=cm,
            agent_service=svc,
            card_registry=reg,
            state_file=tmp_path / "im_state.json",
        )
        # Prime an active IM chat state
        await bot.handle(_msg("/status"))

        hook_task = asyncio.create_task(
            bot.handle_hook_event(
                {
                    "hook_event_name": "needs.approval",
                    "session_id": "sess-hook-1",
                    "request_id": "req-hook-77",
                    "tool_name": "execute",
                    "question": "Run rm -rf build/?",
                    "preview": "rm -rf build/",
                    "options": ["allow", "deny"],
                },
                wait_seconds=5.0,
            )
        )
        await asyncio.sleep(0.05)
        assert "Run rm -rf build/?" in ch.sent[-1][1]

        # Reply "y" directly in IM
        await bot.handle(_msg("y"))
        hook_res = await hook_task
        assert hook_res["decision"] == "allow"
        assert hook_res["request_id"] == "req-hook-77"

    @pytest.mark.asyncio
    async def test_im_turn_streams_to_live_turn_and_bumps_pulse(self, tmp_path):
        """IM turns stream events into LiveTurn and bump /api/sessions/pulse for real-time Web sync."""
        from agentica_gateway.services import live_turn

        live_turn.reset()
        proj = tmp_path / "proj_stream"
        proj.mkdir()
        ch = FakeChannel()
        cm = FakeChannelManager(ch)
        svc = FakeAgentService(default_work_dir=str(proj))

        mid_turn_pulse = {}
        mid_turn_public = {}

        async def _fake_chat_stream(
            message,
            session_id,
            user_id="default",
            owner=None,
            on_content=None,
            on_tool_call=None,
            on_tool_result=None,
            on_thinking=None,
            media=None,
            include_usage=True,
            channel=None,
            automated=False,
            input_meta=None,
        ):
            assert include_usage is False
            assert input_meta is None
            assert channel == "wechat"
            assert automated is False
            svc.chat_calls.append((session_id, svc.get_session_work_dir(session_id, owner), message))
            mid_turn_pulse["ver"] = live_turn.pulse("default")
            active = live_turn.active(session_id, "default")
            assert active is not None
            mid_turn_public.update(active.public())
            if on_thinking:
                on_thinking("先思考一下")
            if on_tool_call:
                on_tool_call("apply_patch", {"file": "a.py"}, "tc-1")
            if on_tool_result:
                on_tool_result("apply_patch", "patched", {"files": ["a.py"]})
            if on_content:
                on_content("已改好 a.py")
            return ChatResult(content="已改好 a.py", tool_calls=1, session_id=session_id)

        svc.chat_stream = _fake_chat_stream  # type: ignore[attr-defined]
        bot = ImBotController(
            channel_manager=cm,
            agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )

        v0 = live_turn.pulse("default")
        await bot.handle(_msg("帮我改一下 a.py"))
        state = bot.state_for(_msg("noop"))
        task = bot._turn_tasks.get(state.session_id)
        if task:
            await task

        # 1. Mid-turn pulse had incremented ver; the live turn carries the message
        assert mid_turn_pulse["ver"] == v0 + 1
        assert mid_turn_public["user_message"] == "帮我改一下 a.py"

        # 2. LiveTurn recorded thinking, tool_call, tool_result, content, and done events for Web SSE
        finished_turn = live_turn.get(state.session_id, "default")
        assert finished_turn is not None
        event_names = [ev["event"] for ev in finished_turn.events]
        assert "thinking" in event_names
        assert "tool_call" in event_names
        assert "tool_result" in event_names
        assert "content" in event_names
        assert "done" in event_names

        # 3. Post-turn pulse incremented ver again; nothing is running
        assert live_turn.pulse("default") == v0 + 2
        assert live_turn.active(state.session_id, "default") is None
        assert "已改好 a.py" in ch.sent[-1][1]

    @pytest.mark.asyncio
    async def test_cli_approval_answer_is_translated_to_an_accepted_key(self, tmp_path):
        """An approval forwarded from a live CLI must answer in a form that CLI accepts.

        The card and the numbered menu answer in decision keys ("allow"/"deny").
        The terminal's ``session/answer`` only understands a letter or a 1-based
        index, so handing it the key name gets ``accepted: false`` and the
        approval silently stays open (the CLI keeps waiting, IM says "已处理").
        """
        proj = tmp_path / "cli_approval"
        proj.mkdir()

        running = [False]
        pending_inter: List[dict] = [None]  # type: ignore[list-item]
        answered: List[Tuple[str, str]] = []
        accepted_results: List[bool] = []

        peer_session = peers.PeerSession(
            name="cli-approval-01",
            cwd=str(proj),
            session_id="cli-approval-sess-1",
        )
        peer_session.publish()

        def _inject(text: str, automated=False, ticket_id=None) -> str:
            def _sim_cli_run():
                import time as _t
                _t.sleep(0.03)
                running[0] = True
                _t.sleep(0.05)
                pending_inter[0] = {
                    "requestId": "req-cli-approval-1",
                    "kind": "approval",
                    "prompt": "允许执行 rm -rf build/ ？",
                    # What ``_pending_interaction_snapshot`` publishes: the
                    # visible decisions in allow → allow_prefix → deny order.
                    "options": ["allow", "allow_prefix", "deny"],
                }
                deadline = _t.monotonic() + 5.0
                while pending_inter[0] is not None and _t.monotonic() < deadline:
                    _t.sleep(0.03)
                running[0] = False

            import threading
            threading.Thread(target=_sim_cli_run, daemon=True).start()
            return "queued"

        def _answer_inter(ans: str, req_id):
            # Mirror the CLI: it parses the answer against its own option list.
            decision = approval_decision_from_key(ans, ["allow", "allow_prefix", "deny"])
            answered.append((ans, req_id or ""))
            accepted_results.append(decision is not None)
            if decision is None:
                return False
            pending_inter[0] = None
            return True

        server = AttachServer(
            peer_session.peer_id,
            inject=_inject,
            is_running=lambda: running[0],
            session_id=lambda: "cli-approval-sess-1",
            answer_interaction=_answer_inter,
            grace=5.0,
            snapshot=lambda: {
                "cwd": str(proj),
                "busy": running[0],
                "pendingInteraction": pending_inter[0],
            },
        )
        assert server.start()
        peer_session.publish(attach_socket=str(server.path))

        try:
            ch = FakeChannel()
            bot = ImBotController(
                channel_manager=FakeChannelManager(ch),
                agent_service=FakeAgentService(default_work_dir=str(proj)),
                state_file=tmp_path / "im_state.json",
            )
            await bot.handle(_msg("开始构建"))
            state = bot.state_for(_msg("noop"))

            for _ in range(80):
                if state.has_active_pending() and state.pending.kind == "interaction":
                    break
                await asyncio.sleep(0.05)
            assert state.pending is not None

            # Deny is option 3 in the card/menu the user sees.
            await bot.handle(_msg("3"))
            task = bot._turn_tasks.get("cli-approval-sess-1")
            if task:
                await task

            assert answered, "the CLI never received an answer"
            assert accepted_results == [True], (
                f"CLI rejected the IM answer {answered!r}; it must be a letter or a "
                "1-based index among the options it published"
            )
            # Option 3 is 'deny' — the ordered list the CLI published decides.
            assert approval_decision_from_key(answered[0][0], ["allow", "allow_prefix", "deny"]) == "deny"
        finally:
            server.stop()
            peer_session.unpublish()

    @pytest.mark.asyncio
    async def test_im_ps_status_and_stop_manage_background_jobs_and_live_steps(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
        from agentica_gateway.services import live_turn

        live_turn.reset()
        proj = tmp_path / "proj"
        proj.mkdir()
        ch = FakeChannel()
        svc = FakeAgentService(default_work_dir=str(proj))
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )

        def _m(text: str) -> Message:
            return Message(
                channel=ChannelType.WECHAT,
                channel_id="u1",
                sender_id="u1",
                sender_name="User",
                content=text,
                message_id="m1",
            )

        state = bot.state_for(_m("noop"))
        sid = state.session_id
        now_ms = 1_794_000_000_000
        svc.bg_jobs[sid] = [
            {
                "id": "term_1",
                "num": 1,
                "pid": 43210,
                "kind": "command",
                "label": "监控 devcloud 全量挖掘进度",
                "command": "while ssh 9.134.195.225 ...; done",
                "status": "running",
                "exit_code": None,
                "progress": "users=180/363 probes=312",
                "started_at_ms": now_ms - 120_000,
                "finished_at_ms": None,
                "output": "users=150/363 probes=260\nusers=180/363 probes=312",
                "log_path": str(proj / "term_1.log"),
            },
            {
                "id": "term_2",
                "num": 2,
                "pid": 43100,
                "kind": "command",
                "label": "检查小样评测脚本语法",
                "command": "python3 -m py_compile a_layer.py",
                "status": "completed",
                "exit_code": 0,
                "progress": "",
                "started_at_ms": now_ms - 300_000,
                "finished_at_ms": now_ms - 295_000,
                "output": "syntax ok",
                "log_path": str(proj / "term_2.log"),
            },
        ]

        # 1. /status never falsely says "空闲" while a background job is running,
        # and also shows active LiveTurn tool step when a turn is in flight.
        turn = live_turn.start(sid, owner="default", user_message="查一下")
        turn.publish({
            "event": "tool_call",
            "data": {
                "name": "execute",
                "args": {"description": "读取远程日志末尾"},
                "tool_call_id": "tc_live_1",
            },
        })
        svc.active_sessions.add(sid)
        await bot.handle(_m("状态"))
        status_text = ch.sent[-1][1]
        assert "正在执行: execute (读取远程日志末尾)" in status_text
        assert "监控 devcloud 全量挖掘进度" in status_text
        assert "users=180/363 probes=312" in status_text

        turn.finish("completed")
        svc.active_sessions.discard(sid)

        await bot.handle(_m("/status"))
        idle_turn_status = ch.sent[-1][1]
        assert "1 个后台任务运行中" in idle_turn_status
        assert "· 空闲" not in idle_turn_status

        # 2. /cancel when turn is idle does not say "没有正在运行的任务", opens /ps instead
        await bot.handle(_m("/cancel"))
        cancel_text = ch.sent[-1][1]
        assert "有 1 个后台任务正在运行" in cancel_text
        assert "监控 devcloud 全量挖掘进度" in cancel_text

        # 3. /ps lists running & settled jobs; numeric '1' views live output;
        # numeric '1' refreshes; numeric '2' stops the job!
        await bot.handle(_m("后台"))
        ps_text = ch.sent[-1][1]
        assert "运行中（1）" in ps_text
        assert "最近已结束（1）" in ps_text
        assert "users=180/363 probes=312" in ps_text

        await bot.handle(_m("1"))
        detail_text = ch.sent[-1][1]
        assert "── 最新输出 ──" in detail_text
        assert "users=150/363 probes=260" in detail_text
        assert "1. 🔄 刷新最新输出" in detail_text
        assert "2. 🛑 停止该后台任务" in detail_text

        svc.bg_jobs[sid][0]["output"] += "\nusers=220/363 probes=388"
        await bot.handle(_m("1"))
        refreshed_text = ch.sent[-1][1]
        assert "users=220/363 probes=388" in refreshed_text

        await bot.handle(_m("2"))
        stopped_text = ch.sent[-1][1]
        assert "已停止后台任务 #1 [term_1]" in stopped_text
        assert svc.bg_jobs[sid][0]["status"] == "stopped"
        live_turn.reset()

    @pytest.mark.asyncio
    async def test_session_picker_shows_the_recent_view_and_session_all_shows_the_rest(self, tmp_path):
        import os
        import time

        proj = tmp_path / "proj"
        proj.mkdir()
        old = time.time() - 60 * 86400
        for i in range(5):
            log = SessionLog(session_id=f"old-{i}", work_dir=str(proj), user_id="default")
            log.append("user", f"旧问题 {i}")
            log.set_source("wechat")
            os.utime(log.path, (old, old))
        archived = SessionLog(session_id="arch", work_dir=str(proj), user_id="default")
        archived.append("user", "归档的")
        archived.set_source("gateway")
        archived.set_archived(True)
        for sid in ("new-a", "new-b"):
            log = SessionLog(session_id=sid, work_dir=str(proj), user_id="default")
            log.append("user", f"新问题 {sid}")
            log.set_source("gateway")

        ch = FakeChannel()
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=FakeAgentService(default_work_dir=str(proj)),
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        # The default session for a project is the newest one the picker offers.
        assert bot._default_session_id(str(proj)) in {"new-a", "new-b"}
        bot._bind_session(state, str(proj), "new-a")

        await bot.handle(_msg("/session"))
        recent = ch.sent[-1][1]
        assert "新问题 new-a" in recent and "新问题 new-b" in recent
        assert "旧问题" not in recent and "归档的" not in recent
        assert "另有 6 个较早/归档会话，发送 /session all 查看。" in recent
        assert len(state.pending.options) == 2

        await bot.handle(_msg("/session all"))
        everything = ch.sent[-1][1]
        assert "旧问题 0" in everything and "归档的" in everything and "(已归档)" in everything
        assert "另有" not in everything
        assert state.pending.scope == "all" and len(state.pending.options) == 8

    async def test_switch_pages_by_activity_disambiguates_and_picks_session(self, tmp_path):
        import os
        import time

        now = time.time()

        root = tmp_path / "codes"
        repo = root / "agentica"
        example = repo / "examples" / "basic"
        sys_tmp = tmp_path / "sys_tmp"
        for d in (repo, example, sys_tmp):
            d.mkdir(parents=True)

        # Temp residue should not crowd out real projects.
        tlog = SessionLog(session_id="tmp-sess", work_dir=str(sys_tmp), user_id="default")
        tlog.append("user", "scratch")
        tlog.append("assistant", "ok")
        tlog.set_source("cli")

        ex_log = SessionLog(session_id="ex-sess-1", work_dir=str(example), user_id="default")
        ex_log.append("user", "跑一下示例")
        ex_log.append("assistant", "好")
        ex_log.set_source("cli")
        os.utime(ex_log.path, (now - 20000, now - 20000))

        # Fill 9 filler projects older than `repo` so `repo` must win by mtime,
        # and total projects exceed one page (WORKSPACE_PAGE_SIZE = 8).
        for i in range(9):
            d = root / f"old_{i:02d}"
            d.mkdir()
            flog = SessionLog(session_id=f"old-sess-{i}", work_dir=str(d), user_id="default")
            flog.append("user", f"old {i}")
            flog.append("assistant", "done")
            flog.set_source("cli")
            os.utime(flog.path, (now - 9000 + i, now - 9000 + i))

        r1 = SessionLog(session_id="repo-older", work_dir=str(repo), user_id="default")
        r1.set_name("修了网关")
        r1.append("user", "看下网关")
        r1.append("assistant", "好")
        r1.set_source("cli")
        os.utime(r1.path, (now - 10000 + 5000, now - 10000 + 5000))

        r2 = SessionLog(session_id="repo-newer", work_dir=str(repo), user_id="default")
        r2.set_name("做标签统计")
        r2.append("user", "加几个标签")
        r2.append("assistant", "好")
        r2.set_source("cli")
        os.utime(r2.path, (now - 10000 + 6000, now - 10000 + 6000))

        cur = root / "current"
        cur.mkdir()
        ch = FakeChannel()
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=FakeAgentService(default_work_dir=str(cur)),
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        bot._bind_session(state, str(cur), "cur-sess")

        await bot.handle(_msg("/project"))
        page1 = ch.sent[-1][1]
        assert "第 1 页" in page1 and "0. 下一页" in page1
        assert "sys_tmp" not in page1
        assert "agentica · 最近：做标签统计（2 个近期会话）" in page1

        # Page 2 reaches the older nested `examples/basic` with its parent shown.
        await bot.handle(_msg("0"))
        page2 = ch.sent[-1][1]
        assert "第 2 页" in page2
        assert "examples/basic" in page2

        # Go back to page 1 and pick `repo`: multiple sessions -> session picker + new option.
        await bot.handle(_msg("/project"))
        idx_repo = state.pending.options.index(str(repo.resolve())) + 1
        await bot.handle(_msg(str(idx_repo)))
        pick_text = ch.sent[-1][1]
        assert "选择要挂载的会话" in pick_text
        assert "做标签统计" in pick_text and "修了网关" in pick_text
        assert "在此项目新建会话" in pick_text

        # Pick the older session explicitly.
        await bot.handle(_msg("2"))
        assert state.work_dir == str(repo.resolve())
        assert state.session_id == "repo-older"

        # `/session` stays inside `repo` — sessions from `examples/basic` or `old_*` do not leak in.
        await bot.handle(_msg("/session"))
        resume_text = ch.sent[-1][1]
        assert "做标签统计" in resume_text and "修了网关" in resume_text
        assert "跑一下示例" not in resume_text and "old 0" not in resume_text

    @pytest.mark.asyncio
    async def test_session_switch_and_history_command_show_recent_context(self, tmp_path):
        import re

        proj_a = tmp_path / "proj_a"
        proj_b = tmp_path / "proj_b"
        proj_a.mkdir()
        proj_b.mkdir()

        log_b1 = SessionLog(session_id="sess-b-1", work_dir=str(proj_b), user_id="default")
        log_b1.set_source("gateway")
        log_b1.set_name("性能优化")
        log_b1.append("user", "先测一下启动耗时")
        log_b1.append("assistant", "CLI --help 从 900ms 降到 176ms")
        long_q = "Web 打包大小呢？" + "详细对比一下各个分包体积变化，" * 25
        long_a = "index.js 从 581kB 降到 535kB；" + "懒加载把设置、登录、Trace CSS 独立拆包，" * 30
        log_b1.append("user", long_q)
        log_b1.append("assistant", long_a)
        log_b1.append("user", "还有什么能拆吗？")
        log_b1.append("assistant", "建议把 Trace CSS 懒加载也拆出来")

        log_b2 = SessionLog(session_id="sess-b-2", work_dir=str(proj_b), user_id="default")
        log_b2.set_source("gateway")
        log_b2.append("user", "修一下登录态过期")
        log_b2.append("assistant", "已修复 token 刷新逻辑")

        ch = FakeChannel()
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=FakeAgentService(default_work_dir=str(proj_a)),
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        bot._bind_session(state, str(proj_b), "sess-b-2")

        # `/session` shows latest question hint only when different from title.
        await bot.handle(_msg("/session"))
        picker = ch.sent[-1][1]
        assert "性能优化" in picker
        assert "近问: 还有什么能拆吗？" in picker
        assert "近问: 修一下登录态过期" not in picker

        # Selecting sess-b-1 attaches recent 2 turns right in the reply.
        sent_before = len(ch.sent)
        idx_b1 = next(i for i, opt in enumerate(state.pending.options, 1) if opt.get("session_id") == "sess-b-1")
        await bot.handle(_msg(str(idx_b1)))
        bound_reply = "\n".join(m[1] for m in ch.sent[sent_before:])
        assert "已挂载会话" in bound_reply
        assert "最近对话（近 2 轮）" in bound_reply
        # Latest two turns are shown in full without truncation, with assistant timestamps.
        assert long_q in bound_reply
        assert long_a in bound_reply
        assert "还有什么能拆吗？" in bound_reply
        assert "建议把 Trace CSS 懒加载也拆出来" in bound_reply
        assert re.search(r"\[\d{2}-\d{2} \d{2}:\d{2}\] 助手：", bound_reply)
        assert "先测一下启动耗时" not in bound_reply
        assert "/history" in bound_reply

        # `/history 5` shows all 3 turns from the session.
        sent_before = len(ch.sent)
        await bot.handle(_msg("/history 5"))
        hist_reply = "\n".join(m[1] for m in ch.sent[sent_before:])
        assert "最近对话（近 3 轮）" in hist_reply
        assert "先测一下启动耗时" in hist_reply
        assert "CLI --help 从 900ms 降到 176ms" in hist_reply
        assert long_q in hist_reply
        assert long_a in hist_reply
        assert "还有什么能拆吗？" in hist_reply

        # `/history` on a brand-new empty session reports cleanly without crashing.
        await bot.handle(_msg("/new"))
        await bot.handle(_msg("/history"))
        empty_hist = ch.sent[-1][1]
        assert "暂无历史对话记录" in empty_hist

    @pytest.mark.asyncio
    async def test_enriched_status_shows_trace_stats_goal_subagents_and_supervision(self, tmp_path, monkeypatch):
        import time as _t
        from agentica.supervision import create_task as sv_create, record_event as sv_record
        from agentica_gateway.services import live_turn

        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
        live_turn.reset()
        proj = tmp_path / "proj"
        proj.mkdir()

        ch = FakeChannel()
        svc = FakeAgentService(default_work_dir=str(proj))
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        sid = state.session_id
        bot._bind_session(state, str(proj), sid)

        # Populate session log with turns, usage, and active /goal
        log = SessionLog(session_id=sid, work_dir=str(proj), user_id="default")
        log.set_source("wechat")
        log.append("user", "排查网关性能瓶颈")
        log.append(
            "assistant",
            "已完成首轮检查",
            model="gpt-4o",
            usage={"input_tokens": 1200, "output_tokens": 350, "cached_tokens": 600},
            metrics={"elapsed": 2.5},
        )
        log.append_goal({
            "objective": "将首屏响应耗时压到 200ms 以内",
            "status": "active",
            "turns_used": 2,
            "turn_budget": 8,
        })

        svc.pending_switches[sid] = {
            "from": {"profile": "default", "provider": "openai", "model": "gpt-4o"},
            "to": {"profile": "sonnet", "provider": "anthropic", "model": "claude-sonnet-4"},
        }
        now_ms = int(_t.time() * 1000)
        svc.subagent_runs[sid] = [
            {
                "agent_id": "sa_0123456789abcdef",
                "run_id": "r_sub_1",
                "subagent_type": "explore",
                "model_id": "gpt-4o-mini",
                "status": "running",
                "tool_count": 3,
                "tool_name": "grep",
                "info": "session_usage",
                "task": "检索全部用量统计入口",
                "started_ms": now_ms - 15_000,
                "updated_us": now_ms * 1000,
            }
        ]
        svc.bg_jobs[sid] = [
            {
                "id": "term_watch_1",
                "num": 1,
                "pid": 51001,
                "kind": "watch",
                "label": "训练监控",
                "command": "agentica watch ...",
                "status": "running",
                "progress": "step=500/1000 loss=0.42",
                "telemetry": {"completed": 500, "total": 1000, "eta_seconds": 300, "health": "running"},
                "started_at_ms": now_ms - 60_000,
            }
        ]

        sv_task = sv_create(
            name="全量回归训练",
            goal="跑完 1000 步并验证评测达标",
            user_id="default",
            session_id=sid,
        )
        sv_record(sv_task.id, kind="milestone", summary="已完成 500 步 checkpoint", user_id="default")

        turn = live_turn.start(sid, owner="default", user_message="同时读两个配置并跑基准")
        turn.publish({"event": "tool_call", "data": {"tool_call_id": "t1", "name": "read_file", "args": {"file_path": "a.py"}}})
        turn.publish({"event": "tool_result", "data": {"tool_call_id": "t1", "name": "read_file", "result": "ok", "isError": False}})
        turn.publish({"event": "tool_call", "data": {"tool_call_id": "t2", "name": "execute", "args": {"description": "运行基准测试"}}})
        turn.publish({"event": "tool_call", "data": {"tool_call_id": "t3", "name": "grep", "args": {"pattern": "TODO"}}})
        svc.active_sessions.add(sid)

        try:
            await bot.handle(_msg("/status"))
            reply = ch.sent[-1][1]
            assert "下轮切模→anthropic/claude-sonnet-4" in reply
            assert "统计：" in reply and "消耗：" in reply
            assert "🎯 目标 [active 2/8 轮]：将首屏响应耗时压到 200ms 以内" in reply
            assert "⚡ 实时执行轨迹：" in reply
            assert "当前请求：同时读两个配置并跑基准" in reply
            assert "正在执行（2）：" in reply
            assert "▶ execute (运行基准测试)" in reply
            assert "▶ grep (TODO)" in reply
            assert "最近步骤（近 1 步）：" in reply
            assert "✓ read_file a.py" in reply
            assert "🤖 子代理（运行中 1 / 共 1" in reply
            assert "检索全部用量统计入口" in reply
            assert "500/1000 · ETA 5m" in reply
            assert f"• {sv_task.id} [运行中] 全量回归训练" in reply
            assert "已完成 500 步 checkpoint" in reply
        finally:
            turn.finish("completed")
            svc.active_sessions.discard(sid)
            live_turn.reset()

    @pytest.mark.asyncio
    async def test_enriched_ps_supports_subagents_supervision_and_ps_all(self, tmp_path, monkeypatch):
        import time as _t
        from agentica.supervision import create_task as sv_create, record_event as sv_record
        from agentica_gateway.services import live_turn

        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
        live_turn.reset()
        proj = tmp_path / "proj"
        proj.mkdir()

        ch = FakeChannel()
        svc = FakeAgentService(default_work_dir=str(proj))
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("noop"))
        sid = state.session_id
        bot._bind_session(state, str(proj), sid)
        other_sid = "other-sess-9999"

        now_ms = int(_t.time() * 1000)
        svc.bg_jobs[sid] = [
            {
                "id": "term_cur_1",
                "num": 1,
                "pid": 61001,
                "kind": "command",
                "label": "本会话服务",
                "command": "uvicorn app:app --port 8000",
                "cwd": str(proj),
                "status": "running",
                "progress": "Application startup complete",
                "output": "INFO: Started server\nApplication startup complete",
                "log_path": str(proj / "term_cur_1.log"),
                "started_at_ms": now_ms - 30_000,
            }
        ]
        svc.bg_jobs[other_sid] = [
            {
                "id": "term_other_2",
                "num": 2,
                "pid": 62002,
                "kind": "watch",
                "label": "跨会话训练监控",
                "command": "agentica watch ...",
                "status": "running",
                "progress": "epoch=3/10",
                "output": "epoch=3/10",
                "log_path": str(proj / "term_other_2.log"),
                "started_at_ms": now_ms - 90_000,
            }
        ]
        svc.subagent_runs[sid] = [
            {
                "agent_id": "sa_abcdef0123456789",
                "run_id": "r_1",
                "subagent_type": "code",
                "model_id": "gpt-4o",
                "status": "running",
                "tool_count": 4,
                "tool_name": "read_file",
                "info": "menus.py",
                "task": "分析菜单渲染路径",
                "started_ms": now_ms - 10_000,
                "updated_us": now_ms * 1000,
                "activity": [
                    {"kind": "tool", "name": "grep", "info": "_render_status", "status": "completed", "elapsed_ms": 12},
                    {"kind": "tool", "name": "read_file", "info": "menus.py", "status": "running"},
                ],
            }
        ]
        sv_cur = sv_create(name="本会话长程任务", goal="完成端到端压测", user_id="default", session_id=sid)
        sv_record(sv_cur.id, kind="progress", summary="压测完成 50%", user_id="default")
        sv_other = sv_create(name="其他会话长程任务", goal="夜间数据同步", user_id="default", session_id=other_sid)

        # 1. Default /ps shows current session jobs, subagents, supervision, and other-session hint
        await bot.handle(_msg("/ps"))
        ps_cur = ch.sent[-1][1]
        assert "本会话服务" in ps_cur
        assert "PID:61001" in ps_cur
        assert "分析菜单渲染路径" in ps_cur
        assert sv_cur.id in ps_cur
        assert "压测完成 50%" in ps_cur
        assert "跨会话训练监控" not in ps_cur
        assert "其他会话还有" in ps_cur and "发送 /ps all 查看" in ps_cur

        # 2. Numeric '2' opens subagent detail, '1' goes back, numeric '3' opens supervision detail
        await bot.handle(_msg("2"))
        sa_detail = ch.sent[-1][1]
        assert "子代理 [sa_abcdef0123456789]" in sa_detail
        assert "最近工具活动" in sa_detail
        assert "✓ grep _render_status (12ms)" in sa_detail

        await bot.handle(_msg(f"/ps {sv_cur.id}"))
        sv_detail = ch.sent[-1][1]
        assert f"长程监督 {sv_cur.id}" in sv_detail
        assert "完成端到端压测" in sv_detail
        assert "压测完成 50%" in sv_detail

        # 3. `后台 all` / `/ps all` lists cross-session items tagged with origin session
        assert parse_im_command("后台 all").kind == "ps"
        assert parse_im_command("后台 all").arg == "all"
        await bot.handle(_msg("/ps all"))
        ps_all = ch.sent[-1][1]
        assert "全会话" in ps_all
        assert "本会话服务" in ps_all
        assert "跨会话训练监控" in ps_all
        assert f"[会话 {other_sid[:6]}]" in ps_all
        assert sv_other.id in ps_all

        # 4. Entering detail from /ps all and pressing 0 returns to /ps all (not single-session /ps)
        await bot.handle(_msg("1"))
        assert "跨会话训练监控" in ch.sent[-1][1]
        await bot.handle(_msg("0"))
        assert "全会话" in ch.sent[-1][1]

        # 5. Settled / subagent detail: 1 returns to /ps all, 0 opens main menu
        await bot.handle(_msg("/ps all"))
        await bot.handle(_msg("3"))
        assert "子代理 [sa_abcdef0123456789]" in ch.sent[-1][1]
        await bot.handle(_msg("1"))
        assert "全会话" in ch.sent[-1][1]
        await bot.handle(_msg("3"))
        await bot.handle(_msg("0"))
        assert "回复数字选择操作：" in ch.sent[-1][1]

        # 6. Cross-session /ps sa_<id> lookup and bare `sa_` prefix guard
        svc.subagent_runs[other_sid] = [
            {
                "agent_id": "sa_other99998888",
                "run_id": "r_other",
                "subagent_type": "explore",
                "status": "running",
                "task": "跨会话子代理查找",
                "started_ms": now_ms - 5_000,
            }
        ]
        await bot.handle(_msg("/ps sa_other9999"))
        assert "跨会话子代理查找" in ch.sent[-1][1]
        await bot.handle(_msg("/ps sa_"))
        assert "未找到子代理" in ch.sent[-1][1]
        live_turn.reset()

    def test_agent_service_list_all_background_jobs_and_subagent_runs(self, tmp_path, monkeypatch):
        from types import SimpleNamespace
        from agentica.tools.background_processes import BackgroundProcessRegistry
        from agentica_gateway.services.agent_service import AgentService

        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
        svc = AgentService(workspace_path=str(tmp_path / "ws"))

        reg = BackgroundProcessRegistry(user_id="default", session_id="s_mem_1")
        reg._items["term_m1"] = SimpleNamespace(
            id="term_m1",
            num=1,
            session_id="s_mem_1",
            pid=99991,
            kind="command",
            label="mem job",
            command="sleep 10",
            cwd=str(tmp_path),
            log_path="",
            stop_unknown=False,
            stop_requested=False,
            finished=SimpleNamespace(is_set=lambda: False),
            running=True,
            returncode=None,
            watch_outcome="",
            started_at=1000.0,
            finished_at=None,
            elapsed="1s",
            ticket_id="",
        )
        svc._session_background[svc._sk("s_mem_1", "default")] = reg
        svc._subagent_feeds[svc._sk("s_mem_1", "default")] = SimpleNamespace(
            runs={"r1": {"agent_id": "sa_1111222233334444", "run_id": "r1", "status": "running"}}
        )
        svc._subagent_feeds[svc._sk("s_other_owner", "alice")] = SimpleNamespace(
            runs={"r2": {"agent_id": "sa_aaaabbbbccccdddd", "run_id": "r2", "status": "running"}}
        )

        jobs = svc.list_all_background_jobs(owner="default")
        assert [j["id"] for j in jobs] == ["term_m1"]
        assert jobs[0]["session_id"] == "s_mem_1"

        subagents = svc.list_all_subagent_runs(owner="default")
        assert [r["agent_id"] for r in subagents] == ["sa_1111222233334444"]
        assert subagents[0]["session_id"] == "s_mem_1"



