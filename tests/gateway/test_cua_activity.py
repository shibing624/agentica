# -*- coding: utf-8 -*-
"""Tests for B-7 CUA activity extraction, bounded frame side-channel, and /api/app-icon."""
from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from agentica.model.media import multimodal_tool_result  # noqa: E402
from agentica.run.events import ToolCallEndEvent, ToolCallStartEvent  # noqa: E402
from agentica_gateway.routes import settings as settings_routes  # noqa: E402
from agentica_gateway.routes.chat import _cua_activity_hook, _sse_stream_hooks  # noqa: E402
from agentica_gateway.services.agent_service.types import dispatch_stream_event  # noqa: E402
from agentica_gateway.services.cua_activity import (  # noqa: E402
    CuaSessionStore,
    cua_store,
    extract_app_from_result,
    extract_app_selector_from_code,
    extract_cua_step,
    normalize_app_name,
    resolve_cua_tool,
)

# 1x1 valid PNG bytes
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
_TINY_DATA_URL = "data:image/png;base64," + base64.b64encode(_TINY_PNG).decode("ascii")


def test_resolve_cua_tool_handles_direct_prefixed_and_use_capability():
    assert resolve_cua_tool("cua_run_code", {"description": "Click Save", "code": "cua.getApp('Finder')"}) == (
        "cua_run_code",
        {"description": "Click Save", "code": "cua.getApp('Finder')"},
    )
    assert resolve_cua_tool("dsh_cua__cua_reset", {}) == ("cua_reset", {})
    assert resolve_cua_tool("cua_get_api_reference", {}) == ("cua_get_api_reference", {})
    assert resolve_cua_tool(
        "use_capability",
        {
            "action": "call",
            "name": "cua_run_code",
            "arguments": {"description": "Open sheet", "code": "cua.launchApp('Microsoft Excel')"},
        },
    ) == (
        "cua_run_code",
        {"description": "Open sheet", "code": "cua.launchApp('Microsoft Excel')"},
    )
    assert resolve_cua_tool("use_capability", {"action": "list"}) is None
    assert resolve_cua_tool("execute", {"command": "ls"}) is None


def test_app_extraction_and_normalization():
    assert extract_app_selector_from_code('const app = await cua.getApp("com.google.Chrome");') == "com.google.Chrome"
    assert extract_app_selector_from_code("const a = cua.launchApp('Finder');") == "Finder"
    assert extract_app_selector_from_code("const a = cua.getApp('12345');") == ""
    assert normalize_app_name("com.google.Chrome") == "Google Chrome"
    assert normalize_app_name("com.apple.finder") == "Finder"
    assert normalize_app_name("/Applications/Visual Studio Code.app") == "Visual Studio Code"
    assert extract_app_from_result('{"appName": "Numbers", "title": "Budget"}') == "Numbers"
    assert extract_app_from_result('{"window": {"bundleId": "com.apple.Safari"}}') == "Safari"


def test_extract_cua_step_infers_relative_and_normalized_mouse_move():
    assert extract_cua_step("cua_run_code", {"description": "Custom step", "code": "win.mouseMove([10, 0], { moveBy: true })"}) == "Custom step"
    assert extract_cua_step("cua_run_code", {"code": "await win.mouseMove([12, -4], { moveBy: true });"}) == "Moving pointer (relative)"
    assert extract_cua_step("cua_run_code", {"code": "await win.mouseMove([500, 250], { normalized: true });"}) == "Moving pointer (normalized)"
    assert extract_cua_step("cua_run_code", {"code": "await win.getAccessibilityTree({ showDiff: true });"}) == "Reading accessibility tree"
    assert extract_cua_step("cua_run_code", {"code": "const x = 1;"}) == "Running CUA script"


def test_cua_session_store_bounded_frames_and_owner_isolation():
    store = CuaSessionStore(max_frames_per_session=2, max_total_frames=3)
    s1 = store.on_tool_started("alice", "sess-1", "cua_run_code", {
        "description": "Focus Chrome",
        "code": 'const app = cua.getApp("com.google.Chrome");',
    }, "tc-1")
    assert s1 is not None
    assert s1["status"] == "running"
    assert s1["app_name"] == "Google Chrome"
    assert s1["step"] == "Focus Chrome"
    assert s1["count"] == 1

    # Complete with 3 images -> store bounds to 2 per session.
    c1 = store.on_tool_completed(
        "alice",
        "sess-1",
        "cua_run_code",
        {"description": "Focus Chrome", "code": 'cua.getApp("com.google.Chrome")'},
        "tc-1",
        "ok",
        images=[{"url": _TINY_DATA_URL}, {"url": _TINY_DATA_URL}, {"url": _TINY_DATA_URL}],
    )
    assert c1 is not None
    assert c1["status"] == "done"
    assert c1["frame_url"].startswith("/api/sessions/sess-1/cua/frames/")
    fid = c1["frame_id"]
    assert store.get_frame("alice", "sess-1", fid).data == _TINY_PNG
    # Owner isolation: bob cannot see alice's frames or activity.
    assert store.get_frame("bob", "sess-1", fid) is None
    assert store.get_activity("bob", "sess-1")["count"] == 0

    # Adding frames for bob evicts alice's older global LRU frame when total > 3.
    store.on_tool_started("bob", "sess-2", "cua_run_code", {"description": "Finder"}, "tc-2")
    c2 = store.on_tool_completed(
        "bob", "sess-2", "cua_run_code", {"description": "Finder"}, "tc-2", "ok",
        images=[{"url": _TINY_DATA_URL}, {"url": _TINY_DATA_URL}],
    )
    assert store.get_frame("bob", "sess-2", c2["frame_id"]) is not None
    assert len(store._global_lru) <= 3

    store.clear_session("alice", "sess-1")
    assert store.get_activity("alice", "sess-1")["count"] == 0


def test_dispatch_stream_event_emits_cua_activity_without_leaking_base64_to_tool_result():
    sid = "sess-stream-cua"
    cua_store.clear_session("default", sid)
    published = []
    on_content, on_tool_call, on_tool_result, on_thinking = _sse_stream_hooks(published.append)
    on_cua = _cua_activity_hook(published.append)

    start_event = ToolCallStartEvent(
        call_id="call-cua-1",
        name="cua_run_code",
        args={"description": "Inspect window", "code": 'cua.getApp("Safari")'},
    )
    done_event = ToolCallEndEvent(
        call_id="call-cua-1",
        name="cua_run_code",
        args={"description": "Inspect window", "code": 'cua.getApp("Safari")'},
        result="[Image(s) attached for direct viewing]",
        display_meta={"images": [{"url": _TINY_DATA_URL}]},
    )

    async def scenario():
        await dispatch_stream_event(
            start_event, on_content, on_tool_call, on_tool_result, on_thinking,
            on_cua_activity=on_cua, session_id=sid, owner="default",
        )
        await dispatch_stream_event(
            done_event, on_content, on_tool_call, on_tool_result, on_thinking,
            on_cua_activity=on_cua, session_id=sid, owner="default",
        )

    asyncio.run(scenario())

    cua_events = [e for e in published if e["event"] == "cua_activity"]
    tool_results = [e for e in published if e["event"] == "tool_result"]
    assert len(cua_events) == 2
    assert cua_events[0]["data"]["status"] == "running"
    assert cua_events[0]["data"]["app_name"] == "Safari"
    assert cua_events[1]["data"]["status"] == "done"
    assert cua_events[1]["data"]["frame_url"].startswith(f"/api/sessions/{sid}/cua/frames/")
    assert len(tool_results) == 1
    assert "images" not in tool_results[0]["data"]
    assert "_cua_images" not in tool_results[0]["data"]
    cua_store.clear_session("default", sid)


def test_cua_routes_and_app_icon_route(tmp_path, monkeypatch):
    from agentica_gateway.main import app
    from agentica_gateway import deps

    sid = "sess-http-cua"
    cua_store.clear_session("default", sid)
    cua_store.on_tool_started("default", sid, "cua_run_code", {
        "description": "Screenshot Finder",
        "code": 'cua.getApp("Finder")',
    }, "tc-http")
    done = cua_store.on_tool_completed(
        "default", sid, "cua_run_code",
        {"description": "Screenshot Finder", "code": 'cua.getApp("Finder")'},
        "tc-http", "ok", images=[{"url": _TINY_DATA_URL}],
    )

    svc = MagicMock()
    svc._ensure_initialized = AsyncMock()

    with TestClient(app, raise_server_exceptions=False) as client:
        orig = deps.agent_service
        deps.agent_service = svc
        try:
            act = client.get(f"/api/sessions/{sid}/cua/activity")
            assert act.status_code == 200
            body = act.json()
            assert body["status"] == "done"
            assert body["app_name"] == "Finder"
            assert body["frame_url"] == done["frame_url"]

            frame_resp = client.get(done["frame_url"])
            assert frame_resp.status_code == 200
            assert frame_resp.headers["content-type"] == "image/png"
            assert frame_resp.content == _TINY_PNG

            assert client.get(f"/api/sessions/{sid}/cua/frames/nonexistent").status_code == 404

            # Standalone PiP SPA route must return HTML (never FastAPI's 404 JSON)
            from agentica_gateway import auth as gw_auth
            assert "/cua-pip" in gw_auth._SHELL_PREFIXES
            pip_resp = client.get("/cua-pip", params={"session": sid})
            assert pip_resp.status_code in (200, 503)
            assert "text/html" in (pip_resp.headers.get("content-type") or "")

            # Path traversal rejections on /api/app-icon
            monkeypatch.setattr(settings_routes.sys, "platform", "darwin")
            for bad in ("../etc/passwd", "Foo/Bar", "a\\b", ".."):
                assert client.get("/api/app-icon", params={"name": bad}).status_code == 404

            # Off-macOS 404
            monkeypatch.setattr(settings_routes.sys, "platform", "linux")
            assert client.get("/api/app-icon", params={"name": "Finder"}).status_code == 404

            # On macOS with mocked bundle resolver + icon generator
            monkeypatch.setattr(settings_routes.sys, "platform", "darwin")
            monkeypatch.setattr(settings_routes, "AGENTICA_HOME", str(tmp_path))
            monkeypatch.setattr(
                settings_routes, "_resolve_mac_app_bundle",
                lambda name: "/System/Library/CoreServices/Finder.app" if name == "Finder" else None,
            )

            def fake_icon(_bundle: str, out: Path) -> bool:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(_TINY_PNG)
                return True

            monkeypatch.setattr(settings_routes, "_bundle_icon_png", fake_icon)
            icon_ok = client.get("/api/app-icon", params={"name": "Finder"})
            assert icon_ok.status_code == 200
            assert icon_ok.content == _TINY_PNG
            assert client.get("/api/app-icon", params={"name": "MissingApp"}).status_code == 404
        finally:
            deps.agent_service = orig
            cua_store.clear_session("default", sid)


def test_cua_store_enforces_byte_budget_and_session_lru(tmp_path):
    from agentica_gateway.services.cua_activity import CuaSessionStore

    store = CuaSessionStore(
        max_frames_per_session=10, max_total_frames=50, max_total_bytes=2000,
        max_sessions=2, frames_root=tmp_path / "cua",
    )
    big_png = "data:image/png;base64," + base64.b64encode(b"x" * 1200).decode("ascii")

    r1 = store.on_tool_completed("u", "s1", "cua_run_code", {"description": "f1"}, "c1", images=[{"url": big_png}])
    r2 = store.on_tool_completed("u", "s2", "cua_run_code", {"description": "f2"}, "c2", images=[{"url": big_png}])
    # Total bytes > 2000 -> the oldest frame leaves memory (its file stays on disk).
    assert store._total_bytes <= 2000
    assert r1["frame_id"] not in store._sessions[("u", "s1")].frames
    assert store.get_frame("u", "s2", r2["frame_id"]) is not None
    # A third session evicts the oldest session's in-memory state.
    store.on_tool_completed("u", "s3", "cua_run_code", {"description": "f3"}, "c3", images=[{"url": big_png}])
    assert ("u", "s1") not in store._sessions


def test_cua_frames_outlive_memory_and_a_restart(tmp_path):
    from agentica_gateway.services.cua_activity import CuaSessionStore

    root = tmp_path / "cua-cache"
    store = CuaSessionStore(max_frames_per_session=1, frames_root=root)
    first = store.on_tool_completed(
        "u", "s1", "cua_run_code", {"description": "one"}, "c1", images=[{"url": _TINY_DATA_URL}],
    )
    second = store.on_tool_completed(
        "u", "s1", "cua_run_code", {"description": "two"}, "c2", images=[{"url": _TINY_DATA_URL}],
    )
    # Memory keeps only the newest frame, but the file is still on disk.
    assert store.get_frame("u", "s1", first["frame_id"]).data == _TINY_PNG
    assert store.get_frame("u", "s1", second["frame_id"]).data == _TINY_PNG
    assert (root / "u" / "s1" / f"{first['frame_id']}.png").is_file()

    # A frame id can never walk out of the session directory.
    assert store.get_frame("u", "s1", "../../etc/passwd") is None
    assert store.get_frame("u", "s1", "not-a-frame-id") is None

    # A fresh store (gateway restart) still serves the frame and the last activity.
    restarted = CuaSessionStore(frames_root=root)
    assert restarted.get_frame("u", "s1", first["frame_id"]).data == _TINY_PNG
    activity = restarted.get_activity("u", "s1")
    assert activity["frame_id"] == second["frame_id"]
    assert activity["status"] != "running"

    restarted.clear_session("u", "s1")
    assert not (root / "u" / "s1").exists()
    assert restarted.get_frame("u", "s1", first["frame_id"]) is None


def test_cua_default_root_shares_cache_images_dir():
    from agentica.model.media import default_frames_root
    from agentica_gateway.services.cua_activity import CuaSessionStore

    root = default_frames_root()
    assert root.name == "images"
    assert CuaSessionStore()._frames_root == root


def test_cua_disk_pruning_keeps_activity_and_enforces_ttl_and_cap(tmp_path):
    import os
    import time
    from agentica.model.media import (
        MAX_DISK_FRAMES_PER_SESSION,
        prune_frames_root,
        prune_session_frames_dir,
        save_session_frame,
    )

    root = tmp_path / "cua-prune"
    session_dir = root / "u" / "s1"
    session_dir.mkdir(parents=True)
    activity_file = session_dir / "activity.json"
    activity_file.write_text('{"status":"idle"}', encoding="utf-8")

    # Save more than MAX_DISK_FRAMES_PER_SESSION distinct frames.
    ids = []
    for i in range(MAX_DISK_FRAMES_PER_SESSION + 4):
        fid, path = save_session_frame("u", "s1", f"frame-{i:04d}".encode(), "image/png", frames_root=root)
        os.utime(path, (1000 + i, 1000 + i))
        ids.append(fid)
    prune_session_frames_dir(session_dir)
    remaining = sorted(p.stem for p in session_dir.iterdir() if p.suffix == ".png")
    assert len(remaining) == MAX_DISK_FRAMES_PER_SESSION
    assert activity_file.is_file()
    assert ids[-1] in remaining
    assert ids[0] not in remaining

    # Old frame expires by TTL, and stale empty session dir is cleaned up.
    old_dir = root / "u" / "s-old"
    _, old_path = save_session_frame("u", "s-old", b"old-frame", "image/png", frames_root=root)
    old_ts = time.time() - 10 * 24 * 3600
    os.utime(old_path, (old_ts, old_ts))
    old_act = old_dir / "activity.json"
    old_act.write_text('{"status":"idle"}', encoding="utf-8")
    os.utime(old_act, (old_ts, old_ts))

    # Current session's activity.json is fresh; keep it untouched.
    now_ts = time.time()
    os.utime(activity_file, (now_ts, now_ts))
    prune_frames_root(root, max_total_bytes=1024 * 1024, max_age_seconds=7 * 24 * 3600, now=now_ts, force=True)
    assert not old_dir.exists()
    assert activity_file.is_file()


def test_prune_frames_root_throttles_per_root_and_atomic_writes_have_no_tmp_race(tmp_path):
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor
    from agentica.model.media import (
        atomic_write_bytes,
        prune_frames_root,
        save_session_frame,
    )

    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"
    _, old_a = save_session_frame("u", "sa", b"old-a", "image/png", frames_root=root_a)
    _, old_b = save_session_frame("u", "sb", b"old-b", "image/png", frames_root=root_b)
    now_ts = time.time() + 1000.0
    old_ts = now_ts - 10 * 24 * 3600
    os.utime(old_a, (old_ts, old_ts))
    os.utime(old_b, (old_ts, old_ts))

    prune_frames_root(root_a, max_age_seconds=7 * 24 * 3600, now=now_ts)
    # Pruning root_a must not throttle an immediate prune on distinct root_b.
    prune_frames_root(root_b, max_age_seconds=7 * 24 * 3600, now=now_ts)
    assert not old_a.exists()
    assert not old_b.exists()

    target = tmp_path / "concurrent.png"
    payload = b"\x89PNG\r\n\x1a\nconcurrent"
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(atomic_write_bytes, target, payload) for _ in range(32)]
        for fut in futs:
            fut.result()
    assert target.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_prune_frames_root_leaves_clipboard_images_at_images_root(tmp_path):
    import os
    import time
    from agentica.model.media import prune_frames_root, save_session_frame

    root = tmp_path / "images"
    root.mkdir()
    clip = root / "clip_20260101_120000_1.png"
    clip.write_bytes(b"\x89PNG\r\n\x1a\nclipboard")
    _, frame = save_session_frame("u", "s1", b"old-frame", "image/png", frames_root=root)
    now_ts = time.time() + 1000.0
    old_ts = now_ts - 10 * 24 * 3600
    os.utime(clip, (old_ts, old_ts))
    os.utime(frame, (old_ts, old_ts))

    prune_frames_root(root, max_age_seconds=7 * 24 * 3600, now=now_ts, force=True)
    assert clip.is_file()
    assert not frame.exists()
