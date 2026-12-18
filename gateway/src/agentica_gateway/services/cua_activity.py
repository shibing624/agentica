# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CUA tool activity extraction and bounded per-session frame side-channel.

Preview screenshots returned by ``cua_run_code`` are captured from
``tool_display_meta["images"]`` into an in-memory per-session bounded store and
exposed over HTTP + SSE ``cua_activity`` events so preview frames never enter
the LLM context or session JSONL.

Frames are also written under ``$AGENTICA_CACHE_DIR/cua/<owner>/<session>/`` so
they outlive the provider's own temp files (a CUA screenshot lands in the OS
temp dir, which the OS prunes) and a gateway restart: memory is a bounded cache
in front of the files, and the last activity snapshot is restored from disk when
a session has no live state.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import shutil
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote
from uuid import uuid4

from agentica.config import AGENTICA_CACHE_DIR

CUA_TOOL_NAMES = frozenset({"cua_run_code", "cua_get_api_reference", "cua_reset"})
MAX_FRAMES_PER_SESSION = 32
MAX_TOTAL_FRAMES = 256
MAX_FRAME_BYTES = 12 * 1024 * 1024
MAX_TOTAL_BYTES = 128 * 1024 * 1024
MAX_TRACKED_SESSIONS = 64
MAX_DISK_FRAMES_PER_SESSION = 64
MAX_DISK_BYTES_PER_SESSION = 256 * 1024 * 1024

_EXT_BY_MIME = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}
_MIME_BY_EXT = {ext: mime for mime, ext in _EXT_BY_MIME.items()}
_FRAME_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")
_ACTIVITY_FILE = "activity.json"


def _safe_component(value: str) -> str:
    """A path component that cannot escape its parent, whatever the input."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "").strip("._")
    return (cleaned or "default")[:64]

_APP_CALL_RE = re.compile(
    r"""\b(?:[A-Za-z_]\w*\.)?(?:getApp|launchApp)\(\s*(["'])([^"'\r\n]+)\1""",
)
_BUNDLE_ID_APP_NAMES: Dict[str, str] = {
    "com.apple.finder": "Finder",
    "com.apple.safari": "Safari",
    "com.apple.terminal": "Terminal",
    "com.apple.textedit": "TextEdit",
    "com.apple.notes": "Notes",
    "com.apple.preview": "Preview",
    "com.apple.mail": "Mail",
    "com.apple.calendar": "Calendar",
    "com.apple.systempreferences": "System Settings",
    "com.apple.systemsettings": "System Settings",
    "com.apple.iwork.numbers": "Numbers",
    "com.apple.iwork.pages": "Pages",
    "com.apple.iwork.keynote": "Keynote",
    "com.google.chrome": "Google Chrome",
    "com.microsoft.excel": "Microsoft Excel",
    "com.microsoft.word": "Microsoft Word",
    "com.microsoft.powerpoint": "Microsoft PowerPoint",
    "com.microsoft.vscode": "Visual Studio Code",
    "com.todesktop.230313mzl4w4u92": "Cursor",
    "com.tinyspeck.slackmacgap": "Slack",
    "com.tencent.xinwechat": "WeChat",
    "com.electron.lark": "Feishu",
    "org.mozilla.firefox": "Firefox",
    "com.googlecode.iterm2": "iTerm2",
}
_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)


def _canonical_cua_name(raw_name: str) -> Optional[str]:
    name = (raw_name or "").strip()
    if name in CUA_TOOL_NAMES:
        return name
    if "__" in name:
        tail = name.rsplit("__", 1)[-1]
        if tail in CUA_TOOL_NAMES:
            return tail
    return None


def resolve_cua_tool(
    tool_name: str,
    tool_args: Optional[Dict[str, Any]],
) -> Optional[tuple[str, Dict[str, Any]]]:
    """Return ``(canonical_cua_name, tool_arguments)`` if ``tool_name`` invokes CUA."""
    direct = _canonical_cua_name(tool_name)
    args = dict(tool_args) if isinstance(tool_args, dict) else {}
    if direct is not None:
        return direct, args
    if tool_name == "use_capability" and args.get("action") == "call":
        target = str(args.get("name") or "")
        canonical = _canonical_cua_name(target)
        if canonical is not None:
            nested = args.get("arguments")
            return canonical, (dict(nested) if isinstance(nested, dict) else {})
    return None


def normalize_app_name(selector: str) -> str:
    """Turn a bundle ID, ``.app`` path, or display name into a clean app label."""
    s = (selector or "").strip()
    if not s or s.isdigit():
        return ""
    if s.lower().endswith(".app") or "/" in s or "\\" in s:
        stem = Path(s.replace("\\", "/")).stem.strip()
        return stem
    lowered = s.lower()
    if lowered in _BUNDLE_ID_APP_NAMES:
        return _BUNDLE_ID_APP_NAMES[lowered]
    if "." in s and " " not in s and len(s.split(".")) >= 3:
        tail = s.rsplit(".", 1)[-1].strip()
        if tail:
            return tail[:1].upper() + tail[1:]
    return s


def extract_app_selector_from_code(code: str) -> str:
    """Extract the target application selector from ``getApp(...)`` / ``launchApp(...)``."""
    if not isinstance(code, str) or not code:
        return ""
    for match in _APP_CALL_RE.finditer(code):
        candidate = match.group(2).strip()
        if candidate and not candidate.isdigit():
            return candidate
    return ""


def extract_cua_step(canonical_name: str, args: Dict[str, Any]) -> str:
    if canonical_name == "cua_get_api_reference":
        return "Reading CUA API reference"
    if canonical_name == "cua_reset":
        return "Resetting CUA environment"
    desc = args.get("description")
    if isinstance(desc, str) and desc.strip():
        return desc.strip()
    return "Running CUA script"


def extract_app_from_result(result_text: str) -> str:
    """Extract an app name or bundleId from structured JSON in CUA output, if present."""
    if not isinstance(result_text, str) or not result_text.strip():
        return ""
    for line in result_text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            continue
        try:
            obj = json.loads(stripped)
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        for key in ("appName", "app_name", "bundleName", "bundleId", "bundle_id"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                norm = normalize_app_name(val)
                if norm:
                    return norm
        for subkey in ("app", "window"):
            sub = obj.get(subkey)
            if isinstance(sub, dict):
                for key in ("appName", "app_name", "name", "bundleId", "bundle_id"):
                    val = sub.get(key)
                    if isinstance(val, str) and val.strip():
                        norm = normalize_app_name(val)
                        if norm:
                            return norm
    return ""


def decode_cua_image(img: Any) -> Optional[tuple[bytes, str]]:
    """Decode one inline image item (``{url: data:...}`` or ``{data, mime_type}``)."""
    if not isinstance(img, dict):
        return None
    mime = ""
    b64_payload = ""
    url = img.get("url")
    if isinstance(url, str):
        m = _DATA_URL_RE.match(url.strip())
        if m:
            mime = m.group(1).lower()
            b64_payload = m.group(2).strip()
    elif isinstance(img.get("data"), str):
        raw_mime = str(img.get("mime_type") or img.get("mime") or "image/png").lower()
        if raw_mime.startswith("image/"):
            mime = raw_mime
            b64_payload = img["data"].strip()
    if not mime or not b64_payload:
        return None
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw or len(raw) > MAX_FRAME_BYTES:
        return None
    return raw, mime


def frame_url_for(session_id: str, frame_id: str) -> str:
    return f"/api/sessions/{quote(session_id, safe='')}/cua/frames/{quote(frame_id, safe='')}"


@dataclass
class CuaFrame:
    frame_id: str
    data: bytes
    mime: str
    ts: float
    app_name: str
    step: str
    path: Optional[Path] = None


@dataclass
class _CuaAppRecord:
    name: str
    status: str
    last_ts: float
    count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "last_ts": self.last_ts,
            "count": self.count,
        }


@dataclass
class _SessionCuaState:
    status: str = "idle"
    app_name: str = ""
    step: str = ""
    frame_id: str = ""
    frame_url: str = ""
    ts: float = 0.0
    count: int = 0
    apps: "OrderedDict[str, _CuaAppRecord]" = field(default_factory=OrderedDict)
    frames: "OrderedDict[str, CuaFrame]" = field(default_factory=OrderedDict)
    in_flight_apps: Dict[str, str] = field(default_factory=dict)
    in_flight_steps: Dict[str, str] = field(default_factory=dict)


class CuaSessionStore:
    """Per-session bounded CUA activity & screenshot frame store (memory + disk)."""

    def __init__(
        self,
        *,
        max_frames_per_session: int = MAX_FRAMES_PER_SESSION,
        max_total_frames: int = MAX_TOTAL_FRAMES,
        max_total_bytes: int = MAX_TOTAL_BYTES,
        max_sessions: int = MAX_TRACKED_SESSIONS,
        frames_root: Optional[Path] = None,
    ) -> None:
        self._max_per_session = max(1, int(max_frames_per_session))
        self._max_total = max(1, int(max_total_frames))
        self._max_total_bytes = max(1024, int(max_total_bytes))
        self._max_sessions = max(1, int(max_sessions))
        self._frames_root = (
            Path(frames_root) if frames_root is not None else Path(AGENTICA_CACHE_DIR) / "cua"
        )
        self._total_bytes = 0
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[tuple[str, str], _SessionCuaState]" = OrderedDict()
        self._global_lru: "OrderedDict[tuple[str, str, str], None]" = OrderedDict()

    def _key(self, owner: str, session_id: str) -> tuple[str, str]:
        return (owner or "default", session_id)

    def _session_dir(self, owner: str, session_id: str) -> Path:
        return self._frames_root / _safe_component(owner) / _safe_component(session_id)

    def _frame_path(self, owner: str, session_id: str, frame_id: str, mime: str) -> Path:
        ext = _EXT_BY_MIME.get((mime or "").lower(), "png")
        return self._session_dir(owner, session_id) / f"{frame_id}.{ext}"

    def _frame_file(self, owner: str, session_id: str, frame_id: str) -> Optional[Path]:
        """The stored file for a frame id, or None. Ids are shape-checked first."""
        if not _FRAME_ID_RE.match(frame_id or ""):
            return None
        directory = self._session_dir(owner, session_id)
        for ext in _EXT_BY_MIME.values():
            path = directory / f"{frame_id}.{ext}"
            try:
                if path.is_file():
                    return path
            except OSError:
                continue
        return None

    def _persist_frame(self, owner: str, session_id: str, frame: CuaFrame) -> None:
        """Write one frame under the cache dir; memory still serves it on failure."""
        try:
            path = self._frame_path(owner, session_id, frame.frame_id, frame.mime)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(frame.data)
            tmp.replace(path)
            frame.path = path
        except OSError:
            return
        self._prune_disk(owner, session_id)

    def _prune_disk(self, owner: str, session_id: str) -> None:
        """Keep the newest frames; the cache dir must not grow without bound."""
        directory = self._session_dir(owner, session_id)
        try:
            sized = [
                (p.stat().st_mtime, p.stat().st_size, p)
                for p in directory.iterdir()
                if p.is_file() and p.suffix != ".tmp"
            ]
        except OSError:
            return
        sized.sort(key=lambda item: item[0])
        total = sum(size for _, size, _ in sized)
        while sized and (
            len(sized) > MAX_DISK_FRAMES_PER_SESSION or total > MAX_DISK_BYTES_PER_SESSION
        ):
            _, size, victim = sized.pop(0)
            try:
                victim.unlink()
                total -= size
            except OSError:
                break

    def _persist_activity(self, owner: str, session_id: str, snapshot: Dict[str, Any]) -> None:
        try:
            directory = self._session_dir(owner, session_id)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / _ACTIVITY_FILE
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass

    def _restore_activity(self, owner: str, session_id: str) -> Optional[_SessionCuaState]:
        """Last known activity for a session this process never saw run."""
        path = self._session_dir(owner, session_id) / _ACTIVITY_FILE
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        st = _SessionCuaState(
            # A stored "running" cannot still be true after a restart.
            status="idle" if payload.get("status") == "running" else str(payload.get("status") or "idle"),
            app_name=str(payload.get("app_name") or ""),
            step=str(payload.get("step") or ""),
            frame_id=str(payload.get("frame_id") or ""),
            frame_url=str(payload.get("frame_url") or ""),
            ts=float(payload.get("ts") or 0.0),
            count=int(payload.get("count") or 0),
        )
        for app in payload.get("apps") or []:
            if not isinstance(app, dict) or not app.get("name"):
                continue
            st.apps[str(app["name"])] = _CuaAppRecord(
                name=str(app["name"]),
                status=str(app.get("status") or "idle"),
                last_ts=float(app.get("last_ts") or 0.0),
                count=int(app.get("count") or 0),
            )
        if st.frame_id and self._frame_file(owner, session_id, st.frame_id) is None:
            st.frame_id, st.frame_url = "", ""
        return st

    def _get_or_create(self, owner: str, session_id: str) -> _SessionCuaState:
        k = self._key(owner, session_id)
        st = self._sessions.get(k)
        if st is None:
            st = _SessionCuaState()
            self._sessions[k] = st
        self._sessions.move_to_end(k)
        while len(self._sessions) > self._max_sessions:
            old_key, old_st = self._sessions.popitem(last=False)
            old_owner, old_sid = old_key
            for fid, frame in old_st.frames.items():
                self._total_bytes = max(0, self._total_bytes - len(frame.data))
                self._global_lru.pop((old_owner, old_sid, fid), None)
        return st

    def _touch_app(
        self,
        st: _SessionCuaState,
        app_name: str,
        *,
        status: str,
        ts: float,
        increment: bool,
    ) -> None:
        if not app_name:
            return
        rec = st.apps.get(app_name)
        if rec is None:
            rec = _CuaAppRecord(name=app_name, status=status, last_ts=ts, count=1 if increment else 0)
            st.apps[app_name] = rec
        else:
            rec.status = status
            rec.last_ts = ts
            if increment:
                rec.count += 1
            st.apps.move_to_end(app_name)

    def _evict_frame_key(self, owner: str, session_id: str, frame_id: str) -> None:
        st = self._sessions.get(self._key(owner, session_id))
        if st is not None:
            removed = st.frames.pop(frame_id, None)
            if removed is not None:
                self._total_bytes = max(0, self._total_bytes - len(removed.data))
        self._global_lru.pop((owner, session_id, frame_id), None)

    def _store_frame(
        self,
        st: _SessionCuaState,
        owner: str,
        session_id: str,
        raw: bytes,
        mime: str,
        ts: float,
        app_name: str,
        step: str,
    ) -> CuaFrame:
        fid = uuid4().hex[:12]
        frame = CuaFrame(
            frame_id=fid,
            data=raw,
            mime=mime,
            ts=ts,
            app_name=app_name,
            step=step,
        )
        st.frames[fid] = frame
        self._total_bytes += len(raw)
        self._global_lru[(owner, session_id, fid)] = None
        self._persist_frame(owner, session_id, frame)
        while len(st.frames) > self._max_per_session:
            oldest_fid, oldest_frame = st.frames.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - len(oldest_frame.data))
            self._global_lru.pop((owner, session_id, oldest_fid), None)
        while len(self._global_lru) > self._max_total or (
            self._total_bytes > self._max_total_bytes and len(self._global_lru) > 1
        ):
            (old_owner, old_sid, old_fid), _ = self._global_lru.popitem(last=False)
            old_st = self._sessions.get(self._key(old_owner, old_sid))
            if old_st is not None:
                removed = old_st.frames.pop(old_fid, None)
                if removed is not None:
                    self._total_bytes = max(0, self._total_bytes - len(removed.data))
        return frame

    def on_tool_started(
        self,
        owner: str,
        session_id: str,
        tool_name: str,
        tool_args: Optional[Dict[str, Any]],
        tool_call_id: str = "",
    ) -> Optional[Dict[str, Any]]:
        resolved = resolve_cua_tool(tool_name, tool_args)
        if resolved is None or not session_id:
            return None
        canonical_name, args = resolved
        selector = extract_app_selector_from_code(str(args.get("code") or ""))
        parsed_app = normalize_app_name(selector)
        step = extract_cua_step(canonical_name, args)
        ts = time.time()
        norm_owner = owner or "default"

        with self._lock:
            st = self._get_or_create(norm_owner, session_id)
            app_name = parsed_app or st.app_name
            st.status = "running"
            st.app_name = app_name
            st.step = step
            st.ts = ts
            st.count += 1
            if tool_call_id:
                st.in_flight_apps[tool_call_id] = app_name
                st.in_flight_steps[tool_call_id] = step
            self._touch_app(st, app_name, status="running", ts=ts, increment=True)
            return self._record(norm_owner, session_id, self._snapshot(session_id, st, frame_url=st.frame_url))

    def on_tool_completed(
        self,
        owner: str,
        session_id: str,
        tool_name: str,
        tool_args: Optional[Dict[str, Any]],
        tool_call_id: str = "",
        result_text: str = "",
        *,
        is_error: bool = False,
        images: Optional[Sequence[Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        resolved = resolve_cua_tool(tool_name, tool_args)
        if resolved is None or not session_id:
            return None
        canonical_name, args = resolved
        ts = time.time()
        norm_owner = owner or "default"
        status = "error" if (is_error or (isinstance(result_text, str) and result_text.lstrip().startswith("Error:"))) else "done"
        result_app = extract_app_from_result(result_text)
        code_app = normalize_app_name(extract_app_selector_from_code(str(args.get("code") or "")))

        with self._lock:
            st = self._get_or_create(norm_owner, session_id)
            started_app = st.in_flight_apps.pop(tool_call_id, "") if tool_call_id else ""
            started_step = st.in_flight_steps.pop(tool_call_id, "") if tool_call_id else ""
            app_name = result_app or code_app or started_app or st.app_name
            step = started_step or extract_cua_step(canonical_name, args)

            if images:
                # Keep all returned frames in the bounded store; emit the latest one.
                latest_frame: Optional[CuaFrame] = None
                for img in images:
                    decoded = decode_cua_image(img)
                    if decoded is None:
                        continue
                    raw, mime = decoded
                    latest_frame = self._store_frame(
                        st, norm_owner, session_id, raw, mime, ts, app_name, step,
                    )
                if latest_frame is not None:
                    st.frame_id = latest_frame.frame_id
                    st.frame_url = frame_url_for(session_id, latest_frame.frame_id)

            st.status = status
            st.app_name = app_name
            st.step = step
            st.ts = ts
            if app_name:
                # If completion revealed an app name that start didn't know, ensure it's recorded.
                need_inc = app_name not in st.apps
                self._touch_app(st, app_name, status=status, ts=ts, increment=need_inc)
                # If start marked a previous placeholder app running, settle it.
                if started_app and started_app != app_name and started_app in st.apps:
                    st.apps[started_app].status = status
            return self._record(norm_owner, session_id, self._snapshot(session_id, st, frame_url=st.frame_url))

    def _record(self, owner: str, session_id: str, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Persist the snapshot so a restart can still show what happened."""
        self._persist_activity(owner, session_id, snapshot)
        return snapshot

    def _snapshot(self, session_id: str, st: _SessionCuaState, *, frame_url: str) -> Dict[str, Any]:
        return {
            "session_id": session_id,
            "status": st.status,
            "app_name": st.app_name,
            "step": st.step,
            "frame_url": frame_url,
            "frame_id": st.frame_id,
            "ts": st.ts,
            "count": st.count,
            "apps": [rec.to_dict() for rec in reversed(list(st.apps.values()))],
        }

    def get_activity(self, owner: str, session_id: str) -> Dict[str, Any]:
        norm_owner = owner or "default"
        with self._lock:
            st = self._sessions.get(self._key(norm_owner, session_id))
            if st is None:
                restored = self._restore_activity(norm_owner, session_id)
                if restored is not None:
                    self._sessions[self._key(norm_owner, session_id)] = restored
                    return self._snapshot(session_id, restored, frame_url=restored.frame_url)
                return {
                    "session_id": session_id,
                    "status": "idle",
                    "app_name": "",
                    "step": "",
                    "frame_url": "",
                    "frame_id": "",
                    "ts": 0.0,
                    "count": 0,
                    "apps": [],
                }
            return self._snapshot(session_id, st, frame_url=st.frame_url)

    def get_frame(self, owner: str, session_id: str, frame_id: str) -> Optional[CuaFrame]:
        norm_owner = owner or "default"
        with self._lock:
            st = self._sessions.get(self._key(norm_owner, session_id))
            if st is not None:
                frame = st.frames.get(frame_id)
                if frame is not None:
                    return frame
            path = self._frame_file(norm_owner, session_id, frame_id)
        if path is None:
            return None
        try:
            data = path.read_bytes()
            mtime = path.stat().st_mtime
        except OSError:
            return None
        return CuaFrame(
            frame_id=frame_id,
            data=data,
            mime=_MIME_BY_EXT.get(path.suffix.lstrip(".").lower(), "image/png"),
            ts=mtime,
            app_name="",
            step="",
            path=path,
        )

    def clear_session(self, owner: str, session_id: str) -> None:
        norm_owner = owner or "default"
        with self._lock:
            st = self._sessions.pop(self._key(norm_owner, session_id), None)
            if st is not None:
                for fid, frame in list(st.frames.items()):
                    self._total_bytes = max(0, self._total_bytes - len(frame.data))
                    self._global_lru.pop((norm_owner, session_id, fid), None)
        shutil.rmtree(self._session_dir(norm_owner, session_id), ignore_errors=True)


cua_store = CuaSessionStore()
