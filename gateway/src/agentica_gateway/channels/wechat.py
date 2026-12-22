# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description:
Personal WeChat channel implementation using an inline ``WxBotClient``.

Talks to ``https://ilinkai.weixin.qq.com`` (the official WeChat ClawBot /
iLink backend) via HTTP JSON and supports QR-code login. This is the
Python equivalent of Tencent's official iLink Node plugin — the iLink
protocol is plain HTTP, so no external Node process is required. The client
is synchronous and runs ``run_loop`` in a background daemon thread; inbound
messages are dispatched to the main asyncio event loop via
``call_soon_threadsafe``.

Protocol alignment follows the official iLink reference implementation:
* Every request carries ``base_info.channel_version`` and
  ``base_info.bot_agent`` (an observability UA — it lives in the JSON body,
  *not* an HTTP header).
* Typing indicator requires a ``typing_ticket`` from ``getconfig`` and is
  sent with ``ilink_user_id`` + ``status`` (1=typing, 2=cancel).
* Media (image/file/voice/video) is AES-128-ECB encrypted and uploaded to
  the CDN (POST of ``application/octet-stream``); the returned
  ``x-encrypted-param`` response header becomes the ``encrypt_query_param``
  of a ``CDNMedia`` reference attached to the outbound ``sendmessage``.
"""
import asyncio
import base64
import hashlib
import io
import json
import os
import struct
import threading
import time
import uuid
import webbrowser
from collections import deque
from pathlib import Path
from typing import Optional, List, Callable
from urllib.parse import quote

import requests

from agentica.config import AGENTICA_CACHE_DIR
from agentica.utils.log import logger
from agentica.version import __version__

from .base import Channel, ChannelType, InboundMedia, Message
from ..config import settings

# ── ilinkai protocol constants ──
_API = "https://ilinkai.weixin.qq.com"
# Cache the WeChat bot token under the shared Agentica cache root
# (~/.agentica/cache/) alongside every other regenerable scratch file,
# instead of a stray ~/.wxbot/ directory.
_DEFAULT_TOKEN_FILE = Path(AGENTICA_CACHE_DIR) / "wxbot_token.json"
_VERSION = __version__
_BOT_AGENT = f"Agentica/{__version__}"
# Official iLink C2C CDN. Inbound CDNMedia often has encrypt_query_param
# without full_url; the download path is then this base + the query param.
_CDN_BASE_URL = "https://novac2c.cdn.weixin.qq.com/c2c"

# Message / item / media type enums (mirror the official iLink types.ts)
_MSG_USER, _MSG_BOT = 1, 2
_ITEM_TEXT, _ITEM_IMAGE, _ITEM_VOICE, _ITEM_FILE, _ITEM_VIDEO = 1, 2, 3, 4, 5
_MEDIA_IMAGE, _MEDIA_VIDEO, _MEDIA_FILE, _MEDIA_VOICE = 1, 2, 3, 4
_STATE_FINISH = 2
_TYPING, _CANCEL = 1, 2

# Poll-failure backoff, mirroring the official iLink retry guidance
# (protocol-spec §4.4): 2s for the first two consecutive failures, 30s once
# the failure is clearly persistent. An expired session (errcode -14) gets a
# bounded number of QR re-login attempts instead — an unattended gateway must
# not mint QR codes forever; after that the loop stops and the log names the
# manual fix.
_POLL_RETRY_DELAY = 2
_POLL_BACKOFF_AFTER = 3
_POLL_BACKOFF_DELAY = 30
_RELOGIN_RETRY_DELAY = 60
_RELOGIN_MAX_ATTEMPTS = 3
# ilink QR codes last about two minutes; the web countdown uses this TTL.
QR_TTL_SECONDS = 120

# ``qrcode`` is only needed when the token cache is empty; lazy-import to
# avoid pulling Pillow into core gateway installs. ``Crypto`` is only needed
# for media (AES-128-ECB); lazy-import so the gateway runs without
# pycryptodome unless media is actually used.
qrcode = None
Crypto = None
_AES = None
_pad = None
_unpad = None


def _ensure_qrcode():
    """Ensure the ``qrcode`` package has been imported (lazy)."""
    global qrcode
    if qrcode is None:
        try:
            import qrcode as _qr
            qrcode = _qr
        except ImportError:
            raise ImportError(
                "qrcode not installed. Run: pip install 'agentica[wechat]'"
            )


class SessionExpiredError(RuntimeError):
    """The ilink session (bot_token) expired — getUpdates errcode -14.

    The token is dead, so polling further only spams the server; a fresh QR
    login is required (protocol-spec §4.4).
    """


def _uin() -> str:
    """Generate a one-shot ``X-WECHAT-UIN`` header value."""
    return base64.b64encode(str(struct.unpack(">I", os.urandom(4))[0]).encode()).decode()


class WxBotClient:
    """WeChat bot client (inline ilinkai HTTP transport).

    Talks to the official ClawBot / iLink backend. Supports text and media:
    media is AES-128-ECB (PKCS7) encrypted and uploaded to the CDN, with the
    returned ``x-encrypted-param`` header reused as the ``encrypt_query_param``
    of a ``CDNMedia`` reference attached to ``sendmessage``.
    """

    def __init__(self, token: Optional[str] = None, token_file: Optional[str] = None):
        self._tf = Path(token_file) if token_file else _DEFAULT_TOKEN_FILE
        self._tf.parent.mkdir(parents=True, exist_ok=True)
        self.token = token
        self.bot_id: Optional[str] = None
        self._buf = ""
        # Gateway account this WeChat login belongs to (web/desktop login).
        self.gateway_user_id = ""
        if not self.token:
            self._load()

    def _load(self) -> None:
        """Load cached token from disk if present."""
        if self._tf.exists():
            d = json.loads(self._tf.read_text("utf-8"))
            self.token = d.get("bot_token", "")
            self.bot_id = d.get("ilink_bot_id", "")
            self._buf = d.get("updates_buf", "")
            self.gateway_user_id = d.get("gateway_user_id", "") or ""

    def _save(self, **kw) -> None:
        """Persist current token state to disk."""
        d = {
            "bot_token": self.token or "",
            "ilink_bot_id": self.bot_id or "",
            "updates_buf": self._buf or "",
            "gateway_user_id": self.gateway_user_id or "",
            **kw,
        }
        self._tf.write_text(json.dumps(d, ensure_ascii=False, indent=2), "utf-8")

    def _base_info(self) -> dict:
        """Request ``base_info`` per the iLink protocol (channel_version + bot_agent)."""
        return {"channel_version": _VERSION, "bot_agent": _BOT_AGENT}

    def _post(self, ep: str, body: dict, timeout: int = 15) -> dict:
        """POST to an ilinkai endpoint with auth headers.

        ``base_info`` (carrying channel_version + bot_agent) is always
        attached, matching the official protocol.
        """
        h = {
            "Content-Type": "application/json",
            "AuthorizationType": "ilink_bot_token",
            "X-WECHAT-UIN": _uin(),
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        body = dict(body)
        body["base_info"] = self._base_info()
        r = requests.post(f"{_API}/{ep}", json=body, headers=h, timeout=timeout)
        r.raise_for_status()
        return r.json()

    # ── crypto (AES-128-ECB, PKCS7) — lazy import pycryptodome ──
    def _ensure_crypto(self) -> None:
        """Import ``Crypto`` on first use; raise with an install hint if missing."""
        global Crypto, _AES, _pad, _unpad
        if Crypto is None:
            try:
                from Crypto.Cipher import AES as _aes
                from Crypto.Util.Padding import pad as _p, unpad as _u
            except ImportError:
                raise ImportError(
                    "pycryptodome not installed. Run: pip install 'agentica[wechat]'"
                )
            Crypto = True
            _AES = _aes
            _pad = _p
            _unpad = _u

    @staticmethod
    def _padded_size(n: int) -> int:
        """PKCS7 padded ciphertext length for ``n`` plaintext bytes (AES block 16)."""
        return ((n // 16) + 1) * 16

    def _aes_ecb_encrypt(self, plain: bytes, key: bytes) -> bytes:
        self._ensure_crypto()
        return _AES.new(key, _AES.MODE_ECB).encrypt(_pad(plain, 16))

    def _aes_ecb_decrypt(self, cipher: bytes, key: bytes) -> bytes:
        self._ensure_crypto()
        return _unpad(_AES.new(key, _AES.MODE_ECB).decrypt(cipher), 16)

    @staticmethod
    def _parse_aes_key(value: str) -> bytes:
        """Turn a CDNMedia.aes_key / ImageItem.aeskey string into 16 raw bytes.

        Three encodings show up on inbound messages (the official Node
        ``parseAesKey``):

        * ``base64(raw 16 bytes)`` — typical ``media.aes_key`` on images
        * ``base64(32 hex chars)`` — ``media.aes_key`` on voice / file / video
        * bare 32-char hex — ``image_item.aeskey``

        Feeding the hex form straight to ``AES.new`` is a 32-byte key
        (AES-256). Decrypting AES-128 ciphertext with it yields garbage
        whose PKCS7 check is ``Padding is incorrect.``
        """
        raw = (value or "").strip()
        if not raw:
            raise ValueError("empty aes_key")
        if len(raw) == 32 and all(c in "0123456789abcdefABCDEF" for c in raw):
            return bytes.fromhex(raw)
        decoded = base64.b64decode(raw)
        if len(decoded) == 16:
            return decoded
        if len(decoded) == 32:
            try:
                hex_text = decoded.decode("ascii")
            except UnicodeDecodeError:
                hex_text = ""
            if len(hex_text) == 32 and all(c in "0123456789abcdefABCDEF" for c in hex_text):
                return bytes.fromhex(hex_text)
        raise ValueError(
            f"aes_key must decode to 16 bytes (got {len(decoded)} after base64)"
        )

    def create_login_qr(self) -> dict:
        """Fetch a login QR from ilink. Does not poll and does not open a browser.

        Returns ``qrcode`` (id), ``url``, ``png`` (base64), ``expires_in``.
        """
        _ensure_qrcode()
        r = requests.get(f"{_API}/ilink/bot/get_bot_qrcode", params={"bot_type": 3}, timeout=10)
        r.raise_for_status()
        d = r.json()
        qr_id, url = d["qrcode"], d.get("qrcode_img_content", "")
        logger.info(f"WeChat: QR login ID = {qr_id}")
        png_b64 = ""
        if url:
            try:
                png_b64 = self._qr_png_b64(url)
            except Exception as e:
                logger.warning(f"WeChat: QR PNG render failed: {e}")
        return {
            "qrcode": qr_id,
            "url": url,
            "png": png_b64,
            "expires_in": QR_TTL_SECONDS,
        }

    @staticmethod
    def _qr_png_b64(url: str) -> str:
        qr = qrcode.QRCode(box_size=8, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        buf = io.BytesIO()
        qr.make_image().save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def poll_login_qr(self, qr_id: str) -> dict:
        """One status check. On ``confirmed``, persists the token."""
        s = requests.get(
            f"{_API}/ilink/bot/get_qrcode_status",
            params={"qrcode": qr_id},
            timeout=60,
        ).json()
        st = s.get("status", "")
        if st == "confirmed":
            self.token = s.get("bot_token", "")
            self.bot_id = s.get("ilink_bot_id", "")
            self._save(login_time=time.strftime("%Y-%m-%d %H:%M:%S"))
            logger.info(f"WeChat: QR login OK (bot_id={self.bot_id})")
        return s

    def login_qr(self, poll_interval: int = 2) -> dict:
        """Interactive QR-code login for a terminal (CLI / session-expiry relogin).

        Saves the QR PNG to ``<token_file_dir>/wx_qr.png``, opens it in the
        default web browser, and polls until the QR is confirmed or expires.
        Returns the final status payload on success.
        """
        info = self.create_login_qr()
        qr_id, url = info["qrcode"], info.get("url") or ""
        if url:
            qr = qrcode.QRCode(box_size=2, border=2)
            qr.add_data(url)
            qr.make(fit=True)
            try:
                qr.print_ascii(invert=True)
            except Exception as e:  # pragma: no cover - terminal edge cases
                logger.warning(f"WeChat: ASCII QR render failed: {e}")
            try:
                img = self._tf.parent / "wx_qr.png"
                qr.make_image().save(str(img))
                try:
                    webbrowser.open(str(img))
                except Exception:
                    pass
                logger.info(f"WeChat: scan QR at {img}")
            except Exception as e:  # pragma: no cover - Pillow missing
                logger.warning(f"WeChat: QR PNG save skipped (Pillow missing?): {e}")
        last = ""
        while True:
            time.sleep(poll_interval)
            try:
                s = self.poll_login_qr(qr_id)
            except requests.exceptions.ReadTimeout:
                continue
            st = s.get("status", "")
            if st != last:
                logger.info(f"WeChat: QR status = {st}")
                last = st
            if st == "confirmed":
                return s
            if st == "expired":
                raise RuntimeError("WeChat: QR code expired")

    def get_updates(self, timeout: int = 30) -> list:
        """Long-poll for new messages.

        Raises :class:`SessionExpiredError` on errcode -14 (the token is dead;
        a fresh QR login is required) and ``RuntimeError`` on any other error
        code, so the poll loop backs off instead of hot-looping against a
        persistent failure.
        """
        try:
            resp = self._post(
                "ilink/bot/getupdates",
                {"get_updates_buf": self._buf or "", "base_info": {"channel_version": _VERSION}},
                timeout=timeout + 5,
            )
        except requests.exceptions.ReadTimeout:
            return []
        errcode = resp.get("errcode") or resp.get("ret") or 0
        if errcode:
            errmsg = resp.get("errmsg", "")
            if errcode == -14:
                # Session expired (protocol-spec §4.4): the token AND the
                # cursor must both be dropped. Persisting the cleared token
                # also means a plain restart goes straight to QR login.
                self._buf = ""
                self.token = ""
                self._save()
                raise SessionExpiredError(f"getUpdates err {errcode} {errmsg}")
            raise RuntimeError(f"getUpdates err {errcode} {errmsg}")
        nb = resp.get("get_updates_buf", "")
        if nb:
            self._buf = nb
            self._save()
        return resp.get("msgs") or []

    def send_text(self, to_user_id: str, text: str, context_token: str = "") -> dict:
        """Send a text message to a user."""
        msg = {
            "from_user_id": "",
            "to_user_id": to_user_id,
            "client_id": f"pyclient-{uuid.uuid4().hex[:16]}",
            "message_type": _MSG_BOT,
            "message_state": _STATE_FINISH,
            "item_list": [{"type": _ITEM_TEXT, "text_item": {"text": text}}],
        }
        if context_token:
            msg["context_token"] = context_token
        return self._post(
            "ilink/bot/sendmessage",
            {"msg": msg, "base_info": {"channel_version": _VERSION}},
        )

    def get_config(self, ilink_user_id: str, context_token: str = "") -> str:
        """Fetch account config (typing_ticket) for a user from ``getconfig``."""
        body = {"ilink_user_id": ilink_user_id}
        if context_token:
            body["context_token"] = context_token
        resp = self._post("ilink/bot/getconfig", body, timeout=10)
        return resp.get("typing_ticket", "") or ""

    def send_typing(
        self,
        ilink_user_id: str,
        typing_ticket: str = "",
        context_token: str = "",
        cancel: bool = False,
    ) -> dict:
        """Show / cancel the typing indicator.

        The official protocol requires a ``typing_ticket`` from ``getconfig``;
        it is fetched automatically when not supplied. The request uses
        ``ilink_user_id`` + ``status`` (1=typing, 2=cancel).
        """
        if not typing_ticket:
            typing_ticket = self.get_config(ilink_user_id, context_token)
        return self._post("ilink/bot/sendtyping", {
            "ilink_user_id": ilink_user_id,
            "typing_ticket": typing_ticket,
            "status": _CANCEL if cancel else _TYPING,
        }, timeout=10)

    # ── media (AES-128-ECB + CDN upload/download) ──
    def get_upload_url(
        self,
        *,
        filekey: str,
        media_type: int,
        to_user_id: str,
        raw_bytes: bytes,
        aeskey: bytes,
        context_token: str = "",
        need_thumb: bool = False,
    ) -> tuple:
        """Request a CDN pre-signed upload from ``getuploadurl``.

        Returns ``(upload_param, upload_full_url, thumb_upload_param)``.
        """
        rawsize = len(raw_bytes)
        body = {
            "filekey": filekey,
            "media_type": media_type,
            "to_user_id": to_user_id,
            "rawsize": rawsize,
            "rawfilemd5": hashlib.md5(raw_bytes).hexdigest(),
            "filesize": self._padded_size(rawsize),
            "no_need_thumb": not need_thumb,
            "aeskey": base64.b64encode(aeskey).decode(),
        }
        if context_token:
            body["context_token"] = context_token
        resp = self._post("ilink/bot/getuploadurl", body, timeout=15)
        return (
            resp.get("upload_param", ""),
            resp.get("upload_full_url", ""),
            resp.get("thumb_upload_param", ""),
        )

    @staticmethod
    def _cdn_upload_url(
        upload_param: str, upload_full_url: str, filekey: str, cdn_base_url: Optional[str] = None
    ) -> str:
        """Resolve the CDN upload URL (prioritise ``upload_full_url``)."""
        full = (upload_full_url or "").strip()
        if full:
            return full
        if upload_param and cdn_base_url:
            return (
                f"{cdn_base_url.rstrip('/')}/upload"
                f"?encrypted_query_param={quote(upload_param)}&filekey={quote(filekey)}"
            )
        raise ValueError("CDN upload URL missing (need upload_full_url or cdn_base_url)")

    @staticmethod
    def _cdn_download_url(
        encrypt_query_param: str, full_url: str, cdn_base_url: Optional[str] = None
    ) -> str:
        """Resolve the CDN download URL (prioritise ``full_url``)."""
        full = (full_url or "").strip()
        if full:
            return full
        if encrypt_query_param and cdn_base_url:
            return (
                f"{cdn_base_url.rstrip('/')}/download"
                f"?encrypted_query_param={quote(encrypt_query_param)}"
            )
        raise ValueError("CDN download URL missing (need full_url or cdn_base_url)")

    def send_media(
        self,
        to_user_id: str,
        media_type: int,
        data: bytes,
        filename: str = "",
        context_token: str = "",
        need_thumb: bool = False,
        cdn_base_url: Optional[str] = None,
    ) -> dict:
        """Encrypt + upload media to the CDN, then send it via ``sendmessage``.

        Flow: random 16-byte AES key -> ``getuploadurl`` -> POST encrypted
        bytes (application/octet-stream) to the CDN URL -> read the
        ``x-encrypted-param`` response header -> build a ``CDNMedia``
        reference -> ``sendmessage`` with the matching item.
        """
        aeskey = os.urandom(16)
        upload_param, upload_full_url, _ = self.get_upload_url(
            filekey=filename or f"{uuid.uuid4().hex}.bin",
            media_type=media_type,
            to_user_id=to_user_id,
            raw_bytes=data,
            aeskey=aeskey,
            context_token=context_token,
            need_thumb=need_thumb,
        )
        url = self._cdn_upload_url(upload_param, upload_full_url, filename, cdn_base_url)
        cipher = self._aes_ecb_encrypt(data, aeskey)
        h = {
            "Content-Type": "application/octet-stream",
            "AuthorizationType": "ilink_bot_token",
            "X-WECHAT-UIN": _uin(),
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        r = requests.post(url, data=cipher, headers=h, timeout=30)
        r.raise_for_status()
        encrypt_query_param = r.headers.get("x-encrypted-param", "")
        cdn_media = {
            "encrypt_query_param": encrypt_query_param,
            "aes_key": base64.b64encode(aeskey).decode(),
        }
        if media_type == _MEDIA_IMAGE:
            item = {"type": _ITEM_IMAGE, "image_item": {"media": cdn_media}}
        elif media_type == _MEDIA_VIDEO:
            item = {"type": _ITEM_VIDEO, "video_item": {"media": cdn_media}}
        elif media_type == _MEDIA_VOICE:
            item = {"type": _ITEM_VOICE, "voice_item": {"media": cdn_media}}
        else:
            item = {
                "type": _ITEM_FILE,
                "file_item": {
                    "media": cdn_media,
                    "file_name": filename,
                    "md5": hashlib.md5(data).hexdigest(),
                    "len": len(data),
                },
            }
        msg = {
            "from_user_id": "",
            "to_user_id": to_user_id,
            "client_id": f"pyclient-{uuid.uuid4().hex[:16]}",
            "message_type": _MSG_BOT,
            "message_state": _STATE_FINISH,
            "item_list": [item],
        }
        if context_token:
            msg["context_token"] = context_token
        return self._post("ilink/bot/sendmessage", {"msg": msg})

    def download_media(self, cdn_media: dict, cdn_base_url: Optional[str] = None) -> bytes:
        """Download and AES-128-ECB decrypt a ``CDNMedia`` reference."""
        encrypt_query_param = cdn_media.get("encrypt_query_param", "")
        aes_key = cdn_media.get("aes_key") or cdn_media.get("aeskey") or ""
        url = self._cdn_download_url(
            encrypt_query_param,
            cdn_media.get("full_url", ""),
            cdn_base_url or _CDN_BASE_URL,
        )
        h = {
            "AuthorizationType": "ilink_bot_token",
            "X-WECHAT-UIN": _uin(),
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        r = requests.get(url, headers=h, timeout=30)
        r.raise_for_status()
        # encrypt_type 0 = CDN already returned plaintext (no AES).
        if cdn_media.get("encrypt_type") == 0 or not aes_key:
            return r.content
        key = self._parse_aes_key(aes_key)
        return self._aes_ecb_decrypt(r.content, key)

    @staticmethod
    def extract_media(msg: dict) -> list:
        """Collect all ``CDNMedia`` references from an inbound message."""
        out = []
        for it in msg.get("item_list", []):
            for key in ("image_item", "file_item", "voice_item", "video_item"):
                sub = it.get(key)
                if not sub:
                    continue
                media = sub.get("media")
                if media:
                    out.append(media)
                if key == "video_item" and sub.get("thumb_media"):
                    out.append(sub["thumb_media"])
        return out

    @staticmethod
    def extract_media_typed(msg: dict) -> list:
        """Collect ``(kind, CDNMedia)`` pairs from an inbound message.

        ``kind`` is ``"image" | "voice" | "video" | "file"``. A video's
        ``thumb_media`` is skipped — the understanding pipeline wants the
        video itself, not its poster frame.
        """
        out = []
        for it in msg.get("item_list", []):
            for key, kind in (
                ("image_item", "image"),
                ("voice_item", "voice"),
                ("video_item", "video"),
                ("file_item", "file"),
            ):
                sub = it.get(key)
                if not (sub and sub.get("media")):
                    continue
                media = dict(sub["media"])
                # ImageItem.aeskey is a bare hex key and is preferred over
                # media.aes_key when present (same rule as the official Node plugin).
                if sub.get("aeskey"):
                    media["aes_key"] = sub["aeskey"]
                if key == "voice_item" and isinstance(sub.get("text"), str) and sub["text"].strip():
                    media["_transcript"] = sub["text"].strip()
                out.append((kind, media))
        return out

    @staticmethod
    def extract_text(msg: dict) -> str:
        """Concatenate all text items from an inbound message."""
        return "\n".join(
            it["text_item"].get("text", "")
            for it in msg.get("item_list", [])
            if it.get("type") == _ITEM_TEXT and it.get("text_item")
        )

    @staticmethod
    def is_user_msg(msg: dict) -> bool:
        return msg.get("message_type") == _MSG_USER

    def run_loop(self, on_message: Callable[["WxBotClient", dict], None], poll_timeout: int = 30) -> None:
        """Blocking inbound message loop. Run in a background thread.

        ``on_message(client, msg)`` is invoked once per new user message.
        Errors raised by the callback are logged but do not stop the loop.
        Poll failures back off (2s, then 30s once persistent); an expired
        session (errcode -14) triggers a fresh QR login instead of hammering
        the server with a dead token.
        """
        logger.info(f"WeChat: listening (bot_id={self.bot_id})")
        seen: set = set()
        failures = 0
        relogin_attempts = 0
        while True:
            try:
                msgs = self.get_updates(poll_timeout)
                failures = 0
            except KeyboardInterrupt:
                logger.info("WeChat: loop interrupted")
                break
            except SessionExpiredError as e:
                if relogin_attempts >= _RELOGIN_MAX_ATTEMPTS:
                    logger.error(
                        f"WeChat: session expired and {relogin_attempts} QR re-login "
                        "attempts went unused — polling stopped. To log in afresh: "
                        f"rm {self._tf} and restart the gateway."
                    )
                    break
                relogin_attempts += 1
                logger.warning(
                    f"WeChat: session expired ({e}); stale credentials cleared from "
                    f"{self._tf}. Starting QR re-login "
                    f"({relogin_attempts}/{_RELOGIN_MAX_ATTEMPTS}) — scan the QR code "
                    "with WeChat. Gateway unattended? Fix later with: "
                    f"rm {self._tf} + restart the gateway."
                )
                try:
                    self.login_qr()
                    relogin_attempts = 0
                except Exception as le:
                    logger.error(f"WeChat: QR re-login failed: {le}; retry in {_RELOGIN_RETRY_DELAY}s")
                    time.sleep(_RELOGIN_RETRY_DELAY)
                continue
            except Exception as e:
                failures += 1
                delay = _POLL_RETRY_DELAY if failures < _POLL_BACKOFF_AFTER else _POLL_BACKOFF_DELAY
                log_poll_error = (
                    logger.warning
                    if isinstance(e, requests.exceptions.RequestException)
                    else logger.error
                )
                log_poll_error(f"WeChat: loop error: {e}, retry in {delay}s")
                time.sleep(delay)
                continue
            for msg in msgs:
                mid = msg.get("message_id", 0)
                if not self.is_user_msg(msg) or mid in seen:
                    continue
                seen.add(mid)
                if len(seen) > 5000:
                    seen = set(list(seen)[-2000:])
                try:
                    on_message(self, msg)
                except Exception as e:
                    logger.error(f"WeChat: callback error: {e}")


class WeChatChannel(Channel):
    """Personal WeChat messaging channel.

    Wraps :class:`WxBotClient` (sync, blocking) inside the async
    ``Channel`` ABC. Inbound messages are received on a daemon thread and
    dispatched to the main event loop via ``call_soon_threadsafe``.
    """

    SPLIT_LIMIT = 1800

    def __init__(
        self,
        token_file: Optional[str] = None,
        allowed_users: Optional[List[str]] = None,
    ):
        super().__init__(allowed_users=allowed_users or settings.wechat_allowed_users or [])
        self.token_file = token_file or settings.wechat_token_file
        self._bot: Optional[WxBotClient] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._main_loop: Optional[asyncio.AbstractEventLoop] = None
        self._processed_ids: deque = deque(maxlen=2000)
        # Cache the latest ``context_token`` per user so replies stay in
        # the same WeChat conversation thread.
        self._user_ctx: dict = {}

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.WECHAT

    async def connect(self) -> bool:
        """Reuse a cached token. QR login is started from the web UI, not here."""
        try:
            self._ensure_bot()
            if not self._bot.token:
                logger.info("WeChat: no cached token; scan the QR in Personal Assistant")
                return False
            return await self._begin_polling()
        except ImportError as e:
            logger.error(f"WeChat: dependency missing: {e}")
            return False
        except Exception as e:
            logger.error(f"WeChat: Connect failed: {e}")
            return False

    def _ensure_bot(self) -> WxBotClient:
        if self._bot is None:
            self._bot = WxBotClient(token_file=self.token_file)
        if self._main_loop is None:
            self._main_loop = asyncio.get_running_loop()
        return self._bot

    async def _begin_polling(self) -> bool:
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._connected = True
            return True
        self._loop_thread = threading.Thread(
            target=self._bot.run_loop,
            args=(self._on_native_message,),
            daemon=True,
            name="wechat-poll",
        )
        self._loop_thread.start()
        self._connected = True
        logger.info(f"WeChat: Connected (bot_id={self._bot.bot_id})")
        return True

    def bind_owner(self, owner: str) -> None:
        """Remember which gateway account scanned this WeChat login."""
        owner = (owner or "").strip()
        if not owner:
            return
        bot = self._bot
        if bot is None:
            bot = WxBotClient(token_file=self.token_file)
            self._bot = bot
        if bot.gateway_user_id == owner:
            return
        bot.gateway_user_id = owner
        bot._save()
        logger.info(f"WeChat: bound to gateway account {owner!r}")

    @property
    def gateway_user_id(self) -> str:
        if self._bot is not None and self._bot.gateway_user_id:
            return self._bot.gateway_user_id
        return ""

    async def start_web_qr(self, owner: str = "") -> dict:
        """Mint a QR for the Personal Assistant page. Does not wait for a scan."""
        if owner:
            self.bind_owner(owner)
        if self.is_connected:
            return {"status": "connected"}
        bot = self._ensure_bot()
        if owner:
            self.bind_owner(owner)
        if bot.token:
            await self._begin_polling()
            return {"status": "connected"}
        info = await asyncio.to_thread(bot.create_login_qr)
        if not info.get("png"):
            raise RuntimeError("Could not render QR. pip install 'agentica[wechat]'")
        return {
            "status": "pending",
            "qrcode": info["qrcode"],
            "png": info["png"],
            "expires_in": info["expires_in"],
        }

    async def poll_web_qr(self, qr_id: str, owner: str = "") -> dict:
        """One status check for a QR minted by :meth:`start_web_qr`."""
        bot = self._bot
        if bot is None:
            raise RuntimeError("No WeChat login in progress")
        s = await asyncio.to_thread(bot.poll_login_qr, qr_id)
        st = s.get("status") or "wait"
        if st == "confirmed":
            if owner:
                self.bind_owner(owner)
            await self._begin_polling()
        return {"status": st}

    async def disconnect(self):
        """Mark disconnected. The polling thread is daemon and exits with the process."""
        self._connected = False
        logger.info("WeChat: Disconnected")

    async def send(self, channel_id: str, content: str, **kwargs) -> bool:  # noqa: ARG002
        """Send a text reply to a WeChat user.

        ``channel_id`` is the WeChat ``user_id``. The cached
        ``context_token`` (if any) is included to keep the reply in the
        same conversation thread.
        """
        if not self._bot:
            logger.warning("WeChat: Not connected")
            return False

        ctx = self._user_ctx.get(channel_id, "")
        try:
            for chunk in self.split_text(content, self.SPLIT_LIMIT):
                await asyncio.to_thread(self._bot.send_text, channel_id, chunk, ctx)
            return True
        except Exception as e:
            logger.error(f"WeChat: Send error: {e} channel_id={channel_id}")
            return False

    async def send_typing(self, channel_id: str, context_token: str = "", cancel: bool = False) -> bool:
        """Show / cancel the typing indicator for a WeChat user.

        ``channel_id`` is the WeChat ``user_id``. The ``typing_ticket`` is
        fetched from ``getconfig`` automatically by the underlying client.
        """
        if not self._bot:
            logger.warning("WeChat: Not connected")
            return False
        try:
            await asyncio.to_thread(self._bot.send_typing, channel_id, "", context_token, cancel)
            return True
        except Exception as e:
            logger.error(f"WeChat: send_typing error: {e} channel_id={channel_id}")
            return False

    async def send_media(
        self,
        channel_id: str,
        media_type: int,
        data: bytes,
        filename: str = "",
        context_token: Optional[str] = None,
        need_thumb: bool = False,
        cdn_base_url: Optional[str] = None,
    ) -> bool:
        """Encrypt + upload media to a WeChat user (channel_id = user_id)."""
        if not self._bot:
            logger.warning("WeChat: Not connected")
            return False
        ctx = context_token if context_token is not None else self._user_ctx.get(channel_id, "")
        try:
            await asyncio.to_thread(
                self._bot.send_media,
                channel_id,
                media_type,
                data,
                filename,
                ctx,
                need_thumb,
                cdn_base_url,
            )
            return True
        except Exception as e:
            logger.error(f"WeChat: send_media error: {e} channel_id={channel_id}")
            return False

    async def send_file(
        self,
        channel_id: str,
        data: bytes,
        filename: str,
        mime_type: str = "application/octet-stream",
    ) -> bool:
        media_type = _MEDIA_IMAGE if mime_type.startswith("image/") else _MEDIA_FILE
        return await self.send_media(
            channel_id=channel_id,
            media_type=media_type,
            data=data,
            filename=filename,
        )

    async def fetch_media(self, message: Message) -> List[InboundMedia]:
        """Download + decrypt the media referenced by an inbound message.

        Reads the typed ``{"kind", "media"}`` references that
        ``_on_native_message`` put into ``message.metadata["media"]`` and
        fetches each payload from the CDN (AES-128-ECB decrypt included).
        Items that fail to download are skipped with a warning so one bad
        reference doesn't drop the whole message.
        """
        if not self._bot:
            logger.warning("WeChat: Not connected")
            return []
        out: List[InboundMedia] = []
        for ref in message.metadata.get("media") or []:
            kind, cdn_media = ref.get("kind", ""), ref.get("media")
            if not kind or not cdn_media:
                continue
            try:
                data = await asyncio.to_thread(self._bot.download_media, cdn_media)
            except Exception as e:
                logger.warning(f"WeChat: media download failed ({kind}): {e}")
                continue
            transcript = str(cdn_media.get("_transcript") or "").strip() if isinstance(cdn_media, dict) else ""
            out.append(InboundMedia(kind=kind, data=data, transcript=transcript))
        return out

    def _on_native_message(self, bot: WxBotClient, msg: dict) -> None:
        """Sync callback (runs in poll thread). Dispatches to main loop."""
        try:
            mid = msg.get("message_id")
            if mid in self._processed_ids:
                return
            if mid:
                self._processed_ids.append(mid)

            text = bot.extract_text(msg).strip()
            media = [{"kind": kind, "media": ref} for kind, ref in WxBotClient.extract_media_typed(msg)]
            if not text and not media:
                return

            uid = msg.get("from_user_id", "") or "unknown"
            ctx = msg.get("context_token", "")
            if ctx:
                self._user_ctx[uid] = ctx

            if not self.check_allowlist(uid):
                logger.debug(f"WeChat: User {uid} not in allowlist")
                return

            message = Message(
                channel=ChannelType.WECHAT,
                channel_id=uid,
                sender_id=uid,
                sender_name=uid,
                content=text,
                message_id=str(mid) if mid else "",
                metadata={"context_token": ctx, "media": media},
            )

            if self._message_handler and self._main_loop:
                def _dispatch():
                    fut = asyncio.ensure_future(self._emit_message(message))
                    fut.add_done_callback(WeChatChannel._log_dispatch_error)

                self._main_loop.call_soon_threadsafe(_dispatch)
        except Exception as e:
            logger.error(f"WeChat: native message error: {e}")

    @staticmethod
    def _log_dispatch_error(fut: asyncio.Future) -> None:
        """Surface errors from dispatched message tasks."""
        if fut.exception():
            logger.error(f"WeChat: Dispatch error: {fut.exception()}")
