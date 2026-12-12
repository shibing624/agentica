# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ACP attach server — let an external program send a user message
into an agentica session that is already running in a terminal.

Why this exists: a session's input has exactly one writer, the person at the
keyboard, and until now nothing else could give that session a line. The desktop
app / pet case is "the user says something from over there", which is *user
input*, not an agent-to-agent message (that is ``send-message``) — so it belongs
on a protocol entry point, the way codex exposes ``turn/start`` and hermes
exposes ``session/prompt`` over ACP.

## Why a socket and not stdio

ACP's default transport is stdio: the client spawns the agent as a subprocess and
speaks JSON-RPC on its pipes. That cannot express "attach to a session that is
already up", and for this process it is impossible anyway — the interactive CLI's
TUI owns stdin/stdout (prompt_toolkit). ACP allows other transports as long as
they preserve the JSON-RPC message format and lifecycle; this is that transport,
and it follows the spec's framing (newline-delimited JSON, no embedded newlines).

## Why the address is the socket

**One listener per session, and connecting to it *is* naming the session.** There
is no ``--to`` and no second way to say who you mean: no name collisions, no
prefix ambiguity, and no cwd matching (symlinked ``/tmp`` vs ``/private/tmp`` is a
real trap that has already cost somebody a debugging session). A client discovers
the socket path from the peer record it can already list.

## Authority

This channel's effect is the user speaking, so it demands more care than a
read-only observer: the socket lives in a ``0700`` directory, every connection
must present the session's token on ``initialize``, and a missing/wrong token is
refused. It is local-only by construction (a unix domain socket).
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from agentica.utils.log import logger

#: This transport's own version, **not** ACP's protocol version. It borrows ACP's
#: shaping — newline-delimited JSON-RPC, ``session/*`` method names, content
#: blocks in ``session/prompt`` — but it is a purpose-built local channel, not an
#: ACP implementation: stdio ACP spawns a fresh agent, while this attaches to one
#: already running under a TUI. Do not read this number as "talks ACP v1".
PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 8 * 1024 * 1024

#: JSON-RPC error codes we produce. Standard ones, plus -32000 for our refusals.
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_REFUSED = -32000

#: The subset of ACP this transport implements. ``session/new`` is deliberately
#: absent: a session already exists — the one whose socket this is — and
#: inventing a second one here would let a client address a conversation that no
#: terminal is driving. ``session/load`` is how you attach to it.
METHODS = (
    "initialize",
    "session/load",
    "session/prompt",
    "session/cancel",
    "session/answer",
    "ping",
)


def attach_dir() -> Path:
    """Where per-session sockets live.

    **Deliberately not under the cache dir.** ``AF_UNIX`` paths are capped by
    ``sun_path`` (~104 bytes on macOS), and the cache dir is user-configurable
    and often deep — putting sockets there makes the attach point vanish with
    ``AF_UNIX path too long`` for exactly the users who moved their cache, with
    a symptom ("the pet can't see my session") that looks nothing like the cause.
    Measured: this path is 31 bytes, so it fits with room to spare.

    Per-uid so two users on one machine cannot collide, and ``gettempdir()``
    rather than a hardcoded ``/tmp`` because that is what honours ``TMPDIR``.
    ``AGENTICA_ATTACH_DIR`` overrides it (tests, and anyone whose temp is on a
    filesystem without unix sockets).

    Kept ``0700``: clients are processes running as this user (a desktop app, a
    script they launched), so nothing else has any business here, and a private
    parent means only this user can even reach the socket or read its token.
    """
    override = os.getenv("AGENTICA_ATTACH_DIR")
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / f"agentica-{os.getuid()}"


def attach_enabled(config: Optional[Dict[str, Any]] = None) -> bool:
    """Is the attach point switched on for this process?

    On by default so the local IM gateway / controller can attach to any live
    CLI session without extra setup (the socket lives in a ``0700`` directory
    with a ``0600`` token file). Set ``settings.attach_enabled: false`` or
    ``AGENTICA_ATTACH_ENABLED=0`` to opt out.
    """
    override = os.getenv("AGENTICA_ATTACH_ENABLED")
    if override is not None:
        return override.strip().lower() not in ("0", "false", "no", "off")
    try:
        from agentica.config.profiles import get_setting

        val = get_setting("attach_enabled", True, config=config)
        return True if val is None else bool(val)
    except Exception as exc:  # a broken config must not break session start
        logger.debug(f"attach: could not read settings.attach_enabled: {exc}")
        return True


def socket_path(peer_id: str) -> Path:
    return attach_dir() / f"{peer_id}.sock"


def token_path(peer_id: str) -> Path:
    return attach_dir() / f"{peer_id}.token"


def _ensure_private_dir(path: Path) -> bool:
    """``0700`` directory, or False when it cannot be made private.

    Refusing to serve is the right answer when the directory is not private:
    the socket on the other side of it carries the user's own authority.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o700)
        return True
    except OSError as exc:
        logger.warning(f"attach: cannot prepare {path} ({exc}); not serving")
        return False


def _load_or_create_token(path: Path) -> Optional[str]:
    """The session token: read it, else create it once with mode 0600.

    Same rule as the notify token — never overwrite an existing one — because a
    client that already read this session's token would otherwise be locked out
    mid-session.
    """
    try:
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    token = secrets.token_hex(32)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
            existing = path.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return existing or None
    except OSError as exc:
        logger.warning(f"attach: cannot write the token at {path} ({exc})")
        return None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
    except OSError as exc:
        logger.warning(f"attach: cannot write the token at {path} ({exc})")
        return None
    return token


class AttachServer:
    """Serves JSON-RPC to whoever connects to this session's socket.

    Transport-agnostic on purpose: the host passes in what it knows
    (``inject`` / ``is_running`` / ``snapshot``), so the protocol can be tested
    against a real socket without a TUI, and the CLI keeps ownership of what
    "hand this text to the agent" means.
    """

    def __init__(
        self,
        peer_id: str,
        *,
        # Called as ``inject(text, automated=..., ticket_id=...)``. The host owns
        # what that means (the CLI routes it through ``hand_to_agent``); the
        # server only carries the provenance the client supplied.
        inject: Callable[..., str],
        is_running: Callable[[], bool] = lambda: False,
        snapshot: Optional[Callable[[], Dict[str, Any]]] = None,
        session_id: Optional[Callable[[], Optional[str]]] = None,
        cancel: Optional[Callable[[], None]] = None,
        answer: Optional[Callable[[], Optional[str]]] = None,
        answer_interaction: Optional[Callable[[str, Optional[str]], bool]] = None,
        grace: float = 600.0,
        settle: float = 1.0,
    ):
        self._peer_id = peer_id
        self._inject = inject
        self._is_running = is_running
        self._snapshot = snapshot
        self._session_id = session_id
        self._cancel = cancel
        self._answer = answer
        self._answer_interaction = answer_interaction
        # How long a prompt may wait for its turn. Generous because a turn
        # legitimately takes minutes and the alternative is claiming an answer
        # that is still being produced. Injectable so tests do not sit for it.
        self._grace = grace
        # How long a *steered* prompt may watch for a re-queued turn after the
        # run that accepted it ends. ``steer()`` can park text accepted during
        # the final inference; ``promote_late_steer`` then starts a fresh turn.
        # Queued prompts do not use this window — their turn is already the
        # next one, and sitting it out would tax every idle inject by a second
        # and swallow a goal lap / typed line as ``agenticaAnswer``. 0 disables
        # it. See ``_wait_for_turn``.
        self._settle = settle
        # Set by ``session/cancel`` so the prompt it interrupted reports
        # ``cancelled`` rather than looking like a normal completion.
        self._cancelled = threading.Event()
        # One blocking prompt at a time. Two prompts in flight would both read the
        # same ``is_running`` and each would take the other's turn end as its own,
        # so a second client waits here instead of being told about a completion
        # that belongs to someone else's message.
        self._prompt_lock = threading.Lock()
        self._token: Optional[str] = None
        self._sock: Optional[socket.socket] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._clients: List[socket.socket] = []

    # ------------------------------------------------------------------ lifecycle

    @property
    def path(self) -> Path:
        return socket_path(self._peer_id)

    @property
    def token_file(self) -> Path:
        return token_path(self._peer_id)

    @property
    def listening(self) -> bool:
        return self._sock is not None

    def start(self) -> bool:
        """Bind and serve in the background. False means "not serving".

        Every failure here is non-fatal for the session: the terminal works
        exactly as before, there is just no attach point.
        """
        if not (self._peer_id or "").strip():
            logger.debug("attach: no peer id; not serving")
            return False
        if not _ensure_private_dir(attach_dir()):
            return False
        self._token = _load_or_create_token(self.token_file)
        if not self._token:
            return False

        path = self.path
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.debug(f"attach: could not clear a stale socket at {path}: {exc}")
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(path))
            # The socket itself carries the user's authority, so restrict it even
            # though its directory is already 0700 — defence in depth, and it
            # survives someone loosening the directory later.
            os.chmod(path, 0o600)
            sock.listen(8)
            sock.settimeout(0.5)
        except OSError as exc:
            logger.warning(f"attach: cannot listen at {path} ({exc})")
            return False

        self._sock = sock
        self._thread = threading.Thread(
            target=self._accept_loop, name="agentica-attach", daemon=True
        )
        self._thread.start()
        logger.info(f"attach: listening at {path}")
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            # Wake the accept loop. Closing a listening socket from another
            # thread does not necessarily interrupt a blocked accept(), so the
            # 0.5s accept timeout would become this call's latency — paid on
            # every CLI exit and by every test that starts a server. A throwaway
            # connection returns accept() at once; the loop sees _stop and exits.
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as waker:
                    waker.settimeout(0.2)
                    waker.connect(str(self.path))
            except OSError:
                pass
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.close()
            except OSError:
                pass
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        # Join the accept loop so "stop" means the socket is no longer serving.
        # A prompt blocked in a long wait is released by ``_stop`` above (its poll
        # checks it every 50ms), so this does not wait for a turn to finish. The
        # join is bounded: a wedged thread must not hang session teardown.
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        try:
            self.path.unlink()
        except OSError:
            pass
        # The token goes with the socket: leaving it behind would let a later
        # reader authenticate against a session that no longer exists.
        try:
            self.token_file.unlink()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                return
            try:
                client, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            if self._stop.is_set():
                # The connection that woke us is a shutdown waker, not a client.
                try:
                    client.close()
                except OSError:
                    pass
                return
            with self._lock:
                self._clients.append(client)
            threading.Thread(
                target=self._serve_client,
                args=(client,),
                name="agentica-attach-client",
                daemon=True,
            ).start()

    # -------------------------------------------------------------------- serving

    def _serve_client(self, client: socket.socket) -> None:
        authenticated = False
        buf = b""
        try:
            client.settimeout(None)
            while not self._stop.is_set():
                try:
                    chunk = client.recv(65536)
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                if len(buf) > MAX_LINE_BYTES:
                    self._send(client, self._error(None, ERR_INVALID_REQUEST, "message too large"))
                    return
                while b"\n" in buf:
                    line, _, buf = buf.partition(b"\n")
                    if not line.strip():
                        continue
                    response, authenticated = self._handle_line(
                        line, authenticated,
                        on_steered=lambda: self._send(client, {"jsonrpc": "2.0", "method": "agentica/steered"}),
                    )
                    if response is not None:
                        self._send(client, response)
        except Exception as exc:  # a client must never take the session down
            logger.debug(f"attach: client ended: {exc}")
        finally:
            with self._lock:
                if client in self._clients:
                    self._clients.remove(client)
            try:
                client.close()
            except OSError:
                pass

    def _send(self, client: socket.socket, payload: Dict[str, Any]) -> None:
        try:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
            client.sendall(data)
        except OSError:
            pass

    def _handle_line(self, line: bytes, authenticated: bool, *, on_steered: Optional[Callable[[], None]] = None):
        """Parse one request, dispatch it. Returns ``(response_or_None, authed)``."""
        try:
            request = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._error(None, ERR_PARSE, "not a JSON document"), authenticated
        if not isinstance(request, dict):
            return self._error(None, ERR_INVALID_REQUEST, "not a JSON-RPC object"), authenticated

        request_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}
        if not isinstance(method, str):
            return self._error(request_id, ERR_INVALID_REQUEST, "method is required"), authenticated
        if method not in METHODS:
            return (
                self._error(request_id, ERR_METHOD_NOT_FOUND, f"method not found: {method}"),
                authenticated,
            )

        if not authenticated:
            # Everything is gated, including ``initialize``: a client that has
            # not proven it holds the token gets no information about this
            # session at all.
            supplied = str(params.get("authToken") or "")
            if not self._token or not hmac.compare_digest(supplied, self._token):
                logger.debug(f"attach: refused {method} without a valid token")
                return (
                    self._error(
                        request_id,
                        ERR_REFUSED,
                        "authentication required: pass this session's token as "
                        "params.authToken (see the session's <peer_id>.token file)",
                    ),
                    False,
                )
            authenticated = True

        try:
            result = self._dispatch(method, params, on_steered=on_steered)
        except AttachError as exc:
            return self._error(request_id, exc.code, str(exc)), authenticated
        except Exception as exc:
            logger.debug(f"attach: {method} failed: {exc}")
            return self._error(request_id, ERR_INTERNAL, str(exc)), authenticated
        return self._success(request_id, result), authenticated

    def _dispatch(self, method: str, params: Dict[str, Any], *,
                  on_steered: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        if method == "ping":
            return {"status": "ok"}
        if method == "initialize":
            # No ``authMethods`` key on purpose. The official ACP negotiation is
            # "here are the methods, then call auth/login"; this transport instead
            # demands ``params.authToken`` on the first message, so advertising an
            # empty authMethods list would tell a spec-aware client "no auth
            # needed" about a channel that refuses without one.
            return {
                "protocolVersion": PROTOCOL_VERSION,
                # ``loadSession`` is deliberately false. In ACP it means "this
                # agent can load an existing session's content into the client",
                # and ``session/load`` here does not do that — it binds to the
                # live session behind this socket and answers with cwd/busy.
                # Claiming it would be declaring a capability this transport does
                # not implement. The meaning it actually has is named for itself.
                "agentCapabilities": {
                    "loadSession": False,
                    "promptCapabilities": {},
                    "agenticaAttach": True,
                },
                "agentInfo": {"name": "agentica", "version": PROTOCOL_VERSION},
                "agenticaAuth": "token",
            }
        if method == "session/load":
            return self._load(params)
        if method == "session/prompt":
            return self._prompt(params, on_steered=on_steered)
        if method == "session/cancel":
            self._cancel_current(params)
            return {}
        if method == "session/answer":
            return self._answer_pending_interaction(params)
        raise AttachError(ERR_METHOD_NOT_FOUND, f"method not found: {method}")

    def _answer_pending_interaction(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Deliver a user answer to a parked question or approval card."""
        raw_answer = params.get("answer")
        if not isinstance(raw_answer, str) or not raw_answer.strip():
            raise AttachError(ERR_INVALID_PARAMS, "answer must be a non-empty string")
        request_id = params.get("requestId")
        req_id_str = str(request_id).strip() if request_id else None
        if self._answer_interaction is None:
            return {"accepted": False}
        accepted = bool(self._answer_interaction(raw_answer.strip(), req_id_str))
        return {"accepted": accepted}

    def _load(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Attach to this session. A mismatched id means you are on the wrong socket."""
        current = self._current_session_id()
        wanted = params.get("sessionId")
        if wanted and current and str(wanted) != str(current):
            raise AttachError(
                ERR_REFUSED,
                f"this socket serves session {current}, not {wanted}; "
                f"connect to the socket of the session you mean",
            )
        info: Dict[str, Any] = {"sessionId": current or self._peer_id}
        if self._snapshot is not None:
            try:
                info.update(self._snapshot() or {})
            except Exception as exc:
                logger.debug(f"attach: snapshot failed: {exc}")
        return info

    def _current_session_id(self) -> Optional[str]:
        """The session this socket serves, read now.

        Called per request rather than captured at construction: ``/resume`` and
        ``/fork`` swap the session underneath a running CLI, and a value frozen at
        startup would reject the id the client just read from the presence record.
        """
        if callable(self._session_id):
            try:
                return self._session_id()
            except Exception as exc:
                logger.debug(f"attach: session id lookup failed: {exc}")
                return None
        return self._session_id or None

    def _prompt(self, params: Dict[str, Any], *,
                on_steered: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        """Inject the text and answer when the turn carrying it ends.

        The text reaches the agent by the same route a typed line takes
        (``hand_to_agent``): steered into a running turn at the next tool-batch
        boundary, or queued as the next turn when idle.

        ``params["automated"]`` marks text nobody at this terminal typed (a
        scheduled job, a background job's report). It is provenance, not
        permission — the receiver still decides what to do with it — and the
        default is the user, because the IM bridge and the desktop relay a line
        a person actually wrote.
        """
        text = _prompt_text(params.get("prompt"))
        current = self._current_session_id()
        wanted = params.get("sessionId")
        if wanted and current and str(wanted) != str(current):
            raise AttachError(
                ERR_REFUSED,
                f"this socket serves session {current}, not {wanted}",
            )
        automated = bool(params.get("automated"))
        raw_ticket = params.get("ticketId")
        ticket_id = raw_ticket.strip() if isinstance(raw_ticket, str) and raw_ticket.strip() else None

        with self._prompt_lock:
            # A cancel from an earlier prompt must not label this one. Cleared
            # under the lock so it cannot be cleared by a concurrent cancel.
            self._cancelled.clear()
            # ``inject`` reports where the text went, which decides what to wait
            # for. Reading ``is_running`` before injecting cannot: ``hand_to_agent``
            # queues when a run is ending inside its check-then-act window, so a
            # message that looks "steered" may in fact be waiting for the next turn.
            disposition = self._inject(text, automated=automated, ticket_id=ticket_id)
            # Older clients expect exactly one frame, the final response.
            if disposition == "steered" and params.get("notifySteered") and on_steered:
                on_steered()
            if disposition not in ("steered", "queued"):
                # An injector that reports nothing usable: do not claim to know
                # when the work ends. ``end_turn`` would be that claim, so this
                # is the same "accepted, end unknown" answer as a timeout.
                return {"stopReason": "agentica_pending", "agenticaPending": True}
            completed = self._wait_for_turn(disposition)
            answer = None
            if self._answer is not None:
                try:
                    answer = self._answer()
                except Exception:
                    answer = None
            if completed == "cancelled":
                return {"stopReason": "cancelled"}
            if completed == "timeout":
                # The text was accepted but this session did not report the end
                # within the grace window — say so rather than claiming an answer
                # we never saw.
                #
                # ``end_turn`` is what ACP uses for "finished normally", so a
                # client reading only ``stopReason`` would take a timeout for a
                # finished turn. The field itself has to carry the difference;
                # ``agenticaPending`` alone would make a convention more
                # authoritative than the protocol field it sits next to. It is
                # kept as well because consumers in the field already read it.
                return {"stopReason": "agentica_pending", "agenticaPending": True}
            result: Dict[str, Any] = {"stopReason": "end_turn"}
            if answer:
                result["agenticaAnswer"] = answer
            return result

    def _wait_for_turn(self, disposition: str, grace: Optional[float] = None) -> str:
        """Wait for the turn that **carries this text** to finish.

        The question is never "is it busy right now" — that is what the previous
        version got wrong. A run in flight at this moment may be one that will
        never see this text, so which run counts has to be reasoned from where the
        text actually went:

        * ``"steered"`` — a run in flight accepted it, so *that* run is its turn.
          ``steer()`` returning True is not proof it was read before the final
          inference, though: text accepted after the last drain is parked on the
          agent and re-queued as a fresh turn by ``promote_late_steer``
          (``Agent.steer`` documents this). The settle window below covers that
          case only — not queued, not "anything that starts in the next second".
        * ``"queued"`` — nothing took it, so its turn has not started. Waiting for
          the run that happens to be finishing would report a completion that
          never included this message — and would hand back the *previous* turn's
          answer. Three phases instead: let the run in flight end, wait for a run
          to begin, wait for that one to end. No settle after that: the turn
          that just ended *is* the one that carried the text.
        """
        deadline = time.monotonic() + (self._grace if grace is None else grace)
        # A cancel names a specific turn, so it is checked before anything else:
        # the session stopping and an external cancel both end the turn early,
        # and both mean "not a normal completion".
        if self._stop.is_set() or self._cancelled.is_set():
            return "cancelled"

        if disposition == "queued":
            # 1. The run in flight (whose end is now) did not carry this text.
            if self._is_running() and not self._await(lambda: not self._is_running(), deadline):
                return self._gave_up()
            if self._stop.is_set() or self._cancelled.is_set():
                return "cancelled"
            # 2. The turn that does carry it has to start first.
            if not self._await(self._is_running, deadline):
                # Never started: the session is quitting, or the line was consumed
                # by something that does not begin a fresh run.
                return self._gave_up()

        # 3. Wait out the run that carries it.
        if not self._await(lambda: not self._is_running(), deadline):
            return self._gave_up()

        # Settle only for steered: a line accepted during the final inference is
        # parked and re-queued, so the next run may be the one that actually
        # carries the text. Queued already waited for *its* turn; applying the
        # window there taxes every idle prompt by a second and, with a goal
        # loop or a typed line, hands back someone else's answer.
        if disposition == "steered" and self._settle > 0:
            if self._await(
                self._is_running,
                min(deadline, time.monotonic() + self._settle),
                quiet=True,
            ):
                if not self._await(lambda: not self._is_running(), deadline):
                    return self._gave_up()

        if self._stop.is_set():
            return "cancelled"
        if self._cancelled.is_set():
            return "cancelled"
        # Give the response a beat to be recorded before the caller reads it.
        time.sleep(0.2)
        return "completed"

    def _gave_up(self) -> str:
        """Why a wait ended without the turn finishing.

        A cancel is not a timeout: it names this turn, so a caller told
        ``stopReason: cancelled`` can tell "interrupted" from "the session went
        quiet". Reporting a plain timeout here would lose that distinction at
        exactly the moment the docs promise it.
        """
        if self._cancelled.is_set() or self._stop.is_set():
            return "cancelled"
        return "timeout"

    def _await(self, predicate: Callable[[], bool], deadline: float,
               *, quiet: bool = False) -> bool:
        """Poll ``predicate`` until it holds or time runs out.

        ``quiet`` is for the settle window, where not becoming true is the normal
        outcome rather than a timeout.
        """
        while time.monotonic() < deadline:
            if self._stop.is_set():
                return False
            # A cancel ends the turn it names, so a wait for that turn is over the
            # moment it arrives — no point burning the rest of the grace window.
            # Only when not already satisfied: a cancel and the run ending together
            # is a completion that was interrupted, still worth reporting as one.
            if self._cancelled.is_set() and not predicate():
                return False
            if predicate():
                return True
            time.sleep(0.05)
        return bool(predicate()) if not quiet else False

    def _cancel_current(self, params: Dict[str, Any]) -> None:
        """Interrupt the running turn, and make the waiting prompt say so.

        The flag is the part that matters to a client: without it the prompt for
        the cancelled turn would come back ``end_turn`` and a caller could not
        tell "interrupted" from "finished on its own", which is what the docs
        promise it can. Set before the cancel so the wait cannot miss it.
        """
        self._cancelled.set()
        if self._cancel is not None:
            self._cancel()

    @staticmethod
    def _success(request_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }


class AttachError(Exception):
    """A refusal with a JSON-RPC code, so the client gets a real reason."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _prompt_text(prompt: Any) -> str:
    """The user's text out of an ACP prompt.

    ACP sends a list of content blocks; this channel accepts text only. **Any
    block this channel cannot deliver is refused, not skipped** — dropping an
    image out of ``[text, image]`` would hand the agent "describe this image"
    with no image, i.e. a different question than the user asked, and nothing
    downstream could tell.

    Raises ``AttachError`` (``-32602``) with the offending block types, so the
    client learns what was not delivered instead of inferring it from an answer
    that looks merely unhelpful.
    """
    if isinstance(prompt, str):
        text = prompt.strip()
        if not text:
            raise AttachError(ERR_INVALID_PARAMS, "prompt is empty")
        return text
    if not isinstance(prompt, list):
        raise AttachError(
            ERR_INVALID_PARAMS,
            f"prompt must be a string or a list of content blocks, got "
            f"{type(prompt).__name__}",
        )

    parts: List[str] = []
    refused: List[str] = []
    for block in prompt:
        if not isinstance(block, dict):
            refused.append(type(block).__name__)
            continue
        block_type = block.get("type")
        if block_type == "text":
            parts.append(str(block.get("text") or ""))
        else:
            refused.append(str(block_type or "untyped"))

    if refused:
        unique = sorted(set(refused))
        raise AttachError(
            ERR_INVALID_PARAMS,
            f"this channel delivers text only; refused prompt containing "
            f"{', '.join(unique)} block(s). The text was NOT delivered — "
            f"resend it as text, or tell the user this surface cannot send that.",
        )

    text = "\n".join(part for part in parts if part).strip()
    if not text:
        raise AttachError(ERR_INVALID_PARAMS, "prompt is empty")
    return text


# ==================== Client ====================
#
# The server above answers `session/prompt`; this is the matching caller. It
# lives in the core package, not in the gateway, because the callers are not all
# gateway code: the cron daemon hands a scheduled prompt to the terminal that
# has the conversation open, and the gateway hands a finished background job's
# report there. Both need the same three steps (find the socket, authenticate,
# wait for the answer) and a second copy of them would drift from the protocol
# the server actually speaks.

class AttachPromptTimeout(Exception):
    """The prompt request was written, but no answer came back in time.

    The server injects the text *before* waiting for the turn it became, so by
    the time this is raised the terminal has already accepted the work. It is a
    different fact from "the socket could not take the prompt", and callers must
    act on the difference: falling back to running the prompt themselves would
    execute it twice, in the same conversation.
    """


class AttachClient:
    """Minimal synchronous JSON-RPC client for a CLI session's AttachServer socket."""

    def __init__(self, sock_path: str, token: str, timeout: float = 10.0) -> None:
        self.sock_path = sock_path
        self.token = token
        self.timeout = timeout

    def call(self, method: str, params: Optional[Dict[str, Any]] = None, *,
             on_steered: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.sock_path)
            buf = b""
            init_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"authToken": self.token, "clientCapabilities": {}},
            }
            sock.sendall(json.dumps(init_req).encode("utf-8") + b"\n")
            init_resp, buf = self._read_line(sock, buf)
            if "error" in init_resp:
                raise RuntimeError(init_resp["error"].get("message", "attach auth failed"))
            if method == "initialize":
                return init_resp.get("result") or {}

            if on_steered:
                params = {**(params or {}), "notifySteered": True}
            req = {"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}}
            # Split send from receive: everything after the request is on the
            # wire means the server owns the work. A timeout waiting for the
            # reply is "still running", not "it never took it" — the server
            # injects before it waits and holds ``_prompt_lock`` for the turn.
            sock.sendall(json.dumps(req).encode("utf-8") + b"\n")
            try:
                resp, buf = self._read_line(sock, buf)
                if resp.get("method") == "agentica/steered":
                    if on_steered:
                        on_steered()
                    resp, _ = self._read_line(sock, buf)
            except (TimeoutError, socket.timeout) as exc:
                raise AttachPromptTimeout(str(exc)) from exc
            if "error" in resp:
                raise RuntimeError(resp["error"].get("message", f"attach {method} failed"))
            return resp.get("result") or {}

    @staticmethod
    def _read_line(sock: socket.socket, buf: bytes) -> Tuple[Dict[str, Any], bytes]:
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                raise RuntimeError("attach socket closed unexpectedly")
            buf += chunk
        line, _, rest = buf.partition(b"\n")
        return json.loads(line.decode("utf-8")), rest


def read_attach_token(attach_socket: Optional[str], peer_id: str) -> Optional[str]:
    """The auth token for ``attach_socket``, or ``None`` when it is not readable.

    Two locations are tried on purpose: the socket's sibling ``.token`` is what a
    server writes next to itself, while ``token_path(peer_id)`` is the stable
    per-peer file — a server that has not finished writing the sibling yet is
    still reachable through the second.
    """
    if not attach_socket:
        return None
    sock_file = Path(attach_socket)
    tok_file = sock_file.with_suffix(".token")
    if not tok_file.is_file():
        tok_file = token_path(peer_id)
    try:
        return tok_file.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def prompt_live_session(
    peer: Any,
    text: str,
    *,
    timeout: float = 620.0,
    session_id: Optional[str] = None,
    automated: bool = False,
    ticket_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Run ``text`` as a turn in the terminal that holds this session.

    Returns the ACP result (``stopReason`` plus ``agenticaAnswer`` when the turn
    finished), or ``None`` when the terminal *never took it* — no socket, no
    token, or the connection/auth failed. ``None`` is the caller's signal to run
    the turn itself.

    A timeout **after** the prompt was written is not ``None``: it comes back as
    ``{"stopReason": "agentica_pending"}``, because the server injects the text
    before waiting for its turn. Callers that treat it as a soft failure would
    run the same prompt a second time, in the same conversation; the distinction
    is the whole reason this function does not simply catch every error.

    ``automated`` marks text nobody at that terminal typed (a scheduled job, a
    finished background job's report). The receiver keeps its normal authority
    rules; the flag only stops the turn from being recorded and rendered as the
    user's own words. ``ticket_id`` rides along so records started by that turn
    name the dispatch that caused it.

    ``timeout`` defaults to just over the server's 600s grace window: a shorter
    client timeout turns "still running" into "pending", which is honest but
    loses the answer the terminal would have produced.
    """
    sock_path = getattr(peer, "attach_socket", None)
    peer_id = getattr(peer, "peer_id", "") or ""
    token = read_attach_token(sock_path, peer_id)
    if not sock_path or not token:
        return None
    params: Dict[str, Any] = {"prompt": text}
    target_session = session_id or getattr(peer, "session_id", None)
    if target_session:
        params["sessionId"] = target_session
    if automated:
        params["automated"] = True
    if ticket_id:
        params["ticketId"] = str(ticket_id)
    try:
        return AttachClient(sock_path, token, timeout=timeout).call("session/prompt", params)
    except AttachPromptTimeout as exc:
        logger.debug(f"attach prompt to {sock_path} is still running: {exc}")
        return {"stopReason": "agentica_pending", "agenticaPending": True}
    except (OSError, RuntimeError, ValueError) as exc:
        logger.debug(f"attach prompt to {sock_path} failed: {exc}")
        return None


__all__ = [
    "AttachClient",
    "AttachError",
    "AttachPromptTimeout",
    "AttachServer",
    "prompt_live_session",
    "read_attach_token",
]

