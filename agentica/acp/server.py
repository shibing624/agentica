# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ACP Server Implementation

Main ACP server that handles JSON-RPC communication with IDE clients.
Based on Agent Client Protocol (ACP) specification.

Usage:
    from agentica.acp import ACPServer
    
    server = ACPServer()
    server.run()
"""


import asyncio
import inspect
import itertools
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Set

from agentica.acp.protocol import ACPProtocolHandler
from agentica.acp.handlers import ACPHandlers
from agentica.acp.types import ACPError, ACPErrorCode, ACPMethod
from agentica.utils.log import logger, route_console_logging_to_stderr

if TYPE_CHECKING:
    from agentica.agent import Agent
    from agentica.model.base import Model


class ACPServer:
    """
    Agent Client Protocol (ACP) Server
    
    Implements the ACP specification for IDE integration.
    Communicates via JSON-RPC over stdio.
    
    Example IDE configuration:
    {
      "agent_servers": {
        "Agentica": {
          "command": "agentica",
          "args": ["acp"],
          "env": {}
        }
      }
    }
    """
    
    def __init__(self, agent: Optional["Agent"] = None, model: Optional["Model"] = None,
                 session_dir: Optional[str] = None):
        """
        Initialize ACP Server.

        Args:
            agent: Optional pre-configured Agent instance
            model: Optional Model to use for the agent
            session_dir: Where session metadata and transcripts live. Defaults
                to ~/.agentica/acp/sessions; override for tests or embedding.
        """
        self._protocol = ACPProtocolHandler()
        sessions = session_dir or os.environ.get("AGENTICA_ACP_SESSION_DIR") or str(
            Path.home() / ".agentica" / "acp" / "sessions"
        )
        self._handlers = ACPHandlers(
            agent=agent,
            model=model,
            protocol=self._protocol,
            session_dir=sessions,
            client_requester=self._request_client,
        )
        self._running = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending_client_requests: Dict[Any, asyncio.Future] = {}
        self._client_req_ids = itertools.count(1)
        self._bg_tasks: Set[asyncio.Task] = set()
        
        # Method dispatcher
        self._method_handlers = {
            # Lifecycle
            ACPMethod.INITIALIZE: self._handlers.handle_initialize,
            ACPMethod.AUTHENTICATE: self._handlers.handle_authenticate,
            ACPMethod.SHUTDOWN: self._handlers.handle_shutdown,
            ACPMethod.EXIT: self._handlers.handle_exit,
            ACPMethod.PING: self._handlers.handle_ping,
            
            # Tools
            ACPMethod.TOOLS_LIST: self._handlers.handle_tools_list,
            ACPMethod.TOOLS_CALL: self._handlers.handle_tools_call,
            
            # Agent (legacy)
            ACPMethod.AGENT_EXECUTE: self._handlers.handle_agent_execute,
            ACPMethod.AGENT_CANCEL: self._handlers.handle_agent_cancel,
            
            # Session management
            ACPMethod.SESSION_NEW: self._handlers.handle_session_new,
            ACPMethod.SESSION_PROMPT: self._handlers.handle_session_prompt_async,
            ACPMethod.SESSION_LOAD: self._handlers.handle_session_load,
            ACPMethod.SESSION_CANCEL: self._handlers.handle_session_cancel,
            ACPMethod.SESSION_SET_MODE: self._handlers.handle_session_set_mode,
            ACPMethod.SESSION_SET_CONFIG_OPTION: self._handlers.handle_session_set_config_option,
            ACPMethod.SESSION_DELETE: self._handlers.handle_session_delete,
            ACPMethod.SESSION_LIST: self._handlers.handle_session_list,
        }

    async def _request_client(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Send a bidirectional JSON-RPC request to the IDE client and await its reply."""
        loop = self._loop or asyncio.get_running_loop()
        req_id = f"srv-{next(self._client_req_ids)}"
        fut: asyncio.Future = loop.create_future()
        self._pending_client_requests[req_id] = fut
        self._protocol.send_request(req_id, method, params)
        try:
            return await fut
        finally:
            self._pending_client_requests.pop(req_id, None)
    
    def run(self) -> None:
        """
        Run the ACP server.

        Runs an async full-duplex JSON-RPC loop over stdio so long-running
        ``session/prompt`` turns can receive concurrent ``session/cancel``
        notifications and ``session/request_permission`` responses.
        """
        self._running = True
        # stdout is the NDJSON transport. Any other writer — agentica logging,
        # agent printers, third-party print() — would corrupt the frames, so
        # route it to stderr. The protocol handler captured real stdout at
        # construction and keeps writing frames there.
        route_console_logging_to_stderr()
        transport_stdout = sys.stdout
        sys.stdout = sys.stderr
        logger.info("Agentica ACP Server started")

        try:
            asyncio.run(self._run_async())
        except KeyboardInterrupt:
            logger.info("Interrupted, shutting down")
        finally:
            self._running = False
            sys.stdout = transport_stdout
            logger.info("Agentica ACP Server stopped")

    async def _run_async(self) -> None:
        self._loop = asyncio.get_running_loop()
        while self._running:
            frame = await self._loop.run_in_executor(None, self._protocol.read_frame)
            if frame is None:
                logger.info("EOF reached, shutting down")
                break
            if "method" not in frame:
                # Response to an agent->client request (e.g. session/request_permission).
                resp_id = frame.get("id")
                fut = self._pending_client_requests.get(resp_id)
                if fut is not None and not fut.done():
                    if "error" in frame and frame["error"] is not None:
                        fut.set_exception(RuntimeError(str(frame["error"])))
                    else:
                        fut.set_result(frame.get("result") or {})
                continue

            has_id = "id" in frame and frame["id"] is not None
            method = str(frame.get("method") or "")
            params = frame.get("params") if isinstance(frame.get("params"), dict) else {}
            if not has_id:
                if method == ACPMethod.EXIT:
                    self._handlers.handle_exit(params)
                    self._running = False
                    break
                if method == ACPMethod.SESSION_CANCEL:
                    sid = params.get("sessionId")
                    if isinstance(sid, str) and sid:
                        self._handlers.cancel_session(sid)
                continue

            request_id = frame["id"]
            if method in (ACPMethod.SESSION_PROMPT, ACPMethod.AGENT_EXECUTE, ACPMethod.TOOLS_CALL):
                task = asyncio.create_task(self._dispatch_request(request_id, method, params))
                self._bg_tasks.add(task)
                task.add_done_callback(self._bg_tasks.discard)
            else:
                await self._dispatch_request(request_id, method, params)
                if method == ACPMethod.EXIT:
                    self._running = False
                    break

        for task in list(self._bg_tasks):
            task.cancel()
        for fut in list(self._pending_client_requests.values()):
            if not fut.done():
                fut.cancel()

    async def _dispatch_request(self, request_id: Any, method: str, params: Dict[str, Any]) -> None:
        handler = self._method_handlers.get(method)
        if handler is None:
            self._protocol.send_error(
                request_id,
                ACPErrorCode.METHOD_NOT_FOUND,
                f"Method not found: {method}",
            )
            return
        try:
            if inspect.iscoroutinefunction(handler):
                result = await handler(params)
            else:
                result = handler(params)
            self._protocol.send_success(request_id, result)
        except ACPError as e:
            logger.warning(f"ACP error handling {method} ({e.code}): {e.message}")
            self._protocol.send_error(request_id, e.code, e.message, e.data)
        except Exception as e:
            logger.error(f"Error handling method {method}: {e}")
            self._protocol.send_error(
                request_id,
                ACPErrorCode.INTERNAL_ERROR,
                str(e),
            )
    
    def stop(self) -> None:
        """Stop the ACP server"""
        self._running = False


def main():
    """Main entry point for ACP server"""
    # Check if running in ACP mode
    if len(sys.argv) > 1 and sys.argv[1] == "acp":
        if len(sys.argv) > 2 and sys.argv[2] in ("setup", "--setup"):
            from agentica.cli.runtime import get_console
            from agentica.cli.setup import run_onboarding

            run_onboarding(get_console())
            return
        server = ACPServer()
        server.run()
    else:
        print("Usage: agentica acp")
        sys.exit(1)


if __name__ == "__main__":
    main()
