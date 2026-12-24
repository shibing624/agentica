# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ACP Method Handlers

Handles specific ACP methods like initialize, tools/list, tools/call, agent/execute.
"""


import asyncio
import inspect
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Dict, List, Optional, Callable, get_args

from agentica.acp.permissions import PermissionDecision, ToolPermissionPolicy
from agentica.agent.permissions import migrate_permission_mode
from agentica.middleware.permission import PERMISSION_MODES
from agentica.acp.types import (
    ACPError,
    ACPErrorCode,
    ACPTool,
    ACPToolCall,
    ACPToolResult,
    ACPInitializeParams,
    ACPInitializeResult,
    ACPAgentExecuteParams,
    ACPMethod,
)
from agentica.acp.session import SessionManager, ACPSession, SessionStatus
from agentica.run.config import RunConfig
from agentica.run.events import (
    Event,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)
from agentica.run.response import AgentCancelledError, RunEvent

_TYPED_EVENT_CLASSES = get_args(Event)
from agentica.utils.log import logger
from agentica.version import __version__

if TYPE_CHECKING:
    from agentica.agent import Agent
    from agentica.model.base import Model
    from agentica.acp.protocol import ACPProtocolHandler


def _format_prompt_block(block: Any) -> str:
    if not isinstance(block, dict):
        return ""
    btype = block.get("type")
    if btype == "text":
        return str(block.get("text") or "")
    if btype == "resource":
        res = block.get("resource") if isinstance(block.get("resource"), dict) else {}
        uri = str(res.get("uri") or "")
        body = str(res.get("text") or "")
        if body and uri:
            return f"[Resource: {uri}]\n{body}"
        return body or uri
    if btype == "resource_link":
        uri = str(block.get("uri") or "")
        name = str(block.get("name") or uri)
        return f"[Resource link: {name} ({uri})]" if uri else ""
    return ""


def prompt_text(prompt: Any) -> str:
    """Extract text (and embedded resources) from an ACP prompt content block array."""
    if not isinstance(prompt, list):
        raise ValueError("prompt must be a list of ACP content blocks")
    parts = [text for text in (_format_prompt_block(b) for b in prompt) if text]
    text = "\n".join(parts)
    if not text.strip():
        raise ValueError("prompt has no text content")
    return text


def _normalize_acp_mode(raw: Any) -> str:
    """Map ACP / legacy mode names into Agentica's 3-tier permission_mode."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid ACP mode: {raw!r}")
    cleaned = migrate_permission_mode(raw.strip())
    aliases = {
        "default": "auto",
        "edit": "auto",
        "chat": "read-only",
        "plan": "read-only",
        "read_only": "read-only",
        "bypass": "allow-all",
        "full_access": "allow-all",
        "allow_all": "allow-all",
    }
    mapped = aliases.get(str(cleaned), str(cleaned))
    if mapped not in PERMISSION_MODES:
        raise ValueError(f"Unsupported ACP mode: {raw!r}")
    return mapped


def _acp_tool_kind(tool_name: str) -> str:
    mapping = {
        "read_file": "read",
        "write_file": "edit",
        "apply_patch": "edit",
        "glob": "search",
        "grep": "search",
        "execute": "execute",
        "web_search": "fetch",
        "fetch_url": "fetch",
        "task": "think",
        "write_todos": "think",
    }
    return mapping.get(tool_name, "other")


def _tool_locations(tool_name: str, tool_args: Any) -> List[Dict[str, Any]]:
    if not isinstance(tool_args, dict):
        return []
    if tool_name in ("read_file", "write_file") and isinstance(tool_args.get("file_path"), str):
        return [{"path": tool_args["file_path"]}]
    if tool_name == "glob" and isinstance(tool_args.get("path"), str):
        return [{"path": tool_args["path"]}]
    return []


def _profile_options() -> tuple[str, List[Dict[str, str]]]:
    """Build model select choices from ~/.agentica/config.yaml profiles."""
    try:
        from agentica.config.profiles import get_active_profile_name, get_profiles

        profiles = get_profiles()
        active = get_active_profile_name() or ""
        opts: List[Dict[str, str]] = []
        for name, cfg in profiles.items():
            if not isinstance(cfg, dict):
                continue
            model_name = str(cfg.get("model_name") or "").strip()
            provider = str(cfg.get("model_provider") or "").strip()
            label = f"{name} ({provider}/{model_name})" if model_name and provider else (model_name or name)
            opts.append({"value": name, "name": label})
        if active and any(o["value"] == active for o in opts):
            return active, opts
        if opts:
            return opts[0]["value"], opts
    except Exception as exc:
        logger.debug(f"Could not inspect profiles for ACP configOptions: {exc}")
    return "default", [{"value": "default", "name": "Default"}]


class ACPHandlers:
    """Handlers for ACP methods"""
    
    def __init__(self, agent: Optional["Agent"] = None, model: Optional["Model"] = None,
                 protocol: Optional[Any] = None,
                 permission_policy: Optional[Any] = None,
                 permission_callback: Optional[Callable] = None,
                 session_dir: Optional[str] = None,
                 client_requester: Optional[Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]]] = None):
        self._agent = agent
        if isinstance(model, str):
            from agentica.llm import create_model

            self._model = create_model(model)
        else:
            self._model = model
        self._protocol = protocol
        self._client_requester = client_requester
        self._initialized = False
        self._tools: List[ACPTool] = []
        self._session_dir = session_dir
        self._session_manager = SessionManager(storage_dir=session_dir)
        self._agents: Dict[str, "Agent"] = {}
        self._session_grants: Dict[str, Any] = {}
        self._session_locks: Dict[str, asyncio.Lock] = {}
        # IDE tool-permission gate. Default AUTO = allow all (backward compatible).
        # ``permission_callback`` is an optional async/sync callable invoked for
        # ASK decisions: callback(tool_call) -> bool (True = grant). When a tool
        # needs approval but no callback is set, the call is denied (fail-safe).
        self._permission_policy = permission_policy or ToolPermissionPolicy()
        self._permission_callback = permission_callback

        # Lazy-initialized tool instances (avoid repeated instantiation)
        self._file_tool = None
        self._execute_tool_instance = None
        self._web_search_tool = None
        
        # Initialize default tools
        self._setup_tools()
    
    def _get_file_tool(self):
        """Get or create file tool instance (singleton pattern)"""
        if self._file_tool is None:
            from agentica.toolsets import FileToolset
            self._file_tool = FileToolset()
        return self._file_tool
    
    def _get_execute_tool(self):
        """Get or create execute tool instance"""
        if self._execute_tool_instance is None:
            from agentica.toolsets import ShellToolset
            self._execute_tool_instance = ShellToolset()
        return self._execute_tool_instance
    
    def _get_web_search_tool(self):
        """Get or create web search tool instance"""
        if self._web_search_tool is None:
            from agentica.tools.builtin import BuiltinWebSearchTool
            self._web_search_tool = BuiltinWebSearchTool()
        return self._web_search_tool
    
    def _make_approve(self, session: ACPSession):
        """Bridge Agentica's 3-tier approval gate to ACP's ``session/request_permission``."""
        from agentica.agent.approvals import (
            FILE_TOOLS,
            SessionGrants,
            _is_sensitive_path,
            _record_grant,
            apply_path_grant_on_agent,
            call_paths,
            classify,
            describe_approval,
            persist_grants_to_project,
            sync_grants_from_project,
        )

        grants = self._session_grants.setdefault(session.id, SessionGrants())
        work_dir = str(Path(session.cwd or ".").expanduser().resolve())

        async def approve(fc):
            sync_grants_from_project(grants, work_dir=work_dir, user_id=None)
            agent = self._agents.get(session.id) or self._agent
            if agent is not None:
                for granted_path in list(grants.path_prefixes):
                    apply_path_grant_on_agent(agent, granted_path, prefix=True)
            mode = _normalize_acp_mode(session.mode)
            route = classify(mode, fc, grants, work_dir=work_dir)
            if route == "allow":
                return "allow"
            if route == "deny":
                return "deny"
            if self._client_requester is None:
                return "deny"

            title, detail = describe_approval(fc, work_dir=work_dir)
            call_id = fc.call_id or str(uuid.uuid4())
            tool_name = fc.function.name
            params = {
                "sessionId": session.id,
                "toolCall": {
                    "toolCallId": call_id,
                    "title": detail or title or tool_name,
                    "kind": _acp_tool_kind(tool_name),
                    "status": "pending",
                    "rawInput": fc.arguments or {},
                    "locations": _tool_locations(tool_name, fc.arguments),
                },
                "options": [
                    {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                    {"optionId": "allow_always", "name": "Always allow similar", "kind": "allow_always"},
                    {"optionId": "reject_once", "name": "Deny", "kind": "reject_once"},
                ],
            }
            try:
                resp = await self._client_requester(ACPMethod.SESSION_REQUEST_PERMISSION.value, params)
            except Exception as exc:
                logger.warning(f"ACP permission request failed: {exc}")
                return "deny"
            outcome = resp.get("outcome") if isinstance(resp, dict) else None
            if not isinstance(outcome, dict) or outcome.get("outcome") != "selected":
                return "deny"
            option_id = outcome.get("optionId")
            if option_id == "allow_always":
                _record_grant(fc, grants, work_dir=work_dir, prefix=True)
                persist_grants_to_project(grants, work_dir=work_dir, user_id=None)
                if agent is not None and fc.function.name in FILE_TOOLS:
                    for path in call_paths(fc, work_dir=work_dir):
                        apply_path_grant_on_agent(agent, path, prefix=not _is_sensitive_path(path))
                return "allow_prefix"
            if option_id == "allow_once":
                _record_grant(fc, grants, work_dir=work_dir, prefix=False)
                if agent is not None and fc.function.name in FILE_TOOLS:
                    for path in call_paths(fc, work_dir=work_dir):
                        apply_path_grant_on_agent(agent, path, prefix=False)
                return "allow"
            return "deny"

        return approve

    def _new_agent(self, session_id: Optional[str] = None, *, session: Optional[ACPSession] = None):
        """Build a DeepAgent wired to the ACP session's cwd, mode, profile, and transcript."""
        from agentica.presets import deep_agent

        transcript_dir = str(Path(self._session_dir) / "transcripts") if self._session_dir else None
        work_dir = str(Path((session.cwd if session is not None else ".") or ".").expanduser().resolve())
        perm_mode = _normalize_acp_mode(session.mode if session is not None else "auto")
        profile_name = (session.context.get("profile") if session is not None else None) or None
        kwargs: Dict[str, Any] = {
            "name": "Agentica-ACP",
            "description": "Agentica ACP Agent",
            "work_dir": work_dir,
            "permission_mode": perm_mode,
            "session_id": session_id,
            "session_base_dir": transcript_dir if session_id else None,
            "include_ask_user_question": False,
        }
        if self._model is not None:
            kwargs["model"] = self._model
        elif profile_name:
            kwargs["session_profile"] = str(profile_name)
        if session is not None:
            kwargs["approve"] = self._make_approve(session)
        return deep_agent(**kwargs)

    def _get_or_create_agent(self):
        """Shared Agent for the legacy agent/execute path."""
        if self._agent is None:
            self._agent = self._new_agent()
        return self._agent

    def _agent_for(self, session: ACPSession):
        """One Agent per ACP session so session/load resumes its transcript."""
        if self._agent is not None:
            return self._agent
        if session.id not in self._agents:
            self._agents[session.id] = self._new_agent(session_id=session.id, session=session)
        return self._agents[session.id]

    async def _ensure_agent_async(self, session: ACPSession):
        """Construct DeepAgent off the event loop so MCP discovery cannot stall cancel/approval."""
        if self._agent is not None:
            return self._agent
        cached = self._agents.get(session.id)
        if cached is not None:
            return cached
        built = await asyncio.to_thread(self._new_agent, session.id, session=session)
        self._agents[session.id] = built
        return built

    def _modes_state(self, session: ACPSession) -> Dict[str, Any]:
        current = _normalize_acp_mode(session.mode)
        return {
            "currentModeId": current,
            "availableModes": [
                {
                    "id": "auto",
                    "name": "Auto",
                    "description": "Workspace edits run; external writes and risky commands ask.",
                },
                {
                    "id": "read-only",
                    "name": "Read-only",
                    "description": "Allow read-only inspection; ask before editing or running mutating commands.",
                },
                {
                    "id": "allow-all",
                    "name": "Full access",
                    "description": "Run all tools without prompting.",
                },
            ],
        }

    def _config_options(self, session: ACPSession) -> List[Dict[str, Any]]:
        current_mode = _normalize_acp_mode(session.mode)
        default_profile, profile_choices = _profile_options()
        selected_profile = str(session.context.get("profile") or default_profile)
        if not any(c["value"] == selected_profile for c in profile_choices):
            profile_choices = [{"value": selected_profile, "name": selected_profile}, *profile_choices]
        return [
            {
                "id": "model",
                "name": "Model / Profile",
                "category": "model",
                "type": "select",
                "currentValue": selected_profile,
                "options": profile_choices,
            },
            {
                "id": "mode",
                "name": "Permission mode",
                "category": "mode",
                "type": "select",
                "currentValue": current_mode,
                "options": [
                    {"value": "auto", "name": "Auto"},
                    {"value": "read-only", "name": "Read-only"},
                    {"value": "allow-all", "name": "Full access"},
                ],
            },
        ]
    
    def _setup_tools(self) -> None:
        """Setup available tools for ACP"""
        # File tools
        self._tools.extend([
            ACPTool(
                name="read_file",
                description="Read file content from the filesystem",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Path to the file"},
                        "offset": {"type": "integer", "description": "Starting line number"},
                        "limit": {"type": "integer", "description": "Maximum lines to read"},
                    },
                    "required": ["file_path"],
                },
            ),
            ACPTool(
                name="write_file",
                description="Write content to a file",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Path to the file"},
                        "content": {"type": "string", "description": "Content to write"},
                    },
                    "required": ["file_path", "content"],
                },
            ),
            ACPTool(
                name="apply_patch",
                description="Apply one context patch across multiple files",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "patch": {"type": "string", "description": "Complete patch envelope"},
                    },
                    "required": ["patch"],
                },
            ),
            ACPTool(
                name="glob",
                description="Find files matching a pattern",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Glob pattern"},
                        "path": {"type": "string", "description": "Base directory"},
                    },
                    "required": ["pattern"],
                },
            ),
            ACPTool(
                name="grep",
                description="Search for text in files",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Search pattern"},
                        "path": {"type": "string", "description": "Directory to search"},
                    },
                    "required": ["pattern"],
                },
            ),
            ACPTool(
                name="execute",
                description="Execute a shell command",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command to execute"},
                    },
                    "required": ["command"],
                },
            ),
            ACPTool(
                name="web_search",
                description="Search the web",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "queries": {"type": "string", "description": "Search query"},
                        "max_results": {"type": "integer", "description": "Maximum results"},
                    },
                    "required": ["queries"],
                },
            ),
        ])
    
    def handle_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Negotiate protocol version 1 and advertise supported capabilities."""
        init_params = ACPInitializeParams.from_dict(params)
        logger.info(f"ACP initialize from client: {init_params.clientInfo}")
        self._initialized = True
        return ACPInitializeResult().to_dict()

    def _has_configured_credentials(self) -> bool:
        """Return True when at least one profile or provider API key is available."""
        if self._agent is not None or self._model is not None:
            return True
        import os
        from agentica.model.defaults import _configured_api_key, DEFAULT_PROVIDER_ORDER

        if any(_configured_api_key(key) for key in DEFAULT_PROVIDER_ORDER):
            return True
        for extra_var in ("AGENTICA_MODEL_API_KEY", "AZURE_OPENAI_API_KEY", "OLLAMA_HOST"):
            if os.getenv(extra_var):
                return True
        try:
            from agentica.config.profiles import get_profiles
            from agentica.cli.setup import has_api_key

            for cfg in get_profiles().values():
                if not isinstance(cfg, dict):
                    continue
                provider = str(cfg.get("model_provider") or "").strip()
                model_name = str(cfg.get("model_name") or "").strip()
                if not (provider and model_name):
                    continue
                if cfg.get("api_key") or provider == "ollama" or has_api_key(provider, cfg.get("base_url")):
                    return True
        except Exception as exc:
            logger.debug(f"Could not inspect profiles for ACP credentials: {exc}")
        return False

    def handle_authenticate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Verify credentials or direct clients to interactive terminal setup."""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        if self._has_configured_credentials():
            return {}
        raise ACPError(
            ACPErrorCode.AUTH_REQUIRED,
            "Authentication required: run `agentica setup` in a terminal or set a provider API key environment variable.",
        )
    
    def handle_shutdown(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle shutdown request"""
        logger.info("ACP shutdown requested")
        return {}
    
    def handle_exit(self, params: Dict[str, Any]) -> None:
        """Handle exit notification (no response)"""
        logger.info("ACP exit requested")
        self._initialized = False

    def handle_ping(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Health check for IDEs and monitors."""
        return {
            "status": "ok",
            "initialized": self._initialized,
            "version": __version__,
            "timestamp": time.time(),
        }
    
    def handle_tools_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle tools/list request"""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        
        return {
            "tools": [tool.to_dict() for tool in self._tools],
        }
    
    async def handle_tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle tools/call request"""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        
        tool_call = ACPToolCall.from_dict(params)
        
        # Execute the tool
        result = await self._execute_tool(tool_call)
        
        return result.to_dict()
    
    async def _check_permission(self, tool_call: ACPToolCall) -> Optional[ACPToolResult]:
        """Gate a tool call through the permission policy.

        Returns an error ACPToolResult if the call is denied, or None if it may
        proceed. ASK decisions consult ``permission_callback``; absent a
        callback, ASK is treated as denied (fail-safe).
        """
        decision = self._permission_policy.decide(tool_call.name, tool_call.arguments)
        if decision == PermissionDecision.ALLOW:
            return None
        if decision == PermissionDecision.DENY:
            return ACPToolResult(
                content=f"Permission denied by policy for tool '{tool_call.name}'.",
                isError=True,
            )

        # ASK: defer to the IDE/user via the callback.
        granted = False
        if self._permission_callback is not None:
            result = self._permission_callback(tool_call)
            granted = await result if inspect.isawaitable(result) else result
        if not granted:
            return ACPToolResult(
                content=f"Permission not granted for tool '{tool_call.name}'.",
                isError=True,
            )
        return None

    async def _execute_tool(self, tool_call: ACPToolCall) -> ACPToolResult:
        """Execute a tool call (async, since all builtin tools are async)"""
        tool_name = tool_call.name
        arguments = tool_call.arguments

        # Permission gate (no-op in default AUTO mode).
        denied = await self._check_permission(tool_call)
        if denied is not None:
            return denied

        try:
            # File operations - use singleton instance
            if tool_name in (
                "read_file", "write_file", "apply_patch", "glob", "grep"
            ):
                file_tool = self._get_file_tool()
                dispatch = {
                    "read_file": file_tool.read_file,
                    "write_file": file_tool.write_file,
                    "apply_patch": file_tool.apply_patch,
                    "glob": file_tool.glob,
                    "grep": file_tool.grep,
                }
                result = await dispatch[tool_name](**arguments)
                return ACPToolResult(content=result)
            
            # Shell execution
            elif tool_name == "execute":
                execute_tool = self._get_execute_tool()
                result = await execute_tool.execute(**arguments)
                return ACPToolResult(content=result)
            
            # Web search
            elif tool_name == "web_search":
                web_tool = self._get_web_search_tool()
                result = await web_tool.web_search(**arguments)
                return ACPToolResult(content=result)
            
            else:
                return ACPToolResult(
                    content=f"Unknown tool: {tool_name}",
                    isError=True,
                )
        
        except Exception as e:
            logger.error(f"Error executing tool {tool_name}: {e}")
            return ACPToolResult(
                content=f"Error executing {tool_name}: {str(e)}",
                isError=True,
            )
    
    async def handle_agent_execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle agent/execute request"""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        
        exec_params = ACPAgentExecuteParams.from_dict(params)
        
        logger.info(f"Agent execute task: {exec_params.task[:100]}...")
        
        try:
            agent = self._get_or_create_agent()
            from agentica.agent import Agent
            if isinstance(agent, Agent):
                from agentica.run import run as run_agent
                response = await run_agent(agent, exec_params.task)
            else:
                response = await agent.run(exec_params.task)
            
            return {
                "content": response.content if response else "No response",
                "status": "completed",
            }
        
        except Exception as e:
            logger.error(f"Error executing agent task: {e}")
            return {
                "content": f"Error: {str(e)}",
                "status": "error",
            }
    
    def handle_agent_cancel(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle agent/cancel request (legacy)"""
        logger.info("Agent cancel requested (legacy)")
        return {"status": "cancelled"}
    
    # ============ Session Management ============
    
    def handle_session_new(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Create a session; the id is also the agentica transcript id."""
        if not self._initialized:
            raise RuntimeError("Server not initialized")

        session = self._session_manager.create_session(
            mode=_normalize_acp_mode(params.get("mode") if "mode" in params else "auto"),
            initial_context=params.get("context", {}),
            cwd=params.get("cwd", "."),
            session_key=params.get("_meta", {}).get("sessionKey"),
        )
        logger.info(f"Created session {session.id} (cwd: {session.cwd})")
        return {
            "sessionId": session.id,
            "modes": self._modes_state(session),
            "configOptions": self._config_options(session),
        }
    
    async def handle_session_prompt_async(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run one turn asynchronously, streaming updates and allowing concurrent cancel/approval."""
        if not self._initialized:
            raise RuntimeError("Server not initialized")

        session_id = params.get("sessionId")
        if not session_id:
            raise ValueError("sessionId is required")
        text = prompt_text(params.get("prompt"))

        session = self._session_manager.get_session(session_id)
        if session is None:
            session = self._session_manager.restore_session(session_id)
        if session is None:
            raise RuntimeError(f"Session not found: {session_id}")
        if (
            self._agent is None
            and self._model is None
            and session_id not in self._agents
            and not self._has_configured_credentials()
        ):
            raise ACPError(
                ACPErrorCode.AUTH_REQUIRED,
                "Authentication required: run `agentica setup` in a terminal or set a provider API key environment variable.",
            )

        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        if session.active_run_id or lock.locked():
            self.cancel_session(session_id)

        async with lock:
            run_id = str(uuid.uuid4())
            abort_event = asyncio.Event()
            self._session_manager.set_active_run(session_id, run_id, abort_event)
            session.add_message("user", text)
            session.update_status(SessionStatus.RUNNING)
            logger.info(f"Session {session_id} prompt (run_id={run_id[:8]})")

            chunks: List[str] = []
            result: Dict[str, Any] = {"stop_reason": "end_turn", "usage": None}
            errored = False
            try:
                result = await self._execute_with_streaming_async(
                    session, text, chunks=chunks, abort_event=abort_event
                )
            except Exception:
                errored = True
                raise
            finally:
                partial = "".join(chunks)
                if errored:
                    final_status = SessionStatus.ERROR
                elif result.get("stop_reason") == "cancelled":
                    final_status = SessionStatus.CANCELLED
                else:
                    final_status = SessionStatus.COMPLETED
                if partial or (not errored and final_status != SessionStatus.CANCELLED):
                    session.add_message("assistant", partial)
                session.update_status(final_status)
                self._session_manager.clear_active_run(session_id)
                self._session_manager.save_session(session)

            out: Dict[str, Any] = {"stopReason": result.get("stop_reason", "end_turn")}
            if result.get("usage") is not None:
                out["usage"] = result["usage"]
            return out

    def handle_session_prompt(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronous wrapper for unit tests and embedded callers."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.handle_session_prompt_async(params))
        raise RuntimeError("Call handle_session_prompt_async inside a running event loop")

    def handle_session_load(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Resume a session created by an earlier process."""
        if not self._initialized:
            raise RuntimeError("Server not initialized")

        session_id = params.get("sessionId")
        if not session_id:
            raise ValueError("sessionId is required")

        session = self._session_manager.get_session(session_id)
        if session is None:
            raw_cwd = params.get("cwd")
            session = self._session_manager.restore_session(
                session_id, raw_cwd if isinstance(raw_cwd, str) and raw_cwd.strip() else None
            )
        if session is None:
            raise RuntimeError(f"Session not found: {session_id}")
        if self._protocol is not None:
            for msg in session.messages:
                kind = "user_message_chunk" if msg.role == "user" else "agent_message_chunk"
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": kind,
                        "content": {"type": "text", "text": msg.content},
                    },
                })
        return {
            "sessionId": session.id,
            "modes": self._modes_state(session),
            "configOptions": self._config_options(session),
        }

    def cancel_session(self, session_id: str) -> bool:
        """Cancel both the ACP session state and any running Agentica Agent."""
        agent = self._agents.get(session_id) or self._agent
        if agent is not None:
            try:
                agent.cancel()
            except Exception as exc:
                logger.debug(f"Agent cancel error for {session_id}: {exc}")
        return self._session_manager.cancel_session(session_id)
    
    def handle_session_cancel(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle session/cancel request"""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        
        session_id = params.get("sessionId")
        if not session_id:
            raise ValueError("sessionId is required")
        
        success = self.cancel_session(session_id)
        
        return {
            "sessionId": session_id,
            "cancelled": success,
            "status": "cancelled" if success else "not_found",
        }

    def handle_session_set_mode(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Switch permission mode on the active ACP session and live Agent."""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        session_id = params.get("sessionId")
        if not session_id:
            raise ValueError("sessionId is required")
        session = self._session_manager.get_session(session_id) or self._session_manager.restore_session(session_id)
        if session is None:
            raise RuntimeError(f"Session not found: {session_id}")
        mode = _normalize_acp_mode(params.get("modeId") if "modeId" in params else params.get("mode"))
        session.mode = mode
        agent = self._agents.get(session.id)
        if agent is not None:
            agent.set_permission_mode(mode)
        self._session_manager.save_session(session)
        if self._protocol is not None:
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {"sessionUpdate": "current_mode_update", "currentModeId": mode},
            })
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": self._config_options(session),
                },
            })
        return {}

    def handle_session_set_config_option(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Apply a session config option (model profile or permission mode)."""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        session_id = params.get("sessionId")
        if not session_id:
            raise ValueError("sessionId is required")
        session = self._session_manager.get_session(session_id) or self._session_manager.restore_session(session_id)
        if session is None:
            raise RuntimeError(f"Session not found: {session_id}")
        config_id = str(params.get("configId") or "").strip()
        value = params.get("value")
        if config_id == "mode":
            mode = _normalize_acp_mode(value)
            session.mode = mode
            agent = self._agents.get(session.id)
            if agent is not None:
                agent.set_permission_mode(mode)
            if self._protocol is not None:
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {"sessionUpdate": "current_mode_update", "currentModeId": mode},
                })
        elif config_id == "model" and isinstance(value, str) and value.strip():
            session.context["profile"] = value.strip()
            if session.active_run_id:
                self.cancel_session(session.id)
            # Rebuild the session's Agent on next turn with the newly selected profile.
            self._agents.pop(session.id, None)
        else:
            raise ValueError(f"Unknown or invalid configId: {config_id!r}")
        self._session_manager.save_session(session)
        options = self._config_options(session)
        if self._protocol is not None:
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {"sessionUpdate": "config_option_update", "configOptions": options},
            })
        return {"configOptions": options}
    
    def handle_session_delete(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle session/delete request"""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        
        session_id = params.get("sessionId")
        if not session_id:
            raise ValueError("sessionId is required")
        
        success = self._session_manager.delete_session(session_id)
        if success:
            self._agents.pop(session_id, None)
            self._session_grants.pop(session_id, None)
            self._session_locks.pop(session_id, None)
        
        return {
            "sessionId": session_id,
            "deleted": success,
        }
    
    def handle_session_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle session/list request"""
        if not self._initialized:
            raise RuntimeError("Server not initialized")
        
        cwd = params.get("cwd") if isinstance(params, dict) else None
        sessions = self._session_manager.list_session_infos(cwd=cwd if isinstance(cwd, str) else None)
        stats = self._session_manager.get_stats()
        
        return {
            "sessions": sessions,
            "stats": stats,
        }
    
    def _emit_chunk(self, session: ACPSession, chunk: Any, chunks: List[str], seen_tools: set) -> None:
        if chunk is None:
            return
        if isinstance(chunk, TextDeltaEvent):
            if chunk.delta:
                chunks.append(chunk.delta)
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": chunk.delta},
                    },
                })
            return
        if isinstance(chunk, ReasoningDeltaEvent):
            if chunk.delta:
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": chunk.delta},
                    },
                })
            return
        if isinstance(chunk, ToolCallStartEvent):
            call_id = chunk.call_id or str(uuid.uuid4())
            seen_tools.add(call_id)
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": call_id,
                    "title": chunk.name or "tool",
                    "kind": _acp_tool_kind(chunk.name or ""),
                    "status": "in_progress",
                    "rawInput": chunk.args or {},
                    "locations": _tool_locations(chunk.name or "", chunk.args),
                },
            })
            return
        if isinstance(chunk, ToolCallEndEvent):
            call_id = chunk.call_id or str(uuid.uuid4())
            if call_id not in seen_tools:
                seen_tools.add(call_id)
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": call_id,
                        "title": chunk.name or "tool",
                        "kind": _acp_tool_kind(chunk.name or ""),
                        "status": "in_progress",
                        "rawInput": chunk.args or {},
                    },
                })
            out_text = str(chunk.result or "")
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "status": "failed" if chunk.is_error else "completed",
                    "rawOutput": out_text,
                    "content": (
                        [{"type": "content", "content": {"type": "text", "text": out_text}}]
                        if out_text
                        else []
                    ),
                },
            })
            return
        if isinstance(chunk, _TYPED_EVENT_CLASSES):
            # Lifecycle / non-rendered typed Event (e.g. RunStartedEvent,
            # RunFinishedEvent, CompactionStartEvent, SubagentEvent): ignore
            # cleanly instead of falling through to legacy chunk.content access.
            return
        from agentica.run.response import RunResponse

        if not isinstance(chunk, RunResponse):
            text = chunk.content
            if isinstance(text, str) and text:
                chunks.append(text)
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": text},
                    },
                })
            return

        event = chunk.event
        # Only stream actual content/reasoning on RunEvent.run_response; lifecycle
        # chunks (run_started / updating_memory / run_completed) duplicate text/reasoning.
        if event == RunEvent.tool_call_started.value and chunk.tool_call is not None:
            tc = chunk.tool_call
            call_id = tc.tool_call_id or str(uuid.uuid4())
            seen_tools.add(call_id)
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": call_id,
                    "title": tc.tool_name or "tool",
                    "kind": _acp_tool_kind(tc.tool_name or ""),
                    "status": "in_progress",
                    "rawInput": tc.tool_args or {},
                    "locations": _tool_locations(tc.tool_name or "", tc.tool_args),
                },
            })
            return
        if event == RunEvent.tool_call_completed.value and chunk.tool_call is not None:
            tc = chunk.tool_call
            call_id = tc.tool_call_id or str(uuid.uuid4())
            if call_id not in seen_tools:
                seen_tools.add(call_id)
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": call_id,
                        "title": tc.tool_name or "tool",
                        "kind": _acp_tool_kind(tc.tool_name or ""),
                        "status": "in_progress",
                        "rawInput": tc.tool_args or {},
                    },
                })
            out_text = str(tc.content or "")
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "status": "failed" if tc.is_error else "completed",
                    "rawOutput": out_text,
                    "content": (
                        [{"type": "content", "content": {"type": "text", "text": out_text}}]
                        if out_text
                        else []
                    ),
                },
            })
            return
        if event != RunEvent.run_response.value:
            return
        if isinstance(chunk.reasoning_content, str) and chunk.reasoning_content:
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": chunk.reasoning_content},
                },
            })
        if isinstance(chunk.content, str) and chunk.content:
            chunks.append(chunk.content)
            self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                "sessionId": session.id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": chunk.content},
                },
            })

    async def _execute_with_streaming_async(
        self,
        session: ACPSession,
        prompt: str,
        *,
        chunks: Optional[List[str]] = None,
        abort_event: Optional[asyncio.Event] = None,
    ) -> Dict[str, Any]:
        """Stream agent thoughts, tool calls, and text as standard ACP session/update frames."""
        from agentica.agent import Agent

        if chunks is None:
            chunks = []
        seen_tools: set = set()
        agent = await self._ensure_agent_async(session)
        if abort_event is None:
            abort_event = session.abort_event
        stop_reason = "end_turn"
        if (abort_event is not None and abort_event.is_set()) or session.status == SessionStatus.CANCELLED:
            stop_reason = "cancelled"
        else:
            try:
                async for chunk in agent.run_stream(prompt, config=RunConfig(stream_intermediate_steps=True)):
                    if (abort_event is not None and abort_event.is_set()) or session.status == SessionStatus.CANCELLED:
                        stop_reason = "cancelled"
                        break
                    self._emit_chunk(session, chunk, chunks, seen_tools)
            except AgentCancelledError:
                stop_reason = "cancelled"

        if (abort_event is not None and abort_event.is_set()) or session.status == SessionStatus.CANCELLED:
            stop_reason = "cancelled"

        content = "".join(chunks)

        usage_out: Optional[Dict[str, Any]] = None
        rr = agent.run_response if isinstance(agent, Agent) else None
        ct = rr.cost_tracker if rr is not None else None
        if ct is not None and ct.turns > 0:
            usage_out = {
                "inputTokens": ct.total_input_tokens,
                "outputTokens": ct.total_output_tokens,
                "cachedReadTokens": ct.total_cache_read_tokens,
                "cachedWriteTokens": ct.total_cache_write_tokens,
                "totalTokens": ct.total_prompt_tokens + ct.total_output_tokens,
            }
            ctx_window = agent.model.context_window if agent.model is not None else None
            if ctx_window and ctx_window > 0 and self._protocol is not None:
                used_ctx = (
                    min(ct.last_prompt_tokens, int(ctx_window))
                    if ct.last_prompt_tokens > 0
                    else min(ct.total_prompt_tokens, int(ctx_window))
                )
                self._send_notification(ACPMethod.SESSION_UPDATE.value, {
                    "sessionId": session.id,
                    "update": {
                        "sessionUpdate": "usage_update",
                        "used": used_ctx,
                        "size": int(ctx_window),
                        "cost": {"amount": round(rr.total_cost_usd, 6), "currency": "USD"},
                    },
                })
        return {"content": content, "stop_reason": stop_reason, "usage": usage_out}

    def _execute_with_streaming(self, session: ACPSession, prompt: str) -> Dict[str, Any]:
        return asyncio.run(self._execute_with_streaming_async(session, prompt))

    def _send_notification(self, method: str, params: Dict[str, Any]) -> None:
        """Send a one-way notification over the protocol transport."""
        if self._protocol is not None:
            self._protocol.send_notification(method, params)
