# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ACP Protocol Types

Data models for Agent Client Protocol (ACP) communication.
Based on JSON-RPC 2.0 specification.
"""


from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Union
from enum import Enum

from agentica.version import __version__


# ACP protocol version is an integer negotiated by initialize.
ACP_PROTOCOL_VERSION = 1


class ACPMethod(str, Enum):
    """ACP Standard Methods"""
    # Lifecycle
    INITIALIZE = "initialize"
    AUTHENTICATE = "authenticate"
    SHUTDOWN = "shutdown"
    EXIT = "exit"
    PING = "ping"  # Health check: returns {"status": "ok", "version": ...}

    # Tool methods
    TOOLS_LIST = "tools/list"
    TOOLS_CALL = "tools/call"

    # Agent methods (legacy)
    AGENT_EXECUTE = "agent/execute"
    AGENT_CANCEL = "agent/cancel"

    # Session management (ACP core)
    SESSION_NEW = "session/new"
    SESSION_PROMPT = "session/prompt"
    SESSION_LOAD = "session/load"
    SESSION_CANCEL = "session/cancel"
    SESSION_DELETE = "session/delete"
    SESSION_LIST = "session/list"
    SESSION_UPDATE = "session/update"
    SESSION_SET_MODE = "session/set_mode"
    SESSION_SET_CONFIG_OPTION = "session/set_config_option"
    SESSION_REQUEST_PERMISSION = "session/request_permission"

    # File system (Client exposes to Agent)
    FS_READ_TEXT_FILE = "fs/read_text_file"
    FS_WRITE_TEXT_FILE = "fs/write_text_file"
    FS_LIST_DIRECTORY = "fs/list_directory"
    FS_SEARCH = "fs/search"

    # Terminal
    TERMINAL_CREATE = "terminal/create"
    TERMINAL_OUTPUT = "terminal/output"
    TERMINAL_RELEASE = "terminal/release"
    TERMINAL_EXECUTE = "terminal/execute"


@dataclass
class ACPMessage:
    """Base ACP Message"""
    jsonrpc: str = "2.0"

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError


@dataclass
class ACPRequest(ACPMessage):
    """ACP Request Message"""
    id: Union[str, int] = field(default=0)
    method: str = field(default="")
    params: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
            "method": self.method,
        }
        if self.params is not None:
            result["params"] = self.params
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ACPRequest":
        return cls(
            jsonrpc=data.get("jsonrpc", "2.0"),
            id=data.get("id", 0),
            method=data.get("method", ""),
            params=data.get("params"),
        )


@dataclass
class ACPResponse(ACPMessage):
    """ACP Response Message"""
    id: Union[str, int] = field(default=0)
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "jsonrpc": self.jsonrpc,
            "id": self.id,
        }
        if self.error is not None:
            result["error"] = self.error
        elif self.result is not None:
            result["result"] = self.result
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ACPResponse":
        return cls(
            jsonrpc=data.get("jsonrpc", "2.0"),
            id=data.get("id", 0),
            result=data.get("result"),
            error=data.get("error"),
        )

    @classmethod
    def create_success(cls, id: Union[str, int], result: Dict[str, Any]) -> "ACPResponse":
        """Create a success response (factory method)"""
        return cls(id=id, result=result)

    @classmethod
    def create_error(cls, id: Union[str, int], code: int, message: str, data: Any = None) -> "ACPResponse":
        """Create an error response (factory method)"""
        error = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return cls(id=id, error=error)


@dataclass
class ACPTool:
    """ACP Tool Definition"""
    name: str
    description: str
    inputSchema: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.inputSchema,
        }


@dataclass
class ACPToolCall:
    """ACP Tool Call"""
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ACPToolCall":
        return cls(
            name=data["name"],
            arguments=data.get("arguments", {}),
        )


@dataclass
class ACPToolResult:
    """ACP Tool Result"""
    content: str
    isError: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "isError": self.isError,
        }


@dataclass
class ACPInitializeParams:
    """ACP Initialize Parameters"""
    protocolVersion: int = ACP_PROTOCOL_VERSION
    clientCapabilities: Dict[str, Any] = field(default_factory=dict)
    clientInfo: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ACPInitializeParams":
        return cls(
            protocolVersion=data.get("protocolVersion", ACP_PROTOCOL_VERSION),
            clientCapabilities=data.get("clientCapabilities", {}),
            clientInfo=data.get("clientInfo", {}),
        )


def default_auth_methods() -> List[Dict[str, Any]]:
    """Terminal-based onboarding advertised to ACP clients and the ACP Registry."""
    return [
        {
            "id": "agentica-setup",
            "name": "Configure provider & API key",
            "description": (
                "Run `agentica setup` in terminal to configure your LLM provider, "
                "model, and API key in ~/.agentica/config.yaml"
            ),
            "type": "terminal",
            "args": ["--setup"],
            "_meta": {
                "terminal-auth": {
                    "command": "agentica",
                    "args": ["setup"],
                    "label": "Agentica Setup",
                }
            },
        }
    ]


@dataclass
class ACPInitializeResult:
    """ACP Initialize Result (protocol version 1)"""
    protocolVersion: int = ACP_PROTOCOL_VERSION
    agentCapabilities: Dict[str, Any] = field(default_factory=lambda: {
        "loadSession": True,
        "promptCapabilities": {"image": False, "audio": False, "embeddedContext": True},
        "mcpCapabilities": {"stdio": False, "http": False, "sse": False, "acp": False},
        "sessionCapabilities": {"list": {}},
    })
    agentInfo: Dict[str, str] = field(default_factory=lambda: {
        "name": "agentica",
        "version": __version__,
    })
    authMethods: List[Dict[str, Any]] = field(default_factory=default_auth_methods)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocolVersion": self.protocolVersion,
            "agentCapabilities": self.agentCapabilities,
            "agentInfo": self.agentInfo,
            "authMethods": self.authMethods,
        }


@dataclass
class ACPAgentExecuteParams:
    """ACP Agent Execute Parameters"""
    task: str
    context: Optional[Dict[str, Any]] = None
    files: Optional[List[str]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ACPAgentExecuteParams":
        return cls(
            task=data["task"],
            context=data.get("context"),
            files=data.get("files"),
        )


# JSON-RPC Error Codes
class ACPErrorCode:
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    SERVER_ERROR_START = -32000
    AUTH_REQUIRED = -32000


class ACPError(Exception):
    """Structured JSON-RPC error raised by ACP method handlers."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data
