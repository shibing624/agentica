# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
Pydantic request/response models shared across routes.
"""
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator

from agentica.agent.permissions import migrate_permission_mode
from agentica.utils.string import replace_invalid_utf8


def _utf8_text(v: str) -> str:
    return replace_invalid_utf8(v)


ApprovalMode = Literal["read-only", "auto", "allow-all"]


def _approval_mode(v: Optional[str]) -> Optional[str]:
    """Accept the pre-rename ``ask`` as the tier it became (Read Only).

    An older client still sends it; without the mapping the request either
    500s (``validate_permission_mode`` raising inside the route) or is refused,
    and a user who chose the strictest tier loses it either way. Anything else
    is left to the ``Literal`` check, which answers 422.
    """
    return migrate_permission_mode(v)


class ChatImage(BaseModel):
    """One pasted/attached image, already read by the browser as base64."""
    mime: str = "image/png"
    data: str


class ChatRequest(BaseModel):
    """Chat request payload.

    No ``user_id``: who is talking is decided by the session cookie
    (``request.state.principal``), never by the body. It used to be a field, and
    a field naming a user is a field naming somebody else's conversations.
    """
    message: str
    session_id: str = "default"
    agent_id: str = "main"
    work_dir: Optional[str] = None
    goal: str = ""
    skill: str = ""
    tool: str = ""
    approval_mode: Optional[ApprovalMode] = None
    images: List[ChatImage] = []

    @field_validator("message", "goal", "skill")
    @classmethod
    def _sanitize_utf8(cls, v: str) -> str:
        return _utf8_text(v)

    _map_approval_mode = field_validator("approval_mode", mode="before")(_approval_mode)


class SteerRequest(BaseModel):
    """Mid-run interrupt: inject guidance at the next tool-batch boundary.

    Same contract as CLI ``agent.steer()``: accepted only while a run is
    in flight. ``session_id`` is required; an empty ``message`` is rejected
    by the agent and comes back as ``accepted: false``.

    ``images`` ride the same path as an idle turn's attachments: the CLI already
    steers pasted pictures through ``Agent.steer(images=)``, so a Web steer with
    a screenshot must not be the one case that silently degrades to text-only.
    """
    session_id: str
    message: str = ""
    # Client-generated identity for this steer. The SSE echo carries it back so
    # the composer's optimistic chip is confirmed rather than duplicated; an
    # older client that sends none still works (the echo is appended instead).
    # Bounded because it is echoed verbatim into the SSE stream and counted
    # against the replay ring's byte budget: an oversized id is the client
    # spending its own memory, but there is no reason to carry megabytes of it.
    steer_id: str = Field(default="", max_length=64)
    images: List[ChatImage] = []

    @field_validator("message")
    @classmethod
    def _sanitize_utf8(cls, v: str) -> str:
        return _utf8_text(v)


class ApprovalDecisionRequest(BaseModel):
    """Web approval card: allow once, allow similar, deny once, or deny similar."""
    decision: Literal["allow", "allow_prefix", "deny", "deny_prefix"]


class SessionApprovalModeRequest(BaseModel):
    """Live per-session approval mode switch (read-only / auto / allow-all)."""
    approval_mode: ApprovalMode

    _map_approval_mode = field_validator("approval_mode", mode="before")(_approval_mode)


class CompactRequest(BaseModel):
    """Optional extra instructions for ``/compact`` (same as the CLI args)."""
    instructions: str = ""


class ChatResponse(BaseModel):
    """Chat response payload."""
    content: str
    session_id: str
    user_id: str = "default"
    tool_calls: int = 0


class MemoryRequest(BaseModel):
    """Replace this account's user-level AGENTS.md (PUT /api/user_agents_md)."""
    content: str


class SendRequest(BaseModel):
    channel: str
    channel_id: str
    message: str

    @field_validator("message")
    @classmethod
    def _sanitize_utf8(cls, v: str) -> str:
        return _utf8_text(v)


class CronJobCreateRequest(BaseModel):
    prompt: str
    schedule: str
    name: Optional[str] = None
    timezone: str = "Asia/Shanghai"
    deliver: str = "local"
    timeout_seconds: float = 0.0
    max_retries: int = 0
    retry_delay_ms: int = 60000
    permission_mode: Optional[str] = None
    # Which conversation runs land in: "session" (``session_id``, a
    # conversation of the caller), "new_once" or "new".
    target: str = "new_once"
    session_id: Optional[str] = None
    profile: Optional[str] = None
    model_role: Optional[str] = None
    # Directory a conversation the job creates works in (its workspace).
    work_dir: Optional[str] = None
    # When True, the job is started once right after creation so the user
    # can see it work before waiting for the first scheduled tick.
    validate_run: bool = False


class SchedulerToggleRequest(BaseModel):
    enabled: bool


class PolishPromptRequest(BaseModel):
    draft: str


class GoalRequest(BaseModel):
    objective: str
    session_id: str = "default"
    # ``-1`` = unlimited (web default). A positive int is a hard cap.
    # Turns and wall-clock are not web knobs — CLI ``/goal --turns/--wall`` still has them.
    token_budget: int = -1
    approval_mode: Optional[ApprovalMode] = None

    _map_approval_mode = field_validator("approval_mode", mode="before")(_approval_mode)

    @field_validator("objective")
    @classmethod
    def _sanitize_utf8(cls, v: str) -> str:
        return _utf8_text(v)


class SkillCreateRequest(BaseModel):
    name: str
    description: str
    content: str = ""
    trigger: Optional[str] = None


class SkillUpdateRequest(BaseModel):
    description: Optional[str] = None
    content: Optional[str] = None
    trigger: Optional[str] = None


class SkillHubInstallRequest(BaseModel):
    identifier: str
    force: bool = False


class CliToolRequest(BaseModel):
    name: str
    command: str
    description: str = ""
    args: Optional[List[str]] = None
    env: Optional[dict] = None
    timeout: Optional[float] = None


class CliToolUpdateRequest(BaseModel):
    command: Optional[str] = None
    description: Optional[str] = None
    args: Optional[List[str]] = None
    env: Optional[dict] = None
    unset_env: Optional[List[str]] = None
    timeout: Optional[float] = None


class McpServerRequest(BaseModel):
    name: str
    command: Optional[str] = None
    args: Optional[List[str]] = None
    url: Optional[str] = None
    env: Optional[dict] = None
    headers: Optional[dict] = None
    timeout: Optional[float] = None
    defer_loading: Optional[bool] = None


class McpServerUpdateRequest(BaseModel):
    command: Optional[str] = None
    args: Optional[List[str]] = None
    url: Optional[str] = None
    env: Optional[dict] = None
    unset_env: Optional[List[str]] = None
    headers: Optional[dict] = None
    timeout: Optional[float] = None
    defer_loading: Optional[bool] = None


class McpImportRequest(BaseModel):
    sources: Optional[List[str]] = None
    names: Optional[List[str]] = None
    overwrite: bool = False
    defer_loading: bool = False


class CronJobUpdateRequest(BaseModel):
    name: Optional[str] = None
    prompt: Optional[str] = None
    schedule: Optional[str] = None
    timezone: Optional[str] = None
    target: Optional[str] = None
    work_dir: Optional[str] = None
    profile: Optional[str] = None
    model_role: Optional[str] = None
    deliver: Optional[str] = None
    timeout_seconds: Optional[float] = None
    max_retries: Optional[int] = None
    retry_delay_ms: Optional[int] = None
    permission_mode: Optional[str] = None


class ModelSwitchRequest(BaseModel):
    model_provider: str
    model_name: str


class ProfileSwitchRequest(BaseModel):
    name: str


class ProfileUpsertRequest(BaseModel):
    name: str
    model_provider: str
    model_name: str
    base_url: str = ""
    api_key: Optional[str] = None
    wire_api: Optional[str] = None
    reasoning: Optional[str] = None
    reasoning_effort: Optional[str] = None
    reasoning_effort_options: Optional[list[str]] = None
    max_tokens: Optional[int] = None
    context_window: Optional[int] = None
    compact_token_limit: Optional[int] = None
    supports_images: Optional[bool] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    enable_cache_control: Optional[bool] = None
    cache_control_messages: Optional[int] = None
    cache_control_session_header: Optional[str] = None
    max_api_retry: Optional[int] = None
    extra_body: Optional[dict] = None
    extra_headers: Optional[dict] = None
    default_headers: Optional[dict] = None
    fallback_models: Optional[list] = None
    auxiliary_model: Optional[dict] = None
    env: Optional[dict] = None


class RenameRequest(BaseModel):
    name: str


class BaseDirRequest(BaseModel):
    base_dir: str


class OpenRequest(BaseModel):
    path: str = ""
    url: str = ""
    # "finder" = default app, "editor" = default text editor, "reveal" = select
    # in folder, "terminal" = shell there; any other value is an id from
    # ``GET /api/open/apps`` (Cursor, iTerm2, ...), checked by the route.
    app: str = "finder"
