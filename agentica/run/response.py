# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description:
"""
import inspect
import json
from time import time
from enum import Enum
from typing import Optional, Any, Dict, List, Union, Iterable, Coroutine, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from agentica.model.content import Video, Image, Audio
from agentica.model.usage import Usage
from agentica.utils.log import logger
from agentica.utils.timer import Timer
from agentica.model.message import Message
from agentica.model.cost import CostTracker

if TYPE_CHECKING:
    pass

class RunEvent(str, Enum):
    """Events that can be sent by the run() functions.

    Legacy CamelCase values are retained for backward compatibility with
    existing CLI display + gateway consumers. New SDK-internal lifecycle
    events live on `agentica.run.events.RunEventType` and are dispatched via
    `Runner._emit_event` to `agent._event_callback` -- they do NOT replace
    the streaming-content events listed here.
    """

    run_started = "RunStarted"
    run_response = "RunResponse"
    run_completed = "RunCompleted"
    run_failed = "RunFailed"
    run_cancelled = "RunCancelled"
    tool_call_started = "ToolCallStarted"
    tool_call_completed = "ToolCallCompleted"
    tool_call_failed = "ToolCallFailed"
    reasoning_started = "ReasoningStarted"
    reasoning_step = "ReasoningStep"
    reasoning_completed = "ReasoningCompleted"
    updating_memory = "UpdatingMemory"
    subagent_spawned = "SubagentSpawned"
    subagent_completed = "SubagentCompleted"


class RunBreakReason(str, Enum):
    """Machine-readable reason a run was cut short by a Runner safety check.

    When a run ends normally, ``RunResponse.break_reason`` is ``None`` and
    ``RunResponse.is_complete`` is ``True``. When the Runner aborts the agentic
    loop for safety, it sets ``break_reason`` to one of these stable codes and
    keeps ``content`` clean (the human-readable note lives in ``break_message``).

    Downstream consumers should branch on these codes instead of regex-matching
    the response text::

        resp = await agent.run(...)
        if not resp.is_complete:
            if resp.break_reason == RunBreakReason.DEATH_SPIRAL:
                ...  # soft-degrade, retry, alert, etc.
    """

    DEATH_SPIRAL = "death_spiral"
    MAX_TURNS = "max_turns"
    COST_BUDGET = "cost_budget"
    # The reply still hit max_tokens after every max_tokens recovery attempt.
    OUTPUT_TRUNCATED = "output_truncated"
    # The provider kept answering with nothing (no text, reasoning or tool
    # call) after every empty-response retry.
    EMPTY_RESPONSE = "empty_response"


class ToolCallInfo(BaseModel):
    """Flat, typed view of a single tool call result.

    Eliminates nested .get() chains — every field is a direct attribute.

    Usage:
        for t in response.tool_calls:
            print(f"{t.tool_name}({t.tool_args}) → {t.content}  [{t.elapsed:.2f}s]")
    """

    tool_call_id: Optional[str] = None
    tool_name: str = ""
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    content: Optional[Any] = None
    is_error: bool = False
    exit_code: Optional[int] = None
    elapsed: float = 0.0
    # Display-only before/after snapshots. Carried on the event subject so the
    # CLI can render the change this call actually made. Not persisted: the
    # cumulative ``RunResponse.tools`` list strips it (session logs / SSE).
    tool_display_meta: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ToolCallInfo":
        metrics = d.get("metrics") or {}
        return cls(
            tool_call_id=d.get("tool_call_id"),
            tool_name=d.get("tool_name") or d.get("name") or "",
            tool_args=d.get("tool_args") or d.get("arguments") or {},
            content=d.get("content"),
            is_error=d.get("tool_call_error", False),
            exit_code=d.get("exit_code"),
            elapsed=metrics.get("time", 0.0),
            tool_display_meta=d.get("tool_display_meta"),
        )


class RunResponseExtraData(BaseModel):
    history: Optional[List[Message]] = None
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")


class RunResponse(BaseModel):
    """Response returned by Agent.run()"""

    content: Optional[Any] = None
    content_type: str = "str"

    event: str = RunEvent.run_response.value
    messages: Optional[List[Message]] = None
    metrics: Optional[Dict[str, Any]] = None
    usage: Optional[Usage] = None

    model: Optional[str] = None
    run_id: Optional[str] = None
    agent_id: Optional[str] = None
    session_id: Optional[str] = None

    tools: Optional[List[Dict[str, Any]]] = None
    # Subject of a ToolCallStarted / ToolCallCompleted event. ``tools`` is the
    # cumulative list of every call in the run, so without this a consumer can
    # only guess which entry an event is about — and positional guesses
    # (``tools[-1]``, backwards scans) mis-attribute results under a parallel
    # batch. Excluded from serialisation: consumers are in-process, and the same
    # data already rides in ``tools`` for SSE / session-log payloads.
    tool_call: Optional[ToolCallInfo] = Field(default=None, exclude=True)
    images: Optional[List[Image]] = None  # Images attached to the response
    videos: Optional[List[Video]] = None  # Videos attached to the response
    audio: Optional[List[Audio]] = None  # Audio attached to the response
    response_audio: Optional[Dict] = None  # Model audio response
    reasoning_content: Optional[str] = None
    extra_data: Optional[RunResponseExtraData] = None
    # Loop-break signalling. When a Runner safety check (death spiral, max turns,
    # cost budget) aborts the agentic loop, ``break_reason`` carries a stable
    # machine code (see RunBreakReason) and ``break_message`` the human-readable
    # detail. ``content`` stays clean so downstream never has to strip internal
    # error text before showing the reply to an end user.
    break_reason: Optional[str] = None
    break_message: Optional[str] = None
    # True when a loop-break was recovered by a tool-free fallback inference
    # (see Agent.fallback_on_break). When True, `content` holds the fallback
    # reply and `model` reflects the fallback that answered; `break_reason`
    # still records why the primary loop was aborted.
    fallback_used: bool = False
    # How many times this run replaced history with a summary (Layer 2 —
    # local, provider-native, or the reactive retry after prompt_too_long).
    # Compaction is irreversible and costs an LLM call, so a caller that sees
    # a slow turn, an extra charge, or an early exchange it can no longer find
    # in the transcript has something to attribute all three to. A Layer 1
    # prune keeps the window and needs no LLM call, and is not counted here.
    context_compactions: int = 0
    # Prompt-cache observability from the last request in this run (populated by
    # PersistMixin._trace_token_usage when a cache cliff occurs).
    cache_cliff: bool = False
    prefix_reuse_ratio: Optional[float] = None
    prefix_intact: Optional[bool] = None
    prefix_diverged_at: Optional[int] = None
    created_at: int = Field(default_factory=lambda: int(time()))
    # Cost tracking — populated by Runner after each model.response() call.
    # Excluded from serialisation (avoid heavy / circular dumps).
    cost_tracker: Optional["CostTracker"] = Field(default=None, exclude=True)
    # Subagent spend accumulated during this run, kept separate from the main
    # model's ``cost_tracker`` so per-model token counts, cache-hit ratios, and
    # model labels stay unpolluted while budget checks still include both.
    subagent_cost_tracker: Optional["CostTracker"] = Field(default=None, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # ------------------------------------------------------------------
    # Cost convenience properties (Optimization 6)
    # ------------------------------------------------------------------

    @property
    def cost_summary(self) -> str:
        """Human-readable cost summary for this run.

        Example::

            response = agent.run("...")
            print(response.cost_summary)
            # Total cost:   $0.0031
            # Total tokens: 1,234 input + 456 output
            # API calls:    3
            # Usage by model:
            #   gpt-4o: 1,234 in, 456 out ($0.0031)
        """
        if self.cost_tracker is None:
            return "No cost data available (cost_tracker not set)"
        return self.cost_tracker.summary()

    @property
    def total_cost_usd(self) -> float:
        """Total USD cost accumulated during this run."""
        main_cost = self.cost_tracker.total_cost_usd if self.cost_tracker is not None else 0.0
        sub_cost = self.subagent_cost_tracker.total_cost_usd if self.subagent_cost_tracker is not None else 0.0
        return main_cost + sub_cost

    @property
    def is_complete(self) -> bool:
        """True when the run finished normally (no safety check aborted the loop).

        ``False`` means a Runner safety check cut the run short — inspect
        ``break_reason`` for the machine code and ``break_message`` for detail.
        """
        return self.break_reason is None



    def to_json(self) -> str:
        _dict = self.model_dump(
            exclude_none=True,
            exclude={"messages"},
        )
        if self.messages is not None:
            _dict["messages"] = [
                m.model_dump(
                    exclude_none=True,
                    exclude={"parts"},  # Exclude what Gemini adds
                )
                for m in self.messages
            ]
        return json.dumps(_dict, indent=2, ensure_ascii=False)

    def to_dict(self) -> Dict[str, Any]:
        _dict = self.model_dump(
            exclude_none=True,
            exclude={"messages"},
        )
        if self.messages is not None:
            _dict["messages"] = [m.to_model_dict() for m in self.messages]
        return _dict

    def get_content_as_string(self, **kwargs) -> str:
        if isinstance(self.content, str):
            return self.content
        elif isinstance(self.content, BaseModel):
            return self.content.model_dump_json(exclude_none=True, **kwargs)
        else:
            return json.dumps(self.content, ensure_ascii=False, **kwargs)

    def __str__(self) -> str:
        """Return content as string for easy printing, including reasoning_content if available."""
        result = ""
        if self.reasoning_content:
            result += f"[Thinking]:\n{self.reasoning_content}\n\n[Answer]:\n"
        result += self.get_content_as_string()
        return result

    def __repr__(self) -> str:
        """Return detailed representation for debugging."""
        return f"RunResponse(run_id={self.run_id!r}, event={self.event!r}, reasoning_content={self.reasoning_content!r}, content={self.content!r})"

    @property
    def tool_calls(self) -> List["ToolCallInfo"]:
        """Flat, typed list of tool call results.

        Replaces nested .get() chains with direct attribute access:
            for t in response.tool_calls:
                print(f"{t.tool_name}({t.tool_args}) → {t.content}  [{t.elapsed:.2f}s]")
        """
        if not self.tools:
            return []
        return [ToolCallInfo.from_dict(t) for t in self.tools]

    @property
    def tool_call_times(self) -> Dict[str, float]:
        """Per-tool execution time in seconds.

        Returns:
            Dict mapping tool name to execution time, e.g.
            {"search_weather": 1.51, "search_stock": 1.50, "search_news": 1.52}
        """
        if not self.tools:
            return {}
        return {
            t["tool_name"]: t.get("metrics", {}).get("time", 0.0)
            for t in self.tools if t.get("tool_name")
        }

    @property
    def tool_call_count(self) -> int:
        """Number of tool calls made during this run."""
        return len(self.tools) if self.tools else 0


def pprint_run_response(run_response: Union[RunResponse, Iterable[RunResponse], Coroutine[Any, Any, Any]]) -> None:
    """
    Pretty print run response without rich dependency.

    Args:
        run_response: Single RunResponse, iterable of RunResponse objects, or a coroutine
    """
    # Handle coroutine (async result) - convert to sync
    if inspect.iscoroutine(run_response):
        from agentica.utils.async_utils import run_sync
        try:
            run_response = run_sync(run_response)
        except Exception as e:
            logger.error(f"Failed to run coroutine: {e}")
            print(f"Error: Failed to execute async workflow - {e}")
            return

    # Handle single RunResponse
    if isinstance(run_response, RunResponse):
        print("=" * 80)
        print("RESPONSE")
        print("=" * 80)

        # Display reasoning content if available
        if run_response.reasoning_content:
            print("THINKING")
            print("-" * 40)
            print(run_response.reasoning_content)
            print()
            print("-" * 40)
            print("ANSWER")
            print("-" * 40)

        # Display main content
        if isinstance(run_response.content, str):
            print(run_response.content)
        elif isinstance(run_response.content, BaseModel):
            try:
                content_json = run_response.content.model_dump_json(exclude_none=True, indent=2)
                print(content_json)
            except Exception as e:
                logger.warning(f"Failed to convert BaseModel response to JSON: {e}")
                print(str(run_response.content))
        else:
            try:
                content_json = json.dumps(run_response.content, indent=2, ensure_ascii=False)
                print(content_json)
            except Exception as e:
                logger.warning(f"Failed to convert response to JSON: {e}")
                print(str(run_response.content))

        print("=" * 80)
    else:
        # Handle streaming responses
        print("=" * 80)
        print("RESPONSE")
        print("=" * 80)

        streaming_content = ""
        reasoning_content = ""
        reasoning_displayed = False
        response_timer = Timer()
        response_timer.start()

        for resp in run_response:
            if isinstance(resp, RunResponse):
                # Handle reasoning content
                if (resp.reasoning_content
                        and resp.reasoning_content != reasoning_content):

                    if not reasoning_displayed:
                        print("THINKING")
                        print("-" * 40)
                        reasoning_displayed = True

                    print(resp.reasoning_content, end='', flush=True)
                    reasoning_content = resp.reasoning_content

                # Handle main content
                if isinstance(resp.content, str) and resp.content != streaming_content:
                    # Add separator when transitioning from reasoning to answer
                    if reasoning_displayed and streaming_content == "":
                        print()
                        print("-" * 40)
                        print("ANSWER")
                        print("-" * 40)

                    print(resp.content, end='', flush=True)
                    streaming_content = resp.content
        response_timer.stop()


class AgentCancelledError(Exception):
    """Raised when an agent run is cancelled by the user via agent.cancel()."""
    pass


# SDK v2 canonical terminal result alias
RunResult = RunResponse
