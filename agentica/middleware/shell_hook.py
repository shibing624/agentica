# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ShellHookMiddleware — bridge unified Middleware events to external shell hook consumers.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Dict, Optional

from agentica.middleware.base import Middleware
from agentica.shell_hooks.config import ShellHooksConfig
from agentica.utils.log import logger

if TYPE_CHECKING:
    from agentica.run.state import RunState

_EVENT_NAME_MAP: Dict[str, str] = {
    "run.started": "run.started",
    "run.finished": "run.completed",
    "run.completed": "run.completed",
    "run.failed": "run.failed",
    "run.cancelled": "run.cancelled",
    "tool.start": "tool.started",
    "tool.started": "tool.started",
    "tool.end": "tool.completed",
    "tool.completed": "tool.completed",
}


class ShellHookMiddleware(Middleware):
    """Dispatch Agentica lifecycle events to external shell hook consumers.

    Wraps ``agentica.shell_hooks`` inside the unified ``Middleware`` pipeline
    so shell hooks share the exact same registration surface as all other
    cross-cutting concerns.
    """

    def __init__(
        self,
        hooks_config: Optional[ShellHooksConfig] = None,
        *,
        install_global: bool = False,
    ) -> None:
        self.hooks_config = hooks_config
        self.install_global = install_global
        self._agent: Optional[Any] = None

    def configure_agent(self, agent: Any) -> None:
        self._agent = agent
        if self.install_global and self.hooks_config is not None:
            from agentica.shell_hooks.egress import install_hook_egress

            install_hook_egress(self.hooks_config)

    async def on_event(self, state: "RunState", event: Any) -> None:
        raw_type = (
            event.get("type")
            if isinstance(event, dict)
            else getattr(event, "type", None)
        )
        if not isinstance(raw_type, str):
            return
        shell_event = _EVENT_NAME_MAP.get(raw_type)
        if shell_event is None:
            return

        payload = (
            dict(event)
            if isinstance(event, dict)
            else (event.to_dict() if hasattr(event, "to_dict") else {})
        )
        target_agent = getattr(state, "_target_agent", None) or self._agent
        session_id = getattr(target_agent, "session_id", None)
        work_dir = getattr(target_agent, "work_dir", None)
        run_id = getattr(state, "run_id", None)

        if self.hooks_config is None:
            from agentica.shell_hooks.egress import hook_egress_dispatch

            hook_egress_dispatch(
                shell_event,
                payload,
                session_id=session_id,
                work_dir=work_dir,
                agent=target_agent,
            )
            return

        if not self.hooks_config.effective:
            return

        consumers = self.hooks_config.consumers_for(shell_event)
        if not consumers:
            return

        try:
            from agentica.shell_hooks.egress import NOTICE_PROCESS_TIMEOUT_SECONDS
            from agentica.shell_hooks.process import HookProcess
            from agentica.shell_hooks.protocol import build_payload

            doc = build_payload(
                shell_event,
                session_id=session_id,
                work_dir=work_dir,
                run_id=run_id,
                prompt=payload.get("prompt"),
                extra={k: v for k, v in payload.items() if k != "prompt"},
            )
            for consumer in consumers:
                process = HookProcess(consumer.command, doc)
                if process.start():
                    threading.Thread(
                        target=process.wait,
                        args=(NOTICE_PROCESS_TIMEOUT_SECONDS,),
                        name="agentica-middleware-shell-hook",
                        daemon=True,
                    ).start()
        except Exception as exc:
            logger.debug(
                f"ShellHookMiddleware dispatch failed for {shell_event}: {exc}"
            )


__all__ = ["ShellHookMiddleware"]
