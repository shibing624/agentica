# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ShellToolset — semantic SDK v2 wrapper over BuiltinExecuteTool.
"""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from agentica.tools.builtin.execute_tool import BuiltinExecuteTool
from agentica.toolsets.file import _resolve_sandbox_config

if TYPE_CHECKING:
    from agentica.sandbox.policy import SandboxPolicy
    from agentica.tools.background_processes import BackgroundProcessRegistry


class ShellToolset(BuiltinExecuteTool):
    """Shell command execution toolset exposing ``execute``.

    Thin semantic wrapper around :class:`BuiltinExecuteTool` that also accepts
    ``sandbox_policy: SandboxPolicy`` alongside legacy ``sandbox_config``.
    """

    def __init__(
        self,
        work_dir: Optional[str] = None,
        timeout: int = 120,
        max_output_length: int = 20000,
        sandbox_policy: Optional["SandboxPolicy"] = None,
        sandbox_config: Optional[Any] = None,
        background_process_registry: Optional["BackgroundProcessRegistry"] = None,
        max_foreground_timeout: int = 600,
    ):
        resolved_cfg = _resolve_sandbox_config(sandbox_policy, sandbox_config)
        super().__init__(
            work_dir=work_dir,
            timeout=timeout,
            max_output_length=max_output_length,
            sandbox_config=resolved_cfg,
            background_process_registry=background_process_registry,
            max_foreground_timeout=max_foreground_timeout,
        )


__all__ = ["ShellToolset"]
