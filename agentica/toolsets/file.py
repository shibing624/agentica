# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: FileToolset — semantic SDK v2 wrapper over BuiltinFileTool.
"""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from agentica.tools.builtin.file_tool import BuiltinFileTool

if TYPE_CHECKING:
    from agentica.sandbox.policy import SandboxPolicy


def _resolve_sandbox_config(
    sandbox_policy: Optional["SandboxPolicy"],
    sandbox_config: Optional[Any],
) -> Optional[Any]:
    if sandbox_policy is not None and sandbox_config is not None:
        raise ValueError(
            "Pass either 'sandbox_policy' or 'sandbox_config', not both."
        )
    if sandbox_policy is not None:
        return sandbox_policy.to_sandbox_config()
    return sandbox_config


class FileToolset(BuiltinFileTool):
    """Filesystem toolset exposing ``read_file``, ``write_file``, ``apply_patch``, ``glob``, and ``grep``.

    Thin semantic wrapper around :class:`BuiltinFileTool` that also accepts
    ``sandbox_policy: SandboxPolicy`` alongside legacy ``sandbox_config``.
    """

    def __init__(
        self,
        work_dir: Optional[str] = None,
        max_read_lines: int = 500,
        max_line_length: int = 2000,
        sandbox_policy: Optional["SandboxPolicy"] = None,
        sandbox_config: Optional[Any] = None,
        diagnostics_checker: Optional[Any] = None,
        permission_mode: str = "allow-all",
    ):
        resolved_cfg = _resolve_sandbox_config(sandbox_policy, sandbox_config)
        super().__init__(
            work_dir=work_dir,
            max_read_lines=max_read_lines,
            max_line_length=max_line_length,
            sandbox_config=resolved_cfg,
            diagnostics_checker=diagnostics_checker,
            permission_mode=permission_mode,
        )


__all__ = ["FileToolset"]
