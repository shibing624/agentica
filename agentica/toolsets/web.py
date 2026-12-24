# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: WebToolset — composite Toolset combining web_search and fetch_url.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

from agentica.tools.base import Toolset
from agentica.tools.builtin.web_tools import (
    BuiltinFetchUrlTool,
    BuiltinWebSearchTool,
    SearchFn,
)


class WebToolset(Toolset):
    """Composite web research toolset combining ``web_search`` and ``fetch_url``.

    Wraps :class:`BuiltinWebSearchTool` and :class:`BuiltinFetchUrlTool` without
    duplicating their backend dispatch or crawler logic.
    """

    def __init__(
        self,
        *,
        include_search: bool = True,
        include_fetch: bool = True,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        search_fn: Optional[SearchFn] = None,
        max_content_length: int = 16000,
    ):
        if not include_search and not include_fetch:
            raise ValueError(
                "WebToolset requires at least one of include_search=True or include_fetch=True."
            )
        super().__init__(
            name="web_toolset",
            description="Web search and URL fetching toolset.",
        )
        self._include_search = include_search
        self._include_fetch = include_fetch
        self._provider = provider
        self._api_key = api_key
        self._search_fn = search_fn
        self._max_content_length = max_content_length

        self._search_tool: Optional[BuiltinWebSearchTool] = None
        self._fetch_tool: Optional[BuiltinFetchUrlTool] = None

        if include_search:
            self._search_tool = BuiltinWebSearchTool(
                provider=provider,
                api_key=api_key,
                search_fn=search_fn,
            )
            for fn_name, fn in self._search_tool.functions.items():
                self.functions[fn_name] = fn

        if include_fetch:
            self._fetch_tool = BuiltinFetchUrlTool(
                max_content_length=max_content_length,
            )
            for fn_name, fn in self._fetch_tool.functions.items():
                self.functions[fn_name] = fn

    @property
    def search_tool(self) -> Optional[BuiltinWebSearchTool]:
        """Underlying ``BuiltinWebSearchTool`` instance, if enabled."""
        return self._search_tool

    @property
    def fetch_tool(self) -> Optional[BuiltinFetchUrlTool]:
        """Underlying ``BuiltinFetchUrlTool`` instance, if enabled."""
        return self._fetch_tool

    def get_system_prompt(self) -> Optional[str]:
        parts = []
        for sub in (self._search_tool, self._fetch_tool):
            if sub is not None:
                prompt = sub.get_system_prompt()
                if prompt:
                    parts.append(prompt)
        return "\n\n".join(parts) if parts else None

    async def close(self) -> None:
        for sub in (self._search_tool, self._fetch_tool):
            if sub is not None:
                await sub.close()

    def clone_for_background(self) -> Optional["WebToolset"]:
        bg_search = (
            self._search_tool.clone_for_background()
            if self._search_tool is not None
            else None
        )
        bg_fetch = (
            self._fetch_tool.clone_for_background()
            if self._fetch_tool is not None
            else None
        )
        if self._search_tool is not None and bg_search is None and bg_fetch is None:
            return None

        cloned = WebToolset.__new__(WebToolset)
        Toolset.__init__(
            cloned,
            name=self.name,
            description=self.description,
        )
        cloned._include_search = bg_search is not None
        cloned._include_fetch = bg_fetch is not None
        cloned._provider = self._provider
        cloned._api_key = self._api_key
        cloned._search_fn = None
        cloned._max_content_length = self._max_content_length
        cloned._search_tool = bg_search
        cloned._fetch_tool = bg_fetch
        cloned.functions = OrderedDict()
        for sub in (bg_search, bg_fetch):
            if sub is not None:
                for fn_name, fn in sub.functions.items():
                    if fn_name in self.functions:
                        cloned.functions[fn_name] = fn
        return cloned


__all__ = ["WebToolset"]
