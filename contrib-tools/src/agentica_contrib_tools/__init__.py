# -*- coding: utf-8 -*-
"""Community and third-party integration tools for Agentica.

All exports are resolved lazily via ``__getattr__`` so ``import agentica_contrib_tools``
stays fast and never eagerly imports optional third-party dependencies.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "1.6.6"

_LAZY_ATTRS: dict[str, str] = {
    "AirflowTool": "agentica_contrib_tools.airflow_tool",
    "ApifyTool": "agentica_contrib_tools.apify_tool",
    "ArxivTool": "agentica_contrib_tools.arxiv_tool",
    "CodeTool": "agentica_contrib_tools.code_tool",
    "CogVideoTool": "agentica_contrib_tools.cogvideo_tool",
    "CogViewTool": "agentica_contrib_tools.cogview_tool",
    "DalleTool": "agentica_contrib_tools.dalle_tool",
    "DblpTool": "agentica_contrib_tools.dblp_tool",
    "E2BExecuteTool": "agentica_contrib_tools.e2b_tool",
    "HackerNewsTool": "agentica_contrib_tools.hackernews_tool",
    "JinaTool": "agentica_contrib_tools.jina_tool",
    "MemoriTool": "agentica_contrib_tools.memori_tool",
    "NewspaperTool": "agentica_contrib_tools.newspaper_tool",
    "ResendTools": "agentica_contrib_tools.resend_tools",
    "RunNbCodeTool": "agentica_contrib_tools.run_nb_code_tool",
    "RunNbCodeWrapper": "agentica_contrib_tools.run_nb_code_tool",
    "SQLTool": "agentica_contrib_tools.sql_tool",
    "VideoAnalysisTool": "agentica_contrib_tools.video_analysis_tool",
    "VideoDownloaderTool": "agentica_contrib_tools.video_download_tool",
    "capture_screenshot": "agentica_contrib_tools.video_download_tool",
    "VolcTtsTool": "agentica_contrib_tools.volc_tts_tool",
    "WeatherTool": "agentica_contrib_tools.weather_tool",
    "WikipediaTool": "agentica_contrib_tools.wikipedia_tool",
    "YFinanceTool": "agentica_contrib_tools.yfinance_tool",
}

if TYPE_CHECKING:
    from agentica_contrib_tools.airflow_tool import AirflowTool  # noqa: F401
    from agentica_contrib_tools.apify_tool import ApifyTool  # noqa: F401
    from agentica_contrib_tools.arxiv_tool import ArxivTool  # noqa: F401
    from agentica_contrib_tools.code_tool import CodeTool  # noqa: F401
    from agentica_contrib_tools.cogvideo_tool import CogVideoTool  # noqa: F401
    from agentica_contrib_tools.cogview_tool import CogViewTool  # noqa: F401
    from agentica_contrib_tools.dalle_tool import DalleTool  # noqa: F401
    from agentica_contrib_tools.dblp_tool import DblpTool  # noqa: F401
    from agentica_contrib_tools.e2b_tool import E2BExecuteTool  # noqa: F401
    from agentica_contrib_tools.hackernews_tool import HackerNewsTool  # noqa: F401
    from agentica_contrib_tools.jina_tool import JinaTool  # noqa: F401
    from agentica_contrib_tools.memori_tool import MemoriTool  # noqa: F401
    from agentica_contrib_tools.newspaper_tool import NewspaperTool  # noqa: F401
    from agentica_contrib_tools.resend_tools import ResendTools  # noqa: F401
    from agentica_contrib_tools.run_nb_code_tool import RunNbCodeTool, RunNbCodeWrapper  # noqa: F401
    from agentica_contrib_tools.sql_tool import SQLTool  # noqa: F401
    from agentica_contrib_tools.video_analysis_tool import VideoAnalysisTool  # noqa: F401
    from agentica_contrib_tools.video_download_tool import VideoDownloaderTool, capture_screenshot  # noqa: F401
    from agentica_contrib_tools.volc_tts_tool import VolcTtsTool  # noqa: F401
    from agentica_contrib_tools.weather_tool import WeatherTool  # noqa: F401
    from agentica_contrib_tools.wikipedia_tool import WikipediaTool  # noqa: F401
    from agentica_contrib_tools.yfinance_tool import YFinanceTool  # noqa: F401


def __getattr__(name: str):
    mod_path = _LAZY_ATTRS.get(name)
    if mod_path is not None:
        mod = importlib.import_module(mod_path)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__))


__all__ = [
    "__version__",
    *_LAZY_ATTRS.keys(),
]
