# -*- coding: utf-8 -*-
"""Presence check for the optional ``mcp`` SDK (``pip install agentica[mcp]``)."""
import importlib.util

MISSING_SDK_MESSAGE = (
    "agentica.mcp requires the [mcp] extras. Install with:\n\n"
    "    pip install agentica[mcp]\n"
)


def require_mcp_sdk() -> None:
    """Raise ImportError with the install hint when the SDK is not installed."""
    if importlib.util.find_spec("mcp") is None:
        raise ImportError(MISSING_SDK_MESSAGE)
