# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: One resolution of a model's context window for every surface.

The CLI and the gateway used to read different environment variables and apply
different precedence, so the same session could run with two different windows.
Both the skills catalog (a cached system-prompt prefix) and the compression
threshold follow that number, so a divergence showed up as a cold prefix and as
different auto-compression timing. This module is the one place that answers.
"""
import os
from typing import Any, Mapping, Optional

#: A one-off model for this run (``AGENTICA_MODEL_NAME`` switches it on). The
#: profile's tuning was written for another model and must not carry over.
ONE_OFF_MODEL_ENV = "AGENTICA_MODEL_NAME"
ONE_OFF_WINDOW_ENV = "AGENTICA_MODEL_MAX_CONTEXT_SIZE"
#: Shared fallback, read by both surfaces when no profile sets a window.
SHARED_WINDOW_ENV = "AGENTICA_CONTEXT_WINDOW"


def _positive_int(raw: Any) -> Optional[int]:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def resolve_context_window(profile: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """The context window every surface must agree on.

    Precedence: the one-off model's own window while ``AGENTICA_MODEL_NAME`` is
    set, then the profile's ``context_window``, then ``AGENTICA_CONTEXT_WINDOW``.
    ``None`` means "not configured": the model falls back to its catalog value.

    An unparsable value is ignored rather than raised: the gateway reads this
    while building its settings and must not fail to start over a typo. The CLI
    still rejects a bad ``AGENTICA_MODEL_MAX_CONTEXT_SIZE`` at launch, because
    ``env_model_override`` validates it before this runs.
    """
    if os.environ.get(ONE_OFF_MODEL_ENV, "").strip():
        return _positive_int(os.environ.get(ONE_OFF_WINDOW_ENV))
    if profile is not None:
        configured = _positive_int(profile.get("context_window"))
        if configured is not None:
            return configured
    return _positive_int(os.environ.get(SHARED_WINDOW_ENV))