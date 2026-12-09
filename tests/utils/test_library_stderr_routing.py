"""Library noise must stay out of the process stderr (the TUI's user window).

``warnings.warn`` and a third-party ``logging`` record with no root handler both
end up on stderr, which ``patch_stdout`` renders above the prompt — so they look
like something the agent printed. ``route_library_stderr_to_log`` sends them to
the log file instead.
"""
import logging
import warnings

import pytest

from agentica.utils import log as log_module
from agentica.utils.log import logger, route_library_stderr_to_log


@pytest.fixture
def routed(tmp_path):
    """Install the routing with a file handler, then restore global logging state."""
    root = logging.getLogger()
    saved_root_handlers = list(root.handlers)
    saved_showwarning = warnings.showwarning
    saved_flag = log_module._warnings_routed
    saved_logger_handlers = list(logger.handlers)

    log_file = tmp_path / "routed.log"
    file_handler = logging.FileHandler(log_file, delay=False)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logger.addHandler(file_handler)
    # The TUI removes console handlers; mirror that so a leak would be visible.
    for handler in list(logger.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)

    log_module._warnings_routed = False
    route_library_stderr_to_log()
    try:
        yield log_file
    finally:
        for handler in list(logger.handlers):
            if handler not in saved_logger_handlers:
                logger.removeHandler(handler)
                handler.close()
        for handler in list(root.handlers):
            if handler not in saved_root_handlers:
                root.removeHandler(handler)
        warnings.showwarning = saved_showwarning
        log_module._warnings_routed = saved_flag


def _read(path) -> str:
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            handler.flush()
    return path.read_text(encoding="utf-8")


def test_warning_goes_to_log_file_not_stderr(routed, capsys):
    warnings.warn("probe warning", UserWarning, stacklevel=1)

    captured = capsys.readouterr()
    assert "probe warning" not in captured.err
    assert "UserWarning" in _read(routed)
    assert "probe warning" in _read(routed)


def test_third_party_warning_record_goes_to_log_file_not_stderr(routed, capsys):
    logging.getLogger("probe.thirdparty").warning("probe record")

    captured = capsys.readouterr()
    assert "probe record" not in captured.err
    assert "probe record" in _read(routed)


def test_third_party_info_record_is_not_forwarded(routed):
    """Parity with ``logging.lastResort``: only WARNING and above were on stderr."""
    logging.getLogger("probe.thirdparty").info("probe info record")

    assert "probe info record" not in _read(routed)


def test_routing_is_idempotent(routed):
    root = logging.getLogger()
    before = [h for h in root.handlers if type(h).__name__ == "_RootForwardHandler"]
    route_library_stderr_to_log()
    after = [h for h in root.handlers if type(h).__name__ == "_RootForwardHandler"]

    assert len(before) == 1
    assert len(after) == 1
