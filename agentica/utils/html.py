# -*- coding: utf-8 -*-
"""Shared HTML parsing for the tools that scrape or convert markup.

bs4 raises ``XMLParsedAsHTMLWarning`` whenever an XML document — an RSS feed, a
sitemap, an XHTML page — is handed to an HTML builder. Every caller in agentica
wants exactly that: an HTML parser is the lenient one, it survives the
malformed markup real pages are full of, and the stdlib one needs no extra
dependency. The warning is therefore pure noise, and left alone it reaches
``sys.stderr`` — which the interactive TUI renders into the user's window.
Silencing it here means every caller gets it, instead of each one remembering
to wrap its own call.

bs4 stays a lazy import: ``url_crawler_tool`` deliberately defers it so that
importing the builtin tools does not pay for bs4's builders, and this module is
imported by those tools.
"""
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - annotation only, bs4 must stay lazy
    from bs4 import BeautifulSoup

__all__ = ["parse_html"]


def parse_html(markup: str, parser: str = "html.parser") -> "BeautifulSoup":
    """Parse ``markup`` with an HTML builder, without bs4's XML warning.

    Args:
        markup: The document to parse.
        parser: Any bs4 HTML builder name (``html.parser`` / ``lxml`` /
            ``html5lib``). Defaults to the stdlib one, so no extra dependency.

    Returns:
        The ``bs4.BeautifulSoup`` instance.
    """
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        return BeautifulSoup(markup, parser)
