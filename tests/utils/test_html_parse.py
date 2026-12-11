"""``parse_html`` keeps bs4's XML warning out of stderr and stays lazy."""
import subprocess
import sys
import warnings

import pytest

from agentica.utils.html import parse_html

XML = '<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Feed</title></channel></rss>'
MALFORMED = "<html><body><p>unclosed<div>text</body>"


def _warned(markup: str, parser: str) -> list:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parse_html(markup, parser)
    return [w.category.__name__ for w in caught]


@pytest.mark.parametrize("parser", ["html.parser", "lxml"])
def test_xml_document_does_not_warn(parser):
    assert _warned(XML, parser) == []


def test_returns_a_soup_with_the_document_text():
    soup = parse_html(XML)

    assert soup.get_text(strip=True) == "Feed"


def test_malformed_html_still_parses():
    soup = parse_html(MALFORMED)

    assert "text" in soup.get_text()


def test_importing_the_helper_does_not_import_bs4():
    """url_crawler_tool defers bs4 so importing the builtin tools stays cheap."""
    code = "import sys, agentica.utils.html; print('bs4' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )

    assert out.stdout.strip() == "False"
