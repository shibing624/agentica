# -*- coding: utf-8 -*-
"""Multi-format attachment parser for AgentIF-OneDay LLM-as-a-Judge.

Aligns with the official xbench-ai/AgentIF-OneDay attachment parsing pipeline:
- Documents: PDF, DOCX, PPTX, XLSX/XLS, CSV
- Web: HTML rendered via Playwright headless Chromium to PNG screenshots (plus text fallback)
- Images: PNG, JPG/JPEG, WEBP, GIF, BMP resized and base64-encoded for multimodal judge
- Archives: ZIP recursively inspected (text + contained HTML screenshots)
- Notebooks & Code/Text: .ipynb, .py, .js, .ts, .md, .txt, .json, .svg, .srt, etc.
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

MAX_TEXT_CHARS_PER_FILE = 40_000
MAX_IMAGE_LONG_EDGE = 1600
MAX_ZIP_FILES = 30
MAX_HTML_SCREENSHOTS = 6

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
HTML_EXTENSIONS = {".html", ".htm"}
ARCHIVE_EXTENSIONS = {".zip"}
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".json", ".jsonl", ".yaml", ".yml", ".toml",
    ".xml", ".svg", ".srt", ".vtt", ".tex", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".css", ".scss", ".java", ".c", ".cpp", ".h", ".go", ".rs", ".sh", ".sql",
    ".r", ".rb", ".php", ".ini", ".cfg", ".log", ".tsv",
}


@dataclass
class ImagePayload:
    filename: str
    mime_type: str
    base64_data: str


@dataclass
class ParsedAttachment:
    filename: str
    text_content: str = ""
    images: List[ImagePayload] = field(default_factory=list)


def _truncate(text: str, limit: int = MAX_TEXT_CHARS_PER_FILE) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - limit
    return f"{text[:half]}\n\n... [{omitted} chars omitted] ...\n\n{text[-half:]}"


def _encode_image_bytes(raw: bytes, filename: str) -> Optional[ImagePayload]:
    """Normalize image bytes to PNG/JPEG within MAX_IMAGE_LONG_EDGE."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            if max(width, height) > MAX_IMAGE_LONG_EDGE:
                scale = MAX_IMAGE_LONG_EDGE / float(max(width, height))
                img = img.resize(
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    Image.Resampling.LANCZOS,
                )
            buf = io.BytesIO()
            if img.mode in ("RGBA", "LA", "P"):
                img.save(buf, format="PNG", optimize=True)
                mime = "image/png"
            else:
                img.convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
                mime = "image/jpeg"
            return ImagePayload(
                filename=filename,
                mime_type=mime,
                base64_data=base64.b64encode(buf.getvalue()).decode("ascii"),
            )
    except Exception:
        ext = Path(filename).suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
        return ImagePayload(
            filename=filename,
            mime_type=mime,
            base64_data=base64.b64encode(raw).decode("ascii"),
        )


def _parse_pdf_bytes(raw: bytes) -> str:
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    parts: List[str] = [f"[PDF with {len(reader.pages)} page(s)]"]
    for idx, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            parts.append(f"--- Page {idx} ---\n{txt}")
    return _truncate("\n\n".join(parts))


def _parse_docx_bytes(raw: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(raw))
    parts: List[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for t_idx, table in enumerate(doc.tables, 1):
        rows = []
        for row in table.rows:
            rows.append(" | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells))
        if rows:
            parts.append(f"[Table {t_idx}]\n" + "\n".join(rows))
    return _truncate("\n\n".join(parts))


def _parse_pptx_bytes(raw: bytes) -> str:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(raw))
    parts: List[str] = [f"[PPTX with {len(prs.slides)} slide(s)]"]
    for idx, slide in enumerate(prs.slides, 1):
        slide_lines: List[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    slide_lines.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    slide_lines.append(
                        " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
                    )
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_lines.append(f"[Notes] {notes}")
        parts.append(f"--- Slide {idx} ---\n" + "\n".join(slide_lines))
    return _truncate("\n\n".join(parts))


def _parse_xlsx_bytes(raw: bytes) -> str:
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(raw), data_only=True, read_only=True)
    parts: List[str] = []
    for name in wb.sheetnames:
        ws = wb[name]
        rows: List[str] = []
        for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
            if row_idx >= 250:
                rows.append("... [sheet truncated at 250 rows] ...")
                break
            if any(cell is not None for cell in row):
                rows.append(" | ".join("" if c is None else str(c) for c in row))
        parts.append(f"--- Sheet: {name} ---\n" + "\n".join(rows))
    wb.close()
    return _truncate("\n\n".join(parts))


def _parse_csv_bytes(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    lines: List[str] = []
    for idx, row in enumerate(reader):
        if idx >= 300:
            lines.append("... [CSV truncated at 300 rows] ...")
            break
        lines.append(" | ".join(row))
    return _truncate("\n".join(lines))


def _parse_ipynb_bytes(raw: bytes) -> str:
    nb = json.loads(raw.decode("utf-8", errors="replace"))
    parts: List[str] = []
    for idx, cell in enumerate(nb.get("cells", []), 1):
        ctype = cell.get("cell_type", "code")
        src = "".join(cell.get("source", []))
        parts.append(f"--- Cell {idx} ({ctype}) ---\n{src}")
    return _truncate("\n\n".join(parts))


def _parse_html_text(raw: bytes) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw.decode("utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return _truncate(text)


async def _render_html_screenshot(html_path: Path) -> Optional[ImagePayload]:
    """Render a local HTML file to a full-page PNG screenshot using Playwright."""
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            try:
                page = await browser.new_page(viewport={"width": 1280, "height": 900})
                await page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=15_000)
                await page.wait_for_timeout(500)
                png_bytes = await page.screenshot(full_page=True, type="png")
            finally:
                await browser.close()
        return _encode_image_bytes(png_bytes, f"{html_path.name}.png")
    except Exception:
        return None


def _parse_bytes_sync(raw: bytes, filename: str, ext: str) -> str:
    if ext == ".pdf":
        return _parse_pdf_bytes(raw)
    if ext == ".docx":
        return _parse_docx_bytes(raw)
    if ext == ".pptx":
        return _parse_pptx_bytes(raw)
    if ext in (".xlsx", ".xlsm"):
        return _parse_xlsx_bytes(raw)
    if ext == ".csv":
        return _parse_csv_bytes(raw)
    if ext == ".ipynb":
        return _parse_ipynb_bytes(raw)
    if ext in HTML_EXTENSIONS:
        return _parse_html_text(raw)
    if ext in TEXT_EXTENSIONS:
        return _truncate(raw.decode("utf-8", errors="replace"))
    # Fallback: try UTF-8 text if mostly printable, otherwise report binary metadata.
    sample = raw[:2048]
    if b"\x00" not in sample:
        return _truncate(raw.decode("utf-8", errors="replace"))
    return f"[Binary file: {filename}, {len(raw)} bytes]"


async def parse_attachment(
    path: Path,
    *,
    render_html: bool = False,
    include_images: bool = False,
) -> ParsedAttachment:
    """Parse one local attachment file into text and optional multimodal images."""
    filename = path.name
    ext = path.suffix.lower()
    raw = await asyncio.to_thread(path.read_bytes)

    if ext in IMAGE_EXTENSIONS:
        images: List[ImagePayload] = []
        if include_images:
            payload = await asyncio.to_thread(_encode_image_bytes, raw, filename)
            if payload is not None:
                images.append(payload)
        return ParsedAttachment(
            filename=filename,
            text_content=f"[Image file: {filename}, {len(raw)} bytes]",
            images=images,
        )

    if ext in HTML_EXTENSIONS:
        text = await asyncio.to_thread(_parse_html_text, raw)
        images = []
        if render_html and include_images:
            shot = await _render_html_screenshot(path)
            if shot is not None:
                images.append(shot)
        return ParsedAttachment(filename=filename, text_content=text, images=images)

    if ext in ARCHIVE_EXTENSIONS:
        return await _parse_zip(path, raw, include_images=include_images)

    text = await asyncio.to_thread(_parse_bytes_sync, raw, filename, ext)
    return ParsedAttachment(filename=filename, text_content=text)


async def _parse_zip(path: Path, raw: bytes, *, include_images: bool) -> ParsedAttachment:
    parts: List[str] = [f"[ZIP archive: {path.name}]"]
    images: List[ImagePayload] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
        parts.append(f"Contains {len(infos)} file(s): " + ", ".join(i.filename for i in infos[:40]))
        for info in infos[:MAX_ZIP_FILES]:
            inner_ext = Path(info.filename).suffix.lower()
            inner_bytes = zf.read(info)
            if inner_ext in IMAGE_EXTENSIONS and include_images and len(images) < MAX_HTML_SCREENSHOTS:
                payload = await asyncio.to_thread(_encode_image_bytes, inner_bytes, info.filename)
                if payload is not None:
                    images.append(payload)
                parts.append(f"=== {info.filename} ===\n[Image: {len(inner_bytes)} bytes]")
            else:
                try:
                    content = await asyncio.to_thread(
                        _parse_bytes_sync, inner_bytes, info.filename, inner_ext
                    )
                except Exception as exc:
                    content = f"[Parse error: {exc}]"
                parts.append(f"=== {info.filename} ===\n{_truncate(content, 8000)}")
    return ParsedAttachment(
        filename=path.name,
        text_content=_truncate("\n\n".join(parts)),
        images=images,
    )
