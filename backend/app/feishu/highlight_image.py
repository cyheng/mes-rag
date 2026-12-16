"""Render a highlighted PDF citation page as PNG/JPEG for Feishu, falling back to text excerpts on error."""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pymupdf as fitz
from PIL import Image

from app.core.config import AppSettings, get_settings
from app.core.logging import get_logger
from app.ingestion.highlighter import locate_and_highlight_pdf
from app.ingestion.preview import ensure_preview_pdf, load_chunk_for_highlight

logger = get_logger(__name__)

MAX_FEISHU_UPLOAD_BYTES = 8_500_000  # below Feishu's 10MB hard limit with margin
MAX_MARKDOWN_EXCERPT_CHARS = 600
PREVIEW_PDF_TIMEOUT_SEC = 130.0
LOCATE_HIGHLIGHT_TIMEOUT_SEC = 30.0
RASTERIZE_PAGE_TIMEOUT_SEC = 30.0


@dataclass(frozen=True)
class HighlightRenderResult:
    mode: Literal["image", "markdown_excerpt", "failed"]
    image_bytes: bytes | None = None
    image_ext: str = "png"
    matched_page: int | None = None
    total_pages: int = 0
    hit_count: int = 0
    has_diagram_box: bool = False
    excerpt_text: str = ""
    error: str = ""


def _excerpt_from_snippet(snippet: str, limit: int = MAX_MARKDOWN_EXCERPT_CHARS) -> str:
    text = (snippet or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _page_from_locator(locator: str) -> int | None:
    m = re.search(r"(?:P\.?\s*|Slide\s*)(\d+)", locator or "", re.IGNORECASE)
    if m:
        try:
            return max(1, int(m.group(1)))
        except ValueError:
            return None
    return None


def _render_page_bytes_with_count(pdf_source: bytes | Path, page_no: int, dpi: int) -> tuple[bytes, int, int]:
    if isinstance(pdf_source, Path):
        doc = fitz.open(str(pdf_source))
    else:
        doc = fitz.open(stream=pdf_source, filetype="pdf")
    try:
        total = len(doc)
        if total == 0:
            raise ValueError("empty pdf")
        idx = max(0, min(total - 1, page_no - 1))
        page = doc[idx]
        scale = dpi / 72.0
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False, annots=True)
        return bytes(pix.tobytes("png")), idx + 1, total
    finally:
        doc.close()


def _render_page_bytes(pdf_bytes: bytes, page_no: int, dpi: int) -> bytes:
    raw, _, _ = _render_page_bytes_with_count(pdf_bytes, page_no, dpi)
    return raw


def _count_pdf_pages(pdf_path: Path) -> int:
    doc = fitz.open(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def _to_jpeg(png_bytes: bytes, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    with Image.open(io.BytesIO(png_bytes)) as im:
        im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


async def render_citation_highlight_image(
    citation: dict[str, Any],
    query: str,
    answer: str,
    settings: AppSettings | None = None,
    dpi: int = 150,
) -> HighlightRenderResult:
    s = settings or get_settings()
    doc_name = str(citation.get("doc_name") or "")
    snippet = str(citation.get("snippet") or "")
    excerpt = _excerpt_from_snippet(snippet)

    if doc_name.lower().endswith(".md"):
        return HighlightRenderResult(mode="markdown_excerpt", excerpt_text=excerpt)

    doc_id = str(citation.get("doc_id") or "")
    try:
        chunk_id = int(citation.get("chunk_id"))
    except (TypeError, ValueError):
        chunk_id = 0

    try:
        preview_pdf, _ = await asyncio.wait_for(
            ensure_preview_pdf(doc_id, s),
            timeout=PREVIEW_PDF_TIMEOUT_SEC,
        )
    except Exception as exc:
        logger.warning("Feishu preview pdf unavailable for doc %s: %s", doc_id, type(exc).__name__)
        return HighlightRenderResult(mode="failed", excerpt_text=excerpt, error=str(exc))

    content = snippet
    p_start = _page_from_locator(str(citation.get("locator_label") or ""))
    p_end = p_start
    if chunk_id:
        try:
            c_text, c_start, c_end = await asyncio.to_thread(load_chunk_for_highlight, doc_id, chunk_id, s)
            if c_text:
                content = c_text
            if c_start is not None:
                p_start = c_start
            if c_end is not None:
                p_end = c_end
        except Exception as exc:
            logger.debug("Fallback to citation snippet because chunk lookup failed (%s/%s): %s", doc_id, chunk_id, exc)

    try:
        res = await asyncio.wait_for(
            asyncio.to_thread(
                locate_and_highlight_pdf,
                Path(preview_pdf),
                content,
                p_start,
                p_end,
                query or "",
                answer or "",
                True,
            ),
            timeout=LOCATE_HIGHLIGHT_TIMEOUT_SEC,
        )
    except Exception as exc:
        logger.warning("Feishu highlight render failed for doc %s: %s", doc_id, type(exc).__name__)
        return HighlightRenderResult(mode="failed", excerpt_text=excerpt, error=str(exc))

    matched_page = int(res.get("matched_page") or 1)
    pdf_bytes = res.get("pdf_bytes")
    if not pdf_bytes:
        return HighlightRenderResult(
            mode="failed",
            matched_page=matched_page,
            hit_count=int(res.get("hit_count") or 0),
            has_diagram_box=bool(res.get("has_diagram_box")),
            excerpt_text=excerpt,
            error="pdf_bytes missing",
        )

    image_bytes: bytes | None = None
    image_ext = "png"
    actual_page = matched_page
    total_pages = 0
    for try_dpi in (max(36, int(dpi)), 120, 96):
        try:
            candidate, actual_page, total_pages = await asyncio.wait_for(
                asyncio.to_thread(_render_page_bytes_with_count, pdf_bytes, matched_page, try_dpi),
                timeout=RASTERIZE_PAGE_TIMEOUT_SEC,
            )
        except Exception as exc:
            logger.warning("Feishu page rasterize failed: %s", type(exc).__name__)
            continue
        if len(candidate) <= MAX_FEISHU_UPLOAD_BYTES:
            image_bytes = candidate
            break
        try:
            jpg = await asyncio.wait_for(
                asyncio.to_thread(_to_jpeg, candidate, 85),
                timeout=RASTERIZE_PAGE_TIMEOUT_SEC,
            )
        except Exception as exc:
            logger.warning("Feishu page jpeg conversion failed: %s", type(exc).__name__)
            continue
        if len(jpg) <= MAX_FEISHU_UPLOAD_BYTES:
            image_bytes = jpg
            image_ext = "jpg"
            break

    if image_bytes is None:
        return HighlightRenderResult(
            mode="failed",
            matched_page=actual_page,
            total_pages=total_pages,
            hit_count=int(res.get("hit_count") or 0),
            has_diagram_box=bool(res.get("has_diagram_box")),
            excerpt_text=excerpt,
            error="rendered image exceeds feishu upload limit",
        )

    return HighlightRenderResult(
        mode="image",
        image_bytes=image_bytes,
        image_ext=image_ext,
        matched_page=actual_page,
        total_pages=total_pages,
        hit_count=int(res.get("hit_count") or 0),
        has_diagram_box=bool(res.get("has_diagram_box")),
        excerpt_text=excerpt,
    )


async def get_document_page_count(
    doc_id: str,
    settings: AppSettings | None = None,
) -> int:
    """Return total page count of a document's preview PDF (0 if unavailable)."""
    if not doc_id:
        return 0
    s = settings or get_settings()
    try:
        preview_pdf, _ = await asyncio.wait_for(
            ensure_preview_pdf(doc_id, s),
            timeout=PREVIEW_PDF_TIMEOUT_SEC,
        )
        return await asyncio.wait_for(
            asyncio.to_thread(_count_pdf_pages, Path(preview_pdf)),
            timeout=RASTERIZE_PAGE_TIMEOUT_SEC,
        )
    except Exception as exc:
        logger.warning("Feishu page count lookup failed for doc %s: %s", doc_id, type(exc).__name__)
        return 0


async def render_document_page_image(
    doc_id: str,
    page_no: int,
    settings: AppSettings | None = None,
    dpi: int = 150,
) -> HighlightRenderResult:
    """Render an arbitrary page of a document's preview PDF without re-running highlighting."""
    if not doc_id:
        return HighlightRenderResult(mode="failed", error="doc_id missing")
    s = settings or get_settings()
    try:
        preview_pdf, _ = await asyncio.wait_for(
            ensure_preview_pdf(doc_id, s),
            timeout=PREVIEW_PDF_TIMEOUT_SEC,
        )
    except Exception as exc:
        logger.warning("Feishu preview pdf unavailable for doc %s: %s", doc_id, type(exc).__name__)
        return HighlightRenderResult(mode="failed", error=str(exc))

    image_bytes: bytes | None = None
    image_ext = "png"
    actual_page = max(1, int(page_no))
    total_pages = 0
    for try_dpi in (max(36, int(dpi)), 120, 96):
        try:
            candidate, actual_page, total_pages = await asyncio.wait_for(
                asyncio.to_thread(_render_page_bytes_with_count, Path(preview_pdf), actual_page, try_dpi),
                timeout=RASTERIZE_PAGE_TIMEOUT_SEC,
            )
        except Exception as exc:
            logger.warning("Feishu page rasterize failed: %s", type(exc).__name__)
            continue
        if len(candidate) <= MAX_FEISHU_UPLOAD_BYTES:
            image_bytes = candidate
            break
        try:
            jpg = await asyncio.wait_for(
                asyncio.to_thread(_to_jpeg, candidate, 85),
                timeout=RASTERIZE_PAGE_TIMEOUT_SEC,
            )
        except Exception as exc:
            logger.warning("Feishu page jpeg conversion failed: %s", type(exc).__name__)
            continue
        if len(jpg) <= MAX_FEISHU_UPLOAD_BYTES:
            image_bytes = jpg
            image_ext = "jpg"
            break

    if image_bytes is None:
        return HighlightRenderResult(
            mode="failed",
            matched_page=actual_page,
            total_pages=total_pages,
            error="rendered page image exceeds feishu upload limit",
        )

    return HighlightRenderResult(
        mode="image",
        image_bytes=image_bytes,
        image_ext=image_ext,
        matched_page=actual_page,
        total_pages=total_pages,
    )


def excerpt_for_citation(citation: dict[str, Any]) -> str:
    """Return a plain-text excerpt for .md sources or render-failure fallbacks."""
    return _excerpt_from_snippet(str(citation.get("snippet") or ""))
