"""Source-file lookup, preview PDF conversion, and chunk highlight helpers shared by main.py and feishu."""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.core.config import AppSettings, get_settings
from app.core.db import db_connection, run_db
from app.ingestion.renderer import PageRenderer


class DocumentNotFoundError(FileNotFoundError):
    """Raised when a document id is not present in the documents table."""


class SourceFileMissingError(FileNotFoundError):
    """Raised when a document row exists but the original source file cannot be located."""


class UnsupportedPreviewFormatError(ValueError):
    """Raised when the source file format cannot be converted into a preview PDF."""


class PreviewConversionError(RuntimeError):
    """Raised when LibreOffice fails to convert an office document into PDF."""


def resolve_doc_source_file(
    doc_id: str,
    settings: AppSettings | None = None,
) -> tuple[Path, str, str, str]:
    s = settings or get_settings()
    with db_connection(s.psycopg_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_name, rel_path, source_abs_path, category FROM documents WHERE id = %s;",
                (doc_id,),
            )
            row = cur.fetchone()
            if not row:
                raise DocumentNotFoundError(f"Document not found: {doc_id}")
            fname, rel_path, abs_path, category = row

    if abs_path and Path(abs_path).is_file():
        return Path(abs_path), fname, rel_path, category
    # Configurable fallback search in storage/uploads and optional CORPUS_FALLBACK_DIRS
    for base in (s.storage_root / "uploads", *s.corpus_fallback_dirs):
        cand = base / rel_path
        if cand.is_file():
            return cand, fname, rel_path, category
    raise SourceFileMissingError(f"Source file missing for document {doc_id}")


async def aresolve_doc_source_file(
    doc_id: str,
    settings: AppSettings | None = None,
) -> tuple[Path, str, str, str]:
    return await run_db(resolve_doc_source_file, doc_id, settings)


libreoffice_lock = asyncio.Lock()
PREVIEW_CONVERSION_TIMEOUT_SEC = 120.0


async def ensure_preview_pdf(
    doc_id: str,
    settings: AppSettings | None = None,
) -> tuple[Path, str]:
    """Return the preview PDF path, converting and caching Office files on first access."""
    s = settings or get_settings()
    fp, fname, _, _ = await aresolve_doc_source_file(doc_id, s)
    ext = fp.suffix.lower()

    if ext == ".pdf":
        return fp, fname
    if ext in (".pptx", ".docx", ".ppt", ".doc"):
        cached_pdf = s.storage_root / "docs" / doc_id / "preview.pdf"
        if not (cached_pdf.is_file() and cached_pdf.stat().st_size > 0):
            renderer = PageRenderer(
                s.parser.libreoffice_bin,
                convert_timeout_sec=PREVIEW_CONVERSION_TIMEOUT_SEC,
            )
            async with libreoffice_lock:
                if not (cached_pdf.is_file() and cached_pdf.stat().st_size > 0):
                    try:
                        await asyncio.wait_for(
                            asyncio.to_thread(renderer.convert_office_to_pdf, fp, cached_pdf),
                            timeout=PREVIEW_CONVERSION_TIMEOUT_SEC,
                        )
                    except TimeoutError as exc:
                        raise PreviewConversionError("转预览 PDF 超时，请稍后再试") from exc
                    except Exception as exc:
                        raise PreviewConversionError(str(exc)) from exc
        return cached_pdf, fname
    raise UnsupportedPreviewFormatError(f"格式 {ext} 不支持 PDF 预览")


def load_chunk_for_highlight(
    doc_id: str,
    chunk_id: int,
    settings: AppSettings | None = None,
) -> tuple[str, int | None, int | None]:
    s = settings or get_settings()
    with db_connection(s.psycopg_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT content, page_numbers, primary_page_no FROM chunks WHERE id = %s AND doc_id = %s;",
                (chunk_id, doc_id),
            )
            row = cur.fetchone()
            if not row:
                return "", None, None
            content, page_numbers, primary_page_no = row
            p_start = min(page_numbers) if page_numbers else primary_page_no
            p_end = max(page_numbers) if page_numbers else primary_page_no
            return str(content or ""), p_start, p_end
