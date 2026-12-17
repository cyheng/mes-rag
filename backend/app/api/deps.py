"""Shared process-wide singletons, preview helpers, and in-process fallback runners for API routes."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import HTTPException, Response

from app.core.config import AppSettings, get_settings
from app.core.db import run_db
from app.core.logging import get_logger
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.preview import (
    DocumentNotFoundError,
    PreviewConversionError,
    SourceFileMissingError,
    UnsupportedPreviewFormatError,
    ensure_preview_pdf as preview_ensure_preview_pdf,
    load_chunk_for_highlight as preview_load_chunk_for_highlight,
    resolve_doc_source_file as preview_resolve_doc_source_file,
)
from app.ingestion.runner import run_document_ingest_job
from app.ingestion.vlm_pipeline import backfill_document_vlm
from app.llm_gateway.model_gateway import ModelGateway
from app.workers.dispatcher import DispatchResult
from app.workers.progress import emit_job_progress

logger = get_logger(__name__)

_gateway: ModelGateway | None = None

# Only serializes local single-process development fallback; never rely on this
# across multiple uvicorn workers, gunicorn workers, or container replicas.
_upload_parse_lock = asyncio.Lock()
_shared_parser = None


def apply_dispatch_headers(response: Response, result: DispatchResult) -> None:
    """Expose dispatch mode/degradation to clients via ASCII-only response headers."""
    response.headers["X-Dispatch-Mode"] = result.dispatch_mode
    if result.degraded:
        response.headers["X-Dispatch-Degraded"] = "true"
    if result.warning_code:
        response.headers["X-Dispatch-Warning"] = result.warning_code


def _refuse_in_process_when_always(settings: AppSettings, caller: str) -> None:
    if settings.arq_dispatch_mode == "always":
        logger.error("In-process fallback forbidden in %s when ARQ_DISPATCH_MODE=always", caller)
        raise RuntimeError("In-process fallback is forbidden when ARQ_DISPATCH_MODE=always")


def get_app_settings() -> AppSettings:
    """FastAPI dependency returning cached AppSettings (overridable via app.dependency_overrides)."""
    return get_settings()


def get_gateway() -> ModelGateway:
    """Return the process-wide ModelGateway singleton so per-role asyncio.Semaphore limits take effect."""
    global _gateway
    if _gateway is None:
        _gateway = ModelGateway(get_settings())
    return _gateway


def init_gateway(settings: AppSettings | None = None) -> ModelGateway:
    global _gateway
    _gateway = ModelGateway(settings or get_settings())
    return _gateway


async def reload_gateway(settings: AppSettings) -> None:
    if _gateway is not None:
        await _gateway.reload(settings)


async def close_gateway() -> None:
    global _gateway
    if _gateway is not None:
        await _gateway.close()
        _gateway = None


def reset_shared_parser() -> None:
    global _shared_parser
    _shared_parser = None


def resolve_doc_source_file(doc_id: str) -> tuple[Path, str, str, str]:
    try:
        return preview_resolve_doc_source_file(doc_id, get_settings())
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="文档不存在") from exc
    except SourceFileMissingError as exc:
        raise HTTPException(status_code=404, detail="本地原文件未找到或已被移动") from exc


async def aresolve_doc_source_file(doc_id: str) -> tuple[Path, str, str, str]:
    return await run_db(resolve_doc_source_file, doc_id)


async def ensure_preview_pdf(doc_id: str) -> tuple[Path, str]:
    """Resolve or lazily convert/cache a high-fidelity PDF for PDF/PPTX/DOCX preview."""
    try:
        return await preview_ensure_preview_pdf(doc_id, get_settings())
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="文档不存在") from exc
    except SourceFileMissingError as exc:
        raise HTTPException(status_code=404, detail="本地原文件未找到或已被移动") from exc
    except UnsupportedPreviewFormatError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PreviewConversionError as exc:
        raise HTTPException(status_code=500, detail=f"文档预览转换失败：{exc}") from exc


def load_chunk_for_highlight(doc_id: str, chunk_id: int) -> tuple[str, int | None, int | None]:
    return preview_load_chunk_for_highlight(doc_id, chunk_id, get_settings())


async def process_uploaded_batch(
    saved_items: list[tuple[Path, str, str, str]],
    vlm_enabled: bool,
    render_pages: bool,
    auto_summary: bool,
    vlm_budget_limit: int,
    force: bool = False,
) -> None:
    """In-process fallback batch runner sharing the exact same job runner as ARQ parse_worker."""
    global _shared_parser
    settings = get_settings()
    _refuse_in_process_when_always(settings, "process_uploaded_batch")
    logger.warning(
        "Running %d job(s) in-process (pid=%d, arq_dispatch_mode=%s)",
        len(saved_items),
        os.getpid(),
        settings.arq_dispatch_mode,
    )
    async with _upload_parse_lock:
        if _shared_parser is None:
            from app.ingestion.docling_parser import LocalDoclingParser

            _shared_parser = LocalDoclingParser(
                do_ocr=settings.parser.docling_do_ocr,
                do_table_structure=settings.parser.docling_do_table_structure,
                device=settings.parser.docling_device,
                num_threads=settings.parser.docling_num_threads,
                batch_size=settings.parser.docling_batch_size,
                page_chunk_size=settings.parser.docling_page_chunk_size,
            )
        gw = get_gateway()
        pipe = IngestionPipeline(settings=settings, gateway=gw, parser=_shared_parser, use_batch_db_insert=True)
        for fp, cat, rel, job_id in saved_items:
            await run_document_ingest_job(
                job_id=job_id,
                file_path=fp,
                category=cat,
                pipeline=pipe,
                gateway=gw,
                settings=settings,
                vlm_enabled=vlm_enabled,
                vlm_budget_limit=vlm_budget_limit,
                force=force,
                rel_path=rel,
                render_pages=render_pages,
                auto_summary=auto_summary,
            )


async def run_lightweight_vlm_backfill(doc_id: str, fp: Path, job_id: str, budget_limit: int) -> None:
    settings = get_settings()
    _refuse_in_process_when_always(settings, "run_lightweight_vlm_backfill")
    logger.warning(
        "Running %d job(s) in-process (pid=%d, arq_dispatch_mode=%s)",
        1,
        os.getpid(),
        settings.arq_dispatch_mode,
    )
    try:
        await emit_job_progress(job_id, "running", "vlm_backfill", 30, {"file_name": fp.name, "doc_id": doc_id}, settings=settings)
        res = await backfill_document_vlm(doc_id, fp, settings=settings, gateway=get_gateway(), budget_limit=budget_limit)
        await emit_job_progress(job_id, "succeeded", "ready", 100, {"file_name": fp.name, "doc_id": doc_id, **res}, settings=settings)
    except Exception as exc:
        await emit_job_progress(job_id, "failed", "failed", 100, {"file_name": fp.name, "doc_id": doc_id}, error_message=str(exc), settings=settings)
