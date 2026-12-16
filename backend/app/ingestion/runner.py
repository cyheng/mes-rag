"""Unified document ingestion job runner shared by ARQ parse_worker and Web in-process fallback."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.core.config import AppSettings
from app.core.db import run_db
from app.core.logging import get_logger
from app.ingestion.pipeline import IngestionPipeline
from app.llm_gateway.model_gateway import ModelGateway
from app.repositories import document_repository as doc_repo
from app.studio.summarizer import generate_document_preview
from app.workers.progress import JobProgressReporter, emit_job_progress

logger = get_logger(__name__)

# Progress bar budget: ingest_file() sub-stages (parse -> render -> VLM -> chunk -> embed -> index) map onto
# [INGEST_PCT_LO, INGEST_PCT_HI]; auto-summary takes SUMMARY_PCT..99; completion is always 100.
INGEST_PCT_LO = 5
INGEST_PCT_HI = 88
SUMMARY_PCT = 90


async def run_document_ingest_job(
    *,
    job_id: str,
    file_path: Path,
    category: str,
    pipeline: IngestionPipeline,
    gateway: ModelGateway,
    settings: AppSettings,
    vlm_enabled: bool = True,
    vlm_budget_limit: int = 8,
    force: bool = False,
    rel_path: str | None = None,
    render_pages: bool = True,
    auto_summary: bool = True,
) -> dict[str, Any]:
    """Execute one full document ingest job (parse -> embed -> optional summary) and emit SSE progress."""
    await emit_job_progress(job_id, "running", "parsing", INGEST_PCT_LO, {"file_name": file_path.name}, settings=settings)
    reporter = JobProgressReporter(
        job_id, INGEST_PCT_LO, INGEST_PCT_HI, base_detail={"file_name": file_path.name}, settings=settings
    )
    res = await pipeline.ingest_file(
        file_path=file_path,
        category=category,
        rel_path=rel_path,
        vlm_enabled=vlm_enabled,
        vlm_budget_limit=vlm_budget_limit,
        render_all_candidates=render_pages,
        force=force,
        on_progress=reporter,
    )
    if res.status == "failed":
        await emit_job_progress(
            job_id,
            "failed",
            "failed",
            100,
            {"file_name": file_path.name},
            error_message=res.error,
            settings=settings,
        )
        return {"status": "failed", "error": res.error}

    summary_ms = 0
    if res.status == "ready" and res.doc_id and auto_summary:
        await emit_job_progress(
            job_id,
            "running",
            "summarizing",
            SUMMARY_PCT,
            {"file_name": file_path.name, "doc_id": res.doc_id, "chunks": res.chunk_count},
            settings=settings,
        )
        t_sum = time.perf_counter()
        try:
            await generate_document_preview(res.doc_id, settings=settings, gateway=gateway)
            summary_ms = int((time.perf_counter() - t_sum) * 1000)
            total_ms = int(round(res.elapsed_sec * 1000)) + summary_ms
            await run_db(
                doc_repo.merge_ingest_metrics,
                settings.psycopg_dsn,
                res.doc_id,
                {"summary_ms": summary_ms, "total_ms": total_ms},
            )
        except Exception as exc:
            logger.warning("Auto-summary failed for doc_id=%s (%s): %s", res.doc_id, file_path.name, exc)

    final_detail = {
        "file_name": file_path.name,
        "doc_id": res.doc_id,
        "status": res.status,
        "chunks": res.chunk_count,
        "vlm_pages": res.vlm_pages_used,
        "elapsed_sec": round(res.elapsed_sec + summary_ms / 1000.0, 2),
        "timings": {**res.timings, "summary_sec": round(summary_ms / 1000.0, 2)},
    }
    await emit_job_progress(job_id, "succeeded", "ready", 100, final_detail, settings=settings)
    return final_detail
