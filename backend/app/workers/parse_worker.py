"""ARQ Heavy Parse Worker (parse_queue): max_jobs=1 with resident DocumentConverter singleton (FR-A7)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.db import aclose_db_pool, db_connection, init_db_pool, run_db
from app.gateway.model_gateway import ModelGateway
from app.ingestion.docling_parser import LocalDoclingParser
from app.ingestion.pipeline import IngestionPipeline
from app.studio.summarizer import generate_document_preview
from app.workers.progress import JobProgressReporter, emit_job_progress, get_arq_redis_settings, worker_health_key

# Progress bar budget: ingest_file() sub-stages (parse -> render -> VLM -> chunk -> embed -> index) map onto
# [INGEST_PCT_LO, INGEST_PCT_HI]; auto-summary takes SUMMARY_PCT..99; completion is always 100.
INGEST_PCT_LO = 5
INGEST_PCT_HI = 88
SUMMARY_PCT = 90


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    await run_db(init_db_pool, settings.psycopg_dsn)
    ctx["settings"] = settings
    ctx["gateway"] = ModelGateway(settings)
    # Resident singleton honors config/models.yaml parser resource limits (CPU segmented mode, threads, batch size)
    ctx["parser"] = LocalDoclingParser(
        do_ocr=settings.parser.docling_do_ocr,
        do_table_structure=settings.parser.docling_do_table_structure,
        device=settings.parser.docling_device,
        num_threads=settings.parser.docling_num_threads,
        batch_size=settings.parser.docling_batch_size,
        page_chunk_size=settings.parser.docling_page_chunk_size,
    )
    ctx["pipeline"] = IngestionPipeline(
        settings=settings,
        gateway=ctx["gateway"],
        parser=ctx["parser"],
        use_batch_db_insert=True,
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    gw = ctx.get("gateway")
    if gw:
        await gw.close()
    await aclose_db_pool()


def _append_summary_metrics_sync(dsn: str, doc_id: str, summary_ms: int, total_ms: int) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb
                WHERE id = %s;
                """,
                (json.dumps({"summary_ms": summary_ms, "total_ms": total_ms}), doc_id),
            )


async def ingest_document_job(
    ctx: dict[str, Any],
    job_id: str,
    file_path: str,
    category: str = "MES",
    vlm_enabled: bool = True,
    vlm_budget_limit: int = 8,
    force: bool = False,
    rel_path: str | None = None,
    render_pages: bool = True,
    auto_summary: bool = True,
) -> dict[str, Any]:
    settings = ctx["settings"]
    pipeline: IngestionPipeline = ctx["pipeline"]
    fp = Path(file_path)

    await emit_job_progress(job_id, "running", "parsing", INGEST_PCT_LO, {"file_name": fp.name}, settings=settings)
    reporter = JobProgressReporter(
        job_id, INGEST_PCT_LO, INGEST_PCT_HI, base_detail={"file_name": fp.name}, settings=settings
    )
    res = await pipeline.ingest_file(
        file_path=fp,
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
            job_id, "failed", "failed", 100, {"file_name": fp.name}, error_message=res.error, settings=settings
        )
        return {"status": "failed", "error": res.error}

    summary_ms = 0
    if res.status == "ready" and res.doc_id and auto_summary:
        await emit_job_progress(
            job_id,
            "running",
            "summarizing",
            SUMMARY_PCT,
            {"file_name": fp.name, "doc_id": res.doc_id, "chunks": res.chunk_count, "vlm_pages": res.vlm_pages_used},
            settings=settings,
        )
        t_sum = time.perf_counter()
        try:
            await generate_document_preview(res.doc_id, settings=settings, gateway=ctx["gateway"])
            summary_ms = int((time.perf_counter() - t_sum) * 1000)
            total_ms = int(round(res.elapsed_sec * 1000)) + summary_ms
            await run_db(_append_summary_metrics_sync, settings.psycopg_dsn, res.doc_id, summary_ms, total_ms)
        except Exception:
            pass

    await emit_job_progress(
        job_id,
        "succeeded",
        "ready",
        100,
        {
            "file_name": fp.name,
            "doc_id": res.doc_id,
            "status": res.status,
            "chunks": res.chunk_count,
            "vlm_pages": res.vlm_pages_used,
            "elapsed_sec": round(res.elapsed_sec + summary_ms / 1000.0, 2),
            "timings": {**res.timings, "summary_sec": round(summary_ms / 1000.0, 2)},
        },
        settings=settings,
    )
    return {"status": res.status, "doc_id": res.doc_id, "chunks": res.chunk_count}


class WorkerSettings:
    queue_name = "parse_queue"
    max_jobs = 1  # Strictly serial for CPU/GPU-heavy Docling + LibreOffice isolation
    job_timeout = 1800
    health_check_interval = 15
    health_check_key = worker_health_key("parse_queue")
    redis_settings = get_arq_redis_settings()
    on_startup = startup
    on_shutdown = shutdown
    functions = [ingest_document_job]
