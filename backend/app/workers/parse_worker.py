"""ARQ Heavy Parse Worker (parse_queue): max_jobs=1 with resident DocumentConverter singleton (FR-A7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.db import aclose_db_pool, init_db_pool, run_db
from app.core.logging import setup_logging
from app.ingestion.docling_parser import LocalDoclingParser
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.runner import run_document_ingest_job
from app.llm_gateway.model_gateway import ModelGateway
from app.workers.progress import get_arq_redis_settings, worker_health_key


async def startup(ctx: dict[str, Any]) -> None:
    setup_logging()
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
    return await run_document_ingest_job(
        job_id=job_id,
        file_path=Path(file_path),
        category=category,
        pipeline=ctx["pipeline"],
        gateway=ctx["gateway"],
        settings=ctx["settings"],
        vlm_enabled=vlm_enabled,
        vlm_budget_limit=vlm_budget_limit,
        force=force,
        rel_path=rel_path,
        render_pages=render_pages,
        auto_summary=auto_summary,
    )


class WorkerSettings:
    queue_name = "parse_queue"
    max_jobs = 1  # Strictly serialized to avoid OOM on CPU/GPU Docling
    job_timeout = 1800
    health_check_interval = 15
    health_check_key = worker_health_key("parse_queue")
    redis_settings = get_arq_redis_settings()
    on_startup = startup
    on_shutdown = shutdown
    functions = [ingest_document_job]
