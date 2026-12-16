"""ARQ I/O Concurrency Worker (ai_queue): Summaries and cloud VLM backfill jobs (FR-A7, FR-E2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.db import aclose_db_pool, init_db_pool, run_db
from app.core.logging import setup_logging
from app.llm_gateway.model_gateway import ModelGateway
from app.ingestion.vlm_pipeline import backfill_document_vlm
from app.studio.summarizer import generate_document_preview
from app.workers.progress import emit_job_progress, get_arq_redis_settings, worker_health_key


async def startup(ctx: dict[str, Any]) -> None:
    setup_logging()
    settings = get_settings()
    await run_db(init_db_pool, settings.psycopg_dsn)
    ctx["settings"] = settings
    ctx["gateway"] = ModelGateway(settings)


async def shutdown(ctx: dict[str, Any]) -> None:
    gw = ctx.get("gateway")
    if gw:
        await gw.close()
    await aclose_db_pool()


async def summarize_document_job(ctx: dict[str, Any], job_id: str, doc_id: str) -> dict[str, Any]:
    settings = ctx["settings"]
    await emit_job_progress(job_id, "running", "summarizing", 30, {"doc_id": doc_id}, settings=settings)
    try:
        preview = await generate_document_preview(doc_id, settings=settings, gateway=ctx["gateway"])
        await emit_job_progress(job_id, "succeeded", "ready", 100, {"doc_id": doc_id}, settings=settings)
        return preview
    except Exception as exc:
        await emit_job_progress(
            job_id, "failed", "failed", 100, {"doc_id": doc_id}, error_message=str(exc), settings=settings
        )
        raise


async def vlm_backfill_job(
    ctx: dict[str, Any],
    job_id: str,
    doc_id: str,
    file_path: str,
    budget_limit: int = 10,
    reset: bool = False,
) -> dict[str, Any]:
    settings = ctx["settings"]
    fp = Path(file_path)
    await emit_job_progress(
        job_id, "running", "vlm_backfill", 30, {"file_name": fp.name, "doc_id": doc_id}, settings=settings
    )
    try:
        res = await backfill_document_vlm(
            doc_id,
            fp,
            settings=settings,
            gateway=ctx["gateway"],
            budget_limit=budget_limit,
            reset=reset,
        )
        await emit_job_progress(
            job_id, "succeeded", "ready", 100, {"file_name": fp.name, "doc_id": doc_id, **res}, settings=settings
        )
        return res
    except Exception as exc:
        await emit_job_progress(
            job_id,
            "failed",
            "failed",
            100,
            {"file_name": fp.name, "doc_id": doc_id},
            error_message=str(exc),
            settings=settings,
        )
        raise


class WorkerSettings:
    queue_name = "ai_queue"
    max_jobs = 8  # High-concurrency network I/O gated by ModelGateway asyncio.Semaphore
    job_timeout = 900
    health_check_interval = 15
    health_check_key = worker_health_key("ai_queue")
    redis_settings = get_arq_redis_settings()
    on_startup = startup
    on_shutdown = shutdown
    functions = [summarize_document_job, vlm_backfill_job]
