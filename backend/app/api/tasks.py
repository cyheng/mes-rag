"""Async task queue listing, failed task retries, and SSE progress stream routes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import redis.asyncio as aioredis
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.deps import (
    aresolve_doc_source_file,
    get_app_settings,
    process_uploaded_batch,
    run_lightweight_vlm_backfill,
)
from app.core.config import AppSettings
from app.core.db import run_db
from app.repositories import settings_repository as settings_repo
from app.repositories import task_repository as task_repo
from app.schemas.tasks import TaskListResponse, TaskRetryAllResponse, TaskRetryResponse, TaskSkippedItemDTO
from app.workers.progress import try_enqueue_arq_job

router = APIRouter(tags=["tasks"])


@router.get("/api/tasks")
async def list_tasks(
    limit: int = 30,
    settings: AppSettings = Depends(get_app_settings),
) -> TaskListResponse:
    items = await run_db(task_repo.list_tasks, settings.psycopg_dsn, limit)
    return TaskListResponse.model_validate({"tasks": items})


def _find_uploaded_file_by_name(uploads_root: Path, file_name: str) -> tuple[Path, str] | None:
    """Fallback lookup for legacy failed jobs created before file_path was persisted in detail_json."""
    if not file_name or not uploads_root.exists():
        return None
    matches = [p for p in uploads_root.rglob(file_name) if p.is_file()]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    fp = matches[0]
    try:
        rel_parts = fp.relative_to(uploads_root).parts
        rel_str = "/".join(rel_parts[1:]) if len(rel_parts) > 1 else fp.name
    except ValueError:
        rel_str = fp.name
    return fp, rel_str


async def _retry_single_task_impl(
    job_id: str,
    background_tasks: BackgroundTasks,
    settings: AppSettings,
) -> TaskRetryResponse:
    row = await run_db(task_repo.get_job_for_retry, settings.psycopg_dsn, job_id)
    if not row:
        raise HTTPException(status_code=404, detail="任务不存在")

    _, _queue_name, job_type, target_id, status, raw_detail = row
    if status != "failed":
        raise HTTPException(status_code=400, detail=f"当前任务状态为 {status}，仅支持重试失败任务")

    detail = dict(raw_detail) if isinstance(raw_detail, dict) else {}
    fname = str(detail.get("file_name") or "").strip()
    ingest_cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)

    if job_type == "vlm_backfill" and target_id:
        fp, doc_fname, _rel, _cat = await aresolve_doc_source_file(target_id)
        budget = int(detail.get("vlm_budget_limit") or ingest_cfg.get("vlm_budget_limit", 10))
        reset_flag = bool(detail.get("reset", False))
        new_detail = {
            **{k: v for k, v in detail.items() if k not in ("progress_text", "elapsed_sec", "vlm_parsed")},
            "file_name": doc_fname,
            "retry_count": int(detail.get("retry_count", 0)) + 1,
        }
        await run_db(task_repo.reset_job_for_retry, settings.psycopg_dsn, job_id, new_detail)
        arq_id = await try_enqueue_arq_job(
            "ai_queue",
            "vlm_backfill_job",
            job_id,
            target_id,
            str(fp),
            budget,
            reset_flag,
            job_id=job_id,
            settings=settings,
        )
        if arq_id is None:
            background_tasks.add_task(run_lightweight_vlm_backfill, target_id, fp, job_id, budget)
        return TaskRetryResponse(
            ok=True,
            job_id=job_id,
            file_name=doc_fname,
            dispatch_mode="arq_ai_queue" if arq_id is not None else "in_process_fallback",
        )

    # Default: ingest_doc retry
    fp_str = str(detail.get("file_path") or "").strip()
    rel_path = str(detail.get("rel_path") or "").strip()
    category = str(detail.get("category") or "").strip()
    fp: Path | None = Path(fp_str) if fp_str and Path(fp_str).is_file() else None

    if fp is None and target_id:
        try:
            fp, doc_fname, doc_rel, doc_cat = await aresolve_doc_source_file(target_id)
            fname = fname or doc_fname
            rel_path = rel_path or doc_rel
            category = category or doc_cat
        except HTTPException:
            fp = None

    if fp is None and fname:
        found = await asyncio.to_thread(_find_uploaded_file_by_name, settings.storage_root / "uploads", fname)
        if found is not None:
            fp, found_rel = found
            rel_path = rel_path or found_rel

    if fp is None or not fp.is_file():
        raise HTTPException(status_code=400, detail=f"源文件未找到（{fname or job_id}），请重新上传该文档")

    fname = fname or fp.name
    rel_path = rel_path or fname
    if not category:
        parts = Path(rel_path).parts
        category = parts[0] if len(parts) > 1 else "上传资料"

    eff_vlm = bool(detail.get("vlm_enabled", ingest_cfg.get("auto_vlm_enabled", True)))
    eff_render = bool(detail.get("render_pages", ingest_cfg.get("auto_render_pages", True)))
    eff_summary = bool(detail.get("auto_summary", ingest_cfg.get("auto_generate_summary", True)))
    eff_budget = int(detail.get("vlm_budget_limit") or ingest_cfg.get("vlm_budget_limit", 10))

    new_detail = {
        "file_name": fname,
        "category": category,
        "file_path": str(fp),
        "rel_path": rel_path,
        "vlm_enabled": eff_vlm,
        "vlm_budget_limit": eff_budget,
        "render_pages": eff_render,
        "auto_summary": eff_summary,
        "retry_count": int(detail.get("retry_count", 0)) + 1,
    }
    await run_db(task_repo.reset_job_for_retry, settings.psycopg_dsn, job_id, new_detail)

    arq_id = await try_enqueue_arq_job(
        "parse_queue",
        "ingest_document_job",
        job_id,
        str(fp),
        category,
        eff_vlm,
        eff_budget,
        True,
        rel_path,
        eff_render,
        eff_summary,
        job_id=job_id,
        settings=settings,
    )
    if arq_id is None:
        background_tasks.add_task(
            process_uploaded_batch,
            [(fp, category, rel_path, job_id)],
            eff_vlm,
            eff_render,
            eff_summary,
            eff_budget,
            True,
        )

    return TaskRetryResponse(
        ok=True,
        job_id=job_id,
        file_name=fname,
        dispatch_mode="arq_parse_queue" if arq_id is not None else "in_process_fallback",
    )


@router.post("/api/tasks/{job_id}/retry")
async def retry_task_api(
    job_id: str,
    background_tasks: BackgroundTasks,
    settings: AppSettings = Depends(get_app_settings),
) -> TaskRetryResponse:
    """Re-enqueue a single failed async job (ingest_doc or vlm_backfill) without re-uploading."""
    return await _retry_single_task_impl(job_id, background_tasks, settings)


@router.post("/api/tasks/retry-failed")
async def retry_all_failed_tasks_api(
    background_tasks: BackgroundTasks,
    limit: int = 50,
    settings: AppSettings = Depends(get_app_settings),
) -> TaskRetryAllResponse:
    """Re-enqueue all failed async jobs in FIFO order."""
    failed_rows = await run_db(task_repo.list_failed_jobs, settings.psycopg_dsn, limit)
    retried_ids: list[str] = []
    skipped: list[TaskSkippedItemDTO] = []
    for jid, fname in failed_rows:
        try:
            await _retry_single_task_impl(jid, background_tasks, settings)
            retried_ids.append(jid)
        except HTTPException as exc:
            skipped.append(TaskSkippedItemDTO(job_id=jid, file_name=fname, reason=str(exc.detail)))
        except Exception as exc:
            skipped.append(TaskSkippedItemDTO(job_id=jid, file_name=fname, reason=str(exc)[:120]))

    return TaskRetryAllResponse(
        ok=True,
        retried=len(retried_ids),
        skipped=skipped,
        job_ids=retried_ids,
    )


@router.get("/api/tasks/{job_id}/events")
async def stream_task_events(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> StreamingResponse:
    """FR-E2: SSE live progress push subscribed to Redis Pub/Sub."""

    async def gen():
        row = await run_db(task_repo.get_job_snapshot, settings.psycopg_dsn, job_id)
        if row:
            snap = {"job_id": job_id, "status": row[0], "stage": row[1], "progress_pct": row[2], "detail": row[3], "error_message": row[4]}
            yield f"event: progress\ndata: {json.dumps(snap, ensure_ascii=False)}\n\n"
            if row[0] in ("succeeded", "failed"):
                return

        r = aioredis.from_url(settings.redis_url)
        pubsub = r.pubsub()
        await pubsub.subscribe(f"job_events:{job_id}")
        try:
            async for msg in pubsub.listen():
                if msg["type"] != "message":
                    continue
                data_str = msg["data"].decode("utf-8") if isinstance(msg["data"], bytes) else str(msg["data"])
                yield f"event: progress\ndata: {data_str}\n\n"
                parsed = json.loads(data_str)
                if parsed.get("status") in ("succeeded", "failed"):
                    break
        finally:
            await pubsub.unsubscribe(f"job_events:{job_id}")
            await r.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream")
