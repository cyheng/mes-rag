"""Async task queue listing, failed task retries, and SSE progress stream routes."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response
from fastapi.responses import StreamingResponse

from app.api.deps import (
    apply_dispatch_headers,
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
from app.workers.dispatcher import (
    BatchJobSpec,
    DispatchResult,
    QueueUnavailableError,
    dispatch_arq_job,
    dispatch_arq_jobs,
)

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


@dataclass
class _PreparedRetry:
    job_id: str
    file_name: str
    queue_name: str
    new_detail: dict[str, Any]
    spec: BatchJobSpec
    fallback_item: tuple[Path, str, str, str] | None = None
    fallback_params: tuple[bool, bool, bool, int] | None = None
    fallback_vlm: dict[str, Any] | None = None


async def _prepare_retry_job(
    row: tuple[Any, ...],
    ingest_cfg: dict[str, Any],
    settings: AppSettings,
) -> _PreparedRetry:
    """Validate a failed job row and assemble dispatch/fallback payloads without touching DB or Redis."""
    job_id, _queue_name, job_type, target_id, status, raw_detail = row
    if status != "failed":
        raise HTTPException(status_code=400, detail=f"当前任务状态为 {status}，仅支持重试失败任务")

    detail = dict(raw_detail) if isinstance(raw_detail, dict) else {}
    fname = str(detail.get("file_name") or "").strip()

    if job_type == "vlm_backfill" and target_id:
        fp, doc_fname, _rel, _cat = await aresolve_doc_source_file(target_id)
        budget = int(detail.get("vlm_budget_limit") or ingest_cfg.get("vlm_budget_limit", 10))
        reset_flag = bool(detail.get("reset", False))
        new_detail = {
            **{
                k: v
                for k, v in detail.items()
                if k not in ("progress_text", "elapsed_sec", "vlm_parsed", "dispatch_mode", "degraded")
            },
            "file_name": doc_fname,
            "retry_count": int(detail.get("retry_count", 0)) + 1,
        }
        spec = BatchJobSpec(
            job_id=job_id,
            func_name="vlm_backfill_job",
            args=(job_id, target_id, str(fp), budget, reset_flag),
        )
        return _PreparedRetry(
            job_id=job_id,
            file_name=doc_fname,
            queue_name="ai_queue",
            new_detail=new_detail,
            spec=spec,
            fallback_vlm={"doc_id": target_id, "fp": fp, "budget": budget},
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
    spec = BatchJobSpec(
        job_id=job_id,
        func_name="ingest_document_job",
        args=(job_id, str(fp), category, eff_vlm, eff_budget, True, rel_path, eff_render, eff_summary),
    )
    return _PreparedRetry(
        job_id=job_id,
        file_name=fname,
        queue_name="parse_queue",
        new_detail=new_detail,
        spec=spec,
        fallback_item=(fp, category, rel_path, job_id),
        fallback_params=(eff_vlm, eff_render, eff_summary, eff_budget),
    )


def _schedule_single_fallback(background_tasks: BackgroundTasks, prepared: _PreparedRetry) -> None:
    if prepared.fallback_vlm is not None:
        vlm = prepared.fallback_vlm
        background_tasks.add_task(
            run_lightweight_vlm_backfill, vlm["doc_id"], vlm["fp"], prepared.job_id, vlm["budget"]
        )
    elif prepared.fallback_item is not None and prepared.fallback_params is not None:
        background_tasks.add_task(
            process_uploaded_batch,
            [prepared.fallback_item],
            *prepared.fallback_params,
            True,
        )


async def _retry_single_task_impl(
    job_id: str,
    background_tasks: BackgroundTasks,
    settings: AppSettings,
    response: Response,
) -> TaskRetryResponse:
    row = await run_db(task_repo.get_job_for_retry, settings.psycopg_dsn, job_id)
    if not row:
        raise HTTPException(status_code=404, detail="任务不存在")

    ingest_cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)
    prepared = await _prepare_retry_job(row, ingest_cfg, settings)
    await run_db(task_repo.reset_job_for_retry, settings.psycopg_dsn, job_id, prepared.new_detail)

    try:
        result = await dispatch_arq_job(
            prepared.queue_name,
            prepared.spec.func_name,
            *prepared.spec.args,
            job_id=job_id,
            settings=settings,
        )
    except QueueUnavailableError as exc:
        await run_db(
            task_repo.mark_jobs_failed,
            settings.psycopg_dsn,
            [job_id],
            str(exc),
            stage="retry_enqueue_failed",
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if result.use_in_process:
        _schedule_single_fallback(background_tasks, prepared)
    apply_dispatch_headers(response, result)
    return TaskRetryResponse(
        ok=True,
        job_id=job_id,
        file_name=prepared.file_name,
        dispatch_mode=result.dispatch_mode,
        degraded=result.degraded,
        warning=result.warning,
    )


@router.post("/api/tasks/{job_id}/retry")
async def retry_task_api(
    job_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
    settings: AppSettings = Depends(get_app_settings),
) -> TaskRetryResponse:
    """Re-enqueue a single failed async job (ingest_doc or vlm_backfill) without re-uploading."""
    return await _retry_single_task_impl(job_id, background_tasks, settings, response)


@router.post("/api/tasks/retry-failed")
async def retry_all_failed_tasks_api(
    background_tasks: BackgroundTasks,
    response: Response,
    limit: int = 50,
    settings: AppSettings = Depends(get_app_settings),
) -> TaskRetryAllResponse:
    """Re-enqueue all failed async jobs in FIFO order, one dispatch decision per queue."""
    failed_rows = await run_db(task_repo.list_failed_jobs, settings.psycopg_dsn, limit)
    skipped: list[TaskSkippedItemDTO] = []
    groups: dict[str, list[_PreparedRetry]] = {"parse_queue": [], "ai_queue": []}

    if failed_rows:
        ingest_cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)
        for jid, fname in failed_rows:
            try:
                row = await run_db(task_repo.get_job_for_retry, settings.psycopg_dsn, jid)
                if not row:
                    raise HTTPException(status_code=404, detail="任务不存在")
                prepared = await _prepare_retry_job(row, ingest_cfg, settings)
                groups[prepared.queue_name].append(prepared)
            except HTTPException as exc:
                skipped.append(TaskSkippedItemDTO(job_id=jid, file_name=fname, reason=str(exc.detail)))
            except Exception as exc:
                skipped.append(TaskSkippedItemDTO(job_id=jid, file_name=fname, reason=str(exc)[:120]))

    retried_ids: list[str] = []
    modes: list[str] = []
    warning_codes: list[str] = []
    warnings: list[str] = []
    any_degraded = False
    scheduled_in_process_ids: list[str] = []
    pending_bg_tasks: list[tuple[Any, tuple[Any, ...]]] = []

    for queue_name in ("parse_queue", "ai_queue"):
        group = groups[queue_name]
        if not group:
            continue
        for prepared in group:
            await run_db(
                task_repo.reset_job_for_retry,
                settings.psycopg_dsn,
                prepared.job_id,
                prepared.new_detail,
            )
        specs = [prepared.spec for prepared in group]
        try:
            result = await dispatch_arq_jobs(queue_name, specs, settings=settings)
        except QueueUnavailableError as exc:
            # Starlette skips BackgroundTasks when the route raises, so earlier in-process
            # jobs in this request must be put back to failed instead of staying queued forever.
            rollback_ids = list(dict.fromkeys([*exc.failed_job_ids, *scheduled_in_process_ids]))
            await run_db(
                task_repo.mark_jobs_failed,
                settings.psycopg_dsn,
                rollback_ids,
                str(exc),
                stage="retry_enqueue_failed",
            )
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        retried_ids.extend(prepared.job_id for prepared in group)
        modes.append(result.dispatch_mode)
        any_degraded = any_degraded or result.degraded
        if result.warning:
            warnings.append(result.warning)
        if result.warning_code:
            warning_codes.append(result.warning_code)

        if result.use_in_process:
            scheduled_in_process_ids.extend(prepared.job_id for prepared in group)
            if queue_name == "parse_queue":
                # Tasks may carry different ingest flags; bucket by parameter tuple so each
                # process_uploaded_batch call keeps its exact signature.
                buckets: dict[tuple[bool, bool, bool, int], list[tuple[Path, str, str, str]]] = {}
                for prepared in group:
                    if prepared.fallback_item is None or prepared.fallback_params is None:
                        continue
                    buckets.setdefault(prepared.fallback_params, []).append(prepared.fallback_item)
                for params, items in buckets.items():
                    pending_bg_tasks.append((process_uploaded_batch, (items, *params, True)))
            else:
                for prepared in group:
                    if prepared.fallback_vlm is not None:
                        vlm = prepared.fallback_vlm
                        pending_bg_tasks.append(
                            (
                                run_lightweight_vlm_backfill,
                                (
                                    vlm["doc_id"],
                                    vlm["fp"],
                                    prepared.job_id,
                                    vlm["budget"],
                                ),
                            )
                        )

    for task_fn, task_args in pending_bg_tasks:
        background_tasks.add_task(task_fn, *task_args)

    unique_modes = list(dict.fromkeys(modes))
    if not unique_modes:
        dispatch_mode = "none"
    elif len(unique_modes) == 1:
        dispatch_mode = unique_modes[0]
    else:
        dispatch_mode = ",".join(unique_modes)
    warning = "；".join(dict.fromkeys(warnings)) if warnings else None
    warning_code = warning_codes[0] if warning_codes else None
    if any_degraded:
        warning_code = "in_process_fallback"

    apply_dispatch_headers(
        response,
        DispatchResult(
            dispatch_mode=dispatch_mode,
            enqueued_map={},
            degraded=any_degraded,
            warning=warning,
            warning_code=warning_code,
        ),
    )
    return TaskRetryAllResponse(
        ok=True,
        retried=len(retried_ids),
        skipped=skipped,
        job_ids=retried_ids,
        dispatch_mode=dispatch_mode,
        degraded=any_degraded,
        warning=warning,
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
