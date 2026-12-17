"""Unified ARQ job dispatcher: batch enqueue decisions, fast-fail errors, and worker status probing."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any

import redis.asyncio as aioredis
from arq import create_pool
from arq.connections import RedisSettings

from app.core.config import AppSettings, get_settings
from app.core.db import run_db
from app.core.logging import get_logger
from app.repositories import task_repository as task_repo

logger = get_logger(__name__)

KNOWN_QUEUES = ("parse_queue", "ai_queue")


class QueueUnavailableError(RuntimeError):
    """Raised when Redis/ARQ enqueue fails in a mode that must not fall back in-process."""

    def __init__(
        self,
        message: str,
        *,
        queue_name: str = "",
        enqueued_job_ids: list[str] | None = None,
        failed_job_ids: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.queue_name = queue_name
        self.enqueued_job_ids = list(enqueued_job_ids or [])
        self.failed_job_ids = list(failed_job_ids or [])


@dataclass(frozen=True)
class BatchJobSpec:
    job_id: str
    func_name: str
    args: tuple[Any, ...] = ()


@dataclass(frozen=True)
class DispatchResult:
    dispatch_mode: str
    enqueued_map: dict[str, str]
    degraded: bool = False
    warning: str | None = None
    # Pure ASCII code for the X-Dispatch-Warning header; readable Chinese goes in `warning`.
    warning_code: str | None = None
    worker_alive: bool | None = None

    @property
    def use_in_process(self) -> bool:
        return not self.enqueued_map and self.dispatch_mode.startswith("in_process_")


def _health_key(queue_name: str) -> str:
    return f"arq:health-check:{queue_name}"


def get_arq_dispatch_redis_settings(settings: AppSettings | None = None) -> RedisSettings:
    """Fast-fail Redis settings for API requests (workers keep the default retrying settings)."""
    s = settings or get_settings()
    base = RedisSettings.from_dsn(s.redis_url)
    return replace(base, conn_timeout=2, conn_retries=1, conn_retry_delay=0)


async def check_arq_worker_alive(queue_name: str, settings: AppSettings | None = None) -> tuple[bool, str]:
    """Return (alive, reason) for one queue heartbeat; Redis errors are logged, never swallowed."""
    s = settings or get_settings()
    client = aioredis.from_url(s.redis_url, socket_connect_timeout=1.5, socket_timeout=1.5)
    try:
        exists = await client.exists(_health_key(queue_name), f"{queue_name}:health-check")
        if exists:
            return True, "worker heartbeat present"
        return False, "worker heartbeat missing or expired"
    except Exception as exc:
        logger.warning("Failed to check ARQ %s worker heartbeat: %s", queue_name, exc)
        return False, "redis unavailable"
    finally:
        try:
            await client.aclose()
        except Exception as exc:
            logger.debug("Closing ARQ health-check Redis client failed: %s", exc)


async def _update_dispatch_meta(
    jobs: list[BatchJobSpec],
    settings: AppSettings,
    dispatch_mode: str,
    degraded: bool,
) -> None:
    # Compat wrappers may pass an empty job_id when callers don't have one; never send "" to a UUID column.
    job_ids = [j.job_id for j in jobs if j.job_id]
    if not job_ids:
        return
    await run_db(
        task_repo.update_jobs_dispatch_meta,
        settings.psycopg_dsn,
        job_ids,
        dispatch_mode,
        degraded,
    )


async def _set_arq_job_ids(enqueued_map: dict[str, str], settings: AppSettings) -> None:
    pairs = [(jid, aid) for jid, aid in enqueued_map.items() if jid and aid]
    if not pairs:
        return
    await run_db(task_repo.set_arq_job_ids_batch, settings.psycopg_dsn, pairs)


async def _close_pool(redis_pool: Any) -> None:
    try:
        await redis_pool.aclose()
    except Exception as exc:
        # Closing must not mask the original enqueue error.
        logger.debug("Closing ARQ Redis pool failed: %s", exc)


def _fallback_warning(queue_name: str, reason: str, count: int) -> str:
    return (
        f"未检测到 {queue_name} Worker 心跳（{reason}），{count} 个任务已降级到 Web 进程内执行；"
        "该模式仅限本地开发，生产环境请设置 ARQ_DISPATCH_MODE=always"
    )


async def _enqueue_on_pool(
    redis_pool: Any,
    queue_name: str,
    jobs: list[BatchJobSpec],
) -> dict[str, str]:
    enqueued_map: dict[str, str] = {}
    try:
        for job in jobs:
            arq_job = await redis_pool.enqueue_job(job.func_name, *job.args, _queue_name=queue_name)
            arq_id = arq_job.job_id if arq_job else None
            if not arq_id:
                raise RuntimeError(f"enqueue_job returned no job id for local job {job.job_id}")
            enqueued_map[job.job_id] = arq_id
    except Exception as exc:
        failed_ids = [j.job_id for j in jobs if j.job_id not in enqueued_map]
        logger.error(
            "Failed to enqueue %s job(s) onto %s after %d success(es): %s",
            len(failed_ids),
            queue_name,
            len(enqueued_map),
            exc,
            exc_info=True,
        )
        raise QueueUnavailableError(
            f"任务入队 Redis 队列 {queue_name} 失败：{exc}",
            queue_name=queue_name,
            enqueued_job_ids=list(enqueued_map.keys()),
            failed_job_ids=failed_ids,
        ) from exc
    return enqueued_map


async def dispatch_arq_jobs(
    queue_name: str,
    jobs: list[BatchJobSpec],
    *,
    settings: AppSettings | None = None,
    force_always: bool = False,
) -> DispatchResult:
    """Make one dispatch decision for the whole batch and enqueue via a single Redis pool."""
    s = settings or get_settings()
    mode = "always" if force_always else s.arq_dispatch_mode
    if not jobs:
        return DispatchResult(dispatch_mode=f"arq_{queue_name}" if mode != "disabled" else "in_process_disabled", enqueued_map={})

    if mode == "disabled":
        logger.info("ARQ dispatch disabled; running %d job(s) for %s in-process", len(jobs), queue_name)
        return DispatchResult(dispatch_mode="in_process_disabled", enqueued_map={}, degraded=False)

    if mode == "auto":
        alive, reason = await check_arq_worker_alive(queue_name, s)
        if not alive:
            logger.warning(
                "ARQ worker offline for %s (reason=%s); falling back %d job(s) to in-process execution (pid=%d)",
                queue_name,
                reason,
                len(jobs),
                os.getpid(),
            )
            await _update_dispatch_meta(jobs, s, "in_process_fallback", True)
            return DispatchResult(
                dispatch_mode="in_process_fallback",
                enqueued_map={},
                degraded=True,
                warning=_fallback_warning(queue_name, reason, len(jobs)),
                warning_code="in_process_fallback",
                worker_alive=False,
            )

        try:
            redis_pool = await create_pool(get_arq_dispatch_redis_settings(s))
        except Exception as exc:
            logger.warning(
                "Failed to connect to Redis for %s after heartbeat check; falling back %d job(s) to in-process (pid=%d): %s",
                queue_name,
                len(jobs),
                os.getpid(),
                exc,
            )
            await _update_dispatch_meta(jobs, s, "in_process_fallback", True)
            return DispatchResult(
                dispatch_mode="in_process_fallback",
                enqueued_map={},
                degraded=True,
                warning=_fallback_warning(queue_name, "redis unavailable", len(jobs)),
                warning_code="in_process_fallback",
                worker_alive=None,
            )

        try:
            enqueued_map = await _enqueue_on_pool(redis_pool, queue_name, jobs)
        finally:
            await _close_pool(redis_pool)

        await _set_arq_job_ids(enqueued_map, s)
        return DispatchResult(
            dispatch_mode=f"arq_{queue_name}",
            enqueued_map=enqueued_map,
            degraded=False,
            warning=None,
            warning_code=None,
            worker_alive=True,
        )

    # mode == "always" (or force_always): never fall back into the web process.
    try:
        redis_pool = await create_pool(get_arq_dispatch_redis_settings(s))
    except Exception as exc:
        logger.error(
            "Redis unavailable for %s; refusing in-process fallback for %d job(s): %s",
            queue_name,
            len(jobs),
            exc,
            exc_info=True,
        )
        raise QueueUnavailableError(
            f"Redis 队列 {queue_name} 不可用，请检查 Redis 服务后重试：{exc}",
            queue_name=queue_name,
            enqueued_job_ids=[],
            failed_job_ids=[j.job_id for j in jobs],
        ) from exc

    try:
        try:
            alive = bool(await redis_pool.exists(_health_key(queue_name), f"{queue_name}:health-check"))
        except Exception as exc:
            logger.warning("ARQ worker heartbeat probe failed on shared pool for %s: %s", queue_name, exc)
            alive = False
        enqueued_map = await _enqueue_on_pool(redis_pool, queue_name, jobs)
    finally:
        await _close_pool(redis_pool)

    await _set_arq_job_ids(enqueued_map, s)

    if not alive:
        logger.warning(
            "Enqueued %d job(s) onto %s but no worker heartbeat detected; jobs stay queued until worker recovers (pid=%d)",
            len(enqueued_map),
            queue_name,
            os.getpid(),
        )
        return DispatchResult(
            dispatch_mode=f"arq_{queue_name}",
            enqueued_map=enqueued_map,
            degraded=False,
            warning=f"任务已进入 Redis {queue_name} 队列，但当前未检测到对应 Worker 心跳，将在 Worker 启动或恢复后自动处理",
            warning_code="worker_offline_queued",
            worker_alive=False,
        )
    return DispatchResult(
        dispatch_mode=f"arq_{queue_name}",
        enqueued_map=enqueued_map,
        degraded=False,
        warning=None,
        warning_code=None,
        worker_alive=True,
    )


async def dispatch_arq_job(
    queue_name: str,
    func_name: str,
    *args: Any,
    job_id: str,
    settings: AppSettings | None = None,
    force_always: bool = False,
) -> DispatchResult:
    spec = BatchJobSpec(job_id=job_id, func_name=func_name, args=tuple(args))
    return await dispatch_arq_jobs(
        queue_name,
        [spec],
        settings=settings,
        force_always=force_always,
    )


def _disabled_queue_status(queue_name: str) -> dict[str, Any]:
    return {
        "queue_name": queue_name,
        "status": "disabled",
        "alive": False,
        "queued_jobs": 0,
        "detail": "ARQ dispatch disabled",
    }


def _decode_redis_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return str(value)


async def get_arq_workers_status(settings: AppSettings | None = None) -> dict[str, Any]:
    """Probe both ARQ queues' heartbeats and backlog with one short-timeout Redis pipeline."""
    s = settings or get_settings()
    if s.arq_dispatch_mode == "disabled":
        return {
            "dispatch_mode": "disabled",
            "overall": "disabled",
            "redis_ok": None,
            "parse_queue": _disabled_queue_status("parse_queue"),
            "ai_queue": _disabled_queue_status("ai_queue"),
        }

    client: aioredis.Redis | None = None
    try:
        client = aioredis.from_url(
            s.redis_url,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
        pipe = client.pipeline()
        pipe.get(_health_key("parse_queue"))
        pipe.get("parse_queue:health-check")
        pipe.zcard("parse_queue")
        pipe.get(_health_key("ai_queue"))
        pipe.get("ai_queue:health-check")
        pipe.zcard("ai_queue")
        results = await pipe.execute()
    except Exception as exc:
        logger.warning("Failed to query ARQ worker status from Redis: %s", exc)
        # /health is public; keep raw Redis errors in server logs only.
        detail = "redis unavailable"
        return {
            "dispatch_mode": s.arq_dispatch_mode,
            "overall": "degraded",
            "redis_ok": False,
            "parse_queue": {
                "queue_name": "parse_queue",
                "status": "redis_error",
                "alive": False,
                "queued_jobs": 0,
                "detail": detail,
            },
            "ai_queue": {
                "queue_name": "ai_queue",
                "status": "redis_error",
                "alive": False,
                "queued_jobs": 0,
                "detail": detail,
            },
        }
    finally:
        if client is not None:
            try:
                await client.aclose()
            except Exception as exc:
                logger.debug("Closing temporary ARQ status Redis client failed: %s", exc)

    queues: dict[str, dict[str, Any]] = {}
    for idx, queue_name in enumerate(KNOWN_QUEUES):
        base = idx * 3
        heartbeat = _decode_redis_value(results[base]) or _decode_redis_value(results[base + 1])
        try:
            queued_jobs = int(results[base + 2] or 0)
        except (TypeError, ValueError):
            queued_jobs = 0
        alive = bool(heartbeat)
        queues[queue_name] = {
            "queue_name": queue_name,
            "status": "alive" if alive else "offline",
            "alive": alive,
            "queued_jobs": queued_jobs,
            "detail": heartbeat if heartbeat else "worker heartbeat missing or expired",
        }

    overall = "healthy" if all(q["alive"] for q in queues.values()) else "degraded"
    return {
        "dispatch_mode": s.arq_dispatch_mode,
        "overall": overall,
        "redis_ok": True,
        "parse_queue": queues["parse_queue"],
        "ai_queue": queues["ai_queue"],
    }
