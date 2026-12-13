"""Shared async job status persistence & Redis Pub/Sub progress broadcaster for SSE (FR-A7, FR-E2)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import redis.asyncio as aioredis
from arq import create_pool
from arq.connections import RedisSettings

from app.core.config import AppSettings, get_settings
from app.core.db import db_connection, run_db


def worker_health_key(queue_name: str) -> str:
    return f"arq:health-check:{queue_name}"


async def is_arq_worker_alive(queue_name: str, settings: AppSettings | None = None) -> bool:
    """Check whether an ARQ worker for `queue_name` has a fresh health-check heartbeat in Redis."""
    s = settings or get_settings()
    r = aioredis.from_url(s.redis_url, socket_connect_timeout=1.5, socket_timeout=1.5)
    try:
        exists = await r.exists(worker_health_key(queue_name), f"{queue_name}:health-check")
        return bool(exists)
    except Exception:
        return False
    finally:
        try:
            await r.aclose()
        except Exception:
            pass


def _attach_arq_job_id_sync(dsn: str, job_id: str, arq_job_id: str) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE async_jobs SET arq_job_id = %s WHERE id = %s;", (arq_job_id, job_id))


async def try_enqueue_arq_job(
    queue_name: str,
    func_name: str,
    *args: Any,
    job_id: str | None = None,
    settings: AppSettings | None = None,
) -> str | None:
    """Dispatch a job onto an ARQ queue according to `arq_dispatch_mode` (auto | always | disabled).

    Returns the ARQ job_id if enqueued, or None when caller should run an in-process fallback.
    """
    s = settings or get_settings()
    mode = s.arq_dispatch_mode
    if mode == "disabled":
        return None
    if mode == "auto":
        alive = await is_arq_worker_alive(queue_name, s)
        if not alive:
            return None

    redis_pool = await create_pool(get_arq_redis_settings(s))
    try:
        arq_job = await redis_pool.enqueue_job(func_name, *args, _queue_name=queue_name)
        arq_id = arq_job.job_id if arq_job else None
        if job_id and arq_id:
            await run_db(_attach_arq_job_id_sync, s.psycopg_dsn, job_id, arq_id)
        return arq_id
    finally:
        await redis_pool.aclose()


def get_arq_redis_settings(settings: AppSettings | None = None) -> RedisSettings:
    s = settings or get_settings()
    return RedisSettings.from_dsn(s.redis_url)


def create_job_record(
    queue_name: str,
    job_type: str,
    target_id: str | None = None,
    detail: dict[str, Any] | None = None,
    settings: AppSettings | None = None,
) -> str:
    s = settings or get_settings()
    job_id = str(uuid.uuid4())
    with db_connection(s.psycopg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO async_jobs (id, queue_name, job_type, target_id, status, stage, progress_pct, detail_json)
                VALUES (%s, %s, %s, %s, 'queued', 'queued', 0, %s::jsonb);
                """,
                (job_id, queue_name, job_type, target_id, json.dumps(detail or {}, ensure_ascii=False)),
            )
    return job_id


async def acreate_job_record(
    queue_name: str,
    job_type: str,
    target_id: str | None = None,
    detail: dict[str, Any] | None = None,
    settings: AppSettings | None = None,
) -> str:
    return await run_db(create_job_record, queue_name, job_type, target_id, detail, settings)


def _update_job_record_sync(
    dsn: str,
    job_id: str,
    status: str,
    stage: str,
    progress_pct: int,
    detail: dict[str, Any],
    error_message: str | None,
) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE async_jobs
                SET status = %s,
                    stage = %s,
                    progress_pct = %s,
                    detail_json = COALESCE(detail_json, '{}'::jsonb) || %s::jsonb,
                    error_message = %s,
                    updated_at = now()
                WHERE id = %s;
                """,
                (
                    status,
                    stage,
                    progress_pct,
                    json.dumps(detail, ensure_ascii=False),
                    error_message,
                    job_id,
                ),
            )


async def emit_job_progress(
    job_id: str,
    status: str,
    stage: str,
    progress_pct: int,
    detail: dict[str, Any] | None = None,
    error_message: str | None = None,
    settings: AppSettings | None = None,
) -> None:
    s = settings or get_settings()
    pct = max(0, min(100, progress_pct))
    det = detail or {}
    payload = {
        "job_id": job_id,
        "status": status,
        "stage": stage,
        "progress_pct": pct,
        "detail": det,
        "error_message": error_message,
    }
    await run_db(_update_job_record_sync, s.psycopg_dsn, job_id, status, stage, pct, det, error_message)
    try:
        r = aioredis.from_url(s.redis_url)
        try:
            await r.publish(f"job_events:{job_id}", json.dumps(payload, ensure_ascii=False))
        finally:
            await r.aclose()
    except Exception:
        pass


class JobProgressReporter:
    """Maps sub-stage fractions (0..1) onto a [pct_lo, pct_hi] slice of a job's progress bar.

    - Monotonic: the emitted percentage never goes backwards.
    - De-duplicated: identical (stage, pct, progress_text) updates are skipped.
    - Coalescing "latest wins": if an emit is already in flight, callers return immediately and only
      the newest pending update is flushed afterwards, so hot loops (VLM / embedding batches) never
      block on DB + Redis latency and updates are never persisted out of order.
    - Never raises: progress reporting must not break ingestion.
    """

    def __init__(
        self,
        job_id: str,
        pct_lo: int = 0,
        pct_hi: int = 100,
        base_detail: dict[str, Any] | None = None,
        settings: AppSettings | None = None,
        emit: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        self.job_id = job_id
        self.pct_lo = pct_lo
        self.pct_hi = max(pct_lo, pct_hi)
        self.base_detail = dict(base_detail or {})
        self.settings = settings
        self._emit = emit or emit_job_progress
        self._last_pct = -1
        self._last_key: tuple[str, int, str] | None = None
        self._pending: tuple[str, int, dict[str, Any]] | None = None
        self._flushing = False

    @property
    def last_pct(self) -> int:
        return self._last_pct

    def to_pct(self, fraction: float) -> int:
        f = max(0.0, min(1.0, float(fraction)))
        return int(self.pct_lo + (self.pct_hi - self.pct_lo) * f)

    async def __call__(self, stage: str, fraction: float, detail: dict[str, Any] | None = None) -> None:
        pct = max(self.to_pct(fraction), self._last_pct)
        det = {**self.base_detail, **(detail or {})}
        key = (stage, pct, str(det.get("progress_text", "")))
        if key == self._last_key:
            return
        self._last_key = key
        self._last_pct = pct
        self._pending = (stage, pct, det)
        if self._flushing:
            return
        self._flushing = True
        try:
            while self._pending is not None:
                st, p, d = self._pending
                self._pending = None
                try:
                    await self._emit(self.job_id, "running", st, p, d, settings=self.settings)
                except Exception:
                    pass
        finally:
            self._flushing = False
