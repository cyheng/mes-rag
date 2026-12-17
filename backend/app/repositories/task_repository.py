"""Repository for `async_jobs` task queue state and retry metadata."""

from __future__ import annotations

import json
from typing import Any

from app.core.db import db_connection


def list_tasks(dsn: str, limit: int = 30) -> list[dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, queue_name, job_type, target_id::text, status, stage,
                       progress_pct, detail_json, error_message, updated_at
                FROM async_jobs
                ORDER BY updated_at DESC LIMIT %s;
                """,
                (limit,),
            )
            return [
                {
                    "id": r[0],
                    "queue_name": r[1],
                    "job_type": r[2],
                    "target_id": r[3],
                    "status": r[4],
                    "stage": r[5],
                    "progress_pct": r[6],
                    "detail": r[7],
                    "error_message": r[8],
                    "updated_at": r[9].isoformat(),
                }
                for r in cur.fetchall()
            ]


def create_job_record(
    dsn: str,
    *,
    job_id: str,
    queue_name: str,
    job_type: str,
    target_id: str | None,
    detail: dict[str, Any],
) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO async_jobs (id, queue_name, job_type, target_id, status, stage, progress_pct, detail_json)
                VALUES (%s, %s, %s, %s, 'queued', 'queued', 0, %s::jsonb);
                """,
                (job_id, queue_name, job_type, target_id, json.dumps(detail, ensure_ascii=False)),
            )


def update_job_record(
    dsn: str,
    *,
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


def set_arq_job_id(dsn: str, job_id: str, arq_job_id: str) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE async_jobs SET arq_job_id = %s WHERE id = %s;", (arq_job_id, job_id))


def set_arq_job_ids_batch(dsn: str, pairs: list[tuple[str, str]]) -> None:
    """Attach ARQ job ids to multiple async_jobs rows in one transaction."""
    if not pairs:
        return
    with db_connection(dsn, autocommit=True) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE async_jobs SET arq_job_id = %s, updated_at = now() WHERE id = %s;",
                    [(arq_job_id, job_id) for job_id, arq_job_id in pairs],
                )


def delete_jobs(dsn: str, job_ids: list[str]) -> None:
    """Delete async_jobs rows created for a batch that never reached Redis."""
    if not job_ids:
        return
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM async_jobs WHERE id = ANY(%s::uuid[]);", (job_ids,))


def mark_jobs_failed(
    dsn: str,
    job_ids: list[str],
    error_message: str,
    stage: str = "enqueue_failed",
) -> None:
    """Mark jobs failed (used for partial enqueue failures and retry rollback)."""
    if not job_ids:
        return
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE async_jobs
                SET status = 'failed',
                    stage = %s,
                    progress_pct = 0,
                    error_message = %s,
                    updated_at = now()
                WHERE id = ANY(%s::uuid[]);
                """,
                (stage, error_message, job_ids),
            )


def update_jobs_dispatch_meta(
    dsn: str,
    job_ids: list[str],
    dispatch_mode: str,
    degraded: bool,
) -> None:
    """Record dispatch_mode/degraded into detail_json for later troubleshooting."""
    if not job_ids:
        return
    meta = json.dumps({"dispatch_mode": dispatch_mode, "degraded": degraded}, ensure_ascii=False)
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE async_jobs
                SET detail_json = COALESCE(detail_json, '{}'::jsonb) || %s::jsonb,
                    updated_at = now()
                WHERE id = ANY(%s::uuid[]);
                """,
                (meta, job_ids),
            )


def get_job_for_retry(dsn: str, job_id: str) -> tuple[Any, ...] | None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, queue_name, job_type, target_id::text, status, detail_json
                FROM async_jobs
                WHERE id = %s;
                """,
                (job_id,),
            )
            return cur.fetchone()


def reset_job_for_retry(dsn: str, job_id: str, detail: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE async_jobs
                SET status = 'queued',
                    stage = 'queued',
                    progress_pct = 0,
                    detail_json = %s::jsonb,
                    error_message = NULL,
                    updated_at = now()
                WHERE id = %s;
                """,
                (json.dumps(detail, ensure_ascii=False), job_id),
            )


def list_failed_jobs(dsn: str, limit: int = 50) -> list[tuple[str, str]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, COALESCE(detail_json->>'file_name', job_type)
                FROM async_jobs
                WHERE status = 'failed'
                ORDER BY created_at ASC
                LIMIT %s;
                """,
                (limit,),
            )
            return [(r[0], r[1]) for r in cur.fetchall()]


def get_job_snapshot(dsn: str, job_id: str) -> tuple[Any, ...] | None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, stage, progress_pct, detail_json, error_message FROM async_jobs WHERE id = %s;",
                (job_id,),
            )
            return cur.fetchone()
