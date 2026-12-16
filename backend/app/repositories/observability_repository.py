"""Repository for observability metrics across `llm_usage_logs`, `documents`, and `chunks`."""

from __future__ import annotations

from typing import Any

from app.core.db import db_connection


def insert_llm_usage_log(
    dsn: str,
    *,
    trace_id: str | None,
    scene: str,
    role: str,
    provider: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
    estimated_cost_cny: float,
) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO llm_usage_logs (
                    trace_id, scene, model_role, provider, model_name,
                    prompt_tokens, completion_tokens, latency_ms, estimated_cost_cny
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    trace_id,
                    scene,
                    role,
                    provider,
                    model_name,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    round(estimated_cost_cny, 6),
                ),
            )


def load_observability_stats(dsn: str) -> tuple[Any, list[dict[str, Any]], Any, list[tuple]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS calls,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                    COALESCE(SUM(estimated_cost_cny), 0)::float AS total_cost_cny,
                    COALESCE(AVG(latency_ms), 0)::int AS avg_latency_ms
                FROM llm_usage_logs;
                """
            )
            tot_row = cur.fetchone()
            cur.execute(
                """
                SELECT scene, model_name, COUNT(*) AS calls,
                       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens,
                       COALESCE(AVG(latency_ms), 0)::int AS avg_ms,
                       COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::int AS p95_ms,
                       COALESCE(SUM(estimated_cost_cny), 0)::float AS cost_cny
                FROM llm_usage_logs
                GROUP BY scene, model_name
                ORDER BY calls DESC;
                """
            )
            scene_rows = [
                {
                    "scene": r[0],
                    "model": r[1],
                    "calls": r[2],
                    "tokens": r[3],
                    "avg_ms": r[4],
                    "p95_ms": r[5],
                    "cost_cny": round(r[6], 4),
                }
                for r in cur.fetchall()
            ]
            cur.execute(
                """
                SELECT
                    (SELECT count(*) FROM documents WHERE status = 'ready') AS docs_ready,
                    (SELECT count(*) FROM documents WHERE status = 'needs_vlm') AS docs_needs_vlm,
                    (SELECT count(*) FROM documents WHERE status = 'failed') AS docs_failed,
                    (SELECT count(*) FROM chunks) AS total_chunks,
                    pg_size_pretty(pg_database_size(current_database())) AS db_size;
                """
            )
            db_row = cur.fetchone()

            # Per-document ingestion stage timings
            cur.execute(
                """
                SELECT id::text, file_name, file_ext, file_size_bytes, page_count, status,
                       vlm_pages_used, ingest_metrics_json, updated_at,
                       (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count
                FROM documents d
                WHERE ingest_metrics_json <> '{}'::jsonb
                ORDER BY updated_at DESC;
                """
            )
            ing_rows = cur.fetchall()
    return tot_row, scene_rows, db_row, ing_rows
