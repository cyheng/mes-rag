"""Repository for document ingestion pipeline and VLM backfill persistence."""

from __future__ import annotations

import json
import uuid
from typing import Any

from app.core.db import db_connection


def prepare_document_row(
    dsn: str,
    *,
    file_hash: str,
    file_name: str,
    rel_str: str,
    source_abs_path: str,
    category: str,
    file_ext: str,
    file_size: int,
    vlm_enabled: bool,
    vlm_budget_limit: int,
    parser_provider: str,
    doc_key: str,
    force: bool,
) -> tuple[str, bool, str, int | None]:
    """Upsert or prepare a document row for ingestion.

    Returns (doc_id, is_reingest, prev_status, skipped_page_count).
    When skipped_page_count is not None, the caller should treat the file as skipped.
    """
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, status, page_count, is_active FROM documents WHERE sha256 = %s;",
                (file_hash,),
            )
            row = cur.fetchone()
            if row:
                existing_id, existing_status, existing_pages, existing_active = (
                    str(row[0]),
                    row[1],
                    row[2],
                    bool(row[3]),
                )
                if existing_status in ("ready", "needs_vlm") and not force:
                    if not existing_active:
                        # Re-uploading a previously archived identical version reactivates it atomically
                        cur.execute(
                            "UPDATE documents SET is_active = FALSE, updated_at = now() WHERE doc_key = %s AND id <> %s AND is_active = TRUE;",
                            (doc_key, existing_id),
                        )
                        cur.execute(
                            "UPDATE documents SET is_active = TRUE, updated_at = now() WHERE id = %s;",
                            (existing_id,),
                        )
                        conn.commit()
                    return existing_id, False, existing_status or "", int(existing_pages or 0)

                cur.execute(
                    """
                    UPDATE documents
                    SET source_abs_path = %s, vlm_enabled = %s, vlm_budget_limit = %s,
                        parser_provider = %s, error_message = NULL, updated_at = now()
                    WHERE id = %s;
                    """,
                    (source_abs_path, vlm_enabled, vlm_budget_limit, parser_provider, existing_id),
                )
                if (existing_status or "") != "ready":
                    cur.execute("UPDATE documents SET status = 'parsing' WHERE id = %s;", (existing_id,))
                conn.commit()
                return existing_id, True, existing_status or "", None

            # Check if another version with the same logical doc_key already exists
            cur.execute(
                """
                SELECT id::text, version
                FROM documents
                WHERE doc_key = %s
                ORDER BY is_active DESC, version DESC
                LIMIT 1;
                """,
                (doc_key,),
            )
            prev_ver = cur.fetchone()
            if prev_ver:
                supersedes_id = prev_ver[0]
                next_version = int(prev_ver[1] or 1) + 1
                # Stage new version with is_active = FALSE so existing v(n-1) stays searchable until atomic swap
                initial_active = False
            else:
                supersedes_id = None
                next_version = 1
                initial_active = True

            new_id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO documents (
                    id, sha256, file_name, rel_path, source_abs_path, category, file_ext,
                    file_size_bytes, status, vlm_enabled, vlm_budget_limit, parser_provider,
                    doc_key, version, is_active, supersedes_doc_id
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'parsing', %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    new_id,
                    file_hash,
                    file_name,
                    rel_str,
                    source_abs_path,
                    category,
                    file_ext,
                    file_size,
                    vlm_enabled,
                    vlm_budget_limit,
                    parser_provider,
                    doc_key,
                    next_version,
                    initial_active,
                    supersedes_id,
                ),
            )
            conn.commit()
            return new_id, False, "", None


def commit_ingested_document_atomic(
    dsn: str,
    *,
    doc_id: str,
    doc_key: str,
    is_reingest: bool,
    use_batch_db_insert: bool,
    page_rows: list[tuple],
    chunk_rows: list[tuple],
    page_count: int,
    vlm_used: int,
) -> None:
    page_sql = """
        INSERT INTO document_pages (
            doc_id, page_no, page_title, group_id, page_type, raw_char_count,
            is_vlm_candidate, vlm_triage_keep, vlm_triage_reason, vlm_parsed,
            thumb_rel_path, image_rel_path
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
    """
    chunk_sql = """
        INSERT INTO chunks (
            doc_id, chunk_index, chunk_type, content, code_tokens,
            section_path, locator_type, locator_label, page_numbers,
            primary_page_no, group_id, image_rel_path, category, metadata, embedding
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s, %s::jsonb, %s::vector
        );
    """
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            if is_reingest:
                cur.execute("DELETE FROM document_pages WHERE doc_id = %s;", (doc_id,))
                cur.execute("DELETE FROM chunks WHERE doc_id = %s;", (doc_id,))
            if use_batch_db_insert:
                if page_rows:
                    cur.executemany(page_sql, page_rows)
                if chunk_rows:
                    cur.executemany(chunk_sql, chunk_rows)
            else:
                for row_p in page_rows:
                    cur.execute(page_sql, row_p)
                for row_c in chunk_rows:
                    cur.execute(chunk_sql, row_c)

            cur.execute(
                """
                UPDATE documents
                SET is_active = FALSE, updated_at = now()
                WHERE doc_key = %s AND id <> %s AND is_active = TRUE;
                """,
                (doc_key, doc_id),
            )
            cur.execute(
                """
                UPDATE documents
                SET page_count = %s, vlm_pages_used = %s, status = 'ready',
                    is_active = TRUE, error_message = NULL, updated_at = now()
                WHERE id = %s;
                """,
                (page_count, vlm_used, doc_id),
            )
        conn.commit()


def save_ingest_metrics(dsn: str, doc_id: str, metrics_payload: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET ingest_metrics_json = %s::jsonb WHERE id = %s;",
                (json.dumps(metrics_payload, ensure_ascii=False), doc_id),
            )


def update_document_status(
    dsn: str,
    doc_id: str,
    status: str,
    error_message: str | None = None,
    page_count: int | None = None,
) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            if page_count is not None:
                cur.execute(
                    "UPDATE documents SET status = %s, error_message = %s, page_count = %s, updated_at = now() WHERE id = %s;",
                    (status, error_message, page_count, doc_id),
                )
            else:
                cur.execute(
                    "UPDATE documents SET status = %s, error_message = %s, updated_at = now() WHERE id = %s;",
                    (status, error_message, doc_id),
                )


def load_pages_for_vlm_backfill(
    dsn: str,
    doc_id: str,
    *,
    reset: bool = False,
) -> tuple[str, list[tuple]]:
    if reset:
        with db_connection(dsn) as conn_r:
            with conn_r.cursor() as cur_r:
                cur_r.execute("DELETE FROM chunks WHERE doc_id = %s AND chunk_type = 'visual';", (doc_id,))
                cur_r.execute(
                    """
                    UPDATE document_pages
                    SET is_vlm_candidate = FALSE,
                        vlm_triage_keep = NULL,
                        vlm_triage_reason = NULL,
                        vlm_parsed = FALSE,
                        thumb_rel_path = NULL,
                        image_rel_path = NULL
                    WHERE doc_id = %s;
                    """,
                    (doc_id,),
                )
                cur_r.execute("UPDATE documents SET vlm_pages_used = 0 WHERE id = %s;", (doc_id,))
            conn_r.commit()

    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT category FROM documents WHERE id = %s;", (doc_id,))
            drow = cur.fetchone()
            cat_val = drow[0] if drow else "MES"
            cur.execute(
                """
                SELECT page_no, page_title, group_id, page_type, raw_char_count,
                       is_vlm_candidate, vlm_triage_keep, vlm_triage_reason,
                       vlm_parsed, thumb_rel_path, image_rel_path
                FROM document_pages
                WHERE doc_id = %s
                ORDER BY page_no ASC;
                """,
                (doc_id,),
            )
            return cat_val, cur.fetchall()


def insert_vlm_backfill_chunks(
    dsn: str,
    doc_id: str,
    chunk_records: list[tuple[str, str, str, str, str, list[int], int, str | None, str | None, str, str]],
) -> None:
    """Insert newly extracted visual chunks after VLM backfill."""
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(MAX(chunk_index), 0) FROM chunks WHERE doc_id = %s;", (doc_id,))
            next_idx = cur.fetchone()[0] + 1
            for (
                content,
                code_tokens,
                section,
                locator_type,
                locator,
                page_numbers,
                page_no,
                group_id,
                image_rel_path,
                category,
                vec_lit,
            ) in chunk_records:
                cur.execute(
                    """
                    INSERT INTO chunks (
                        doc_id, chunk_index, chunk_type, content, code_tokens,
                        section_path, locator_type, locator_label, page_numbers,
                        primary_page_no, group_id, image_rel_path, category, metadata, embedding
                    )
                    VALUES (%s, %s, 'visual', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, '{"vlm_backfill": true}'::jsonb, %s::vector);
                    """,
                    (
                        doc_id,
                        next_idx,
                        content,
                        code_tokens,
                        section,
                        locator_type,
                        locator,
                        page_numbers,
                        page_no,
                        group_id,
                        image_rel_path,
                        category,
                        vec_lit,
                    ),
                )
                next_idx += 1
        conn.commit()


def persist_vlm_backfill_pages_and_metrics(
    dsn: str,
    *,
    doc_id: str,
    page_rows: list[tuple],
    reset: bool,
    max_valid_page: int,
    ext: str,
    total_vlm_pages: int,
    vlm_ms: int,
    render_ms: int,
) -> None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            for row in page_rows:
                cur.execute(
                    """
                    INSERT INTO document_pages (
                        doc_id, page_no, page_title, group_id, page_type, raw_char_count,
                        is_vlm_candidate, vlm_triage_keep, vlm_triage_reason, vlm_parsed,
                        thumb_rel_path, image_rel_path
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (doc_id, page_no) DO UPDATE SET
                        page_title = CASE WHEN EXCLUDED.page_title <> '' THEN EXCLUDED.page_title ELSE document_pages.page_title END,
                        page_type = EXCLUDED.page_type,
                        is_vlm_candidate = EXCLUDED.is_vlm_candidate,
                        vlm_triage_keep = COALESCE(EXCLUDED.vlm_triage_keep, document_pages.vlm_triage_keep),
                        vlm_triage_reason = COALESCE(EXCLUDED.vlm_triage_reason, document_pages.vlm_triage_reason),
                        vlm_parsed = (document_pages.vlm_parsed OR EXCLUDED.vlm_parsed),
                        thumb_rel_path = COALESCE(EXCLUDED.thumb_rel_path, document_pages.thumb_rel_path),
                        image_rel_path = COALESCE(EXCLUDED.image_rel_path, document_pages.image_rel_path);
                    """,
                    row,
                )
            if reset and max_valid_page > 0:
                cur.execute(
                    "DELETE FROM document_pages WHERE doc_id = %s AND page_no > %s;",
                    (doc_id, max_valid_page),
                )
            cur.execute(
                """
                UPDATE documents
                SET vlm_pages_used = %s,
                    vlm_enabled = TRUE,
                    page_count = CASE WHEN %s > 0 THEN %s ELSE page_count END,
                    ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb,
                    updated_at = now()
                WHERE id = %s;
                """,
                (
                    total_vlm_pages,
                    max_valid_page if (reset and ext == ".pptx") else 0,
                    max_valid_page if (reset and ext == ".pptx") else 0,
                    json.dumps({"vlm_ms": vlm_ms, "render_ms": render_ms}),
                    doc_id,
                ),
            )
        conn.commit()
