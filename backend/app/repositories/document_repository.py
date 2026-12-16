"""Repository for `documents`, `document_pages`, and manual visual `chunks` persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.db import db_connection
from app.repositories.common import InvalidStateError, RecordNotFoundError


def list_documents(
    dsn: str,
    *,
    category: str | None = None,
    status: str | None = None,
    q: str | None = None,
    notebook_id: str | None = None,
    include_archived: bool = False,
) -> dict[str, Any]:
    where = ["1=1"]
    params: list[Any] = []
    if not include_archived:
        where.append("d.is_active = TRUE")
    if category:
        where.append("d.category = %s")
        params.append(category)
    if status:
        where.append("d.status = %s")
        params.append(status)
    if q:
        where.append("d.file_name ILIKE %s")
        params.append(f"%{q}%")
    if notebook_id:
        where.append("EXISTS (SELECT 1 FROM notebook_documents nd WHERE nd.doc_id = d.id AND nd.notebook_id = %s)")
        params.append(notebook_id)

    sql = f"""
        SELECT
            d.id::text, d.file_name, d.rel_path, d.category, d.file_ext,
            d.file_size_bytes, d.page_count, d.status, d.error_message,
            d.vlm_pages_used, (d.preview_json IS NOT NULL) AS has_preview,
            (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count,
            d.created_at,
            d.doc_key, d.version, d.is_active,
            (SELECT count(*) FROM documents d2 WHERE d2.doc_key = d.doc_key) AS version_count
        FROM documents d
        WHERE {' AND '.join(where)}
        ORDER BY d.category ASC, d.created_at DESC;
    """

    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            docs = [
                {
                    "id": r[0],
                    "file_name": r[1],
                    "rel_path": r[2],
                    "category": r[3],
                    "file_ext": r[4],
                    "file_size_bytes": r[5],
                    "page_count": r[6],
                    "status": r[7],
                    "error_message": r[8],
                    "vlm_pages_used": r[9],
                    "has_preview": r[10],
                    "chunk_count": r[11],
                    "created_at": r[12].isoformat(),
                    "doc_key": r[13] or "",
                    "version": int(r[14] or 1),
                    "is_active": bool(r[15]),
                    "version_count": int(r[16] or 1),
                }
                for r in cur.fetchall()
            ]
            cur.execute("SELECT category, count(*) FROM documents WHERE is_active = TRUE GROUP BY category ORDER BY count(*) DESC;")
            categories = [{"name": r[0], "count": r[1]} for r in cur.fetchall()]
    return {"documents": docs, "categories": categories}


def fetch_document_tree_rows(dsn: str, *, include_archived: bool = False) -> list[tuple]:
    where_sql = "1=1" if include_archived else "d.is_active = TRUE"
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    d.id::text, d.file_name, d.rel_path, d.category, d.file_ext,
                    d.file_size_bytes, d.page_count, d.status, d.error_message,
                    d.vlm_pages_used, (d.preview_json IS NOT NULL) AS has_preview,
                    (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count,
                    d.created_at,
                    (d.source_abs_path IS NOT NULL) AS has_source_file,
                    (SELECT count(*) FROM document_pages p WHERE p.doc_id = d.id AND p.image_rel_path IS NOT NULL) AS rendered_pages_count,
                    d.ingest_metrics_json,
                    d.doc_key, d.version, d.is_active,
                    (SELECT count(*) FROM documents d2 WHERE d2.doc_key = d.doc_key) AS version_count
                FROM documents d
                WHERE {where_sql}
                ORDER BY d.rel_path ASC, d.file_name ASC, d.version DESC;
                """
            )
            return cur.fetchall()


def list_document_versions(dsn: str, doc_id: str) -> tuple[str, list[dict[str, Any]]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_key FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise RecordNotFoundError("文档不存在")
            dk = row[0]
            cur.execute(
                """
                SELECT d.id::text, d.file_name, d.version, d.is_active, d.status,
                       d.sha256, d.page_count, d.file_size_bytes,
                       (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count,
                       d.created_at
                FROM documents d
                WHERE d.doc_key = %s
                ORDER BY d.version DESC, d.created_at DESC;
                """,
                (dk,),
            )
            items = [
                {
                    "id": r[0],
                    "file_name": r[1],
                    "version": int(r[2] or 1),
                    "is_active": bool(r[3]),
                    "status": r[4],
                    "sha256_short": (r[5] or "")[:12],
                    "page_count": r[6],
                    "file_size_bytes": r[7],
                    "chunk_count": r[8],
                    "created_at": r[9].isoformat(),
                }
                for r in cur.fetchall()
            ]
            return dk, items


def activate_document_version(dsn: str, doc_id: str) -> dict[str, Any]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT doc_key, version, file_name, status FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise RecordNotFoundError("文档不存在")
            dk, ver, fname, st = row
            if st != "ready":
                raise InvalidStateError(f"仅可激活已就绪版本（当前状态：{st}）")
            cur.execute(
                "UPDATE documents SET is_active = FALSE, updated_at = now() WHERE doc_key = %s AND id <> %s;",
                (dk, doc_id),
            )
            cur.execute(
                "UPDATE documents SET is_active = TRUE, updated_at = now() WHERE id = %s;",
                (doc_id,),
            )
        conn.commit()
    return {"ok": True, "doc_id": doc_id, "doc_key": dk, "version": int(ver or 1), "file_name": fname}


def delete_document(dsn: str, doc_id: str) -> str:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s RETURNING file_name;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise RecordNotFoundError("Document not found")
        conn.commit()
        return row[0]


def get_document_status(dsn: str, doc_id: str) -> str:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT status FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            return row[0] if row else ""


def get_document_preview_json(dsn: str, doc_id: str) -> Any:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT preview_json FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise RecordNotFoundError("Document not found")
            return row[0]


def load_document_preview(dsn: str, doc_id: str) -> tuple[str, dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT file_name, preview_json FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise RecordNotFoundError("文档不存在")
            preview = dict(row[1]) if isinstance(row[1], dict) else {}
            return str(row[0]), preview


def save_document_preview(dsn: str, doc_id: str, preview: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET preview_json = %s::jsonb, updated_at = now() WHERE id = %s;",
                (json.dumps(preview, ensure_ascii=False), doc_id),
            )


def merge_ingest_metrics(dsn: str, doc_id: str, metrics: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb
                WHERE id = %s;
                """,
                (json.dumps(metrics), doc_id),
            )


def list_page_render_candidates(dsn: str, doc_id: str) -> list[tuple]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT page_no, is_vlm_candidate, page_type
                FROM document_pages
                WHERE doc_id = %s
                ORDER BY page_no ASC;
                """,
                (doc_id,),
            )
            return cur.fetchall()


def save_rendered_pages(
    dsn: str,
    doc_id: str,
    rendered_map: dict[int, tuple[Path, Path]],
    storage_root: Path,
    render_ms: int,
) -> None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            for pno, (hd_path, thumb_path) in rendered_map.items():
                hd_rel = str(hd_path.relative_to(storage_root)).replace("\\", "/")
                th_rel = str(thumb_path.relative_to(storage_root)).replace("\\", "/")
                cur.execute(
                    """
                    INSERT INTO document_pages (doc_id, page_no, is_vlm_candidate, image_rel_path, thumb_rel_path)
                    VALUES (%s, %s, TRUE, %s, %s)
                    ON CONFLICT (doc_id, page_no)
                    DO UPDATE SET image_rel_path = EXCLUDED.image_rel_path, thumb_rel_path = EXCLUDED.thumb_rel_path, is_vlm_candidate = TRUE;
                    """,
                    (doc_id, pno, hd_rel, th_rel),
                )
                cur.execute(
                    "UPDATE chunks SET image_rel_path = %s WHERE doc_id = %s AND primary_page_no = %s AND image_rel_path IS NULL;",
                    (hd_rel, doc_id, pno),
                )
            cur.execute(
                "UPDATE documents SET ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb WHERE id = %s;",
                (json.dumps({"render_ms": render_ms}), doc_id),
            )
        conn.commit()


def list_document_pages(dsn: str, doc_id: str) -> list[dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT primary_page_no, content
                FROM chunks
                WHERE doc_id = %s AND chunk_type = 'visual' AND primary_page_no IS NOT NULL
                ORDER BY chunk_index ASC;
                """,
                (doc_id,),
            )
            captions_by_page: dict[int, str] = {}
            for pno, txt in cur.fetchall():
                if pno is not None and txt:
                    captions_by_page[pno] = (
                        f"{captions_by_page[pno]}\n\n{txt.strip()}"
                        if pno in captions_by_page
                        else txt.strip()
                    )

            cur.execute(
                """
                SELECT page_no, page_title, page_type, is_vlm_candidate, vlm_triage_keep,
                       vlm_triage_reason, vlm_parsed, image_rel_path, thumb_rel_path
                FROM document_pages
                WHERE doc_id = %s
                ORDER BY page_no ASC;
                """,
                (doc_id,),
            )
            return [
                {
                    "page_no": r[0],
                    "page_title": r[1],
                    "page_type": r[2],
                    "is_vlm_candidate": r[3],
                    "vlm_triage_keep": r[4],
                    "vlm_triage_reason": r[5],
                    "vlm_parsed": r[6],
                    "image_url": f"/assets/{r[7]}" if r[7] else None,
                    "thumb_url": f"/assets/{r[8]}" if r[8] else None,
                    "vlm_caption": captions_by_page.get(r[0]),
                }
                for r in cur.fetchall()
            ]


def get_page_for_manual_vlm(dsn: str, doc_id: str, page_no: int) -> tuple[Any, ...]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.image_rel_path, p.page_title, p.group_id, d.file_ext, d.category
                FROM document_pages p
                JOIN documents d ON d.id = p.doc_id
                WHERE p.doc_id = %s AND p.page_no = %s;
                """,
                (doc_id, page_no),
            )
            row = cur.fetchone()
            if not row or not row[0]:
                raise RecordNotFoundError("该页未找到已渲染的高清原图，无法手动看图")
            return row


def get_document_source_info(dsn: str, doc_id: str) -> tuple[str, str, str | None, str] | None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_name, rel_path, source_abs_path, category FROM documents WHERE id = %s;",
                (doc_id,),
            )
            return cur.fetchone()


def get_chunk_for_highlight(dsn: str, doc_id: str, chunk_id: int) -> tuple[str, int | None, int | None]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT content, page_numbers, primary_page_no FROM chunks WHERE id = %s AND doc_id = %s;",
                (chunk_id, doc_id),
            )
            row = cur.fetchone()
            if not row:
                return "", None, None
            content, page_numbers, primary_page_no = row
            p_start = min(page_numbers) if page_numbers else primary_page_no
            p_end = max(page_numbers) if page_numbers else primary_page_no
            return str(content or ""), p_start, p_end


def get_document_skeleton_rows(dsn: str, doc_id: str) -> tuple[tuple[str, str, int], list[tuple]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT file_name, category, page_count FROM documents WHERE id = %s;", (doc_id,))
            doc_row = cur.fetchone()
            if not doc_row:
                raise RecordNotFoundError(f"Document not found: {doc_id}")
            cur.execute(
                """
                SELECT chunk_index, section_path, locator_label, chunk_type, content
                FROM chunks
                WHERE doc_id = %s
                ORDER BY chunk_index ASC;
                """,
                (doc_id,),
            )
            chunk_rows = cur.fetchall()
    return doc_row, chunk_rows


def save_document_preview_preserving_flowcharts(
    dsn: str, doc_id: str, preview: dict[str, Any]
) -> dict[str, Any]:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT preview_json FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            existing = row[0] if (row and isinstance(row[0], dict)) else {}
            if isinstance(existing.get("flowcharts"), list):
                preview["flowcharts"] = existing["flowcharts"]
            cur.execute(
                "UPDATE documents SET preview_json = %s::jsonb, updated_at = now() WHERE id = %s;",
                (json.dumps(preview, ensure_ascii=False), doc_id),
            )
    return preview


def save_manual_vlm_chunk(
    dsn: str,
    *,
    doc_id: str,
    page_no: int,
    content: str,
    code_tokens: str,
    section: str,
    locator_type: str,
    locator: str,
    group_id: str | None,
    img_rel: str,
    category: str,
    vec_literal: str,
) -> int:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(MAX(chunk_index), 0) + 1 FROM chunks WHERE doc_id = %s;", (doc_id,))
            next_idx = cur.fetchone()[0]
            cur.execute(
                """
                INSERT INTO chunks (
                    doc_id, chunk_index, chunk_type, content, code_tokens,
                    section_path, locator_type, locator_label, page_numbers,
                    primary_page_no, group_id, image_rel_path, category, metadata, embedding
                )
                VALUES (%s, %s, 'visual', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, '{"manual_vlm": true}'::jsonb, %s::vector)
                RETURNING id;
                """,
                (
                    doc_id,
                    next_idx,
                    content,
                    code_tokens,
                    section,
                    locator_type,
                    locator,
                    [page_no],
                    page_no,
                    group_id,
                    img_rel,
                    category,
                    vec_literal,
                ),
            )
            cid = cur.fetchone()[0]
            cur.execute(
                "UPDATE document_pages SET vlm_parsed = TRUE, vlm_triage_keep = TRUE, vlm_triage_reason = 'manual' WHERE doc_id = %s AND page_no = %s;",
                (doc_id, page_no),
            )
            cur.execute("UPDATE documents SET vlm_pages_used = vlm_pages_used + 1 WHERE id = %s;", (doc_id,))
        conn.commit()
        return cid


def list_all_doc_ids(dsn: str) -> set[str]:
    """Return every document UUID currently stored in ParadeDB (used for storage orphan GC)."""
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id::text FROM documents;")
            return {r[0] for r in cur.fetchall()}
