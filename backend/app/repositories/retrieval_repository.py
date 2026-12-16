"""Repository for ParadeDB hybrid retrieval (pg_search BM25 + pgvector HNSW) and scope/group metadata."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import psycopg

from app.core.db import db_connection
from app.core.logging import get_logger

logger = get_logger(__name__)


def resolve_scope_doc_ids(
    conn: psycopg.Connection,
    *,
    mode: str,
    doc_ids: list[str] | None = None,
    categories: list[str] | None = None,
    notebook_id: str | None = None,
    include_archived: bool = False,
) -> list[str] | None:
    """Resolve ScopeFilter parameters into a list of ready document IDs (or None for whole corpus)."""
    active_clause = "" if include_archived else " AND d.is_active = TRUE"

    if mode == "all":
        return None
    if mode == "docs":
        return doc_ids or []
    with conn.cursor() as cur:
        if mode == "categories" and categories:
            cur.execute(
                f"SELECT d.id::text FROM documents d WHERE d.status = 'ready' AND d.category = ANY(%s){active_clause};",
                (categories,),
            )
            return [r[0] for r in cur.fetchall()]
        if mode == "notebook" and notebook_id:
            cur.execute(
                f"""
                SELECT d.id::text FROM documents d
                JOIN notebook_documents nd ON nd.doc_id = d.id
                WHERE d.status = 'ready' AND nd.notebook_id = %s{active_clause};
                """,
                (notebook_id,),
            )
            return [r[0] for r in cur.fetchall()]
    return None


def list_ready_doc_names(conn: psycopg.Connection, *, include_archived: bool = False) -> list[tuple[str, str]]:
    """Return `(doc_id, file_name)` pairs for all ready documents (active-only by default)."""
    where_sql = "status = 'ready'" if include_archived else "status = 'ready' AND is_active = TRUE"
    with conn.cursor() as cur:
        cur.execute(f"SELECT id::text, file_name FROM documents WHERE {where_sql};")
        return list(cur.fetchall())


def _run_chunk_recall_queries(
    conn: psycopg.Connection,
    *,
    query: str,
    code_q: str,
    query_vec_literal: str | None,
    mode: str,
    include_archived: bool,
    doc_filter: list[str] | None,
    exclude_visual: bool,
    limit_k: int,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    b_rows: list[tuple[Any, ...]] = []
    v_rows: list[tuple[Any, ...]] = []
    w_clauses: list[str] = ["d.status = 'ready'"]
    b_params: list[Any] = []
    if not include_archived:
        w_clauses.append("d.is_active = TRUE")
    if doc_filter is not None:
        w_clauses.append("c.doc_id = ANY(%s::uuid[])")
        b_params.append(doc_filter)
    if exclude_visual:
        w_clauses.append("c.chunk_type <> 'visual'")
    b_where = " AND ".join(w_clauses)

    with conn.cursor() as cur:
        if mode in ("bm25", "hybrid"):
            if code_q:
                bm25_cond = "(c.content ||| %s::pdb.jieba OR c.code_tokens ||| %s::pdb.whitespace)"
                bm25_params = [query, code_q, *b_params, limit_k]
            else:
                bm25_cond = "(c.content ||| %s::pdb.jieba)"
                bm25_params = [query, *b_params, limit_k]

            bm25_sql = f"""
                SELECT
                    c.id, c.doc_id::text, d.file_name, c.category, c.chunk_type,
                    c.content, c.section_path, c.locator_label, c.page_numbers,
                    c.primary_page_no, c.group_id, c.image_rel_path,
                    pdb.score(c.id) AS bm25_score
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE {bm25_cond} AND {b_where}
                ORDER BY bm25_score DESC
                LIMIT %s;
            """
            try:
                cur.execute(bm25_sql, bm25_params)
                b_rows = list(cur.fetchall())
            except Exception as exc:
                logger.warning("BM25 query failed, falling back to vector: %s", exc)
                conn.rollback()

        if mode in ("vector", "hybrid") and query_vec_literal is not None:
            vec_sql = f"""
                SELECT
                    c.id, c.doc_id::text, d.file_name, c.category, c.chunk_type,
                    c.content, c.section_path, c.locator_label, c.page_numbers,
                    c.primary_page_no, c.group_id, c.image_rel_path,
                    (1.0 - (c.embedding <=> %s::vector)) AS vec_score
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.embedding IS NOT NULL AND {b_where}
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s;
            """
            cur.execute(vec_sql, [query_vec_literal, *b_params, query_vec_literal, limit_k])
            v_rows = list(cur.fetchall())
    return b_rows, v_rows


def run_hybrid_recall(
    dsn: str,
    *,
    query: str,
    code_q: str,
    query_vec_literal: str | None,
    scope_mode: str,
    scope_doc_ids: list[str] | None,
    scope_categories: list[str] | None,
    scope_notebook_id: str | None,
    include_archived: bool,
    mode: str,
    top_k: int,
    exclude_visual: bool,
    detect_mentioned_docs_fn: Callable[[psycopg.Connection], list[str]],
) -> tuple[list[tuple[str, list[tuple[Any, ...]]]], list[tuple[str, list[tuple[Any, ...]]]], list[str], bool]:
    """Execute BM25 and vector recall groups in a single pooled DB session.

    Returns ``(bm25_groups, vec_groups, routed_doc_ids, empty_scope)``.
    """
    b_groups: list[tuple[str, list[tuple[Any, ...]]]] = []
    v_groups: list[tuple[str, list[tuple[Any, ...]]]] = []
    routed: list[str] = []

    with db_connection(dsn) as conn:
        allowed_docs = resolve_scope_doc_ids(
            conn,
            mode=scope_mode,
            doc_ids=scope_doc_ids,
            categories=scope_categories,
            notebook_id=scope_notebook_id,
            include_archived=include_archived,
        )
        if allowed_docs is not None and len(allowed_docs) == 0:
            return [], [], [], True

        # Filename-aware soft routing when searching whole corpus or large scope (>5 docs)
        if allowed_docs is None or len(allowed_docs) > 5:
            mentioned = detect_mentioned_docs_fn(conn)
            if allowed_docs is not None:
                mentioned = [d for d in mentioned if d in allowed_docs]
            routed = mentioned

        if routed:
            per_doc_k = max(8, top_k // len(routed) + 4)
            for rdid in routed:
                br, vr = _run_chunk_recall_queries(
                    conn,
                    query=query,
                    code_q=code_q,
                    query_vec_literal=query_vec_literal,
                    mode=mode,
                    include_archived=include_archived,
                    doc_filter=[rdid],
                    exclude_visual=exclude_visual,
                    limit_k=per_doc_k,
                )
                source = f"routed:{rdid}"
                b_groups.append((source, br))
                v_groups.append((source, vr))
            br_g, vr_g = _run_chunk_recall_queries(
                conn,
                query=query,
                code_q=code_q,
                query_vec_literal=query_vec_literal,
                mode=mode,
                include_archived=include_archived,
                doc_filter=allowed_docs,
                exclude_visual=exclude_visual,
                limit_k=max(6, top_k // 3),
            )
            b_groups.append(("global_fallback", br_g))
            v_groups.append(("global_fallback", vr_g))
        else:
            br, vr = _run_chunk_recall_queries(
                conn,
                query=query,
                code_q=code_q,
                query_vec_literal=query_vec_literal,
                mode=mode,
                include_archived=include_archived,
                doc_filter=allowed_docs,
                exclude_visual=exclude_visual,
                limit_k=top_k,
            )
            b_groups.append(("global", br))
            v_groups.append(("global", vr))

    return b_groups, v_groups, routed, False


def fetch_group_page_images(
    dsn: str,
    group_keys: set[tuple[str, str]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Fetch sibling slide screenshots grouped by `(doc_id, group_id)`."""
    if not group_keys:
        return {}
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            for doc_id, gid in group_keys:
                cur.execute(
                    """
                    SELECT page_no, page_title, image_rel_path
                    FROM document_pages
                    WHERE doc_id = %s AND group_id = %s AND image_rel_path IS NOT NULL
                    ORDER BY page_no;
                    """,
                    (doc_id, gid),
                )
                imgs = [
                    {"page_no": r[0], "page_title": r[1], "image_url": f"/assets/{r[2]}"}
                    for r in cur.fetchall()
                ]
                if imgs:
                    out[(doc_id, gid)] = imgs
    return out


def fetch_scope_doc_meta_rows(
    dsn: str,
    *,
    scope_mode: str,
    scope_doc_ids: list[str] | None,
    scope_categories: list[str] | None,
    scope_notebook_id: str | None,
    include_archived: bool,
) -> list[tuple[str, str, str, str]]:
    """Fetch `(doc_id, file_name, category, rel_path)` rows for ready docs matching the scope."""
    active_clause = "" if include_archived else " AND d.is_active = TRUE"
    with db_connection(dsn) as conn:
        allowed_docs = resolve_scope_doc_ids(
            conn,
            mode=scope_mode,
            doc_ids=scope_doc_ids,
            categories=scope_categories,
            notebook_id=scope_notebook_id,
            include_archived=include_archived,
        )
        if allowed_docs is not None and len(allowed_docs) == 0:
            return []
        with conn.cursor() as cur:
            if allowed_docs is not None:
                cur.execute(
                    f"""
                    SELECT d.id::text, d.file_name, COALESCE(d.category, ''), COALESCE(d.rel_path, '')
                    FROM documents d
                    WHERE d.status = 'ready' AND d.id = ANY(%s::uuid[]){active_clause};
                    """,
                    (allowed_docs,),
                )
            else:
                cur.execute(
                    f"""
                    SELECT d.id::text, d.file_name, COALESCE(d.category, ''), COALESCE(d.rel_path, '')
                    FROM documents d
                    WHERE d.status = 'ready'{active_clause};
                    """
                )
            return [(r[0], r[1], r[2], r[3]) for r in cur.fetchall()]
