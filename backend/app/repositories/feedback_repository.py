"""Repository for `message_feedback` storage, summary queries, and eval dataset export."""

from __future__ import annotations

import json
from typing import Any

from app.core.db import db_connection
from app.repositories.common import is_undefined_column, rollback_quietly


def upsert_feedback(
    dsn: str,
    *,
    message_id: str | None,
    conversation_id: str | None,
    rating: int,
    reason_tag: str,
    comment: str,
    question: str,
    rewritten_query: str | None,
    answer_snapshot: str,
    citations: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    conv_id = conversation_id
    clean_question = question.strip()
    rewritten = rewritten_query
    answer = answer_snapshot
    cites = citations
    diags = diagnostics

    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            if message_id:
                cur.execute(
                    """
                    SELECT conversation_id::text, content, rewritten_query, citations_json, diagnostics_json, created_at
                    FROM messages
                    WHERE id = %s;
                    """,
                    (message_id,),
                )
                mrow = cur.fetchone()
                if mrow:
                    conv_id = conv_id or mrow[0]
                    answer = answer or (mrow[1] or "")
                    rewritten = rewritten or mrow[2]
                    if not cites and mrow[3]:
                        cites = mrow[3]
                    if not diags and mrow[4]:
                        diags = mrow[4]
                    if not clean_question:
                        cur.execute(
                            """
                            SELECT content FROM messages
                            WHERE conversation_id = %s AND role = 'user' AND created_at <= %s
                            ORDER BY created_at DESC LIMIT 1;
                            """,
                            (mrow[0], mrow[5]),
                        )
                        qrow = cur.fetchone()
                        if qrow:
                            clean_question = qrow[0] or ""

                cur.execute(
                    """
                    INSERT INTO message_feedback (
                        message_id, conversation_id, rating, reason_tag, comment,
                        question, rewritten_query, answer_snapshot, citations_json, diagnostics_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                    ON CONFLICT (message_id) WHERE message_id IS NOT NULL
                    DO UPDATE SET
                        rating = EXCLUDED.rating,
                        reason_tag = EXCLUDED.reason_tag,
                        comment = EXCLUDED.comment,
                        question = CASE WHEN EXCLUDED.question <> '' THEN EXCLUDED.question ELSE message_feedback.question END,
                        updated_at = now()
                    RETURNING id::text, created_at;
                    """,
                    (
                        message_id,
                        conv_id,
                        rating,
                        reason_tag.strip()[:64],
                        comment.strip()[:1000],
                        clean_question,
                        rewritten,
                        answer,
                        json.dumps(cites, ensure_ascii=False),
                        json.dumps(diags, ensure_ascii=False),
                    ),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO message_feedback (
                        conversation_id, rating, reason_tag, comment,
                        question, rewritten_query, answer_snapshot, citations_json, diagnostics_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                    RETURNING id::text, created_at;
                    """,
                    (
                        conv_id,
                        rating,
                        reason_tag.strip()[:64],
                        comment.strip()[:1000],
                        clean_question,
                        rewritten,
                        answer,
                        json.dumps(cites, ensure_ascii=False),
                        json.dumps(diags, ensure_ascii=False),
                    ),
                )
            fid, ts = cur.fetchone()
        conn.commit()
    return {
        "ok": True,
        "id": fid,
        "message_id": message_id,
        "rating": rating,
        "reason_tag": reason_tag.strip(),
        "comment": comment.strip(),
        "created_at": ts.isoformat(),
    }


def _query_feedback_with_mode(
    cur: Any,
    *,
    rating: int | None,
    reason_tag: str | None,
    source_filter: str | None,
    limit: int,
    with_source: bool,
) -> dict[str, Any]:
    where = ["1=1"]
    params: list[Any] = []
    if rating in (-1, 1):
        where.append("rating = %s")
        params.append(rating)
    if isinstance(reason_tag, str) and reason_tag:
        where.append("reason_tag = %s")
        params.append(reason_tag)
    if source_filter:
        if with_source:
            where.append("source = %s")
            params.append(source_filter)
        elif source_filter == "feishu":
            # Old DB has no source column, so every existing row counts as web.
            where.append("FALSE")
    where_sql = " AND ".join(where)
    item_params = [*params, limit]

    cur.execute(
        f"""
        SELECT
            COUNT(*) AS total,
            COUNT(*) FILTER (WHERE rating = 1) AS pos_cnt,
            COUNT(*) FILTER (WHERE rating = -1) AS neg_cnt
        FROM message_feedback
        WHERE {where_sql};
        """,
        params,
    )
    srow = cur.fetchone()
    cur.execute(
        f"""
        SELECT COALESCE(NULLIF(reason_tag, ''), 'unspecified') AS tag, COUNT(*)
        FROM message_feedback
        WHERE {where_sql} AND rating = -1
        GROUP BY tag
        ORDER BY COUNT(*) DESC;
        """,
        params,
    )
    by_reason = [{"reason_tag": r[0], "count": r[1]} for r in cur.fetchall()]
    if with_source:
        cur.execute(
            """
            SELECT COALESCE(source, 'web') AS src, COUNT(*)
            FROM message_feedback
            GROUP BY src
            ORDER BY COUNT(*) DESC;
            """
        )
        by_source = [{"source": r[0], "count": r[1]} for r in cur.fetchall()]
        cur.execute(
            f"""
            SELECT id::text, message_id::text, conversation_id::text, rating, reason_tag, comment,
                   question, rewritten_query, answer_snapshot, citations_json, diagnostics_json,
                   created_at, COALESCE(source, 'web')
            FROM message_feedback
            WHERE {where_sql}
            ORDER BY updated_at DESC
            LIMIT %s;
            """,
            item_params,
        )
        items = [
            {
                "id": r[0],
                "message_id": r[1],
                "conversation_id": r[2],
                "rating": int(r[3]),
                "reason_tag": r[4] or "",
                "comment": r[5] or "",
                "question": r[6] or "",
                "rewritten_query": r[7],
                "answer_snapshot": r[8] or "",
                "citations": r[9] or [],
                "diagnostics": r[10] or {},
                "created_at": r[11].isoformat(),
                "source": r[12] or "web",
            }
            for r in cur.fetchall()
        ]
    else:
        by_source = [{"source": "web", "count": int(srow[0])}] if srow and srow[0] else []
        cur.execute(
            f"""
            SELECT id::text, message_id::text, conversation_id::text, rating, reason_tag, comment,
                   question, rewritten_query, answer_snapshot, citations_json, diagnostics_json,
                   created_at
            FROM message_feedback
            WHERE {where_sql}
            ORDER BY updated_at DESC
            LIMIT %s;
            """,
            item_params,
        )
        items = [
            {
                "id": r[0],
                "message_id": r[1],
                "conversation_id": r[2],
                "rating": int(r[3]),
                "reason_tag": r[4] or "",
                "comment": r[5] or "",
                "question": r[6] or "",
                "rewritten_query": r[7],
                "answer_snapshot": r[8] or "",
                "citations": r[9] or [],
                "diagnostics": r[10] or {},
                "created_at": r[11].isoformat(),
                "source": "web",
            }
            for r in cur.fetchall()
        ]
    return {
        "summary": {
            "total": srow[0],
            "positive": srow[1],
            "negative": srow[2],
            "by_reason": by_reason,
            "by_source": by_source,
        },
        "items": items,
    }


def list_feedback(
    dsn: str,
    *,
    rating: int | None = None,
    reason_tag: str | None = None,
    source_filter: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            try:
                return _query_feedback_with_mode(
                    cur,
                    rating=rating,
                    reason_tag=reason_tag,
                    source_filter=source_filter,
                    limit=limit,
                    with_source=True,
                )
            except Exception as exc:
                if not is_undefined_column(exc):
                    raise
                rollback_quietly(conn)
                return _query_feedback_with_mode(
                    cur,
                    rating=rating,
                    reason_tag=reason_tag,
                    source_filter=source_filter,
                    limit=limit,
                    with_source=False,
                )


def fetch_feedback_for_export(
    dsn: str,
    *,
    include_positive: bool = False,
    source_filter: str | None = None,
) -> tuple[list[tuple], bool]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            clauses = ["1=1" if include_positive else "rating = -1"]
            params: list[Any] = []
            if source_filter:
                clauses.append("source = %s")
                params.append(source_filter)
            try:
                cur.execute(
                    f"""
                    SELECT id::text, rating, reason_tag, comment, question, rewritten_query,
                           answer_snapshot, citations_json, diagnostics_json, created_at,
                           COALESCE(source, 'web')
                    FROM message_feedback
                    WHERE {' AND '.join(clauses)}
                    ORDER BY created_at DESC;
                    """,
                    params,
                )
                return cur.fetchall(), True
            except Exception as exc:
                if not is_undefined_column(exc):
                    raise
                rollback_quietly(conn)
                legacy_clauses = ["1=1" if include_positive else "rating = -1"]
                if source_filter == "feishu":
                    legacy_clauses.append("FALSE")
                cur.execute(
                    f"""
                    SELECT id::text, rating, reason_tag, comment, question, rewritten_query,
                           answer_snapshot, citations_json, diagnostics_json, created_at
                    FROM message_feedback
                    WHERE {' AND '.join(legacy_clauses)}
                    ORDER BY created_at DESC;
                    """
                )
                return cur.fetchall(), False
