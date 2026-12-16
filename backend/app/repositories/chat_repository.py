"""Repository for `conversations` and `messages` persistence."""

from __future__ import annotations

import json
from typing import Any

from app.core.db import db_connection
from app.core.logging import get_logger
from app.repositories.common import is_undefined_column, rollback_quietly

logger = get_logger(__name__)


def list_conversations(dsn: str, notebook_id: str | None = None) -> list[dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            try:
                if notebook_id:
                    cur.execute(
                        "SELECT id::text, title, scope_filter, updated_at, COALESCE(source, 'web') FROM conversations WHERE notebook_id = %s ORDER BY updated_at DESC LIMIT 50;",
                        (notebook_id,),
                    )
                else:
                    cur.execute(
                        "SELECT id::text, title, scope_filter, updated_at, COALESCE(source, 'web') FROM conversations ORDER BY updated_at DESC LIMIT 50;"
                    )
                rows = cur.fetchall()
                return [
                    {
                        "id": r[0],
                        "title": r[1],
                        "scope_filter": r[2],
                        "updated_at": r[3].isoformat(),
                        "source": r[4] or "web",
                    }
                    for r in rows
                ]
            except Exception as exc:
                if not is_undefined_column(exc):
                    raise
                # Migration 004 not applied yet: keep old databases working as all-web.
                rollback_quietly(conn)
                if notebook_id:
                    cur.execute(
                        "SELECT id::text, title, scope_filter, updated_at FROM conversations WHERE notebook_id = %s ORDER BY updated_at DESC LIMIT 50;",
                        (notebook_id,),
                    )
                else:
                    cur.execute(
                        "SELECT id::text, title, scope_filter, updated_at FROM conversations ORDER BY updated_at DESC LIMIT 50;"
                    )
                return [
                    {
                        "id": r[0],
                        "title": r[1],
                        "scope_filter": r[2],
                        "updated_at": r[3].isoformat(),
                        "source": "web",
                    }
                    for r in cur.fetchall()
                ]


def create_conversation(
    dsn: str,
    *,
    notebook_id: str | None,
    title: str,
    scope_filter: dict[str, Any],
) -> dict[str, Any]:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversations (notebook_id, title, scope_filter)
                VALUES (%s, %s, %s::jsonb) RETURNING id::text, created_at;
                """,
                (notebook_id, title, json.dumps(scope_filter, ensure_ascii=False)),
            )
            cid, ts = cur.fetchone()
    return {"id": cid, "title": title, "created_at": ts.isoformat()}


def list_conversation_messages(dsn: str, conversation_id: str) -> list[dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT m.id::text, m.role, m.content, m.rewritten_query, m.rejected, m.reject_stage,
                       m.citations_json, m.diagnostics_json, m.created_at,
                       f.rating, f.reason_tag, f.comment
                FROM messages m
                LEFT JOIN message_feedback f ON f.message_id = m.id
                WHERE m.conversation_id = %s
                ORDER BY m.created_at ASC;
                """,
                (conversation_id,),
            )
            return [
                {
                    "id": r[0],
                    "role": r[1],
                    "content": r[2],
                    "rewritten_query": r[3],
                    "rejected": r[4],
                    "reject_stage": r[5],
                    "citations": r[6],
                    "diagnostics": r[7],
                    "created_at": r[8].isoformat(),
                    "feedback": (
                        {"rating": int(r[9]), "reason_tag": r[10] or "", "comment": r[11] or ""}
                        if r[9] is not None
                        else None
                    ),
                }
                for r in cur.fetchall()
            ]


def load_conversation_history(
    dsn: str, conversation_id: str | None, limit: int = 6
) -> list[dict[str, str]]:
    """Load recent conversation turns from DB so client-supplied history is never trusted."""
    if not conversation_id:
        return []
    try:
        with db_connection(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = %s AND role IN ('user', 'assistant')
                    ORDER BY created_at DESC
                    LIMIT %s;
                    """,
                    (conversation_id, limit),
                )
                rows = cur.fetchall()
        return [{"role": str(r[0]), "content": str(r[1] or "")} for r in reversed(rows)]
    except Exception as exc:
        logger.warning("Failed to load conversation history for %s: %s", conversation_id, exc)
        return []


def persist_qa_turn(
    dsn: str,
    conversation_id: str | None,
    question: str,
    done_payload: dict[str, Any],
) -> str | None:
    if not conversation_id:
        return None
    try:
        with db_connection(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s);",
                    (conversation_id, question),
                )
                cur.execute(
                    """
                    INSERT INTO messages (
                        conversation_id, role, content, rewritten_query,
                        rejected, reject_stage, citations_json, diagnostics_json
                    )
                    VALUES (%s, 'assistant', %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                    RETURNING id::text;
                    """,
                    (
                        conversation_id,
                        done_payload.get("answer", ""),
                        done_payload.get("rewritten_query"),
                        bool(done_payload.get("rejected", False)),
                        done_payload.get("reject_stage"),
                        json.dumps(done_payload.get("citations", []), ensure_ascii=False),
                        json.dumps(done_payload.get("diagnostics", {}), ensure_ascii=False),
                    ),
                )
                asst_msg_id = cur.fetchone()[0]
                cur.execute(
                    "UPDATE conversations SET title = CASE WHEN title = '新对话' THEN %s ELSE title END, updated_at = now() WHERE id = %s;",
                    (question[:40], conversation_id),
                )
            conn.commit()
            return asst_msg_id
    except Exception as exc:
        logger.warning("Failed to persist QA turn for conversation %s: %s", conversation_id, exc)
        return None
