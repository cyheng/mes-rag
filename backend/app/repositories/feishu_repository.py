"""Repository for Feishu channel sessions, QA message persistence, metadata updates, and feedback."""

from __future__ import annotations

import json
from typing import Any

from app.core.db import db_connection


def get_active_conversation(dsn: str, open_id: str) -> dict[str, Any] | None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, updated_at
                FROM conversations
                WHERE source = 'feishu' AND external_user_id = %s
                ORDER BY updated_at DESC
                LIMIT 1;
                """,
                (open_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return {"id": row[0], "updated_at": row[1]}


def create_conversation(dsn: str, open_id: str, chat_id: str, title: str = "新对话") -> str:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversations (title, scope_filter, source, external_user_id, external_chat_id)
                VALUES (%s, '{"mode": "all"}'::jsonb, 'feishu', %s, %s)
                RETURNING id::text;
                """,
                (title, open_id, chat_id),
            )
            return str(cur.fetchone()[0])


def user_has_conversation(dsn: str, open_id: str) -> bool:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM conversations WHERE source = 'feishu' AND external_user_id = %s LIMIT 1;",
                (open_id,),
            )
            return cur.fetchone() is not None


def get_history(dsn: str, conversation_id: str, limit: int = 6) -> list[dict[str, str]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content
                FROM messages
                WHERE conversation_id = %s AND role IN ('user', 'assistant')
                ORDER BY created_at DESC, CASE WHEN role = 'assistant' THEN 0 ELSE 1 END ASC
                LIMIT %s;
                """,
                (conversation_id, limit),
            )
            rows = cur.fetchall()
    return [{"role": str(r[0]), "content": str(r[1] or "")} for r in reversed(rows)]


def persist_qa_turn(
    dsn: str,
    *,
    conversation_id: str,
    question: str,
    answer: str,
    rewritten_query: str | None,
    rejected: bool,
    reject_stage: str | None,
    citations: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> str:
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
                    answer,
                    rewritten_query,
                    rejected,
                    reject_stage,
                    json.dumps(citations, ensure_ascii=False),
                    json.dumps(diagnostics, ensure_ascii=False),
                ),
            )
            asst_id = str(cur.fetchone()[0])
            cur.execute(
                """
                UPDATE conversations
                SET title = CASE WHEN title = '新对话' THEN %s ELSE title END,
                    updated_at = now()
                WHERE id = %s;
                """,
                (question[:40], conversation_id),
            )
        conn.commit()
        return asst_id


def update_feishu_meta(dsn: str, message_id: str, updates: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE messages
                SET diagnostics_json = jsonb_set(
                    COALESCE(diagnostics_json, '{}'::jsonb),
                    '{feishu}',
                    COALESCE(diagnostics_json->'feishu', '{}'::jsonb) || %s::jsonb,
                    true
                )
                WHERE id = %s;
                """,
                (json.dumps(updates, ensure_ascii=False), message_id),
            )


def get_message_with_context(dsn: str, message_id: str) -> dict[str, Any] | None:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT m.id::text, m.conversation_id::text, m.content, m.rewritten_query,
                       m.rejected, m.reject_stage, m.citations_json, m.diagnostics_json, m.created_at,
                       (SELECT u.content FROM messages u
                        WHERE u.conversation_id = m.conversation_id AND u.role = 'user'
                          AND u.created_at <= m.created_at
                        ORDER BY u.created_at DESC LIMIT 1) AS question,
                       f.rating, f.reason_tag,
                       c.external_user_id, c.external_chat_id
                FROM messages m
                LEFT JOIN conversations c ON c.id = m.conversation_id
                LEFT JOIN message_feedback f ON f.message_id = m.id
                WHERE m.id = %s;
                """,
                (message_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "id": row[0],
                "conversation_id": row[1],
                "answer": row[2] or "",
                "rewritten_query": row[3],
                "rejected": bool(row[4]),
                "reject_stage": row[5],
                "citations": row[6] or [],
                "diagnostics": row[7] or {},
                "created_at": row[8],
                "question": row[9] or "",
                "feedback": (
                    {"rating": int(row[10]), "reason_tag": row[11] or ""}
                    if row[10] is not None
                    else None
                ),
                "external_user_id": str(row[12] or "") if len(row) > 12 else "",
                "external_chat_id": str(row[13] or "") if len(row) > 13 else "",
            }


def get_conversation_chat_id(dsn: str, conversation_id: str) -> str:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(external_chat_id, '') FROM conversations WHERE id = %s;",
                (conversation_id,),
            )
            row = cur.fetchone()
            return str(row[0] or "") if row else ""


def save_feedback(
    dsn: str,
    *,
    message_id: str,
    conversation_id: str | None,
    rating: int,
    reason_tag: str = "",
    comment: str = "",
    question: str = "",
    rewritten_query: str | None = None,
    answer_snapshot: str = "",
    citations: list[dict[str, Any]] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> str:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO message_feedback (
                    message_id, conversation_id, rating, reason_tag, comment,
                    question, rewritten_query, answer_snapshot, citations_json,
                    diagnostics_json, source
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, 'feishu')
                ON CONFLICT (message_id) WHERE message_id IS NOT NULL
                DO UPDATE SET
                    rating = EXCLUDED.rating,
                    reason_tag = EXCLUDED.reason_tag,
                    comment = EXCLUDED.comment,
                    source = 'feishu',
                    updated_at = now()
                RETURNING id::text;
                """,
                (
                    message_id,
                    conversation_id,
                    rating,
                    (reason_tag or "")[:64],
                    (comment or "")[:1000],
                    question,
                    rewritten_query,
                    answer_snapshot,
                    json.dumps(citations or [], ensure_ascii=False),
                    json.dumps(diagnostics or {}, ensure_ascii=False),
                ),
            )
            fid = str(cur.fetchone()[0])
        conn.commit()
        return fid
