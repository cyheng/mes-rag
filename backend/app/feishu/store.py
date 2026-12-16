"""PostgreSQL and Redis helpers for Feishu sessions, messages, feedback, locks, and image cache."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.config import AppSettings, get_settings
from app.core.db import db_connection, run_db

logger = logging.getLogger(__name__)

EVT_TTL_SEC = 600
LOCK_TTL_SEC = 90
WELCOME_TTL_SEC = 86400
IMG_CACHE_TTL_SEC = 86400

_RELEASE_LOCK_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)
_RENEW_LOCK_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    f"return redis.call('expire', KEYS[1], {LOCK_TTL_SEC}) else return 0 end"
)


def query_hash(query: str, answer: str) -> str:
    raw = f"{(query or '')[:120]}|{(answer or '')[:200]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


class FeishuStore:
    def __init__(self, settings: AppSettings | None = None, redis_client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self.redis = redis_client

    # ---------------- Redis helpers ----------------
    async def is_duplicate_event(self, event_id: str) -> bool:
        if not event_id or self.redis is None:
            return False
        try:
            created = await self.redis.set(f"feishu:evt:{event_id}", "1", nx=True, ex=EVT_TTL_SEC)
            return not bool(created)
        except Exception as exc:
            logger.warning("Feishu event dedupe redis error: %s", type(exc).__name__)
            return False

    async def is_duplicate_card_event(self, event_id: str) -> bool:
        if not event_id or self.redis is None:
            return False
        try:
            created = await self.redis.set(f"feishu:evt:card:{event_id}", "1", nx=True, ex=EVT_TTL_SEC)
            return not bool(created)
        except Exception as exc:
            logger.warning("Feishu card event dedupe redis error: %s", type(exc).__name__)
            return False

    async def acquire_user_lock(self, open_id: str) -> str | None:
        if self.redis is None:
            return uuid.uuid4().hex
        token = uuid.uuid4().hex
        try:
            ok = await self.redis.set(f"feishu:lock:{open_id}", token, nx=True, ex=LOCK_TTL_SEC)
        except Exception as exc:
            logger.warning("Feishu concurrency lock redis error: %s", type(exc).__name__)
            return None
        return token if ok else None

    async def release_user_lock(self, open_id: str, token: str | None) -> None:
        if self.redis is None or not token:
            return
        try:
            await self.redis.eval(_RELEASE_LOCK_LUA, 1, f"feishu:lock:{open_id}", token)
        except Exception as exc:
            logger.warning("Feishu concurrency unlock redis error: %s", type(exc).__name__)

    async def renew_user_lock(self, open_id: str, token: str | None) -> bool:
        """Refresh lock TTL only when the stored token still matches ours."""
        if self.redis is None or not token:
            return bool(token)
        try:
            renewed = await self.redis.eval(_RENEW_LOCK_LUA, 1, f"feishu:lock:{open_id}", token)
            return bool(renewed)
        except Exception as exc:
            logger.warning("Feishu concurrency lock renew error: %s", type(exc).__name__)
            return False

    async def mark_welcome_seen(self, open_id: str) -> bool:
        """Return True if this open_id has not been welcomed in the last 24h."""
        if self.redis is None:
            return True
        try:
            ok = await self.redis.set(f"feishu:welcome:{open_id}", "1", nx=True, ex=WELCOME_TTL_SEC)
            return bool(ok)
        except Exception:
            return True

    async def get_cached_image_key(
        self, doc_id: str, chunk_id: int, qhash: str
    ) -> str | None:
        if self.redis is None:
            return None
        try:
            key = f"feishu:img:{doc_id}:{chunk_id}:{qhash}"
            val = await self.redis.get(key)
            return str(val) if val else None
        except Exception:
            return None

    async def set_cached_image_key(
        self, doc_id: str, chunk_id: int, qhash: str, image_key: str
    ) -> None:
        if self.redis is None:
            return
        try:
            key = f"feishu:img:{doc_id}:{chunk_id}:{qhash}"
            await self.redis.set(key, image_key, ex=IMG_CACHE_TTL_SEC)
        except Exception:
            pass

    async def get_cached_page_image_key(self, doc_id: str, page_no: int) -> str | None:
        if self.redis is None or not doc_id or page_no < 1:
            return None
        try:
            val = await self.redis.get(f"feishu:page_img:{doc_id}:{page_no}")
            return str(val) if val else None
        except Exception:
            return None

    async def set_cached_page_image_key(self, doc_id: str, page_no: int, image_key: str) -> None:
        if self.redis is None or not doc_id or page_no < 1 or not image_key:
            return
        try:
            await self.redis.set(f"feishu:page_img:{doc_id}:{page_no}", image_key, ex=IMG_CACHE_TTL_SEC)
        except Exception:
            pass

    async def get_cached_doc_pages(self, doc_id: str) -> int:
        if self.redis is None or not doc_id:
            return 0
        try:
            val = await self.redis.get(f"feishu:doc_pages:{doc_id}")
            return int(val) if val else 0
        except Exception:
            return 0

    async def set_cached_doc_pages(self, doc_id: str, total_pages: int) -> None:
        if self.redis is None or not doc_id or total_pages <= 0:
            return
        try:
            await self.redis.set(f"feishu:doc_pages:{doc_id}", str(total_pages), ex=IMG_CACHE_TTL_SEC)
        except Exception:
            pass

    # ---------------- Session management ----------------
    async def get_active_conversation(self, open_id: str) -> dict[str, Any] | None:
        dsn = self.settings.psycopg_dsn

        def _q() -> dict[str, Any] | None:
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

        return await run_db(_q)

    async def create_conversation(self, open_id: str, chat_id: str, title: str = "新对话") -> str:
        dsn = self.settings.psycopg_dsn

        def _q() -> str:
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

        return await run_db(_q)

    async def get_or_create_conversation(
        self, open_id: str, chat_id: str, timeout_min: int | None = None
    ) -> tuple[str, bool]:
        timeout = timeout_min if timeout_min is not None else self.settings.feishu_session_timeout_min
        active = await self.get_active_conversation(open_id)
        if active:
            updated_at = active.get("updated_at")
            stale = False
            if isinstance(updated_at, datetime):
                now = datetime.now(timezone.utc)
                ts = updated_at if updated_at.tzinfo else updated_at.replace(tzinfo=timezone.utc)
                stale = (now - ts) > timedelta(minutes=timeout)
            if not stale:
                return str(active["id"]), False
        cid = await self.create_conversation(open_id, chat_id)
        return cid, True

    async def create_new_conversation(self, open_id: str, chat_id: str) -> str:
        return await self.create_conversation(open_id, chat_id)

    async def user_has_conversation(self, open_id: str) -> bool:
        dsn = self.settings.psycopg_dsn

        def _q() -> bool:
            with db_connection(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT 1 FROM conversations WHERE source = 'feishu' AND external_user_id = %s LIMIT 1;",
                        (open_id,),
                    )
                    return cur.fetchone() is not None

        return await run_db(_q)

    async def get_history(self, conversation_id: str, limit: int = 6) -> list[dict[str, str]]:
        dsn = self.settings.psycopg_dsn

        def _q() -> list[dict[str, str]]:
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

        return await run_db(_q)

    # ---------------- QA persistence ----------------
    async def persist_qa_turn(
        self,
        *,
        conversation_id: str,
        question: str,
        done_payload: dict[str, Any],
        feishu_meta: dict[str, Any] | None = None,
    ) -> str:
        dsn = self.settings.psycopg_dsn
        diagnostics = dict(done_payload.get("diagnostics") or {})
        if feishu_meta is not None:
            diagnostics["feishu"] = feishu_meta
        answer = str(done_payload.get("answer") or "")
        rewritten = done_payload.get("rewritten_query")
        rejected = bool(done_payload.get("rejected", False))
        reject_stage = done_payload.get("reject_stage")
        citations = done_payload.get("citations") or []

        def _q() -> str:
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
                            rewritten,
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

        return await run_db(_q)

    async def update_feishu_meta(self, message_id: str, updates: dict[str, Any]) -> None:
        dsn = self.settings.psycopg_dsn

        def _q() -> None:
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

        await run_db(_q)

    async def get_message_with_context(self, message_id: str) -> dict[str, Any] | None:
        dsn = self.settings.psycopg_dsn

        def _q() -> dict[str, Any] | None:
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

        return await run_db(_q)

    async def get_conversation_chat_id(self, conversation_id: str) -> str:
        dsn = self.settings.psycopg_dsn

        def _q() -> str:
            with db_connection(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT COALESCE(external_chat_id, '') FROM conversations WHERE id = %s;",
                        (conversation_id,),
                    )
                    row = cur.fetchone()
                    return str(row[0] or "") if row else ""

        return await run_db(_q)

    async def save_feedback(
        self,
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
        dsn = self.settings.psycopg_dsn

        def _q() -> str:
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

        return await run_db(_q)
