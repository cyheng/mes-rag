"""PostgreSQL and Redis helpers for Feishu sessions, messages, feedback, locks, and image cache."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.config import AppSettings, get_settings
from app.core.db import run_db
from app.core.logging import get_logger
from app.repositories import feishu_repository as feishu_repo

logger = get_logger(__name__)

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
        except Exception as exc:
            logger.debug("Failed to cache Feishu highlight image key: %s", exc)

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
        except Exception as exc:
            logger.debug("Failed to cache Feishu page image key: %s", exc)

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
        except Exception as exc:
            logger.debug("Failed to cache Feishu doc page count: %s", exc)

    # ---------------- Session management ----------------
    async def get_active_conversation(self, open_id: str) -> dict[str, Any] | None:
        return await run_db(feishu_repo.get_active_conversation, self.settings.psycopg_dsn, open_id)

    async def create_conversation(self, open_id: str, chat_id: str, title: str = "新对话") -> str:
        return await run_db(feishu_repo.create_conversation, self.settings.psycopg_dsn, open_id, chat_id, title)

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
        return await run_db(feishu_repo.user_has_conversation, self.settings.psycopg_dsn, open_id)

    async def get_history(self, conversation_id: str, limit: int = 6) -> list[dict[str, str]]:
        return await run_db(feishu_repo.get_history, self.settings.psycopg_dsn, conversation_id, limit)

    # ---------------- QA persistence ----------------
    async def persist_qa_turn(
        self,
        *,
        conversation_id: str,
        question: str,
        done_payload: dict[str, Any],
        feishu_meta: dict[str, Any] | None = None,
    ) -> str:
        diagnostics = dict(done_payload.get("diagnostics") or {})
        if feishu_meta is not None:
            diagnostics["feishu"] = feishu_meta
        return await run_db(
            feishu_repo.persist_qa_turn,
            self.settings.psycopg_dsn,
            conversation_id=conversation_id,
            question=question,
            answer=str(done_payload.get("answer") or ""),
            rewritten_query=done_payload.get("rewritten_query"),
            rejected=bool(done_payload.get("rejected", False)),
            reject_stage=done_payload.get("reject_stage"),
            citations=done_payload.get("citations") or [],
            diagnostics=diagnostics,
        )

    async def update_feishu_meta(self, message_id: str, updates: dict[str, Any]) -> None:
        await run_db(feishu_repo.update_feishu_meta, self.settings.psycopg_dsn, message_id, updates)

    async def get_message_with_context(self, message_id: str) -> dict[str, Any] | None:
        return await run_db(feishu_repo.get_message_with_context, self.settings.psycopg_dsn, message_id)

    async def get_conversation_chat_id(self, conversation_id: str) -> str:
        return await run_db(feishu_repo.get_conversation_chat_id, self.settings.psycopg_dsn, conversation_id)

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
        return await run_db(
            feishu_repo.save_feedback,
            self.settings.psycopg_dsn,
            message_id=message_id,
            conversation_id=conversation_id,
            rating=rating,
            reason_tag=reason_tag,
            comment=comment,
            question=question,
            rewritten_query=rewritten_query,
            answer_snapshot=answer_snapshot,
            citations=citations,
            diagnostics=diagnostics,
        )
