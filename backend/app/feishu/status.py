"""Feishu worker connection status stored in Redis (heartbeat every 10s, TTL 35s)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Literal

import redis.asyncio as aioredis

from app.core.config import AppSettings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

FeishuStatusValue = Literal["disabled", "connected", "reconnecting", "error"]

FEISHU_STATUS_KEY = "feishu:worker:status"


async def write_feishu_worker_status(
    redis_client: aioredis.Redis,
    status: FeishuStatusValue,
    detail: str = "",
    ttl_sec: int = 35,
) -> None:
    payload = {
        "status": status,
        "updated_at": int(time.time()),
        "pid": os.getpid(),
        "detail": detail,
    }
    await redis_client.set(FEISHU_STATUS_KEY, json.dumps(payload, ensure_ascii=False), ex=ttl_sec)


async def get_feishu_worker_status(settings: AppSettings | None = None) -> dict[str, Any]:
    """Return {enabled, status, updated_at, detail}. Zero Redis I/O when feishu_enabled=False."""
    s = settings or get_settings()
    if not s.feishu_enabled:
        return {"enabled": False, "status": "disabled", "updated_at": None, "detail": ""}

    client: aioredis.Redis | None = None
    try:
        client = aioredis.from_url(
            s.redis_url,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
        raw = await client.get(FEISHU_STATUS_KEY)
    except Exception:
        return {
            "enabled": True,
            "status": "error",
            "updated_at": None,
            "detail": "redis unavailable",
        }
    finally:
        if client is not None:
            try:
                await client.aclose()
            except Exception as exc:
                logger.debug("Failed to close temporary Feishu status Redis client: %s", exc)

    if not raw:
        return {
            "enabled": True,
            "status": "error",
            "updated_at": None,
            "detail": "worker heartbeat missing or expired",
        }
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, dict):
            raise ValueError("invalid status payload")
        status = str(data.get("status") or "error")
        if status not in ("connected", "reconnecting", "error"):
            status = "error"
        return {
            "enabled": True,
            "status": status,
            "updated_at": data.get("updated_at"),
            "detail": str(data.get("detail") or ""),
        }
    except Exception:
        return {
            "enabled": True,
            "status": "error",
            "updated_at": None,
            "detail": "invalid worker status payload",
        }
