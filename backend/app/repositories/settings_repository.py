"""Repository for application settings persisted in `app_settings`."""

from __future__ import annotations

import json
from typing import Any

from app.core.db import db_connection
from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_INGESTION_SETTINGS: dict[str, Any] = {
    "auto_vlm_enabled": True,
    "auto_render_pages": True,
    "auto_generate_summary": True,
    "vlm_budget_limit": 10,
}


def load_ingestion_settings(dsn: str) -> dict[str, Any]:
    try:
        with db_connection(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT value_json FROM app_settings WHERE key = 'ingestion';")
                row = cur.fetchone()
                if row and isinstance(row[0], dict):
                    return {**DEFAULT_INGESTION_SETTINGS, **row[0]}
    except Exception as exc:
        logger.debug("Falling back to default ingestion settings: %s", exc)
    return dict(DEFAULT_INGESTION_SETTINGS)


def save_ingestion_settings(dsn: str, value: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES ('ingestion', %s::jsonb, now())
                ON CONFLICT (key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = now();
                """,
                (json.dumps(value, ensure_ascii=False),),
            )
