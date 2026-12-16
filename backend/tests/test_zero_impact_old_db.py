"""Zero-impact test: old DB without migration 004 keeps Web APIs working (source falls back to web)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg
import pytest

import app.api.chat as chat_mod
import app.api.feedback as feedback_mod
import app.main as main_mod
import app.repositories.chat_repository as chat_repo
import app.repositories.feedback_repository as feedback_repo


class _OldSchemaCursor:
    def __init__(self, db: "_OldSchemaDb") -> None:
        self.db = db
        self._rows: list[tuple] = []
        self._one: Any = None

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self.db.executed.append((sql, params))
        if "source" in sql.lower():
            raise psycopg.errors.UndefinedColumn("column source does not exist")
        s = " ".join(sql.split())
        if "SELECT id::text, title, scope_filter, updated_at FROM conversations" in s:
            self._rows = [
                (
                    "conv-old",
                    "旧库会话",
                    {"mode": "all"},
                    datetime(2026, 1, 1, tzinfo=timezone.utc),
                )
            ]
        elif "COUNT(*) AS total" in s:
            self._one = (2, 1, 1)
        elif "GROUP BY tag" in s:
            self._rows = [("incomplete", 1)]
        elif "SELECT id::text, message_id::text" in s:
            self._rows = [
                (
                    "fb-old",
                    "msg-old",
                    "conv-old",
                    -1,
                    "incomplete",
                    "",
                    "旧问题",
                    "旧改写",
                    "旧回答",
                    [],
                    {},
                    datetime(2026, 1, 1, tzinfo=timezone.utc),
                )
            ]
        elif "SELECT id::text, rating, reason_tag" in s:
            self._rows = [
                (
                    "fb-old",
                    -1,
                    "incomplete",
                    "",
                    "旧问题",
                    "旧改写",
                    "旧回答",
                    [],
                    {},
                    datetime(2026, 1, 1, tzinfo=timezone.utc),
                )
            ]
        else:
            self._rows = []

    def fetchone(self):
        return self._one

    def fetchall(self):
        return list(self._rows)


class _OldSchemaConn:
    def __init__(self, db: "_OldSchemaDb") -> None:
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def cursor(self):
        return _OldSchemaCursor(self.db)

    def rollback(self) -> None:
        self.db.rollbacks += 1

    def commit(self) -> None:
        pass


class _OldSchemaDb:
    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.rollbacks = 0

    @contextmanager
    def connection(self, *args: Any, **kwargs: Any):
        yield _OldSchemaConn(self)


@pytest.mark.asyncio
async def test_web_apis_fallback_when_source_column_missing(monkeypatch) -> None:
    db = _OldSchemaDb()
    settings = main_mod.get_settings().model_copy(update={"feishu_enabled": False})
    monkeypatch.setattr(chat_repo, "db_connection", db.connection)
    monkeypatch.setattr(feedback_repo, "db_connection", db.connection)

    async def fake_run_db(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(chat_mod, "run_db", fake_run_db)
    monkeypatch.setattr(feedback_mod, "run_db", fake_run_db)

    conv_res = await chat_mod.list_conversations(notebook_id=None, settings=settings)
    assert conv_res.conversations[0].id == "conv-old"
    assert conv_res.conversations[0].source == "web"

    fb_res = await feedback_mod.list_feedback(rating=None, reason_tag=None, source=None, limit=50, settings=settings)
    assert fb_res.items[0].source == "web"
    assert fb_res.summary.total == 2
    assert [s.model_dump() for s in fb_res.summary.by_source] == [{"source": "web", "count": 2}]

    fb_feishu = await feedback_mod.list_feedback(rating=None, reason_tag=None, source="feishu", limit=50, settings=settings)
    assert fb_feishu.items[0].source == "web"
    assert any("FALSE" in sql for sql, _ in db.executed)

    export_res = await feedback_mod.export_feedback_eval_dataset(include_positive=False, source=None, settings=settings)
    exported = json.loads(export_res.body)
    assert exported["items"][0]["badcase_meta"]["source"] == "web"
    assert db.rollbacks >= 3
