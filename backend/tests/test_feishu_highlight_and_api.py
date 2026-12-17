"""Tests for Feishu highlight rendering, worker status heartbeat and Web API source compatibility."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pymupdf as fitz
import pytest
from fastapi import HTTPException

import app.api.chat as chat_mod
import app.api.feedback as feedback_mod
import app.api.observability as obs_mod
import app.feishu.highlight_image as highlight_mod
import app.feishu.status as status_mod
import app.main as main_mod
import app.repositories.chat_repository as chat_repo
import app.repositories.feedback_repository as feedback_repo
from app.feishu.highlight_image import render_citation_highlight_image
from app.feishu.status import get_feishu_worker_status


def _make_two_page_pdf(path: Any) -> None:
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 100), "Unrelated cover page content")
    page2 = doc.new_page()
    page2.insert_text((72, 100), "EXC_008 serial port baudrate fault check gateway")
    doc.save(str(path))
    doc.close()


async def test_render_citation_highlight_image_real_temp_pdf(tmp_path, monkeypatch) -> None:
    pdf_path = tmp_path / "manual.pdf"
    _make_two_page_pdf(pdf_path)

    async def fake_ensure_preview(doc_id: str, settings: Any = None):
        return pdf_path, "manual.pdf"

    def fake_load_chunk(doc_id: str, chunk_id: int, settings: Any = None):
        return "EXC_008 serial port baudrate fault check gateway", 2, 2

    monkeypatch.setattr(highlight_mod, "ensure_preview_pdf", fake_ensure_preview)
    monkeypatch.setattr(highlight_mod, "load_chunk_for_highlight", fake_load_chunk)

    citation = {
        "doc_id": "doc-1",
        "chunk_id": 101,
        "doc_name": "manual.pdf",
        "locator_label": "P2",
        "snippet": "EXC_008 serial port baudrate fault check gateway",
    }
    result = await render_citation_highlight_image(
        citation,
        query="EXC_008 报错怎么排查",
        answer="检查串口波特率与网关",
        settings=SimpleNamespace(),
    )
    assert result.mode == "image"
    assert result.image_bytes is not None
    assert result.image_bytes.startswith(b"\x89PNG")
    assert result.matched_page == 2
    assert result.hit_count > 0
    assert result.image_ext == "png"


async def test_render_citation_highlight_image_missing_pdf_graceful_fallback(monkeypatch) -> None:
    async def missing_preview(doc_id: str, settings: Any = None):
        raise FileNotFoundError("no preview pdf")

    monkeypatch.setattr(highlight_mod, "ensure_preview_pdf", missing_preview)
    citation = {
        "doc_id": "doc-missing",
        "chunk_id": 1,
        "doc_name": "missing.pdf",
        "locator_label": "P3",
        "snippet": "这是需要展示的原文摘录内容",
    }
    result = await render_citation_highlight_image(
        citation, query="q", answer="a", settings=SimpleNamespace()
    )
    assert result.mode == "failed"
    assert result.image_bytes is None
    assert "原文摘录" in result.excerpt_text
    assert result.error


async def test_render_markdown_citation_degrades_without_preview(monkeypatch) -> None:
    called = {"preview": False}

    async def fake_preview(doc_id: str, settings: Any = None):
        called["preview"] = True
        raise AssertionError("markdown must not request preview pdf")

    monkeypatch.setattr(highlight_mod, "ensure_preview_pdf", fake_preview)
    citation = {
        "doc_id": "doc-md",
        "chunk_id": 9,
        "doc_name": "操作指南.md",
        "locator_label": "§2.1",
        "snippet": "步骤一：先断电；步骤二：检查接线。",
    }
    result = await render_citation_highlight_image(
        citation, query="q", answer="a", settings=SimpleNamespace()
    )
    assert result.mode == "markdown_excerpt"
    assert "步骤一" in result.excerpt_text
    assert called["preview"] is False


async def test_render_citation_highlight_image_timeout_degrades(monkeypatch) -> None:
    import asyncio

    async def slow_preview(doc_id: str, settings: Any = None):
        await asyncio.sleep(1.0)
        return Path("x.pdf"), "x.pdf"

    monkeypatch.setattr(highlight_mod, "ensure_preview_pdf", slow_preview)
    monkeypatch.setattr(highlight_mod, "PREVIEW_PDF_TIMEOUT_SEC", 0.01)
    citation = {
        "doc_id": "doc-slow",
        "chunk_id": 1,
        "doc_name": "slow.pdf",
        "locator_label": "P1",
        "snippet": "超时也要保留的原文摘录",
    }
    result = await render_citation_highlight_image(citation, query="q", answer="a", settings=SimpleNamespace())
    assert result.mode == "failed"
    assert "超时也要保留的原文摘录" in result.excerpt_text


async def test_preview_pdf_conversion_timeout_raises(monkeypatch, tmp_path) -> None:
    import time
    import app.ingestion.preview as preview_mod

    source = tmp_path / "deck.pptx"
    source.write_bytes(b"fake-pptx")
    settings = main_mod.get_settings().model_copy(update={"storage_root": tmp_path})

    async def fake_aresolve(doc_id: str, settings_arg: Any = None):
        return source, "deck.pptx", "deck.pptx", "MES"

    class SlowRenderer:
        def __init__(self, libreoffice_bin: str = "auto", convert_timeout_sec: float = 300.0) -> None:
            self.convert_timeout_sec = convert_timeout_sec

        def convert_office_to_pdf(self, src: Path, dest: Path) -> Path:
            time.sleep(0.2)
            dest.write_bytes(b"%PDF")
            return dest

    monkeypatch.setattr(preview_mod, "aresolve_doc_source_file", fake_aresolve)
    monkeypatch.setattr(preview_mod, "PageRenderer", SlowRenderer)
    monkeypatch.setattr(preview_mod, "PREVIEW_CONVERSION_TIMEOUT_SEC", 0.01)
    with pytest.raises(preview_mod.PreviewConversionError):
        await preview_mod.ensure_preview_pdf("doc-1", settings)


class _FakeRedisForStatus:
    def __init__(self, value: Any) -> None:
        self.value = value
        self.closed = False

    async def get(self, key: str):
        return self.value

    async def aclose(self) -> None:
        self.closed = True


def test_feishu_disabled_does_not_import_lark_oapi_or_touch_redis() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["FEISHU_ENABLED"] = "false"
    code = (
        "import sys\n"
        "import app.main\n"
        "import app.workers.feishu_worker\n"
        "assert 'lark_oapi' not in sys.modules, 'lark_oapi must not be imported when disabled'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(backend_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr[-1000:]


def test_settings_repr_never_leaks_feishu_secret() -> None:
    settings = main_mod.get_settings().model_copy(update={"feishu_app_secret": "dummy-secret-value-xyz"})
    text = repr(settings)
    assert "dummy-secret-value-xyz" not in text
    assert "feishu_app_secret" not in text


async def test_feishu_disabled_zero_redis_and_health_status(monkeypatch) -> None:
    disabled_settings = main_mod.get_settings().model_copy(
        update={
            "feishu_enabled": False,
            "feishu_app_secret": "dummy-not-real",
            "arq_dispatch_mode": "disabled",
        }
    )

    async def fail_from_url(*args: Any, **kwargs: Any):
        raise AssertionError("Redis must not be touched when Feishu is disabled")

    monkeypatch.setattr(status_mod.aioredis, "from_url", fail_from_url)

    status = await get_feishu_worker_status(disabled_settings)
    assert status["enabled"] is False
    assert status["status"] == "disabled"

    health = await main_mod.health(settings=disabled_settings)
    assert health.status == "ok"
    assert health.feishu.status == "disabled"


async def test_feishu_enabled_status_mapping(monkeypatch) -> None:
    enabled_settings = main_mod.get_settings().model_copy(
        update={"feishu_enabled": True, "feishu_app_secret": "dummy-not-real"}
    )

    async def run_case(raw: Any) -> dict[str, Any]:
        fake = _FakeRedisForStatus(raw)
        monkeypatch.setattr(status_mod.aioredis, "from_url", lambda *a, **k: fake)
        result = await get_feishu_worker_status(enabled_settings)
        assert fake.closed is True
        return result

    connected = await run_case(json.dumps({"status": "connected", "updated_at": 123, "detail": ""}))
    assert connected["status"] == "connected"
    assert connected["enabled"] is True

    reconnecting = await run_case(json.dumps({"status": "reconnecting", "updated_at": 124, "detail": "retry"}))
    assert reconnecting["status"] == "reconnecting"

    missing = await run_case(None)
    assert missing["status"] == "error"

    invalid = await run_case("not-json")
    assert invalid["status"] == "error"


class _FakeDb:
    """Minimal DB double for list_feedback / conversations / export-eval route tests."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.export_source = "web"

    @contextmanager
    def connection(self, *args: Any, **kwargs: Any):
        yield _FakeConn(self)


class _FakeConn:
    def __init__(self, db: _FakeDb) -> None:
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def commit(self) -> None:
        pass

    def cursor(self):
        return _FakeCursor(self.db)


class _FakeCursor:
    def __init__(self, db: _FakeDb) -> None:
        self.db = db
        self._rows: list[Any] = []
        self._one: Any = None

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self.db.executed.append((sql, params))
        s = " ".join(sql.split())
        if "SELECT id::text, title, scope_filter" in s:
            self._rows = [
                (
                    "conv-feishu",
                    "飞书问题",
                    {"mode": "all"},
                    datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "feishu",
                )
            ]
        elif "COUNT(*) AS total" in s:
            self._one = (3, 2, 1)
        elif "GROUP BY tag" in s:
            self._rows = [("not_retrieved", 1)]
        elif "GROUP BY src" in s:
            self._rows = [("web", 2), ("feishu", 1)]
        elif "SELECT id::text, message_id::text" in s:
            self._rows = [
                (
                    "fb-1",
                    "msg-1",
                    "conv-feishu",
                    -1,
                    "not_retrieved",
                    "",
                    "问题",
                    "改写问题",
                    "回答",
                    [{"doc_name": "a.pdf", "chunk_id": 1, "locator_label": "P1"}],
                    {"total_ms": 100},
                    datetime(2026, 1, 1, tzinfo=timezone.utc),
                    "feishu",
                )
            ]
        elif "SELECT id::text, rating, reason_tag" in s:
            self._rows = [
                (
                    "fb-1",
                    -1,
                    "not_retrieved",
                    "",
                    "问题",
                    "改写问题",
                    "回答",
                    [{"doc_name": "a.pdf", "chunk_id": 1, "locator_label": "P1"}],
                    {"total_ms": 100},
                    datetime(2026, 1, 1, tzinfo=timezone.utc),
                    self.db.export_source,
                )
            ]
        else:
            self._rows = []

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._rows


def _patch_db(monkeypatch, fake_db: _FakeDb) -> None:
    monkeypatch.setattr(chat_repo, "db_connection", fake_db.connection)
    monkeypatch.setattr(feedback_repo, "db_connection", fake_db.connection)


async def test_observability_stats_feishu_status_disabled_and_enabled(monkeypatch) -> None:
    disabled_settings = main_mod.get_settings().model_copy(
        update={"feishu_enabled": False, "feishu_app_secret": "dummy-not-real", "arq_dispatch_mode": "disabled"}
    )
    disabled_from_url_calls: list[Any] = []

    async def fake_run_db(fn, *args, **kwargs):
        return ((0, 0, 0, 0.0, 0), [], (0, 0, 0, 0, "0 MB"), [])

    async def fail_from_url(*args: Any, **kwargs: Any):
        disabled_from_url_calls.append(1)
        raise AssertionError("Redis must not be touched when Feishu is disabled")

    monkeypatch.setattr(obs_mod, "run_db", fake_run_db)
    monkeypatch.setattr(status_mod.aioredis, "from_url", fail_from_url)

    disabled_res = await obs_mod.observability_stats(settings=disabled_settings)
    assert disabled_res.feishu.status == "disabled"
    assert disabled_res.feishu.enabled is False
    assert disabled_from_url_calls == []

    enabled_settings = disabled_settings.model_copy(update={"feishu_enabled": True})
    fake_redis = _FakeRedisForStatus(json.dumps({"status": "connected", "updated_at": 123, "detail": ""}))
    enabled_from_url_calls: list[Any] = []

    def from_url(*args: Any, **kwargs: Any):
        enabled_from_url_calls.append(1)
        return fake_redis

    monkeypatch.setattr(status_mod.aioredis, "from_url", from_url)
    enabled_res = await obs_mod.observability_stats(settings=enabled_settings)
    assert enabled_res.feishu.status == "connected"
    assert enabled_res.feishu.enabled is True
    assert len(enabled_from_url_calls) == 1
    assert fake_redis.closed is True


async def test_feedback_and_conversations_source_filter_compat(monkeypatch) -> None:
    fake_db = _FakeDb()
    _patch_db(monkeypatch, fake_db)
    s = main_mod.get_settings()

    conv_res = await chat_mod.list_conversations(notebook_id=None, settings=s)
    assert conv_res.conversations[0].source == "feishu"

    fb_res = await feedback_mod.list_feedback(rating=None, reason_tag=None, source="feishu", limit=50, settings=s)
    assert fb_res.items[0].source == "feishu"
    assert any(entry.source == "feishu" for entry in fb_res.summary.by_source)
    assert any("source = %s" in sql for sql, _ in fake_db.executed)
    assert any(
        "source = %s" in sql and isinstance(params, list) and "feishu" in params
        for sql, params in fake_db.executed
    )

    fake_db.export_source = "feishu"
    export_res = await feedback_mod.export_feedback_eval_dataset(include_positive=False, source="feishu", settings=s)
    export_body = json.loads(export_res.body)
    assert export_body["items"][0]["badcase_meta"]["source"] == "feishu"

    # Legacy call without source stays compatible and returns the row's source.
    fake_db.executed.clear()
    fake_db.export_source = "web"
    legacy_res = await feedback_mod.export_feedback_eval_dataset(include_positive=False, source=None, settings=s)
    legacy_body = json.loads(legacy_res.body)
    assert legacy_body["items"][0]["badcase_meta"]["source"] == "web"
    assert not any("source = %s" in sql for sql, _ in fake_db.executed)

    with pytest.raises(HTTPException) as exc_info:
        await feedback_mod.list_feedback(rating=None, reason_tag=None, source="invalid", limit=50, settings=s)
    assert exc_info.value.status_code == 400
