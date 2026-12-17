"""Tests for unified ARQ dispatch: mode validation, batch decisions, status probes, API behavior."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import app.api.deps as deps_mod
import app.api.document_viewer as document_viewer_mod
import app.api.documents as documents_mod
import app.api.tasks as tasks_mod
import app.main as main_mod
from app.api.deps import get_app_settings
from app.core.config import get_settings
from app.repositories import document_repository as doc_repo
from app.repositories import settings_repository as settings_repo
from app.repositories import task_repository as task_repo
from app.workers import dispatcher, progress as progress_mod
from app.workers.dispatcher import (
    BatchJobSpec,
    DispatchResult,
    QueueUnavailableError,
    dispatch_arq_jobs,
    get_arq_workers_status,
)


def _settings(**updates: Any):
    return get_settings().model_copy(update=updates)


@contextmanager
def _override_app_settings(settings):
    main_mod.app.dependency_overrides[get_app_settings] = lambda: settings
    try:
        yield
    finally:
        main_mod.app.dependency_overrides.pop(get_app_settings, None)


class _FakeArqJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


class _FakePool:
    def __init__(self, *, exists_result: int = 1, fail_at: int | None = None) -> None:
        self.exists_result = exists_result
        self.fail_at = fail_at
        self.calls: list[tuple[str, tuple[Any, ...], str | None]] = []
        self.exists_calls = 0
        self.closed = False

    async def exists(self, *keys: str) -> int:
        self.exists_calls += 1
        return self.exists_result

    async def enqueue_job(self, func_name: str, *args: Any, _queue_name: str | None = None):
        idx = len(self.calls)
        self.calls.append((func_name, args, _queue_name))
        if self.fail_at is not None and idx == self.fail_at:
            raise ConnectionError("redis dropped mid-batch")
        return _FakeArqJob(f"arq-{idx + 1}")

    async def aclose(self) -> None:
        self.closed = True


def _patch_repo(monkeypatch) -> dict[str, list[Any]]:
    calls: dict[str, list[Any]] = {
        "set_ids": [],
        "meta": [],
        "delete": [],
        "failed": [],
        "reset": [],
        "created": [],
    }
    monkeypatch.setattr(
        task_repo,
        "set_arq_job_ids_batch",
        lambda dsn, pairs: calls["set_ids"].append(list(pairs)),
    )
    monkeypatch.setattr(
        task_repo,
        "update_jobs_dispatch_meta",
        lambda dsn, job_ids, dispatch_mode, degraded: calls["meta"].append(
            (list(job_ids), dispatch_mode, degraded)
        ),
    )
    monkeypatch.setattr(
        task_repo,
        "delete_jobs",
        lambda dsn, job_ids: calls["delete"].append(list(job_ids)),
    )
    monkeypatch.setattr(
        task_repo,
        "mark_jobs_failed",
        lambda dsn, job_ids, error_message, stage="enqueue_failed": calls["failed"].append(
            (list(job_ids), error_message, stage)
        ),
    )
    monkeypatch.setattr(
        task_repo,
        "reset_job_for_retry",
        lambda dsn, job_id, detail: calls["reset"].append((job_id, detail)),
    )
    monkeypatch.setattr(
        task_repo,
        "create_job_record",
        lambda dsn, *, job_id, queue_name, job_type, target_id, detail: calls["created"].append(
            (job_id, queue_name, job_type, detail)
        ),
    )
    return calls


def _make_jobs(n: int) -> list[BatchJobSpec]:
    return [BatchJobSpec(job_id=f"j{i}", func_name="ingest_document_job", args=(f"j{i}",)) for i in range(1, n + 1)]


# ---------------------------- config validation ----------------------------


def test_config_arq_dispatch_mode_validation(monkeypatch) -> None:
    get_settings.cache_clear()
    try:
        for raw, expected in [
            ("auto", "auto"),
            ("always", "always"),
            ("disabled", "disabled"),
            ("  ALWAYS  ", "always"),
            ("Disabled", "disabled"),
        ]:
            monkeypatch.setenv("ARQ_DISPATCH_MODE", raw)
            get_settings.cache_clear()
            assert get_settings().arq_dispatch_mode == expected

        monkeypatch.delenv("ARQ_DISPATCH_MODE", raising=False)
        get_settings.cache_clear()
        assert get_settings().arq_dispatch_mode == "auto"

        monkeypatch.setenv("ARQ_DISPATCH_MODE", "alway")
        get_settings.cache_clear()
        with pytest.raises(ValueError, match="ARQ_DISPATCH_MODE"):
            get_settings()
    finally:
        get_settings.cache_clear()


# ---------------------------- dispatcher: always ----------------------------


async def test_dispatch_always_worker_alive_single_pool(monkeypatch) -> None:
    s = _settings(arq_dispatch_mode="always")
    calls = _patch_repo(monkeypatch)
    pool = _FakePool(exists_result=1)
    create_calls: list[Any] = []

    async def fake_create_pool(redis_settings):
        create_calls.append(redis_settings)
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)

    jobs = _make_jobs(5)
    result = await dispatch_arq_jobs("parse_queue", jobs, settings=s)

    assert len(create_calls) == 1
    assert pool.exists_calls == 1
    assert len(pool.calls) == 5
    assert all(call[2] == "parse_queue" for call in pool.calls)
    assert pool.closed is True
    assert len(calls["set_ids"]) == 1 and len(calls["set_ids"][0]) == 5
    assert result.dispatch_mode == "arq_parse_queue"
    assert result.degraded is False
    assert result.warning is None
    assert result.worker_alive is True
    assert len(result.enqueued_map) == 5


async def test_dispatch_always_worker_offline_still_enqueues_with_warning(monkeypatch, caplog) -> None:
    s = _settings(arq_dispatch_mode="always")
    _patch_repo(monkeypatch)
    pool = _FakePool(exists_result=0)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)

    jobs = _make_jobs(3)
    with caplog.at_level(logging.WARNING):
        result = await dispatch_arq_jobs("parse_queue", jobs, settings=s)

    assert len(pool.calls) == 3
    assert result.enqueued_map and len(result.enqueued_map) == 3
    assert result.dispatch_mode == "arq_parse_queue"
    assert result.degraded is False
    assert result.worker_alive is False
    assert result.warning
    assert result.warning_code == "worker_offline_queued"
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_dispatch_always_redis_down_raises_queue_unavailable(monkeypatch, caplog) -> None:
    s = _settings(arq_dispatch_mode="always")
    calls = _patch_repo(monkeypatch)

    async def fail_create_pool(redis_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)
    jobs = _make_jobs(4)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(QueueUnavailableError) as exc_info:
            await dispatch_arq_jobs("parse_queue", jobs, settings=s)

    exc = exc_info.value
    assert exc.enqueued_job_ids == []
    assert exc.failed_job_ids == [j.job_id for j in jobs]
    assert not calls["set_ids"]
    assert any(r.levelno == logging.ERROR for r in caplog.records)


async def test_dispatch_always_mid_batch_failure_tracks_partial_ids(monkeypatch, caplog) -> None:
    s = _settings(arq_dispatch_mode="always")
    calls = _patch_repo(monkeypatch)
    pool = _FakePool(exists_result=1, fail_at=1)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)
    jobs = _make_jobs(3)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(QueueUnavailableError) as exc_info:
            await dispatch_arq_jobs("parse_queue", jobs, settings=s)

    exc = exc_info.value
    assert exc.enqueued_job_ids == ["j1"]
    assert exc.failed_job_ids == ["j2", "j3"]
    assert pool.closed is True
    assert not calls["set_ids"]
    assert any(r.levelno == logging.ERROR for r in caplog.records)


# ---------------------------- dispatcher: auto & disabled ----------------------------


async def test_dispatch_auto_batch_single_decision_no_split(monkeypatch) -> None:
    s = _settings(arq_dispatch_mode="auto")
    _patch_repo(monkeypatch)
    pool = _FakePool(exists_result=1)
    heartbeat_calls = 0

    async def fake_alive(queue_name, settings=None):
        nonlocal heartbeat_calls
        heartbeat_calls += 1
        return (heartbeat_calls == 1), "ok" if heartbeat_calls == 1 else "offline"

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "check_arq_worker_alive", fake_alive)
    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)

    jobs = _make_jobs(5)
    result = await dispatch_arq_jobs("parse_queue", jobs, settings=s)

    assert heartbeat_calls == 1
    assert len(result.enqueued_map) == 5
    assert len(pool.calls) == 5
    assert result.dispatch_mode == "arq_parse_queue"
    assert result.degraded is False


async def test_dispatch_auto_worker_offline_falls_back_with_warning(monkeypatch, caplog) -> None:
    s = _settings(arq_dispatch_mode="auto")
    calls = _patch_repo(monkeypatch)

    async def fake_alive(queue_name, settings=None):
        return False, "worker heartbeat missing or expired"

    async def fail_create_pool(redis_settings):
        raise AssertionError("create_pool must not be called when heartbeat is missing")

    monkeypatch.setattr(dispatcher, "check_arq_worker_alive", fake_alive)
    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)

    jobs = _make_jobs(3)
    with caplog.at_level(logging.WARNING):
        result = await dispatch_arq_jobs("parse_queue", jobs, settings=s)

    assert result.enqueued_map == {}
    assert result.dispatch_mode == "in_process_fallback"
    assert result.degraded is True
    assert result.warning
    assert result.warning_code == "in_process_fallback"
    assert result.use_in_process is True
    assert calls["meta"] == [(["j1", "j2", "j3"], "in_process_fallback", True)]
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_dispatch_auto_redis_error_logs_warning_and_falls_back(monkeypatch, caplog) -> None:
    s = _settings(arq_dispatch_mode="auto")
    calls = _patch_repo(monkeypatch)

    class _BrokenRedis:
        async def exists(self, *keys):
            raise ConnectionError("redis unreachable")

        async def aclose(self):
            return None

    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: _BrokenRedis())

    async def fail_create_pool(redis_settings):
        raise AssertionError("create_pool must not be called after heartbeat failure")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)
    with caplog.at_level(logging.WARNING):
        result = await dispatch_arq_jobs("parse_queue", _make_jobs(2), settings=s)

    assert result.degraded is True
    assert result.dispatch_mode == "in_process_fallback"
    assert any("Failed to check ARQ" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert calls["meta"][0][1:] == ("in_process_fallback", True)


async def test_dispatch_disabled_zero_redis_io(monkeypatch) -> None:
    s = _settings(arq_dispatch_mode="disabled")
    _patch_repo(monkeypatch)

    async def fail_create_pool(redis_settings):
        raise AssertionError("create_pool must not be called in disabled mode")

    def fail_from_url(*args, **kwargs):
        raise AssertionError("Redis must not be touched in disabled mode")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)
    monkeypatch.setattr(dispatcher.aioredis, "from_url", fail_from_url)

    result = await dispatch_arq_jobs("parse_queue", _make_jobs(2), settings=s)
    assert result.dispatch_mode == "in_process_disabled"
    assert result.degraded is False
    assert result.warning is None
    assert result.enqueued_map == {}


# ---------------------------- workers status probing ----------------------------


class _FakePipe:
    def __init__(self, results: Any, exc: Exception | None = None) -> None:
        self.results = results
        self.exc = exc
        self.commands: list[tuple[str, str]] = []

    def get(self, key: str):
        self.commands.append(("get", key))

    def zcard(self, key: str):
        self.commands.append(("zcard", key))

    async def execute(self):
        if self.exc:
            raise self.exc
        return self.results


class _FakeStatusRedis:
    def __init__(self, results: Any = None, exc: Exception | None = None) -> None:
        self.pipe = _FakePipe(results, exc)
        self.closed = False

    def pipeline(self):
        return self.pipe

    async def aclose(self):
        self.closed = True


async def test_workers_status_disabled_healthy_degraded_and_redis_error(monkeypatch, caplog) -> None:
    # disabled: zero Redis I/O
    def fail_from_url(*args, **kwargs):
        raise AssertionError("Redis must not be touched in disabled mode")

    monkeypatch.setattr(dispatcher.aioredis, "from_url", fail_from_url)
    disabled = await get_arq_workers_status(_settings(arq_dispatch_mode="disabled"))
    assert disabled["overall"] == "disabled"
    assert disabled["redis_ok"] is None
    assert disabled["parse_queue"]["status"] == "disabled"
    assert disabled["ai_queue"]["status"] == "disabled"

    # healthy: both queues alive + backlog counts
    healthy_client = _FakeStatusRedis(
        results=[b"Dec-17 10:20:30 j_complete=5 queued=3", None, 3, "Dec-17 10:20:30 ai", None, 1]
    )
    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: healthy_client)
    healthy = await get_arq_workers_status(_settings(arq_dispatch_mode="always"))
    assert healthy["overall"] == "healthy"
    assert healthy["redis_ok"] is True
    assert healthy["parse_queue"]["alive"] is True
    assert healthy["parse_queue"]["queued_jobs"] == 3
    assert healthy["ai_queue"]["alive"] is True
    assert healthy["ai_queue"]["queued_jobs"] == 1
    assert healthy_client.closed is True
    assert len(healthy_client.pipe.commands) == 6

    # one offline queue -> degraded
    degraded_client = _FakeStatusRedis(results=[None, None, 0, "ai heartbeat", None, 2])
    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: degraded_client)
    degraded = await get_arq_workers_status(_settings(arq_dispatch_mode="always"))
    assert degraded["overall"] == "degraded"
    assert degraded["parse_queue"]["status"] == "offline"
    assert degraded["parse_queue"]["alive"] is False
    assert degraded["ai_queue"]["alive"] is True

    # redis error -> degraded + warning log
    error_client = _FakeStatusRedis(exc=ConnectionError("redis down"))
    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: error_client)
    with caplog.at_level(logging.WARNING):
        errored = await get_arq_workers_status(_settings(arq_dispatch_mode="always"))
    assert errored["overall"] == "degraded"
    assert errored["redis_ok"] is False
    assert errored["parse_queue"]["status"] == "redis_error"
    assert errored["ai_queue"]["status"] == "redis_error"
    assert errored["parse_queue"]["detail"] == "redis unavailable"
    assert errored["ai_queue"]["detail"] == "redis unavailable"
    assert "redis down" not in errored["parse_queue"]["detail"]
    assert any(r.levelno == logging.WARNING for r in caplog.records)


# ---------------------------- API end-to-end behavior ----------------------------


_INGEST_CFG = {
    "auto_vlm_enabled": True,
    "auto_render_pages": False,
    "auto_generate_summary": False,
    "vlm_budget_limit": 5,
}


def _upload_files(count: int) -> list[tuple[str, tuple[str, bytes, str]]]:
    return [
        ("files", (f"doc{i}.pdf", b"%PDF-1.4 fake", "application/pdf"))
        for i in range(1, count + 1)
    ]


def test_upload_always_redis_down_returns_503_and_cleans_up(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="always", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: dict(_INGEST_CFG))
    bg = MagicMock()
    monkeypatch.setattr(documents_mod, "process_uploaded_batch", bg)

    async def fail_create_pool(redis_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/documents/upload", files=_upload_files(1))

    assert res.status_code == 503
    assert len(calls["delete"]) == 1 and calls["delete"][0] == [calls["created"][0][0]]
    assert list((tmp_path / "uploads").iterdir()) == []
    bg.assert_not_called()


def test_upload_always_worker_offline_returns_200_with_warning_header(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="always", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: dict(_INGEST_CFG))
    bg = MagicMock()
    monkeypatch.setattr(documents_mod, "process_uploaded_batch", bg)
    pool = _FakePool(exists_result=0)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/documents/upload", files=_upload_files(2))

    assert res.status_code == 200
    body = res.json()
    assert body["degraded"] is False
    assert body["warning"]
    assert res.headers["X-Dispatch-Warning"] == "worker_offline_queued"
    assert res.headers["X-Dispatch-Mode"] == "arq_parse_queue"
    assert len(pool.calls) == 2
    assert len(calls["set_ids"]) == 1 and len(calls["set_ids"][0]) == 2
    bg.assert_not_called()


def test_upload_auto_fallback_sets_degraded_headers_and_single_bg_task(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="auto", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: dict(_INGEST_CFG))
    bg = MagicMock()
    monkeypatch.setattr(documents_mod, "process_uploaded_batch", bg)

    async def offline(queue_name, settings=None):
        return False, "worker heartbeat missing or expired"

    async def fail_create_pool(redis_settings):
        raise AssertionError("create_pool must not be called when heartbeat is missing")

    monkeypatch.setattr(dispatcher, "check_arq_worker_alive", offline)
    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/documents/upload", files=_upload_files(3))

    assert res.status_code == 200
    body = res.json()
    assert body["degraded"] is True
    assert body["dispatch_mode"] == "in_process_fallback"
    assert body["warning"]
    assert res.headers["X-Dispatch-Degraded"] == "true"
    assert res.headers["X-Dispatch-Warning"] == "in_process_fallback"
    assert res.headers["X-Dispatch-Mode"] == "in_process_fallback"
    bg.assert_called_once()
    saved_items = bg.call_args.args[0]
    assert len(saved_items) == 3
    assert calls["meta"][0][1:] == ("in_process_fallback", True)


def test_ingest_local_redis_down_returns_503(monkeypatch, tmp_path) -> None:
    src_root = tmp_path / "src"
    src_root.mkdir()
    source = src_root / "local.md"
    source.write_text("# hello", encoding="utf-8")
    s = _settings(
        arq_dispatch_mode="auto",
        storage_root=tmp_path / "storage",
        local_ingest_roots=[src_root],
    )
    calls = _patch_repo(monkeypatch)

    async def fail_create_pool(redis_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/documents/ingest-local", json={"path": str(source), "category": "MES"})

    assert res.status_code == 503
    assert len(calls["delete"]) == 1 and calls["delete"][0] == [calls["created"][0][0]]
    assert source.exists(), "local ingest must never delete the user's original source file"


def test_run_vlm_always_redis_down_returns_503_both_queues(monkeypatch, tmp_path) -> None:
    source = tmp_path / "manual.pdf"
    source.write_bytes(b"%PDF-1.4 fake")
    s = _settings(arq_dispatch_mode="always", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: {"vlm_budget_limit": 5})
    bg_parse = MagicMock()
    bg_vlm = MagicMock()
    monkeypatch.setattr(document_viewer_mod, "process_uploaded_batch", bg_parse)
    monkeypatch.setattr(document_viewer_mod, "run_lightweight_vlm_backfill", bg_vlm)

    async def fake_resolve(doc_id):
        return source, source.name, source.name, "MES"

    monkeypatch.setattr(document_viewer_mod, "aresolve_doc_source_file", fake_resolve)

    async def fail_create_pool(redis_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        for status_value, expected_queue in [("ready", "ai_queue"), ("needs_vlm", "parse_queue")]:
            monkeypatch.setattr(doc_repo, "get_document_status", lambda dsn, doc_id, sv=status_value: sv)
            before = len(calls["created"])
            res = client.post("/api/documents/doc-1/run-vlm")
            assert res.status_code == 503
            assert len(calls["created"]) == before + 1
            assert calls["created"][-1][1] == expected_queue
            assert calls["delete"][-1] == [calls["created"][-1][0]]

    bg_parse.assert_not_called()
    bg_vlm.assert_not_called()


def _failed_ingest_row(tmp_path, job_id: str, name: str = "a.pdf"):
    fp = tmp_path / name
    fp.write_bytes(b"%PDF-1.4 fake")
    detail = {
        "file_name": name,
        "file_path": str(fp),
        "rel_path": name,
        "category": "MES",
        "vlm_enabled": False,
        "render_pages": False,
        "auto_summary": False,
        "vlm_budget_limit": 2,
    }
    return job_id, "parse_queue", "ingest_doc", None, "failed", detail


def test_retry_single_and_batch_always_redis_down_restores_failed(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="always", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: {})
    row1 = _failed_ingest_row(tmp_path, "job-1", "a.pdf")
    row2 = _failed_ingest_row(tmp_path, "job-2", "b.pdf")
    rows = {"job-1": row1, "job-2": row2}
    monkeypatch.setattr(task_repo, "get_job_for_retry", lambda dsn, jid: rows.get(jid))
    monkeypatch.setattr(task_repo, "list_failed_jobs", lambda dsn, limit=50: [("job-1", "a.pdf"), ("job-2", "b.pdf")])

    async def fail_create_pool(redis_settings):
        raise ConnectionError("redis down")

    monkeypatch.setattr(dispatcher, "create_pool", fail_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        single = client.post("/api/tasks/job-1/retry")
        assert single.status_code == 503
        assert calls["failed"][-1][0] == ["job-1"]
        assert calls["failed"][-1][2] == "retry_enqueue_failed"

        batch = client.post("/api/tasks/retry-failed")
        assert batch.status_code == 503
        assert calls["failed"][-1][0] == ["job-1", "job-2"]
        assert calls["failed"][-1][2] == "retry_enqueue_failed"


def test_retry_batch_auto_single_decision_per_queue(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="auto", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: {})
    rows = {
        "job-1": _failed_ingest_row(tmp_path, "job-1", "a.pdf"),
        "job-2": _failed_ingest_row(tmp_path, "job-2", "b.pdf"),
    }
    monkeypatch.setattr(task_repo, "get_job_for_retry", lambda dsn, jid: rows.get(jid))
    monkeypatch.setattr(task_repo, "list_failed_jobs", lambda dsn, limit=50: [("job-1", "a.pdf"), ("job-2", "b.pdf")])

    dispatch_calls: list[tuple[str, list[str]]] = []

    async def fake_dispatch(queue_name, specs, *, settings=None, force_always=False):
        dispatch_calls.append((queue_name, [spec.job_id for spec in specs]))
        return DispatchResult(
            dispatch_mode=f"arq_{queue_name}",
            enqueued_map={spec.job_id: f"arq-{spec.job_id}" for spec in specs},
        )

    monkeypatch.setattr(tasks_mod, "dispatch_arq_jobs", fake_dispatch)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/tasks/retry-failed")

    assert res.status_code == 200
    body = res.json()
    assert body["retried"] == 2
    assert dispatch_calls == [("parse_queue", ["job-1", "job-2"])]
    assert len(calls["reset"]) == 2


async def test_in_process_runner_refuses_when_always_mode(monkeypatch) -> None:
    s = _settings(arq_dispatch_mode="always")
    monkeypatch.setattr(deps_mod, "get_settings", lambda: s)
    with pytest.raises(RuntimeError, match="ARQ_DISPATCH_MODE=always"):
        await deps_mod.process_uploaded_batch([], True, True, True, 5)
    with pytest.raises(RuntimeError, match="ARQ_DISPATCH_MODE=always"):
        await deps_mod.run_lightweight_vlm_backfill("doc-1", Path("x.pdf"), "job-1", 5)


def test_upload_mid_batch_failure_marks_only_unsent_and_keeps_batch_dir(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="always", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: dict(_INGEST_CFG))
    bg = MagicMock()
    monkeypatch.setattr(documents_mod, "process_uploaded_batch", bg)
    pool = _FakePool(exists_result=1, fail_at=1)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/documents/upload", files=_upload_files(3))

    assert res.status_code == 503
    created_ids = [c[0] for c in calls["created"]]
    assert len(created_ids) == 3
    assert calls["delete"] == []
    assert len(calls["failed"]) == 1
    assert calls["failed"][0][0] == created_ids[1:]
    assert calls["set_ids"] == []
    assert len(list((tmp_path / "uploads").rglob("*.pdf"))) == 3
    bg.assert_not_called()


def test_ingest_local_mid_batch_failure_keeps_source_files(monkeypatch, tmp_path) -> None:
    src_root = tmp_path / "src"
    src_root.mkdir()
    for name in ("a.md", "b.md", "c.md"):
        (src_root / name).write_text("# hello", encoding="utf-8")
    s = _settings(
        arq_dispatch_mode="always",
        storage_root=tmp_path / "storage",
        local_ingest_roots=[src_root],
    )
    calls = _patch_repo(monkeypatch)
    pool = _FakePool(exists_result=1, fail_at=1)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/documents/ingest-local", json={"path": str(src_root), "category": "MES"})

    assert res.status_code == 503
    created_ids = [c[0] for c in calls["created"]]
    assert calls["delete"] == []
    assert len(calls["failed"]) == 1
    assert calls["failed"][0][0] == created_ids[1:]
    assert all((src_root / name).exists() for name in ("a.md", "b.md", "c.md"))
    assert set(p.name for p in src_root.iterdir()) == {"a.md", "b.md", "c.md"}


def _failed_vlm_row(tmp_path, job_id: str, name: str = "diagram.pdf"):
    fp = tmp_path / name
    fp.write_bytes(b"%PDF-1.4 fake")
    detail = {
        "file_name": name,
        "vlm_budget_limit": 3,
        "dispatch_mode": "in_process_fallback",
        "degraded": True,
        "progress_text": "stale progress",
    }
    return job_id, "ai_queue", "vlm_backfill", "doc-1", "failed", detail


def test_retry_batch_mixed_queues_rolls_back_in_process_fallback_on_503(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="auto", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: {})
    parse_row = _failed_ingest_row(tmp_path, "job-parse", "a.pdf")
    ai_row = _failed_vlm_row(tmp_path, "job-ai", "diagram.pdf")
    rows = {"job-parse": parse_row, "job-ai": ai_row}
    monkeypatch.setattr(task_repo, "get_job_for_retry", lambda dsn, jid: rows.get(jid))
    monkeypatch.setattr(
        task_repo,
        "list_failed_jobs",
        lambda dsn, limit=50: [("job-parse", "a.pdf"), ("job-ai", "diagram.pdf")],
    )

    async def fake_resolve(doc_id):
        fp = tmp_path / "diagram.pdf"
        return fp, fp.name, fp.name, "MES"

    monkeypatch.setattr(tasks_mod, "aresolve_doc_source_file", fake_resolve)
    bg_parse = MagicMock()
    bg_vlm = MagicMock()
    monkeypatch.setattr(tasks_mod, "process_uploaded_batch", bg_parse)
    monkeypatch.setattr(tasks_mod, "run_lightweight_vlm_backfill", bg_vlm)

    async def fake_dispatch(queue_name, specs, *, settings=None, force_always=False):
        if queue_name == "parse_queue":
            return DispatchResult(
                dispatch_mode="in_process_fallback",
                enqueued_map={},
                degraded=True,
                warning="fallback",
                warning_code="in_process_fallback",
                worker_alive=False,
            )
        raise QueueUnavailableError(
            "redis down",
            queue_name="ai_queue",
            failed_job_ids=[spec.job_id for spec in specs],
        )

    monkeypatch.setattr(tasks_mod, "dispatch_arq_jobs", fake_dispatch)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/tasks/retry-failed")

    assert res.status_code == 503
    assert len(calls["failed"]) == 1
    failed_ids, _msg, stage = calls["failed"][0]
    assert set(failed_ids) == {"job-parse", "job-ai"}
    assert stage == "retry_enqueue_failed"
    bg_parse.assert_not_called()
    bg_vlm.assert_not_called()
    # Retrying a vlm_backfill job must drop stale dispatch metadata.
    ai_reset = [detail for jid, detail in calls["reset"] if jid == "job-ai"]
    assert ai_reset and "dispatch_mode" not in ai_reset[0] and "degraded" not in ai_reset[0]
    assert "progress_text" not in ai_reset[0]


def test_retry_batch_auto_fallback_buckets_parse_jobs_by_params(monkeypatch, tmp_path) -> None:
    s = _settings(arq_dispatch_mode="auto", storage_root=tmp_path)
    calls = _patch_repo(monkeypatch)
    monkeypatch.setattr(settings_repo, "load_ingestion_settings", lambda dsn: {})

    def row_with(job_id: str, name: str, **flags):
        base = list(_failed_ingest_row(tmp_path, job_id, name))
        detail = dict(base[5])
        detail.update(flags)
        base[5] = detail
        return tuple(base)

    rows = {
        "job-1": row_with("job-1", "a.pdf", vlm_enabled=True, render_pages=True, auto_summary=True, vlm_budget_limit=4),
        "job-2": row_with("job-2", "b.pdf", vlm_enabled=False, render_pages=True, auto_summary=False, vlm_budget_limit=4),
    }
    monkeypatch.setattr(task_repo, "get_job_for_retry", lambda dsn, jid: rows.get(jid))
    monkeypatch.setattr(
        task_repo,
        "list_failed_jobs",
        lambda dsn, limit=50: [("job-1", "a.pdf"), ("job-2", "b.pdf")],
    )

    dispatch_calls: list[tuple[str, list[str]]] = []

    async def fake_dispatch(queue_name, specs, *, settings=None, force_always=False):
        dispatch_calls.append((queue_name, [spec.job_id for spec in specs]))
        return DispatchResult(
            dispatch_mode="in_process_fallback",
            enqueued_map={},
            degraded=True,
            warning="fallback",
            warning_code="in_process_fallback",
            worker_alive=False,
        )

    monkeypatch.setattr(tasks_mod, "dispatch_arq_jobs", fake_dispatch)
    bg = MagicMock()
    monkeypatch.setattr(tasks_mod, "process_uploaded_batch", bg)

    with _override_app_settings(s), TestClient(main_mod.app) as client:
        res = client.post("/api/tasks/retry-failed")

    assert res.status_code == 200
    assert res.json()["retried"] == 2
    assert dispatch_calls == [("parse_queue", ["job-1", "job-2"])]
    # Two different flag tuples must produce two separate process_uploaded_batch calls.
    assert bg.call_count == 2
    param_sets = {tuple(call.args[1:5]) for call in bg.call_args_list}
    assert param_sets == {(True, True, True, 4), (False, True, False, 4)}
    assert len(calls["reset"]) == 2


async def test_dispatch_close_error_does_not_mask_queue_unavailable(monkeypatch) -> None:
    class _CloseBoomPool(_FakePool):
        async def aclose(self) -> None:
            self.closed = True
            raise ConnectionError("close failed")

    s = _settings(arq_dispatch_mode="always")
    _patch_repo(monkeypatch)
    pool = _CloseBoomPool(exists_result=1, fail_at=1)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)
    with pytest.raises(QueueUnavailableError) as exc_info:
        await dispatch_arq_jobs("parse_queue", _make_jobs(3), settings=s)
    assert exc_info.value.failed_job_ids == ["j2", "j3"]
    assert pool.closed is True


async def test_progress_compat_try_enqueue_none_job_id_never_writes_empty_uuid(monkeypatch) -> None:
    calls = _patch_repo(monkeypatch)

    async def offline(queue_name, settings=None):
        return False, "worker heartbeat missing or expired"

    monkeypatch.setattr(dispatcher, "check_arq_worker_alive", offline)
    result = await progress_mod.try_enqueue_arq_job(
        "parse_queue", "ingest_document_job", "arg", settings=_settings(arq_dispatch_mode="auto")
    )
    assert result is None
    assert calls["meta"] == []

    pool = _FakePool(exists_result=1)

    async def fake_create_pool(redis_settings):
        return pool

    monkeypatch.setattr(dispatcher, "create_pool", fake_create_pool)
    arq_id = await progress_mod.try_enqueue_arq_job(
        "parse_queue", "ingest_document_job", "arg", settings=_settings(arq_dispatch_mode="always")
    )
    assert arq_id == "arq-1"
    assert calls["set_ids"] == []
    assert pool.closed is True


async def test_progress_compat_is_arq_worker_alive(monkeypatch, caplog) -> None:
    class _HeartbeatRedis:
        def __init__(self, result: int | None = None, exc: Exception | None = None) -> None:
            self.result = result
            self.exc = exc
            self.closed = False

        async def exists(self, *keys: str):
            if self.exc:
                raise self.exc
            return self.result

        async def aclose(self):
            self.closed = True

    ok = _HeartbeatRedis(result=1)
    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: ok)
    assert await progress_mod.is_arq_worker_alive("parse_queue", _settings()) is True
    assert ok.closed is True

    missing = _HeartbeatRedis(result=0)
    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: missing)
    assert await progress_mod.is_arq_worker_alive("parse_queue", _settings()) is False

    broken = _HeartbeatRedis(exc=ConnectionError("redis down"))
    monkeypatch.setattr(dispatcher.aioredis, "from_url", lambda *a, **k: broken)
    with caplog.at_level(logging.WARNING):
        assert await progress_mod.is_arq_worker_alive("parse_queue", _settings()) is False
    assert any(r.levelno == logging.WARNING for r in caplog.records)
