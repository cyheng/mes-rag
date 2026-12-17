"""Unit tests for FastAPI routes, path traversal guards, and ARQ worker definitions."""

from __future__ import annotations

import inspect
from fastapi.testclient import TestClient

import app.api.tasks as tasks_mod
import app.main as main_mod
from app.workers import ai_worker, parse_worker


def test_health_and_assets_traversal_guard() -> None:
    with TestClient(main_mod.app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["arq_dispatch_mode"] in ("auto", "always", "disabled")
        workers = body["workers"]
        assert workers["dispatch_mode"] in ("auto", "always", "disabled")
        assert workers["overall"] in ("healthy", "degraded", "disabled")
        assert workers["parse_queue"]["queue_name"] == "parse_queue"
        assert workers["ai_queue"]["queue_name"] == "ai_queue"

        assert main_mod.get_gateway() is main_mod.get_gateway()

        assert client.get("/assets/..%2F.env").status_code == 404
        assert client.get("/assets/../../etc/passwd").status_code == 404


def test_arq_workers_configuration_and_parser_args() -> None:
    assert parse_worker.WorkerSettings.queue_name == "parse_queue"
    assert parse_worker.WorkerSettings.max_jobs == 1
    assert parse_worker.WorkerSettings.health_check_interval == 15
    assert parse_worker.WorkerSettings.health_check_key == "arq:health-check:parse_queue"

    startup_src = inspect.getsource(parse_worker.startup)
    for field in ("docling_device", "docling_num_threads", "docling_batch_size", "docling_page_chunk_size"):
        assert field in startup_src, f"parse_worker.startup missing {field}"

    assert ai_worker.WorkerSettings.queue_name == "ai_queue"
    assert ai_worker.WorkerSettings.health_check_interval == 15
    assert ai_worker.WorkerSettings.health_check_key == "arq:health-check:ai_queue"
    assert ai_worker.vlm_backfill_job in ai_worker.WorkerSettings.functions
    assert ai_worker.summarize_document_job in ai_worker.WorkerSettings.functions


def test_task_retry_routes_and_upload_fallback_lookup(tmp_path) -> None:
    paths = set(main_mod.app.openapi()["paths"].keys())
    assert "/api/tasks/{job_id}/retry" in paths
    assert "/api/tasks/retry-failed" in paths

    # Legacy failed-job fallback lookup should pick the newest uploaded file matching file_name
    older = tmp_path / "batch1" / "sub" / "sample.pdf"
    newer = tmp_path / "batch2" / "manuals" / "sample.pdf"
    older.parent.mkdir(parents=True)
    newer.parent.mkdir(parents=True)
    older.write_bytes(b"v1")
    newer.write_bytes(b"v2")

    import os, time
    now = time.time()
    os.utime(older, (now - 60, now - 60))
    os.utime(newer, (now, now))

    found = tasks_mod._find_uploaded_file_by_name(tmp_path, "sample.pdf")
    assert found is not None
    fp, rel = found
    assert fp == newer
    assert rel == "manuals/sample.pdf"
    assert tasks_mod._find_uploaded_file_by_name(tmp_path, "missing.pdf") is None
