"""Unit tests for ModelGateway streaming token capture, PageRenderer, StorageManager, and doc_key."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import BadRequestError

from app.core.config import get_settings
from app.core.storage import StorageManager
from app.llm_gateway.model_gateway import ModelGateway
from app.ingestion.pipeline import normalize_doc_key
from app.ingestion.renderer import PageRenderer


@pytest.mark.asyncio
async def test_chat_stream_captures_exact_usage_and_schedules_nonblocking_log() -> None:
    settings = get_settings()
    gw = ModelGateway(settings, log_usage=True)
    recorded: list[tuple] = []
    gw._write_usage_sync = lambda *args: recorded.append(args)  # type: ignore[method-assign]

    async def fake_stream():
        yield types.SimpleNamespace(
            choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content="MES "))],
            usage=None,
        )
        yield types.SimpleNamespace(
            choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content="系统"))],
            usage=None,
        )
        yield types.SimpleNamespace(
            choices=[],
            usage=types.SimpleNamespace(prompt_tokens=210, completion_tokens=38),
        )

    captured_kwargs: dict = {}
    fake_client = MagicMock()

    async def fake_create(**kwargs):
        captured_kwargs.update(kwargs)
        return fake_stream()

    fake_client.chat.completions.create = fake_create
    fake_client.close = AsyncMock()
    gw._openai_clients["llm_chat"] = fake_client

    usage_out: dict[str, int] = {}
    pieces = [p async for p in gw.chat_stream([{"role": "user", "content": "什么是MES"}], usage_out=usage_out)]
    await asyncio.gather(*list(gw._bg_tasks), return_exceptions=True)
    await gw.close()

    assert "".join(pieces) == "MES 系统"
    assert captured_kwargs.get("stream_options") == {"include_usage": True}
    assert usage_out == {"prompt_tokens": 210, "completion_tokens": 38, "estimated": 0}
    assert recorded and recorded[-1][5] == 210 and recorded[-1][6] == 38


@pytest.mark.asyncio
async def test_chat_stream_falls_back_when_stream_options_rejected() -> None:
    settings = get_settings()
    gw = ModelGateway(settings, log_usage=False)
    calls: list[dict] = []

    async def fake_stream():
        yield types.SimpleNamespace(
            choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content="降级返回成功"))],
            usage=None,
        )

    async def fake_create(**kwargs):
        calls.append(kwargs)
        if "stream_options" in kwargs:
            req = httpx.Request("POST", "http://localhost/v1/chat/completions")
            raise BadRequestError("unsupported stream_options", response=httpx.Response(400, request=req), body={})
        return fake_stream()

    fake_client = MagicMock()
    fake_client.chat.completions.create = fake_create
    fake_client.close = AsyncMock()
    gw._openai_clients["llm_chat"] = fake_client

    usage_out: dict[str, int] = {}
    pieces = [p async for p in gw.chat_stream([{"role": "user", "content": "测试问题内容"}], usage_out=usage_out)]
    await gw.close()

    assert "".join(pieces) == "降级返回成功"
    assert len(calls) == 2 and "stream_options" not in calls[1]
    assert usage_out["estimated"] == 1
    assert usage_out["prompt_tokens"] > 0
    assert usage_out["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_gateway_reload_clears_clients_and_semaphores() -> None:
    settings = get_settings()
    gw = ModelGateway(settings, log_usage=False)
    fake_client = MagicMock()
    fake_client.close = AsyncMock()
    gw._openai_clients["llm_chat"] = fake_client
    gw._semaphores["llm_chat"] = asyncio.Semaphore(3)

    await gw.reload(settings)
    assert gw._openai_clients == {}
    assert gw._semaphores == {}
    fake_client.close.assert_awaited_once()
    await gw.close()


def test_normalize_doc_key_cross_platform() -> None:
    assert normalize_doc_key(r"MES\VendorA\Plan.PDF", "Plan.PDF") == "mes/vendora/plan.pdf"
    assert normalize_doc_key("/MES/VendorA/Plan.PDF/", "Plan.PDF") == "mes/vendora/plan.pdf"
    assert normalize_doc_key(None, "Spec.md") == "spec.md"


def test_storage_manager_blocks_path_traversal(tmp_path: Path) -> None:
    settings = get_settings().model_copy(update={"storage_root": tmp_path})
    sm = StorageManager(settings)
    sibling = tmp_path / "docs_evil"
    sibling.mkdir()
    assert sm.delete_doc_assets("../docs_evil") is False
    assert sm.delete_doc_assets("") is False
    assert sibling.exists()


def test_renderer_resolves_auto_without_crashing() -> None:
    resolved = PageRenderer._resolve_soffice("auto")
    assert isinstance(resolved, str) and len(resolved) > 0
