"""Extra unit tests for LarkApiClient and remaining FeishuStore methods (S9)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

import app.feishu.store as store_mod
import app.repositories.feishu_repository as feishu_repo
from app.core.config import get_settings
from app.feishu.client import LarkApiClient
from app.feishu.store import FeishuStore


def _settings(**overrides: Any):
    base = get_settings().model_copy(
        update={
            "feishu_enabled": True,
            "feishu_app_id": "cli_test_only",
            "feishu_app_secret": "dummy-not-real",
            "public_web_base_url": "",
        }
    )
    return base.model_copy(update=overrides)


class _FakeResponse:
    def __init__(self, *, ok: bool = True, code: int = 0, msg: str = "", data: Any = None, file: Any = None) -> None:
        self._ok = ok
        self.code = code
        self.msg = msg
        self.data = data
        self.file = file

    def success(self) -> bool:
        return self._ok


class _FakeStream:
    def __init__(self, total_bytes: int) -> None:
        self.remaining = total_bytes
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if self.remaining <= 0:
            return b""
        n = min(size, self.remaining) if size and size > 0 else self.remaining
        self.remaining -= n
        return b"x" * n


def _make_lark_client(message_api: Any, image_api: Any, resource_api: Any) -> LarkApiClient:
    import app.feishu.client as client_mod

    client_mod._load_im_v1()
    client = LarkApiClient.__new__(LarkApiClient)
    client._lark = None
    client._client = SimpleNamespace(
        im=SimpleNamespace(
            v1=SimpleNamespace(
                message=message_api,
                image=image_api,
                message_resource=resource_api,
            )
        )
    )
    return client


@pytest.mark.asyncio
async def test_lark_api_client_message_patch_and_upload() -> None:
    created: list[Any] = []
    patched: list[Any] = []
    uploaded: list[Any] = []

    class MessageApi:
        def create(self, req):
            created.append(req)
            return _FakeResponse(data=SimpleNamespace(message_id=f"om_{len(created)}"))

        def patch(self, req):
            patched.append(req)
            return _FakeResponse(ok=True)

    class ImageApi:
        def create(self, req):
            uploaded.append(req)
            return _FakeResponse(data=SimpleNamespace(image_key="img_key_1"))

    client = _make_lark_client(MessageApi(), ImageApi(), SimpleNamespace())

    card_id = await client.send_card("chat_1", {"schema": "2.0", "body": {}})
    text_id = await client.send_text("chat_1", "hello")
    image_id = await client.send_image("chat_1", "img_key_0")
    assert (card_id, text_id, image_id) == ("om_1", "om_2", "om_3")

    assert created[0].receive_id_type == "chat_id"
    assert created[0].request_body.receive_id == "chat_1"
    assert created[0].request_body.msg_type == "interactive"
    assert json.loads(created[0].request_body.content) == {"schema": "2.0", "body": {}}
    assert created[1].request_body.msg_type == "text"
    assert json.loads(created[1].request_body.content) == {"text": "hello"}
    assert created[2].request_body.msg_type == "image"
    assert json.loads(created[2].request_body.content) == {"image_key": "img_key_0"}

    assert await client.patch_card("om_1", {"schema": "2.0", "header": {}}) is True
    assert patched[0].message_id == "om_1"
    assert json.loads(patched[0].request_body.content) == {"schema": "2.0", "header": {}}

    key = await client.upload_image(b"png-bytes", "highlight.png")
    assert key == "img_key_1"
    upload_body = uploaded[0].request_body
    assert upload_body.image_type == "message"
    assert upload_body.image.name == "highlight.png"
    assert upload_body.image.getvalue() == b"png-bytes"


@pytest.mark.asyncio
async def test_lark_api_client_patch_failure_and_create_error() -> None:
    class FailingPatchMessageApi:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def patch(self, req):
            if self.mode == "raise":
                raise ConnectionError("rate limited")
            return _FakeResponse(ok=False, code=230099, msg="message expired")

        def create(self, req):
            return _FakeResponse(ok=False, code=1001, msg="invalid param")

    expired = _make_lark_client(FailingPatchMessageApi("false"), SimpleNamespace(), SimpleNamespace())
    assert await expired.patch_card("om_1", {"schema": "2.0"}) is False

    raised = _make_lark_client(FailingPatchMessageApi("raise"), SimpleNamespace(), SimpleNamespace())
    assert await raised.patch_card("om_1", {"schema": "2.0"}) is False

    with pytest.raises(RuntimeError, match="message.create"):
        await raised.send_text("chat_1", "hello")


@pytest.mark.asyncio
async def test_lark_api_client_download_image_streaming_limit_and_variants() -> None:
    resource_requests: list[Any] = []

    class ResourceApi:
        def __init__(self) -> None:
            self.response = _FakeResponse(ok=True, file=None)

        def get(self, req):
            resource_requests.append(req)
            return self.response

    resource = ResourceApi()
    client = _make_lark_client(SimpleNamespace(), SimpleNamespace(), resource)

    # Default 10 MB limit while streaming: stops once the accumulated bytes exceed max_bytes.
    limit = 10 * 1024 * 1024
    stream = _FakeStream(limit + 256 * 1024)
    resource.response = _FakeResponse(ok=True, file=stream)
    with pytest.raises(ValueError, match="exceeds maximum"):
        await client.download_message_image("om_img", "file_key_1")
    assert resource_requests[-1].message_id == "om_img"
    assert resource_requests[-1].file_key == "file_key_1"
    assert resource_requests[-1].type == "image"
    assert stream.read_sizes and all(size == 64 * 1024 for size in stream.read_sizes)
    # It must stop reading right after crossing the limit instead of draining the stream.
    assert stream.remaining > 0

    # Exact-size stream is accepted.
    ok_stream = _FakeStream(limit)
    resource.response = _FakeResponse(ok=True, file=ok_stream)
    data = await client.download_message_image("om_img", "file_key_1")
    assert len(data) == limit

    # Raw bytes response and empty response.
    resource.response = _FakeResponse(ok=True, file=b"raw-bytes")
    assert await client.download_message_image("om_img", "file_key_1", max_bytes=64) == b"raw-bytes"
    resource.response = _FakeResponse(ok=True, file=None)
    assert await client.download_message_image("om_img", "file_key_1") == b""

    # Unexpected response object fails clearly.
    resource.response = _FakeResponse(ok=True, file=object())
    with pytest.raises(RuntimeError, match="unexpected stream"):
        await client.download_message_image("om_img", "file_key_1")


@pytest.mark.asyncio
async def test_lark_api_client_external_calls_timeout(monkeypatch) -> None:
    import time
    import app.feishu.client as client_mod

    monkeypatch.setattr(client_mod, "SEND_TIMEOUT_SEC", 0.01)
    monkeypatch.setattr(client_mod, "PATCH_TIMEOUT_SEC", 0.01)
    monkeypatch.setattr(client_mod, "UPLOAD_TIMEOUT_SEC", 0.01)

    class SlowMessageApi:
        def create(self, req):
            time.sleep(0.1)
            return _FakeResponse(data=SimpleNamespace(message_id="om_slow"))

        def patch(self, req):
            time.sleep(0.1)
            return _FakeResponse(ok=True)

    class SlowImageApi:
        def create(self, req):
            time.sleep(0.1)
            return _FakeResponse(data=SimpleNamespace(image_key="img_slow"))

    class SlowResourceApi:
        def get(self, req):
            time.sleep(0.1)
            return _FakeResponse(ok=True, file=b"late")

    client = _make_lark_client(SlowMessageApi(), SlowImageApi(), SlowResourceApi())
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        await client.send_text("chat_1", "hello")
    assert time.monotonic() - t0 < 0.5

    assert await client.patch_card("om_1", {"schema": "2.0"}) is False
    with pytest.raises(TimeoutError):
        await client.upload_image(b"img")
    with pytest.raises(TimeoutError):
        await client.download_message_image("om_1", "key_1", timeout_sec=0.01)


def test_lark_api_client_sets_underlying_http_timeout() -> None:
    import app.feishu.client as client_mod

    client = LarkApiClient("cli_test_only", "dummy-not-real")
    assert client._client.config is not None
    assert client._client.config.timeout == client_mod.HTTP_TIMEOUT_SEC


class _ScriptedCursor:
    def __init__(self, db: "_ScriptedDb") -> None:
        self.db = db
        self.current: Any = None

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self.db.executed.append((sql, params, self.db.autocommit))
        self.current = self.db.responses.pop(0) if self.db.responses else None

    def fetchone(self):
        if isinstance(self.current, list):
            return self.current[0] if self.current else None
        return self.current

    def fetchall(self):
        if isinstance(self.current, list):
            return list(self.current)
        return []


class _ScriptedConn:
    def __init__(self, db: "_ScriptedDb") -> None:
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def cursor(self):
        return _ScriptedCursor(self.db)

    def commit(self) -> None:
        pass


class _ScriptedDb:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.executed: list[tuple[str, Any, bool]] = []
        self.autocommit = False

    @contextmanager
    def connection(self, *args: Any, **kwargs: Any):
        self.autocommit = bool(kwargs.get("autocommit"))
        try:
            yield _ScriptedConn(self)
        finally:
            self.autocommit = False


def _patch_store_db(monkeypatch, db: _ScriptedDb) -> None:
    monkeypatch.setattr(feishu_repo, "db_connection", db.connection)

    async def fake_run_db(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(store_mod, "run_db", fake_run_db)


@pytest.mark.asyncio
async def test_feishu_store_update_feishu_meta_uses_jsonb_set(monkeypatch) -> None:
    db = _ScriptedDb()
    _patch_store_db(monkeypatch, db)
    store = FeishuStore(_settings(), None)
    updates = {"top1_image_key": "img_key_1", "note": "中文"}
    await store.update_feishu_meta("msg-1", updates)

    sql, params, autocommit = db.executed[-1]
    assert "jsonb_set" in sql
    assert "COALESCE(diagnostics_json, '{}'::jsonb)" in sql
    assert "'{feishu}'" in sql
    assert "COALESCE(diagnostics_json->'feishu', '{}'::jsonb) || %s::jsonb" in sql
    assert params == (json.dumps(updates, ensure_ascii=False), "msg-1")
    assert autocommit is True


@pytest.mark.asyncio
async def test_feishu_store_get_message_with_context_sql_and_mapping(monkeypatch) -> None:
    created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row = (
        "msg-1",
        "conv-1",
        "回答",
        "改写问题",
        True,
        "rerank_threshold",
        [{"doc_id": "doc-1"}],
        {"total_ms": 600, "feishu": {"top1_image_key": "img_1"}},
        created,
        "原问题",
        1,
        "",
        "ou_owner",
        "chat_owner",
    )
    db = _ScriptedDb(responses=[[row], [row[:10] + (None, None, "ou_owner", "chat_owner")], []])
    _patch_store_db(monkeypatch, db)
    store = FeishuStore(_settings(), None)

    msg = await store.get_message_with_context("msg-1")
    assert msg is not None
    assert msg["id"] == "msg-1"
    assert msg["conversation_id"] == "conv-1"
    assert msg["answer"] == "回答"
    assert msg["rejected"] is True
    assert msg["reject_stage"] == "rerank_threshold"
    assert msg["citations"] == [{"doc_id": "doc-1"}]
    assert msg["diagnostics"]["feishu"]["top1_image_key"] == "img_1"
    assert msg["question"] == "原问题"
    assert msg["feedback"] == {"rating": 1, "reason_tag": ""}
    assert msg["external_user_id"] == "ou_owner"
    assert msg["external_chat_id"] == "chat_owner"

    sql, params, _ = db.executed[-1]
    assert "LEFT JOIN conversations c ON c.id = m.conversation_id" in sql
    assert "LEFT JOIN message_feedback f ON f.message_id = m.id" in sql
    assert "c.external_user_id, c.external_chat_id" in sql
    assert "ORDER BY u.created_at DESC LIMIT 1" in sql
    assert "WHERE m.id = %s" in sql
    assert params == ("msg-1",)

    no_feedback = await store.get_message_with_context("msg-1")
    assert no_feedback is not None
    assert no_feedback["feedback"] is None

    missing = await store.get_message_with_context("msg-missing")
    assert missing is None


@pytest.mark.asyncio
async def test_feishu_store_remaining_session_queries(monkeypatch) -> None:
    updated_at = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    db = _ScriptedDb(
        responses=[
            [("conv-1", updated_at)],  # get_active_conversation hit
            [],  # get_active_conversation miss
            [("conv-new",)],  # create_conversation / create_new_conversation
            [("conv-new-2",)],
            [("hit",)],  # user_has_conversation True
            [],  # user_has_conversation False
            [("chat-9",)],  # get_conversation_chat_id hit
            [],  # get_conversation_chat_id miss
        ]
    )
    _patch_store_db(monkeypatch, db)
    store = FeishuStore(_settings(), None)

    active = await store.get_active_conversation("ou_1")
    assert active == {"id": "conv-1", "updated_at": updated_at}
    sql, params, _ = db.executed[-1]
    assert "WHERE source = 'feishu' AND external_user_id = %s" in sql
    assert params == ("ou_1",)
    assert await store.get_active_conversation("ou_missing") is None

    cid = await store.create_conversation("ou_1", "chat_1")
    assert cid == "conv-new"
    sql, params, autocommit = db.executed[-1]
    assert "INSERT INTO conversations" in sql and "'feishu'" in sql
    assert params == ("新对话", "ou_1", "chat_1")
    assert autocommit is True

    cid2 = await store.create_new_conversation("ou_1", "chat_1")
    assert cid2 == "conv-new-2"

    assert await store.user_has_conversation("ou_1") is True
    assert await store.user_has_conversation("ou_missing") is False

    assert await store.get_conversation_chat_id("conv-1") == "chat-9"
    assert await store.get_conversation_chat_id("conv-missing") == ""
