"""End-to-end unit tests for FeishuBotService, FeishuStore and feishu_worker wrappers.

All Feishu OpenAPI, Redis, DB, VLM and RAG dependencies are mocked/faked: no credentials,
no network and no running Redis/ParadeDB are required.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import app.feishu.service as service_mod
import app.feishu.store as store_mod
import app.repositories.feishu_repository as feishu_repo
from app.core.config import get_settings
from app.feishu.highlight_image import HighlightRenderResult
from app.feishu.service import (
    UNSUPPORTED_MSG,
    VLM_UNREADABLE_MSG,
    FeishuBotService,
    IncomingCardAction,
    IncomingFeishuMessage,
)
from app.feishu.store import FeishuStore
from app.feishu.vlm_query import VlmQueryResult
from app.workers.feishu_worker import (
    make_card_action_callback,
    make_chat_entered_callback,
    make_message_callback,
    probe_lark_connection,
)


def _settings(**overrides: Any):
    base = get_settings().model_copy(
        update={
            "feishu_enabled": True,
            "feishu_app_id": "cli_test_only",
            "feishu_app_secret": "dummy-not-real",
            "feishu_allowed_open_ids": [],
            "feishu_session_timeout_min": 30,
            "public_web_base_url": "",
        }
    )
    return base.model_copy(update=overrides)


def _citation(
    doc_name: str,
    locator: str,
    *,
    chunk_id: int,
    doc_id: str = "doc-1",
    snippet: str = "原文片段内容",
) -> dict[str, Any]:
    return {
        "ref_no": chunk_id,
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "doc_name": doc_name,
        "locator_label": locator,
        "section_path": "",
        "chunk_type": "text",
        "snippet": snippet,
        "image_url": None,
        "related_images": [],
        "rerank_score": 0.9,
    }


def _diagnostics(**overrides: Any) -> dict[str, Any]:
    diag: dict[str, Any] = {
        "total_ms": 2800,
        "citation_mode": "direct",
        "soft_alerts": [],
        "grounding": {
            "has_evidence_block": True,
            "items": [{"quote": "a"}, {"quote": "b"}, {"quote": "c"}],
            "verified_quotes": 3,
            "entity_mismatches": 0,
            "summary_warnings": [],
        },
    }
    diag.update(overrides)
    return diag


def _done_payload(
    answer: str,
    citations: list[dict[str, Any]],
    *,
    rejected: bool = False,
    reject_stage: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "rewritten_query": answer[:60],
        "rejected": rejected,
        "reject_stage": reject_stage,
        "citations": citations,
        "diagnostics": diagnostics if diagnostics is not None else _diagnostics(),
    }


def _event(
    *,
    event_id: str = "evt-1",
    open_id: str = "ou_1",
    chat_id: str = "chat_1",
    chat_type: str = "p2p",
    msg_type: str = "text",
    content: dict[str, Any] | str | None = None,
    message_id: str = "om_1",
) -> IncomingFeishuMessage:
    if content is None:
        content = {"text": "报 EXC_005 怎么排查"}
    content_str = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return IncomingFeishuMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        open_id=open_id,
        chat_type=chat_type,
        msg_type=msg_type,
        content=content_str,
    )


def _card_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _action_values(card: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for b in obj.get("behaviors") or []:
                if isinstance(b, dict) and isinstance(b.get("value"), dict):
                    out.append(b["value"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(card)
    return out


class FakeFeishuApi:
    def __init__(self) -> None:
        self.cards: list[tuple[str, dict[str, Any], str]] = []
        self.patches: list[tuple[str, dict[str, Any]]] = []
        self.texts: list[tuple[str, str]] = []
        self.images: list[tuple[str, str]] = []
        self.uploads: list[tuple[bytes, str]] = []
        self.downloads: list[tuple[str, str]] = []
        self._seq = 0
        self.download_bytes = b"\x89PNG\r\n\x1a\nfake-image"
        self.download_error: Exception | None = None
        self.upload_error: Exception | None = None

    async def send_card(self, chat_id: str, card: dict[str, Any]) -> str:
        self._seq += 1
        mid = f"card-{self._seq}"
        self.cards.append((chat_id, copy.deepcopy(card), mid))
        return mid

    async def patch_card(self, message_id: str, card: dict[str, Any]) -> bool:
        self.patches.append((message_id, copy.deepcopy(card)))
        return True

    async def send_text(self, chat_id: str, text: str) -> str:
        self.texts.append((chat_id, text))
        return f"text-{len(self.texts)}"

    async def send_image(self, chat_id: str, image_key: str) -> str:
        self.images.append((chat_id, image_key))
        return f"image-{len(self.images)}"

    async def upload_image(self, image_bytes: bytes, file_name: str = "highlight.png") -> str:
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append((image_bytes, file_name))
        return f"img_key_{len(self.uploads)}"

    async def download_message_image(
        self,
        message_id: str,
        image_key: str,
        *,
        max_bytes: int = 10_485_760,
        timeout_sec: float = 15.0,
    ) -> bytes:
        self.downloads.append((message_id, image_key))
        if self.download_error is not None:
            raise self.download_error
        return self.download_bytes


class FakeStore:
    def __init__(self, timeout_min: int = 30) -> None:
        self.default_timeout = timeout_min
        self.now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        self.seen_events: set[str] = set()
        self.seen_card_events: set[str] = set()
        self.locks: dict[str, str] = {}
        self.renewals: list[tuple[str, str]] = []
        self.welcome_seen: set[str] = set()
        self.image_cache: dict[str, str] = {}
        self.page_image_cache: dict[str, str] = {}
        self.doc_pages_cache: dict[str, int] = {}
        self.conversations: dict[str, dict[str, Any]] = {}
        self.user_conv: dict[str, str] = {}
        self.chat_ids: dict[str, str] = {}
        self.messages: dict[str, dict[str, Any]] = {}
        self.feedback: dict[str, dict[str, Any]] = {}
        self.feedback_calls: list[dict[str, Any]] = []
        self._msg_seq = 0

    async def is_duplicate_event(self, event_id: str) -> bool:
        if not event_id:
            return False
        if event_id in self.seen_events:
            return True
        self.seen_events.add(event_id)
        return False

    async def is_duplicate_card_event(self, event_id: str) -> bool:
        if not event_id:
            return False
        if event_id in self.seen_card_events:
            return True
        self.seen_card_events.add(event_id)
        return False

    async def acquire_user_lock(self, open_id: str) -> str | None:
        if open_id in self.locks:
            return None
        token = f"token-{open_id}"
        self.locks[open_id] = token
        return token

    async def release_user_lock(self, open_id: str, token: str | None) -> None:
        if token and self.locks.get(open_id) == token:
            del self.locks[open_id]

    async def renew_user_lock(self, open_id: str, token: str | None) -> bool:
        if not token:
            return False
        self.renewals.append((open_id, token))
        return self.locks.get(open_id) == token

    async def mark_welcome_seen(self, open_id: str) -> bool:
        if open_id in self.welcome_seen:
            return False
        self.welcome_seen.add(open_id)
        return True

    async def get_cached_image_key(self, doc_id: str, chunk_id: int, qhash: str) -> str | None:
        return self.image_cache.get(f"{doc_id}:{chunk_id}:{qhash}")

    async def set_cached_image_key(
        self, doc_id: str, chunk_id: int, qhash: str, image_key: str
    ) -> None:
        self.image_cache[f"{doc_id}:{chunk_id}:{qhash}"] = image_key

    async def get_cached_page_image_key(self, doc_id: str, page_no: int) -> str | None:
        return self.page_image_cache.get(f"{doc_id}:{page_no}")

    async def set_cached_page_image_key(self, doc_id: str, page_no: int, image_key: str) -> None:
        self.page_image_cache[f"{doc_id}:{page_no}"] = image_key

    async def get_cached_doc_pages(self, doc_id: str) -> int:
        return self.doc_pages_cache.get(doc_id, 0)

    async def set_cached_doc_pages(self, doc_id: str, total_pages: int) -> None:
        self.doc_pages_cache[doc_id] = total_pages

    async def get_or_create_conversation(
        self, open_id: str, chat_id: str, timeout_min: int | None = None
    ) -> tuple[str, bool]:
        timeout = timeout_min if timeout_min is not None else self.default_timeout
        cid = self.user_conv.get(open_id)
        if cid:
            conv = self.conversations[cid]
            age = (self.now - conv["updated_at"]).total_seconds()
            if age <= timeout * 60:
                return cid, False
        cid = await self.create_new_conversation(open_id, chat_id)
        return cid, True

    async def create_new_conversation(self, open_id: str, chat_id: str) -> str:
        cid = f"conv-{len(self.conversations) + 1}"
        self.conversations[cid] = {
            "id": cid,
            "open_id": open_id,
            "updated_at": self.now,
            "messages": [],
        }
        self.user_conv[open_id] = cid
        self.chat_ids[cid] = chat_id
        return cid

    async def user_has_conversation(self, open_id: str) -> bool:
        return open_id in self.user_conv

    async def get_history(self, conversation_id: str, limit: int = 6) -> list[dict[str, str]]:
        conv = self.conversations.get(conversation_id)
        if not conv:
            return []
        rows = [{"role": r, "content": c} for r, c in conv["messages"][-limit:]]
        return rows

    async def persist_qa_turn(
        self,
        *,
        conversation_id: str,
        question: str,
        done_payload: dict[str, Any],
        feishu_meta: dict[str, Any] | None = None,
    ) -> str:
        conv = self.conversations[conversation_id]
        conv["updated_at"] = self.now
        conv["messages"].append(("user", question))
        conv["messages"].append(("assistant", str(done_payload.get("answer") or "")))
        self._msg_seq += 1
        mid = f"msg-{self._msg_seq}"
        diag = copy.deepcopy(done_payload.get("diagnostics") or {})
        if feishu_meta is not None:
            diag["feishu"] = copy.deepcopy(feishu_meta)
        self.messages[mid] = {
            "id": mid,
            "conversation_id": conversation_id,
            "answer": str(done_payload.get("answer") or ""),
            "rewritten_query": done_payload.get("rewritten_query"),
            "rejected": bool(done_payload.get("rejected", False)),
            "reject_stage": done_payload.get("reject_stage"),
            "citations": copy.deepcopy(done_payload.get("citations") or []),
            "diagnostics": diag,
            "question": question,
            "created_at": self.now,
        }
        return mid

    async def update_feishu_meta(self, message_id: str, updates: dict[str, Any]) -> None:
        msg = self.messages[message_id]
        meta = msg["diagnostics"].setdefault("feishu", {})
        meta.update(copy.deepcopy(updates))

    async def get_message_with_context(self, message_id: str) -> dict[str, Any] | None:
        msg = self.messages.get(message_id)
        if not msg:
            return None
        out = copy.deepcopy(msg)
        fb = self.feedback.get(message_id)
        out["feedback"] = copy.deepcopy(fb) if fb else None
        conv_id = out.get("conversation_id")
        conv = self.conversations.get(conv_id) if conv_id else None
        out["external_user_id"] = conv["open_id"] if conv else ""
        out["external_chat_id"] = self.chat_ids.get(conv_id, "") if conv_id else ""
        return out

    async def get_conversation_chat_id(self, conversation_id: str) -> str:
        return self.chat_ids.get(conversation_id, "")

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
        rec = {
            "id": f"fb-{len(self.feedback) + 1}",
            "message_id": message_id,
            "conversation_id": conversation_id,
            "rating": rating,
            "reason_tag": reason_tag,
            "comment": comment,
            "question": question,
            "rewritten_query": rewritten_query,
            "answer_snapshot": answer_snapshot,
            "citations": copy.deepcopy(citations or []),
            "diagnostics": copy.deepcopy(diagnostics or {}),
            "source": "feishu",
        }
        self.feedback[message_id] = rec
        self.feedback_calls.append(rec)
        return rec["id"]


class FakeEngine:
    def __init__(
        self,
        done_payload: dict[str, Any] | None = None,
        *,
        delta_count: int = 0,
        citations: list[dict[str, Any]] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.done_payload = done_payload
        self.delta_count = delta_count
        self.citations = citations or []

    def _default_done(self, question: str) -> dict[str, Any]:
        citations = self.citations or [
            _citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1"),
        ]
        return _done_payload(
            f"针对问题：{question} 的回答 [方案A.pdf P42]",
            citations,
        )

    async def answer_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        scope: Any = None,
        retrieval_mode: str = "hybrid",
        use_rerank: bool = True,
    ):
        self.calls.append({"question": question, "history": list(history or [])})
        yield {"event": "status", "data": {"stage": "rewriting"}}
        yield {"event": "status", "data": {"stage": "retrieving", "rewritten_query": question}}
        yield {"event": "status", "data": {"stage": "verifying", "soft_alerts_count": 0}}
        done = self.done_payload if self.done_payload is not None else self._default_done(question)
        meta_cits = done.get("citations") or []
        yield {"event": "meta", "data": {"rewritten_query": question, "citations": meta_cits, "diagnostics": {}}}
        for i in range(self.delta_count):
            yield {"event": "delta", "data": {"text": f"片段{i}"}}
        yield {"event": "done", "data": done}


class BlockingEngine:
    def __init__(self, done: dict[str, Any]) -> None:
        self.done = done
        self.calls: list[dict[str, Any]] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def answer_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        scope: Any = None,
        retrieval_mode: str = "hybrid",
        use_rerank: bool = True,
    ):
        self.calls.append({"question": question})
        yield {"event": "status", "data": {"stage": "rewriting"}}
        self.started.set()
        await self.release.wait()
        yield {"event": "done", "data": self.done}


class FakeRender:
    def __init__(self, result: HighlightRenderResult | None = None, *, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.result = result or HighlightRenderResult(
            mode="image",
            image_bytes=b"\x89PNG\r\n\x1a\nrendered",
            image_ext="png",
            matched_page=42,
            total_pages=100,
            hit_count=3,
        )
        self.error = error

    async def __call__(self, citation: dict[str, Any], query: str, answer: str, settings: Any = None, **kwargs: Any):
        self.calls.append({"citation": citation, "query": query, "answer": answer})
        if self.error is not None:
            raise self.error
        return self.result


class FakePageRender:
    def __init__(self, total_pages: int = 100) -> None:
        self.calls: list[tuple[str, int]] = []
        self.total_pages = total_pages

    async def __call__(self, doc_id: str, page_no: int, settings: Any = None, **kwargs: Any):
        self.calls.append((doc_id, page_no))
        clamped = max(1, min(self.total_pages, page_no))
        return HighlightRenderResult(
            mode="image",
            image_bytes=f"\x89PNG-page-{clamped}".encode("utf-8"),
            image_ext="png",
            matched_page=clamped,
            total_pages=self.total_pages,
        )


def _make_service(
    *,
    settings: Any = None,
    api: FakeFeishuApi | None = None,
    store: FakeStore | None = None,
    engine: Any = None,
    render: FakeRender | None = None,
    page_render: FakePageRender | None = None,
    clock: Any = None,
) -> tuple[FeishuBotService, FakeFeishuApi, FakeStore, Any]:
    api = api or FakeFeishuApi()
    store = store or FakeStore()
    engine = engine or FakeEngine()
    pr = page_render or FakePageRender()

    async def _fake_count(doc_id: str, settings: Any = None) -> int:
        return pr.total_pages

    svc = FeishuBotService(
        settings or _settings(),
        api,
        store,
        engine,
        gateway=object(),
        throttle_ms=350,
        render_highlight_fn=render or FakeRender(),
        render_page_fn=pr,
        get_page_count_fn=_fake_count,
        clock=clock or (lambda: 100.0),
    )
    return svc, api, store, engine


async def test_group_chat_ignored_and_whitelist_denied() -> None:
    settings = _settings(feishu_allowed_open_ids=["ou_allowed"])
    svc, api, _store, engine = _make_service(settings=settings)

    await svc.handle_message_event(_event(chat_type="group", open_id="ou_allowed", event_id="e-group"))
    assert engine.calls == []
    assert api.cards == []

    await svc.handle_message_event(_event(open_id="ou_denied", event_id="e-denied"))
    assert engine.calls == []
    assert api.cards == []
    assert api.texts and "权限" in api.texts[-1][1]

    await svc.handle_message_event(_event(open_id="ou_allowed", event_id="e-ok"))
    assert len(engine.calls) == 1
    assert len(api.cards) == 1


async def test_event_dedup_drops_duplicate() -> None:
    svc, api, _store, engine = _make_service()
    ev = _event(event_id="dup-1")
    await svc.handle_message_event(ev)
    await svc.handle_message_event(ev)
    assert len(engine.calls) == 1
    assert len(api.cards) == 1


async def test_per_user_concurrency_lock_blocks_parallel_and_releases() -> None:
    done = _done_payload("回答", [_citation("方案A.pdf", "P42", chunk_id=11)])
    blocking = BlockingEngine(done)
    svc, api, store, _ = _make_service(engine=blocking)

    task1 = asyncio.create_task(
        svc.handle_message_event(_event(event_id="c-1", open_id="ou_same", content={"text": "问题一"}))
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=2)
    assert "ou_same" in store.locks

    await svc.handle_message_event(_event(event_id="c-2", open_id="ou_same", content={"text": "问题二"}))
    assert any("上一条问题还在处理中" in text for _, text in api.texts)
    assert len(blocking.calls) == 1

    blocking.release.set()
    await asyncio.wait_for(task1, timeout=2)
    assert "ou_same" not in store.locks

    blocking.started = asyncio.Event()
    blocking.release.set()
    await svc.handle_message_event(_event(event_id="c-3", open_id="ou_same", content={"text": "问题三"}))
    assert len(blocking.calls) == 2


async def test_text_streaming_throttle_and_top1_highlight_cache(monkeypatch) -> None:
    citations = [
        _citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1"),
        _citation("方案A.pdf", "P45", chunk_id=12, doc_id="doc-1"),
    ]
    answer = "请检查串口波特率 [方案A.pdf P42]，并重启网关 [方案A.pdf P45]。"
    done = _done_payload(answer, citations)
    render = FakeRender()
    engine = FakeEngine(done, delta_count=20)

    class SteppingClock:
        def __init__(self) -> None:
            self.now = 100.0

        def __call__(self) -> float:
            self.now += 0.1
            return self.now

    stream_calls: list[str] = []
    original_build_streaming = service_mod.build_streaming_card

    def spy_build_streaming(body_md: str, vlm_summary: str | None = None):
        stream_calls.append(body_md)
        return original_build_streaming(body_md, vlm_summary)

    monkeypatch.setattr(service_mod, "build_streaming_card", spy_build_streaming)
    svc, api, store, _ = _make_service(engine=engine, render=render, clock=SteppingClock())

    await svc.handle_message_event(_event(event_id="stream-1", open_id="ou_stream"))

    assert len(engine.calls) == 1
    assert len(api.cards) == 1
    assert 0 < len(stream_calls) < 20
    assert all(len(stream_calls[i]) < len(stream_calls[i + 1]) for i in range(len(stream_calls) - 1))
    assert any("片段0" in text for text in stream_calls)
    # 3 stage patches + throttled delta patches + final + top1-image patch.
    assert len(api.patches) < 20
    assert len(api.uploads) == 1
    final_patch_card = api.patches[-1][1]
    assert "img_key_1" in _card_json(final_patch_card)
    assert "原话核验 3/3 通过 | 耗时 2.8s" in _card_json(final_patch_card)

    msg_id = next(iter(store.messages.keys()))
    message = store.messages[msg_id]
    assert message["diagnostics"]["feishu"]["top1_image_key"] == "img_key_1"
    assert message["diagnostics"]["feishu"]["source_buttons"][0]["cite_idx"] == 1
    assert any(":11:" in key for key in store.image_cache)

    view_action = IncomingCardAction(
        open_id="ou_stream",
        chat_id="chat_1",
        action_value={"action": "view_source", "msg_id": msg_id, "cite_idx": 1},
        card_message_id="card-1",
    )
    render_before = len(render.calls)
    uploads_before = len(api.uploads)
    cards_before = len(api.cards)
    await svc.handle_card_action(view_action)
    assert len(render.calls) == render_before + 1
    assert len(api.uploads) == uploads_before + 1
    assert len(api.cards) == cards_before + 1
    src_card_json = _card_json(api.cards[-1][1])
    assert "方案A.pdf" in src_card_json
    assert "img_key_2" in src_card_json
    assert "page_nav" in src_card_json
    assert any(":12:" in key for key in store.image_cache)

    await svc.handle_card_action(view_action)
    assert len(render.calls) == render_before + 1  # cache hit, no re-render
    assert len(api.uploads) == uploads_before + 1  # cache hit, no re-upload
    assert len(api.cards) == cards_before + 2


async def test_markdown_citation_degrades_without_pdf_render() -> None:
    citations = [
        _citation("操作指南.md", "§2.1", chunk_id=21, doc_id="doc-md", snippet="步骤一：先断电；步骤二：检查接线。"),
        _citation("附录.md", "§3", chunk_id=22, doc_id="doc-md2", snippet="附录原文摘录内容"),
    ]
    answer = "按步骤一操作 [操作指南.md §2.1]，详见 [附录.md §3]。"
    render = FakeRender(error=AssertionError("markdown must not render PDF"))
    engine = FakeEngine(_done_payload(answer, citations))
    svc, api, store, _ = _make_service(engine=engine, render=render)

    await svc.handle_message_event(_event(event_id="md-1", open_id="ou_md"))
    assert render.calls == []
    assert api.uploads == []
    assert "步骤一：先断电" in _card_json(api.patches[-1][1])
    assert "原文摘录" in _card_json(api.patches[-1][1])
    msg_id = next(iter(store.messages.keys()))
    assert store.messages[msg_id]["diagnostics"]["feishu"]["top1_md_excerpt"].startswith("步骤一")

    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_md",
            chat_id="chat_1",
            action_value={"action": "view_source", "msg_id": msg_id, "cite_idx": 1},
            card_message_id="card-1",
        )
    )
    assert render.calls == []
    assert api.texts and "原文摘录" in api.texts[-1][1]
    assert "附录原文摘录内容" in api.texts[-1][1]


async def test_vlm_image_question_success_blurry_and_timeout(monkeypatch) -> None:
    # Success
    async def fake_ok(gateway, image_bytes, user_text=""):
        return VlmQueryResult(
            ok=True,
            extracted_summary="型号 S7-1500 / 故障码 EXC_005",
            search_question="设备型号：S7-1500；故障码：EXC_005",
        )

    monkeypatch.setattr(service_mod, "extract_question_from_image", fake_ok)
    citations = [_citation("操作指南.md", "§1", chunk_id=1, doc_id="doc-md", snippet="EXC_005 排查步骤")]
    engine = FakeEngine(_done_payload("排查步骤 [操作指南.md §1]", citations))
    svc, api, store, _ = _make_service(engine=engine)
    await svc.handle_message_event(
        _event(
            event_id="vlm-ok",
            open_id="ou_img",
            msg_type="image",
            content={"image_key": "img_001"},
            message_id="om_img_1",
        )
    )
    assert len(engine.calls) == 1
    assert engine.calls[0]["question"] == "设备型号：S7-1500；故障码：EXC_005"
    assert "正在识别图片内容..." in _card_json(api.cards[0][1])
    final_text = _card_json(api.patches[-1][1])
    assert "识图提取" in final_text
    assert "型号 S7-1500 / 故障码 EXC_005" in final_text
    assert store.messages[next(iter(store.messages))]["diagnostics"]["feishu"]["vlm_query"] == (
        "型号 S7-1500 / 故障码 EXC_005"
    )

    # Blurry / irrelevant image
    async def fake_blurry(gateway, image_bytes, user_text=""):
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="blurry_or_irrelevant")

    monkeypatch.setattr(service_mod, "extract_question_from_image", fake_blurry)
    engine2 = FakeEngine()
    svc2, api2, store2, _ = _make_service(engine=engine2)
    await svc2.handle_message_event(
        _event(event_id="vlm-blur", open_id="ou_img2", msg_type="image", content={"image_key": "img_002"})
    )
    assert engine2.calls == []
    assert len(api2.patches) == 1
    assert VLM_UNREADABLE_MSG in _card_json(api2.patches[-1][1])
    assert store2.messages == {}

    # VLM timeout follows real contract: extractor returns ok=False, reason="timeout".
    async def fake_timeout(gateway, image_bytes, user_text=""):
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="timeout")

    monkeypatch.setattr(service_mod, "extract_question_from_image", fake_timeout)
    engine3 = FakeEngine()
    svc3, api3, store3, _ = _make_service(engine=engine3)
    await svc3.handle_message_event(
        _event(event_id="vlm-timeout", open_id="ou_img3", msg_type="image", content={"image_key": "img_003"})
    )
    assert engine3.calls == []
    assert "超时" in _card_json(api3.patches[-1][1])
    assert "ou_img3" not in store3.locks
    await svc3.handle_message_event(
        _event(event_id="vlm-after", open_id="ou_img3", content={"text": "文字补充提问"})
    )
    assert len(engine3.calls) == 1


async def test_session_timeout_and_new_command() -> None:
    engine = FakeEngine(citations=[])
    svc, api, store, _ = _make_service(engine=engine)

    await svc.handle_message_event(_event(event_id="s-1", open_id="ou_sess", content={"text": "第一个问题"}))
    assert len(store.conversations) == 1
    conv1 = store.user_conv["ou_sess"]
    assert engine.calls[0]["history"] == []

    store.now += timedelta(minutes=10)
    await svc.handle_message_event(_event(event_id="s-2", open_id="ou_sess", content={"text": "第二个问题"}))
    assert store.user_conv["ou_sess"] == conv1
    assert any(m["content"] == "第一个问题" for m in engine.calls[1]["history"])

    store.now += timedelta(minutes=31)
    await svc.handle_message_event(_event(event_id="s-3", open_id="ou_sess", content={"text": "第三个问题"}))
    conv2 = store.user_conv["ou_sess"]
    assert conv2 != conv1
    assert len(store.conversations) == 2
    assert engine.calls[2]["history"] == []

    await svc.handle_message_event(_event(event_id="s-new", open_id="ou_sess", content={"text": "/new"}))
    conv3 = store.user_conv["ou_sess"]
    assert conv3 != conv2
    assert len(store.conversations) == 3
    assert any("已开启新对话" in t for _, t in api.texts)

    await svc.handle_message_event(_event(event_id="s-4", open_id="ou_sess", content={"text": "第四个问题"}))
    assert engine.calls[3]["history"] == []

    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_sess",
            chat_id="chat_1",
            action_value={"action": "new_conv"},
            card_message_id="card-1",
        )
    )
    assert len(store.conversations) == 4
    assert any("已开启新对话" in t for _, t in api.texts)


async def test_stateless_callbacks_after_restart(monkeypatch) -> None:
    async def fake_extract(gateway, image_bytes, user_text=""):
        return VlmQueryResult(
            ok=True,
            extracted_summary="型号 S7-1500 / 故障码 EXC_005",
            search_question="设备型号：S7-1500；故障码：EXC_005",
        )

    monkeypatch.setattr(service_mod, "extract_question_from_image", fake_extract)

    citations = [
        _citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1"),
        _citation("方案A.pdf", "P45", chunk_id=12, doc_id="doc-1"),
    ]
    answer = "先检查串口 [方案A.pdf P42]，再重启网关 [方案A.pdf P45]。"
    engine = FakeEngine(_done_payload(answer, citations))
    render = FakeRender()
    svc1, api, store, _ = _make_service(engine=engine, render=render)

    await svc1.handle_message_event(
        _event(
            event_id="restart-1",
            open_id="ou_restart",
            msg_type="image",
            content={"image_key": "img_r1"},
            message_id="om_r1",
        )
    )
    msg_id = next(iter(store.messages.keys()))
    assert store.messages[msg_id]["diagnostics"]["feishu"]["top1_image_key"] == "img_key_1"

    # Brand new service instance = simulated worker restart, zero in-memory state.
    engine2 = FakeEngine()
    render2 = FakeRender()
    svc2 = FeishuBotService(
        _settings(),
        api,
        store,
        engine2,
        gateway=object(),
        throttle_ms=350,
        render_highlight_fn=render2,
        clock=lambda: 100.0,
    )

    cards_before = len(api.cards)
    await svc2.handle_card_action(
        IncomingCardAction(
            open_id="ou_restart",
            chat_id="chat_1",
            action_value={"action": "view_source", "msg_id": msg_id, "cite_idx": 1},
            card_message_id="card-1",
        )
    )
    assert len(api.cards) == cards_before + 1
    assert "方案A.pdf" in _card_json(api.cards[-1][1])
    assert "page_nav" in _card_json(api.cards[-1][1])

    await svc2.handle_card_action(
        IncomingCardAction(
            open_id="ou_restart",
            chat_id="chat_1",
            action_value={"action": "fb_up", "msg_id": msg_id},
            card_message_id="card-1",
        )
    )
    assert store.feedback[msg_id]["rating"] == 1
    assert store.feedback[msg_id]["source"] == "feishu"
    card_up = _card_json(api.patches[-1][1])
    assert "img_key_1" in card_up
    assert "识图提取" in card_up
    assert "型号 S7-1500" in card_up
    assert "已反馈" in card_up

    await svc2.handle_card_action(
        IncomingCardAction(
            open_id="ou_restart",
            chat_id="chat_1",
            action_value={"action": "fb_down_expand", "msg_id": msg_id},
            card_message_id="card-1",
        )
    )
    card_expand = _card_json(api.patches[-1][1])
    for code in ("not_retrieved", "hallucination", "wrong_citation", "false_reject", "incomplete"):
        assert code in card_expand
    assert "img_key_1" in card_expand

    await svc2.handle_card_action(
        IncomingCardAction(
            open_id="ou_restart",
            chat_id="chat_1",
            action_value={"action": "fb_down_submit", "msg_id": msg_id, "reason": "hallucination"},
            card_message_id="card-1",
        )
    )
    assert store.feedback[msg_id]["rating"] == -1
    assert store.feedback[msg_id]["reason_tag"] == "hallucination"
    assert store.feedback[msg_id]["source"] == "feishu"
    card_down = _card_json(api.patches[-1][1])
    assert "已记录到错例监控" in card_down
    assert "存在幻觉" in card_down
    assert "img_key_1" in card_down


async def test_p2p_chat_entered_debounce_and_existing_user_skip() -> None:
    svc, api, store, _ = _make_service()

    await svc.handle_p2p_chat_entered("ou_new", "chat_new")
    assert len(api.cards) == 1
    assert "sample_q" in _card_json(api.cards[0][1])
    await svc.handle_p2p_chat_entered("ou_new", "chat_new")
    assert len(api.cards) == 1

    await store.create_new_conversation("ou_old", "chat_old")
    await svc.handle_p2p_chat_entered("ou_old", "chat_old")
    assert len(api.cards) == 1


async def test_unsupported_message_type_reply() -> None:
    svc, api, store, engine = _make_service()
    for idx, msg_type in enumerate(("file", "audio", "video", "sticker")):
        await svc.handle_message_event(
            _event(event_id=f"unsup-{idx}", open_id="ou_unsup", msg_type=msg_type, content={"file_key": "f1"})
        )
    assert engine.calls == []
    assert len(api.texts) == 4
    assert all(text == UNSUPPORTED_MSG for _, text in api.texts)
    assert store.locks == {}


async def test_top1_highlight_render_failure_degrades() -> None:
    citations = [_citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1", snippet="降级展示的原文摘录")]
    render = FakeRender(HighlightRenderResult(mode="failed", excerpt_text="降级展示的原文摘录", error="boom"))
    engine = FakeEngine(_done_payload("正常回答 [方案A.pdf P42]", citations))
    svc, api, store, _ = _make_service(engine=engine, render=render)

    await svc.handle_message_event(_event(event_id="degrade-1", open_id="ou_deg"))
    assert api.uploads == []
    final_text = _card_json(api.patches[-1][1])
    assert "正常回答" in final_text
    assert "降级展示的原文摘录" in final_text
    msg_id = next(iter(store.messages.keys()))
    assert store.messages[msg_id]["diagnostics"]["feishu"]["top1_md_excerpt"] == "降级展示的原文摘录"

    # Upload failure also degrades gracefully without breaking the already-delivered answer.
    api2 = FakeFeishuApi()
    api2.upload_error = RuntimeError("upload failed")
    engine2 = FakeEngine(_done_payload("正常回答 [方案A.pdf P42]", citations))
    svc2, _, _, _ = _make_service(api=api2, engine=engine2, render=FakeRender())
    await svc2.handle_message_event(_event(event_id="degrade-2", open_id="ou_deg2"))
    final_text2 = _card_json(api2.patches[-1][1])
    assert "正常回答" in final_text2
    assert "降级展示的原文摘录" in final_text2


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}
        self.exps: dict[str, int] = {}
        self.renews: list[str] = []

    async def set(self, key: str, value: Any, nx: bool = False, ex: int | None = None):
        if nx and key in self.data:
            return None
        self.data[key] = value
        if ex is not None:
            self.exps[key] = ex
        return True

    async def get(self, key: str):
        return self.data.get(key)

    async def eval(self, script: str, numkeys: int, key: str, token: str):
        if "expire" in script:
            if self.data.get(key) == token:
                self.renews.append(key)
                self.exps[key] = 90
                return 1
            return 0
        if self.data.get(key) == token:
            del self.data[key]
            return 1
        return 0

    async def aclose(self) -> None:
        pass


async def test_feishu_store_redis_coordination() -> None:
    redis = FakeRedis()
    store = FeishuStore(_settings(), redis)

    assert await store.is_duplicate_event("evt-1") is False
    assert await store.is_duplicate_event("evt-1") is True
    assert redis.exps["feishu:evt:evt-1"] == 600

    assert await store.is_duplicate_card_event("card-evt-1") is False
    assert await store.is_duplicate_card_event("card-evt-1") is True
    assert redis.exps["feishu:evt:card:card-evt-1"] == 600

    token = await store.acquire_user_lock("ou_lock")
    assert token
    assert await store.acquire_user_lock("ou_lock") is None
    assert redis.exps["feishu:lock:ou_lock"] == 90
    assert await store.renew_user_lock("ou_lock", token) is True
    assert await store.renew_user_lock("ou_lock", "wrong-token") is False
    assert redis.renews == ["feishu:lock:ou_lock"]
    assert await store.acquire_user_lock("ou_lock") is None
    await store.release_user_lock("ou_lock", "wrong-token")
    assert await store.acquire_user_lock("ou_lock") is None
    await store.release_user_lock("ou_lock", token)
    token2 = await store.acquire_user_lock("ou_lock")
    assert token2
    await store.release_user_lock("ou_lock", token2)

    assert await store.mark_welcome_seen("ou_w") is True
    assert await store.mark_welcome_seen("ou_w") is False
    assert redis.exps["feishu:welcome:ou_w"] == 86400

    await store.set_cached_image_key("doc-1", 5, "abc", "img_key_x")
    assert await store.get_cached_image_key("doc-1", 5, "abc") == "img_key_x"
    assert redis.exps["feishu:img:doc-1:5:abc"] == 86400


class _RecordingCursor:
    def __init__(self, executes: list[tuple[str, Any]], fetchone_value: Any) -> None:
        self._executes = executes
        self._fetchone_value = fetchone_value

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self._executes.append((sql, params))

    def fetchone(self):
        return self._fetchone_value

    def fetchall(self):
        return []


class _RecordingConn:
    def __init__(self, executes: list[tuple[str, Any]], fetchone_value: Any) -> None:
        self._executes = executes
        self._fetchone_value = fetchone_value

    def __enter__(self):
        return self

    def __exit__(self, *args: Any):
        return False

    def commit(self) -> None:
        pass

    def cursor(self):
        return _RecordingCursor(self._executes, self._fetchone_value)


async def test_feishu_store_persist_meta_and_feedback_source(monkeypatch) -> None:
    executes: list[tuple[str, Any]] = []

    @contextmanager
    def fake_db_connection(*args: Any, **kwargs: Any):
        yield _RecordingConn(executes, ("msg-uuid-1",))

    monkeypatch.setattr(feishu_repo, "db_connection", fake_db_connection)
    store = FeishuStore(_settings(), FakeRedis())
    done_payload = _done_payload("回答", [_citation("方案A.pdf", "P42", chunk_id=11)])
    msg_id = await store.persist_qa_turn(
        conversation_id="conv-1",
        question="问题",
        done_payload=done_payload,
        feishu_meta={"vlm_query": "识图摘要", "top1_image_key": None, "source_buttons": []},
    )
    assert msg_id == "msg-uuid-1"
    assistant_insert = next(
        (sql, params)
        for sql, params in executes
        if "INSERT INTO messages" in sql and "diagnostics_json" in sql
    )
    diag_json = assistant_insert[1][-1]
    diag = json.loads(diag_json)
    assert diag["feishu"]["vlm_query"] == "识图摘要"
    assert diag["citation_mode"] == "direct"

    executes.clear()
    fid = await store.save_feedback(
        message_id="msg-uuid-1",
        conversation_id="conv-1",
        rating=-1,
        reason_tag="not_retrieved",
        question="问题",
        answer_snapshot="回答",
        citations=[],
        diagnostics={},
    )
    assert fid == "msg-uuid-1"
    fb_sql, fb_params = executes[0]
    assert "message_feedback" in fb_sql
    assert "source" in fb_sql and "'feishu'" in fb_sql
    assert "msg-uuid-1" in fb_params and "not_retrieved" in fb_params


async def test_feishu_store_session_timeout_creates_new_conversation(monkeypatch) -> None:
    state = {"active": None, "inserts": 0}
    executes: list[tuple[str, Any]] = []

    class Cursor(_RecordingCursor):
        def execute(self, sql: str, params: Any = None) -> None:
            executes.append((sql, params))
            if "INSERT INTO conversations" in sql:
                state["inserts"] += 1
                self._fetchone_value = (f"conv-new-{state['inserts']}",)
            elif "SELECT id::text, updated_at" in sql:
                self._fetchone_value = state["active"]
            else:
                self._fetchone_value = None

    class Conn(_RecordingConn):
        def cursor(self):
            return Cursor(executes, None)

    @contextmanager
    def fake_db_connection(*args: Any, **kwargs: Any):
        yield Conn(executes, None)

    monkeypatch.setattr(feishu_repo, "db_connection", fake_db_connection)
    store = FeishuStore(_settings(feishu_session_timeout_min=30), FakeRedis())

    state["active"] = ("conv-old", datetime.now(timezone.utc) - timedelta(minutes=31))
    cid, created = await store.get_or_create_conversation("ou_1", "chat_1", 30)
    assert created is True
    assert cid == "conv-new-1"
    assert state["inserts"] == 1

    state["active"] = ("conv-old", datetime.now(timezone.utc) - timedelta(minutes=5))
    cid2, created2 = await store.get_or_create_conversation("ou_1", "chat_1", 30)
    assert created2 is False
    assert cid2 == "conv-old"
    assert state["inserts"] == 1


def test_worker_disabled_exits_zero_without_traceback() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["FEISHU_ENABLED"] = "false"
    res = subprocess.run(
        [sys.executable, "-m", "app.workers.feishu_worker"],
        cwd=str(backend_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0
    assert "skipping feishu_worker startup" in res.stdout
    assert "Traceback" not in res.stderr


async def test_worker_callback_wrappers_return_immediately() -> None:
    from lark_oapi.event.callback.model.p2_card_action_trigger import P2CardActionTriggerResponse

    submitted: list[Any] = []
    card_cb = make_card_action_callback(lambda factory: submitted.append(factory))

    class FakeSvc:
        def __init__(self) -> None:
            self.actions: list[IncomingCardAction] = []

        async def handle_card_action(self, action: IncomingCardAction) -> None:
            self.actions.append(action)

    payload = {
        "header": {"event_id": "evt-card"},
        "event": {
            "operator": {"open_id": "ou_cb"},
            "action": {"value": {"action": "new_conv"}},
            "context": {"open_chat_id": "chat_cb", "open_message_id": "card_cb"},
        },
    }
    resp = card_cb(payload)
    assert isinstance(resp, P2CardActionTriggerResponse)
    assert len(submitted) == 1
    fake_svc = FakeSvc()
    await submitted[0](fake_svc)
    assert len(fake_svc.actions) == 1
    act = fake_svc.actions[0]
    assert act.open_id == "ou_cb"
    assert act.chat_id == "chat_cb"
    assert act.card_message_id == "card_cb"
    assert act.action_value == {"action": "new_conv"}

    msg_submitted: list[Any] = []
    msg_cb = make_message_callback(lambda factory: msg_submitted.append(factory))
    msg_payload = {
        "header": {"event_id": "evt-msg"},
        "event": {
            "sender": {"sender_id": {"open_id": "ou_m"}},
            "message": {
                "message_id": "om_m",
                "chat_id": "chat_m",
                "chat_type": "p2p",
                "message_type": "text",
                "content": json.dumps({"text": "你好"}, ensure_ascii=False),
            },
        },
    }
    assert msg_cb(msg_payload) is None
    assert len(msg_submitted) == 1
    captured: list[Any] = []

    class FakeMsgSvc:
        async def handle_message_event(self, ev: IncomingFeishuMessage) -> None:
            captured.append(ev)

    await msg_submitted[0](FakeMsgSvc())
    assert captured[0].event_id == "evt-msg"
    assert captured[0].open_id == "ou_m"
    assert captured[0].chat_id == "chat_m"
    assert captured[0].chat_type == "p2p"

    entered_submitted: list[Any] = []
    entered_cb = make_chat_entered_callback(lambda factory: entered_submitted.append(factory))
    entered_cb({"event": {"chat_id": "chat_e", "operator_id": {"open_id": "ou_e"}}})
    assert len(entered_submitted) == 1


def test_probe_lark_connection_maps_states() -> None:
    assert probe_lark_connection(None)[0] == "error"
    assert probe_lark_connection(object())[0] == "reconnecting"

    class Conn:
        def __init__(self, **kwargs: Any) -> None:
            self.closed = kwargs.get("closed")
            self.state = kwargs.get("state")
            self.close_code = kwargs.get("close_code")

    class Ws:
        def __init__(self, conn: Any) -> None:
            self._conn = conn

    assert probe_lark_connection(Ws(Conn(closed=False)))[0] == "connected"
    assert probe_lark_connection(Ws(Conn(closed=True)))[0] == "reconnecting"
    assert probe_lark_connection(Ws(Conn(state="CONNECTING")))[0] == "reconnecting"
    assert probe_lark_connection(Ws(Conn(state="OPEN")))[0] == "connected"
    assert probe_lark_connection(Ws(Conn(state="CLOSED")))[0] == "reconnecting"


async def test_yellow_fallback_consistent_between_service_and_card() -> None:
    citations = [_citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1")]
    diag = _diagnostics(citation_mode="", grounding={})
    done = _done_payload(
        "资料仅提及相似型号，以下为近似参考 [方案A.pdf P42]。",
        citations,
        rejected=True,
        reject_stage="llm_self_check",
        diagnostics=diag,
    )
    render = FakeRender()
    engine = FakeEngine(done)
    svc, api, store, _ = _make_service(engine=engine, render=render)

    await svc.handle_message_event(_event(event_id="yellow-fb-1", open_id="ou_yf"))

    assert render.calls == []
    assert api.uploads == []
    final_card = api.patches[-1][1]
    assert final_card["header"]["template"] == "yellow"
    view_actions = [a for a in _action_values(final_card) if a.get("action") == "view_source"]
    assert len(view_actions) == 1 and view_actions[0]["cite_idx"] == 0
    msg_id = next(iter(store.messages.keys()))
    assert store.messages[msg_id]["diagnostics"]["citation_mode"] == "approximate_reference"


async def test_feedback_patch_failure_degrades_to_text_without_db_uuid() -> None:
    svc, api, store, _ = _make_service()
    await svc.handle_message_event(_event(event_id="fb-fail-1", open_id="ou_fail"))
    msg_id = next(iter(store.messages.keys()))
    patched_ids: list[str] = []

    async def failing_patch(message_id: str, card: dict[str, Any]) -> bool:
        patched_ids.append(message_id)
        return False

    api.patch_card = failing_patch  # type: ignore[method-assign]
    api.texts.clear()

    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_fail",
            chat_id="chat_1",
            action_value={"action": "fb_up", "msg_id": msg_id},
            card_message_id="card-real-1",
        )
    )
    assert store.feedback[msg_id]["rating"] == 1
    assert patched_ids == ["card-real-1"]
    assert api.texts and "准确" in api.texts[-1][1]

    # Empty card_message_id must never fall back to the DB UUID as Feishu message_id.
    patched_ids.clear()
    api.texts.clear()
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_fail",
            chat_id="",
            action_value={"action": "fb_down_submit", "msg_id": msg_id, "reason": "hallucination"},
            card_message_id="",
        )
    )
    assert store.feedback[msg_id]["rating"] == -1
    assert store.feedback[msg_id]["reason_tag"] == "hallucination"
    assert patched_ids == []
    assert api.texts
    assert api.texts[-1][0] == "chat_1"
    assert "已记录到错例监控" in api.texts[-1][1]
    assert "存在幻觉" in api.texts[-1][1]

    # Patch failure on "有问题" expand also degrades to text.
    patched_ids.clear()
    api.texts.clear()
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_fail",
            chat_id="chat_1",
            action_value={"action": "fb_down_expand", "msg_id": msg_id},
            card_message_id="card-expired",
        )
    )
    assert patched_ids == ["card-expired"]
    assert api.texts and "错例原因" in api.texts[-1][1]


async def test_card_action_dedup_by_event_id_skips_duplicates() -> None:
    svc, api, store, _ = _make_service()
    action = IncomingCardAction(
        open_id="ou_card_dedup",
        chat_id="chat_1",
        action_value={"action": "new_conv"},
        card_message_id="card-1",
        event_id="card-evt-dedup-1",
    )
    await svc.handle_card_action(action)
    await svc.handle_card_action(action)
    assert len(store.conversations) == 1
    assert len([t for _, t in api.texts if "已开启新对话" in t]) == 1
    assert store.seen_card_events == {"card-evt-dedup-1"}

    # Empty event_id is never deduplicated.
    action_no_id = IncomingCardAction(
        open_id="ou_card_dedup",
        chat_id="chat_1",
        action_value={"action": "new_conv"},
        card_message_id="card-1",
        event_id="",
    )
    await svc.handle_card_action(action_no_id)
    await svc.handle_card_action(action_no_id)
    assert len(store.conversations) == 3
    assert len([t for _, t in api.texts if "已开启新对话" in t]) == 3


async def test_feishu_store_get_history_sql_tiebreaker(monkeypatch) -> None:
    executes: list[tuple[str, Any]] = []
    rows = [("assistant", "回答"), ("user", "问题")]

    class Cursor(_RecordingCursor):
        def fetchall(self):
            return rows

    class Conn(_RecordingConn):
        def cursor(self):
            return Cursor(executes, None)

    @contextmanager
    def fake_db_connection(*args: Any, **kwargs: Any):
        yield Conn(executes, None)

    monkeypatch.setattr(feishu_repo, "db_connection", fake_db_connection)
    store = FeishuStore(_settings(), FakeRedis())
    history = await store.get_history("conv-1")
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history == [
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": "回答"},
    ]
    sql, params = executes[0]
    assert "ORDER BY created_at DESC, CASE WHEN role = 'assistant' THEN 0 ELSE 1 END ASC" in sql
    assert params == ("conv-1", 6)


def test_signal_handlers_stop_worker_and_raise_keyboard_interrupt(monkeypatch) -> None:
    import signal
    import app.workers.feishu_worker as worker_mod

    handlers: dict[Any, Any] = {}
    monkeypatch.setattr(
        worker_mod.signal,
        "signal",
        lambda sig, handler: handlers.__setitem__(sig, handler),
    )
    stopped: list[bool] = []
    worker_mod._install_signal_handlers(lambda: stopped.append(True))
    for sig in (signal.SIGINT, signal.SIGTERM):
        assert sig in handlers
        stopped.clear()
        with pytest.raises(KeyboardInterrupt):
            handlers[sig](sig, None)
        assert stopped == [True]


async def test_write_fatal_error_status_writes_error_heartbeat() -> None:
    import app.workers.feishu_worker as worker_mod

    class FakeRedis:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, int | None]] = []

        async def set(self, key: str, value: str, ex: int | None = None):
            self.calls.append((key, value, ex))
            return True

    redis = FakeRedis()
    await worker_mod._write_fatal_error_status(redis, {"fatal_error": "RuntimeError"})
    assert len(redis.calls) == 1
    key, value, ex = redis.calls[0]
    assert key == "feishu:worker:status"
    payload = json.loads(value)
    assert payload["status"] == "error"
    assert payload["detail"] == "RuntimeError"
    assert ex == 35


def _main_with_fake_ws(monkeypatch, start_exc: BaseException) -> tuple[int, dict[str, Any]]:
    import lark_oapi as lark_mod
    import app.workers.feishu_worker as worker_mod

    settings = _settings()
    monkeypatch.setattr(worker_mod, "get_settings", lambda: settings)
    captured: dict[str, Any] = {}

    def fake_worker_thread(_settings: Any, state: dict[str, Any]) -> None:
        captured["state"] = state
        state["ready"].set()

    monkeypatch.setattr(worker_mod, "_worker_thread", fake_worker_thread)
    monkeypatch.setattr(worker_mod, "_install_signal_handlers", lambda stop_cb: None)

    class FakeBuilder:
        def register_p2_im_message_receive_v1(self, cb):
            return self

        def register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(self, cb):
            return self

        def register_p2_card_action_trigger(self, cb):
            return self

        def build(self):
            return object()

    class FakeDispatcher:
        @staticmethod
        def builder(a, b):
            return FakeBuilder()

    class FakeWsClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            raise start_exc

    monkeypatch.setattr(lark_mod, "EventDispatcherHandler", FakeDispatcher)
    monkeypatch.setattr(lark_mod.ws, "Client", FakeWsClient)
    code = worker_mod.main()
    return code, captured.get("state", {})


def test_worker_fatal_ws_error_returns_nonzero_exit_code(monkeypatch) -> None:
    code, state = _main_with_fake_ws(monkeypatch, RuntimeError("ws fatal"))
    assert code == 1
    assert state.get("fatal_error") == "RuntimeError"


def test_worker_keyboard_interrupt_returns_zero(monkeypatch) -> None:
    code, state = _main_with_fake_ws(monkeypatch, KeyboardInterrupt())
    assert code == 0
    assert not state.get("fatal_error")


async def test_callback_ownership_validation_blocks_forwarded_and_group_clicks() -> None:
    citations = [
        _citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1"),
        _citation("方案A.pdf", "P45", chunk_id=12, doc_id="doc-1"),
    ]
    engine = FakeEngine(_done_payload("排查 [方案A.pdf P42] 详见 [方案A.pdf P45]", citations))
    svc, api, store, _ = _make_service(engine=engine)
    await svc.handle_message_event(
        _event(event_id="own-1", open_id="ou_owner", chat_id="chat_owner")
    )
    msg_id = next(iter(store.messages))
    view_value = {"action": "view_source", "msg_id": msg_id, "cite_idx": 1}
    api.images.clear()
    api.texts.clear()
    api.cards.clear()

    # Another user forwarding the card to their own chat gets nothing.
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_other",
            chat_id="chat_owner",
            action_value=view_value,
            card_message_id="card-1",
        )
    )
    assert api.images == []
    assert api.texts == []
    assert api.cards == []

    # Same user clicking in a group chat (different chat_id) is ignored.
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_owner",
            chat_id="group_chat_1",
            action_value=view_value,
            card_message_id="card-1",
        )
    )
    assert api.images == []
    assert api.texts == []
    assert api.cards == []

    # Empty open_id is rejected for callbacks carrying msg_id.
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="",
            chat_id="chat_owner",
            action_value=view_value,
            card_message_id="card-1",
        )
    )
    assert api.images == []
    assert api.texts == []
    assert api.cards == []

    # Cross-user and group feedback attempts do not write anything.
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_other",
            chat_id="chat_owner",
            action_value={"action": "fb_up", "msg_id": msg_id},
            card_message_id="card-1",
        )
    )
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_owner",
            chat_id="group_chat_1",
            action_value={"action": "fb_down_submit", "msg_id": msg_id, "reason": "hallucination"},
            card_message_id="card-1",
        )
    )
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="",
            chat_id="chat_owner",
            action_value={"action": "fb_up", "msg_id": msg_id},
            card_message_id="card-1",
        )
    )
    assert store.feedback == {}

    # Owner clicking in the original private chat still works.
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_owner",
            chat_id="chat_owner",
            action_value=view_value,
            card_message_id="card-1",
        )
    )
    assert len(api.cards) == 1
    assert "page_nav" in _card_json(api.cards[-1][1])
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_owner",
            chat_id="chat_owner",
            action_value={"action": "fb_up", "msg_id": msg_id},
            card_message_id="card-1",
        )
    )
    assert store.feedback[msg_id]["rating"] == 1


async def test_lock_renewal_keeps_lock_alive_and_stops_after_question() -> None:
    blocking = BlockingEngine(_done_payload("回答", [_citation("方案A.pdf", "P42", chunk_id=11)]))
    svc, api, store, _ = _make_service(engine=blocking)
    svc.lock_renew_interval_sec = 0.01
    task = asyncio.create_task(
        svc.handle_message_event(_event(event_id="renew-1", open_id="ou_renew"))
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=2)
    for _ in range(100):
        if store.renewals:
            break
        await asyncio.sleep(0.01)
    assert store.renewals
    assert store.renewals[0][0] == "ou_renew"
    assert "ou_renew" in store.locks

    blocking.release.set()
    await asyncio.wait_for(task, timeout=2)
    count = len(store.renewals)
    await asyncio.sleep(0.05)
    assert len(store.renewals) == count
    assert "ou_renew" not in store.locks


async def test_answer_stream_timeout_notifies_user_and_releases_lock() -> None:
    class SlowEngine:
        async def answer_stream(self, question, history=None, **kwargs):
            yield {"event": "status", "data": {"stage": "rewriting"}}
            await asyncio.sleep(5)
            yield {"event": "done", "data": _done_payload("迟到回答", [])}

    svc, api, store, _ = _make_service(engine=SlowEngine())
    svc.answer_timeout_sec = 0.05
    svc.lock_renew_interval_sec = 0.01

    await svc.handle_message_event(_event(event_id="timeout-1", open_id="ou_timeout"))
    assert api.patches
    assert "超时" in _card_json(api.patches[-1][1])
    assert "ou_timeout" not in store.locks
    assert store.messages == {}


async def test_view_source_concurrency_guard_ignores_double_click() -> None:
    class BlockingSecondRender(FakeRender):
        def __init__(self) -> None:
            super().__init__()
            self.gate = asyncio.Event()
            self.started = asyncio.Event()

        async def __call__(self, citation, query, answer, settings=None, **kwargs):
            self.calls.append({"citation": citation, "query": query, "answer": answer})
            if len(self.calls) == 1:
                return self.result
            self.started.set()
            await self.gate.wait()
            return self.result

    citations = [
        _citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1"),
        _citation("方案A.pdf", "P45", chunk_id=12, doc_id="doc-1"),
    ]
    engine = FakeEngine(_done_payload("排查 [方案A.pdf P42] 详见 [方案A.pdf P45]", citations))
    render = BlockingSecondRender()
    svc, api, store, _ = _make_service(engine=engine, render=render)
    await svc.handle_message_event(_event(event_id="view-lock-1", open_id="ou_view"))
    msg_id = next(iter(store.messages))
    action = IncomingCardAction(
        open_id="ou_view",
        chat_id="chat_1",
        action_value={"action": "view_source", "msg_id": msg_id, "cite_idx": 1},
        card_message_id="card-1",
    )

    cards_before = len(api.cards)
    first = asyncio.create_task(svc.handle_card_action(action))
    await asyncio.wait_for(render.started.wait(), timeout=2)
    await svc.handle_card_action(action)  # duplicate click while rendering is ignored
    assert len(render.calls) == 2
    assert len(api.cards) == cards_before

    render.gate.set()
    await asyncio.wait_for(first, timeout=2)
    assert len(api.cards) == cards_before + 1
    assert svc._active_view_sources == set()


def test_worker_missing_credentials_returns_nonzero_exit_code(monkeypatch) -> None:
    import app.workers.feishu_worker as worker_mod

    settings = _settings(feishu_app_id="", feishu_app_secret="")
    monkeypatch.setattr(worker_mod, "get_settings", lambda: settings)

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(worker_mod, "_write_missing_cred_error", noop)
    assert worker_mod.main() == 1


def test_worker_ready_timeout_returns_nonzero_and_logs(monkeypatch, caplog) -> None:
    import time as time_mod
    import app.workers.feishu_worker as worker_mod

    settings = _settings()
    monkeypatch.setattr(worker_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(worker_mod, "READY_WAIT_TIMEOUT_SEC", 0.01)

    def slow_unready_worker(_settings, state) -> None:
        time_mod.sleep(0.05)

    monkeypatch.setattr(worker_mod, "_worker_thread", slow_unready_worker)
    with caplog.at_level("ERROR"):
        assert worker_mod.main() == 1
    assert "timed out" in caplog.text


async def test_drain_inflight_waits_then_cancels_on_timeout(caplog) -> None:
    import concurrent.futures
    import threading
    import app.workers.feishu_worker as worker_mod

    loop = asyncio.get_running_loop()
    fut = concurrent.futures.Future()
    state = {"inflight": {fut}, "inflight_lock": threading.Lock()}
    loop.call_later(0.05, fut.set_result, None)
    t0 = loop.time()
    await worker_mod._drain_inflight(state, timeout_sec=1.0)
    assert loop.time() - t0 >= 0.04

    pending = concurrent.futures.Future()
    state2 = {"inflight": {pending}, "inflight_lock": threading.Lock()}
    with caplog.at_level("WARNING"):
        await worker_mod._drain_inflight(state2, timeout_sec=0.02)
    assert "timed out" in caplog.text
    assert pending.cancelled()


async def test_drain_inflight_allows_cancelled_coroutine_finally_cleanup() -> None:
    import threading
    import app.workers.feishu_worker as worker_mod

    cleaned = False
    started = asyncio.Event()

    async def slow_handler() -> None:
        nonlocal cleaned
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            cleaned = True

    task = asyncio.create_task(slow_handler())
    await started.wait()
    state = {"inflight": {task}, "inflight_lock": threading.Lock()}
    await worker_mod._drain_inflight(state, timeout_sec=0.02)
    assert cleaned is True
    assert task.cancelled()


def test_worker_real_startup_isolates_ws_loop_from_running_worker_loop(monkeypatch) -> None:
    """Catch the exact lark-oapi 1.9.0 loop conflict: worker_loop runs in a background thread
    while ws_client.start() calls lark_oapi.ws.client.loop.run_until_complete() on the main thread.
    """
    import warnings
    import lark_oapi as lark_mod
    import lark_oapi.ws.client as lark_ws_client_mod
    import app.workers.feishu_worker as worker_mod

    settings = _settings()
    monkeypatch.setattr(worker_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(worker_mod, "_install_signal_handlers", lambda stop_cb: None)

    handled_on_loop: list[tuple[Any, str]] = []
    handled_event = threading.Event()
    captured_state: dict[str, Any] = {}

    class DummyService:
        async def handle_message_event(self, ev: IncomingFeishuMessage) -> None:
            handled_on_loop.append((asyncio.get_running_loop(), ev.event_id))
            handled_event.set()

    async def fake_worker_main(_settings: Any, state: dict[str, Any]) -> None:
        captured_state["state"] = state
        stop_event = asyncio.Event()
        state["stop_event"] = stop_event
        # Simulate LarkApiClient importing lark_oapi inside the running worker_loop.
        import lark_oapi as _inner_lark  # noqa: F401

        state["service"] = DummyService()
        state["ready"].set()
        if state["stop_requested"].is_set():
            stop_event.set()
        await stop_event.wait()

    monkeypatch.setattr(worker_mod, "_worker_main", fake_worker_main)

    # Poison lark_oapi.ws.client.loop with a closed loop beforehand to verify main() rebinds it.
    poisoned_loop = asyncio.new_event_loop()
    poisoned_loop.close()
    monkeypatch.setattr(lark_ws_client_mod, "loop", poisoned_loop)

    registered_msg_cb: list[Any] = []
    ws_assertions: dict[str, Any] = {}

    class FakeBuilder:
        def register_p2_im_message_receive_v1(self, cb):
            registered_msg_cb.append(cb)
            return self

        def register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(self, cb):
            return self

        def register_p2_card_action_trigger(self, cb):
            return self

        def build(self):
            return object()

    class FakeDispatcher:
        @staticmethod
        def builder(a, b):
            return FakeBuilder()

    class RealLoopSemanticsWsClient:
        """Mirrors lark_oapi.ws.Client.start() calling module-level loop.run_until_complete()."""

        def __init__(self, *args, **kwargs) -> None:
            self._conn = object()
            self._auto_reconnect = True
            self.disconnected = False
            self.bg_task_cancelled = False

        async def _connect(self) -> None:
            ws_assertions["connect_loop"] = asyncio.get_running_loop()

        async def _bg_loop(self) -> None:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                self.bg_task_cancelled = True
                raise

        async def _disconnect(self) -> None:
            self.disconnected = True
            self._conn = None

        def start(self) -> None:
            ws_loop = lark_ws_client_mod.loop
            ws_assertions["ws_loop"] = ws_loop
            ws_assertions["worker_loop_running"] = captured_state["state"]["loop"].is_running()
            ws_assertions["loops_distinct"] = ws_loop is not captured_state["state"]["loop"]
            # This would raise "RuntimeError: This event loop is already running" if loops collided.
            ws_loop.run_until_complete(self._connect())
            bg_task = ws_loop.create_task(self._bg_loop())
            ws_loop.run_until_complete(asyncio.sleep(0))  # enter _bg_loop before shutdown interrupt
            ws_assertions["bg_task"] = bg_task
            # Trigger a callback on the main thread and verify it crosses into worker_loop.
            registered_msg_cb[0](
                {
                    "header": {"event_id": "evt-cross-loop"},
                    "event": {
                        "sender": {"sender_id": {"open_id": "ou_1"}},
                        "message": {
                            "message_id": "om_1",
                            "chat_id": "chat_1",
                            "chat_type": "p2p",
                            "message_type": "text",
                            "content": json.dumps({"text": "hello"}),
                        },
                    },
                }
            )
            assert handled_event.wait(timeout=3.0)
            ws_assertions["client"] = self
            raise KeyboardInterrupt

    monkeypatch.setattr(lark_mod, "EventDispatcherHandler", FakeDispatcher)
    monkeypatch.setattr(lark_mod.ws, "Client", RealLoopSemanticsWsClient)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        code = worker_mod.main()

    assert code == 0
    assert ws_assertions["worker_loop_running"] is True
    assert ws_assertions["loops_distinct"] is True
    assert ws_assertions["connect_loop"] is ws_assertions["ws_loop"]
    assert ws_assertions["ws_loop"].is_closed() is True
    assert ws_assertions["client"].bg_task_cancelled is True
    assert ws_assertions["client"].disconnected is True
    assert len(handled_on_loop) == 1
    assert handled_on_loop[0] == (captured_state["state"]["loop"], "evt-cross-loop")
    unawaited = [w for w in caught if "was never awaited" in str(w.message)]
    assert unawaited == []


async def test_image_question_db_error_patches_placeholder_and_empty_ids_ignored(monkeypatch) -> None:
    svc, api, store, _ = _make_service()

    # Empty open_id or chat_id is safely dropped.
    await svc.handle_message_event(_event(event_id="empty-1", open_id="", chat_id="chat_1"))
    await svc.handle_message_event(_event(event_id="empty-2", open_id="ou_1", chat_id=""))
    assert api.cards == []
    assert api.texts == []

    # Image question whose DB conversation load fails must patch the placeholder card, not leave it stuck.
    async def ok_vlm(gateway, image_bytes, user_text="", **kwargs):
        return VlmQueryResult(ok=True, extracted_summary="型号 X1", search_question="X1 报警")

    async def broken_db(*args, **kwargs):
        raise RuntimeError("db temporarily down")

    monkeypatch.setattr(service_mod, "extract_question_from_image", ok_vlm)
    monkeypatch.setattr(store, "get_or_create_conversation", broken_db)

    await svc.handle_message_event(
        _event(
            event_id="img-db-err-1",
            open_id="ou_db_err",
            msg_type="image",
            content=json.dumps({"image_key": "img_k1"}),
        )
    )
    assert len(api.cards) == 1
    assert api.patches
    assert "读取对话记录失败" in _card_json(api.patches[-1][1])
    assert "ou_db_err" not in store.locks


async def test_slow_patch_card_does_not_stall_streaming() -> None:
    import time

    citations = [_citation("方案A.pdf", "P12", chunk_id=21, doc_id="doc-2")]
    answer = "完整最终回答 [方案A.pdf P12]"
    done = _done_payload(answer, citations)

    class FastTokenEngine:
        async def answer_stream(self, question: str, history=None, **kwargs):
            yield {"event": "meta", "data": {"rewritten_query": question, "citations": citations, "diagnostics": {}}}
            for i in range(25):
                await asyncio.sleep(0.005)
                yield {"event": "delta", "data": {"text": f"字{i}"}}
            yield {"event": "done", "data": done}

    class SlowPatchApi(FakeFeishuApi):
        def __init__(self) -> None:
            super().__init__()
            self.stream_patch_count = 0

        async def patch_card(self, message_id: str, card: dict[str, Any]) -> bool:
            if "字0" in _card_json(card):
                self.stream_patch_count += 1
                await asyncio.sleep(0.08)
            return await super().patch_card(message_id, card)

    api = SlowPatchApi()
    store = FakeStore()
    svc = FeishuBotService(
        _settings(),
        api,
        store,
        FastTokenEngine(),
        gateway=object(),
        throttle_ms=30,
        render_highlight_fn=FakeRender(),
        clock=time.monotonic,
    )

    t0 = time.monotonic()
    await svc.handle_message_event(_event(event_id="slow-patch-1", open_id="ou_slow"))
    elapsed = time.monotonic() - t0

    # If patch_card blocked every token, 25 * 0.08s = 2.0s; non-blocking single-flight finishes much faster.
    assert 1 <= api.stream_patch_count <= 4
    assert elapsed < 0.8
    assert "完整最终回答" in _card_json(api.patches[-1][1])


async def test_source_page_card_nav_prev_next_origin_cache_and_ownership() -> None:
    citations = [
        _citation("方案A.pdf", "P42", chunk_id=11, doc_id="doc-1"),
        _citation("方案A.pdf", "P45", chunk_id=12, doc_id="doc-1"),
    ]
    engine = FakeEngine(_done_payload("排查步骤 [方案A.pdf P42]，参考 [方案A.pdf P45]", citations))
    page_render = FakePageRender(total_pages=100)
    render = FakeRender(
        HighlightRenderResult(
            mode="image",
            image_bytes=b"\x89PNG-highlight",
            image_ext="png",
            matched_page=42,
            total_pages=100,
        )
    )
    svc, api, store, _ = _make_service(engine=engine, render=render, page_render=page_render)
    await svc.handle_message_event(_event(event_id="nav-1", open_id="ou_nav", chat_id="chat_nav"))
    msg_id = next(iter(store.messages))

    # Main card embeds Top-1 image and exposes "翻看前后页" button targeting cite_idx=0.
    main_card_json = _card_json(api.patches[-1][1])
    assert "翻看前后页" in main_card_json

    # Open standalone page browser for Top-1 (cite_idx=0).
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_nav",
            chat_id="chat_nav",
            action_value={"action": "view_source", "msg_id": msg_id, "cite_idx": 0},
            card_message_id="card-1",
        )
    )
    browser_card_mid = api.cards[-1][2]
    assert "第 42 / 100 页" in _card_json(api.cards[-1][1])
    assert "标黄定位页" in _card_json(api.cards[-1][1])

    # Flip to next page (P43): renders plain page and patches standalone card in place.
    uploads_before = len(api.uploads)
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_nav",
            chat_id="chat_nav",
            action_value={
                "action": "page_nav",
                "msg_id": msg_id,
                "cite_idx": 0,
                "page": 43,
                "origin_page": 42,
            },
            card_message_id=browser_card_mid,
        )
    )
    assert page_render.calls == [("doc-1", 43)]
    assert len(api.uploads) == uploads_before + 1
    assert api.patches[-1][0] == browser_card_mid
    assert "第 43 / 100 页" in _card_json(api.patches[-1][1])
    assert "标黄页在第 42 页" in _card_json(api.patches[-1][1])

    # Return to origin page (P42): reuses cached highlighted image without re-rendering/re-uploading.
    render_before = len(render.calls)
    uploads_after_43 = len(api.uploads)
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_nav",
            chat_id="chat_nav",
            action_value={
                "action": "page_nav",
                "msg_id": msg_id,
                "cite_idx": 0,
                "page": 42,
                "origin_page": 42,
            },
            card_message_id=browser_card_mid,
        )
    )
    assert len(render.calls) == render_before
    assert len(api.uploads) == uploads_after_43
    assert "第 42 / 100 页" in _card_json(api.patches[-1][1])
    assert "标黄定位页" in _card_json(api.patches[-1][1])

    # Revisit P43: hits page_image_cache, zero extra render/upload.
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_nav",
            chat_id="chat_nav",
            action_value={
                "action": "page_nav",
                "msg_id": msg_id,
                "cite_idx": 0,
                "page": 43,
                "origin_page": 42,
            },
            card_message_id=browser_card_mid,
        )
    )
    assert page_render.calls == [("doc-1", 43)]
    assert len(api.uploads) == uploads_after_43

    # Ownership check: another user cannot flip pages on this card.
    patches_before = len(api.patches)
    await svc.handle_card_action(
        IncomingCardAction(
            open_id="ou_intruder",
            chat_id="chat_nav",
            action_value={
                "action": "page_nav",
                "msg_id": msg_id,
                "cite_idx": 0,
                "page": 44,
                "origin_page": 42,
            },
            card_message_id=browser_card_mid,
        )
    )
    assert len(api.patches) == patches_before
