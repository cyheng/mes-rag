"""Handle Feishu P2P messages, streaming answer cards, and card button callbacks."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.config import AppSettings
from app.feishu.cards import (
    FEEDBACK_REASON_MAP,
    SAMPLE_QUESTIONS,
    VALID_FEEDBACK_REASONS,
    build_error_card,
    build_final_answer_card,
    build_source_page_card,
    build_status_card,
    build_streaming_card,
    build_welcome_card,
    resolve_card_mode,
)
from app.feishu.client import FeishuApiClient
from app.feishu.highlight_image import (
    HighlightRenderResult,
    _page_from_locator,
    excerpt_for_citation,
    get_document_page_count,
    render_citation_highlight_image,
    render_document_page_image,
)
from app.feishu.parser import (
    ParsedFeishuMessage,
    parse_feishu_message,
    select_feishu_citations,
)
from app.feishu.store import FeishuStore, query_hash
from app.feishu.vlm_query import extract_question_from_image
from app.gateway.model_gateway import ModelGateway
from app.rag.engine import RAGEngine

logger = logging.getLogger(__name__)

UNSUPPORTED_MSG = "目前仅支持文字提问或发送报错/铭牌图片提问，上传资料请前往知识库 Web 端。"
VLM_UNREADABLE_MSG = "未能从图片中识别出明确的设备型号或报错信息（可能存在模糊或屏幕反光），请换角度避开反光重拍，或补充文字提问"

STAGE_TEXT = {
    "rewriting": "正在理解问题...",
    "retrieving": "正在检索资料并重排...",
    "verifying": "正在核对原文依据并生成回答...",
}

LOCK_RENEW_INTERVAL_SEC = 30.0
ANSWER_STREAM_TIMEOUT_SEC = 180.0


@dataclass
class IncomingFeishuMessage:
    event_id: str = ""
    message_id: str = ""
    chat_id: str = ""
    open_id: str = ""
    chat_type: str = "p2p"
    msg_type: str = "text"
    content: str = "{}"


@dataclass
class IncomingCardAction:
    open_id: str = ""
    chat_id: str = ""
    action_value: dict[str, Any] = field(default_factory=dict)
    card_message_id: str = ""
    event_id: str = ""


class FeishuBotService:
    def __init__(
        self,
        settings: AppSettings,
        api_client: FeishuApiClient,
        store: FeishuStore,
        engine: RAGEngine,
        gateway: ModelGateway,
        *,
        throttle_ms: int = 350,
        render_highlight_fn: Callable[..., Awaitable[HighlightRenderResult]] = render_citation_highlight_image,
        render_page_fn: Callable[..., Awaitable[HighlightRenderResult]] = render_document_page_image,
        get_page_count_fn: Callable[..., Awaitable[int]] = get_document_page_count,
        clock: Callable[[], float] | None = None,
        lock_renew_interval_sec: float | None = None,
        answer_timeout_sec: float | None = None,
    ) -> None:
        self.settings = settings
        self.api = api_client
        self.store = store
        self.engine = engine
        self.gateway = gateway
        self.throttle_ms = throttle_ms
        self.render_highlight_fn = render_highlight_fn
        self.render_page_fn = render_page_fn
        self.get_page_count_fn = get_page_count_fn
        self._clock = clock or time.monotonic
        self.lock_renew_interval_sec = (
            LOCK_RENEW_INTERVAL_SEC if lock_renew_interval_sec is None else lock_renew_interval_sec
        )
        self.answer_timeout_sec = (
            ANSWER_STREAM_TIMEOUT_SEC if answer_timeout_sec is None else answer_timeout_sec
        )
        self._active_view_sources: set[str] = set()
        self._active_page_navs: set[str] = set()

    # ---------------- helpers ----------------
    def _is_allowed(self, open_id: str) -> bool:
        allowed = self.settings.feishu_allowed_open_ids or []
        if not allowed:
            return True
        return open_id in allowed

    async def _safe_patch(self, card_message_id: str, card: dict[str, Any], *, context: str = "") -> bool:
        if not card_message_id:
            return False
        try:
            return await self.api.patch_card(card_message_id, card)
        except Exception as exc:
            logger.warning("Feishu card patch skipped (%s): %s", context, type(exc).__name__)
            return False

    async def _safe_send_text(self, chat_id: str, text: str) -> None:
        if not chat_id:
            return
        try:
            await self.api.send_text(chat_id, text)
        except Exception as exc:
            logger.warning("Feishu send_text failed: %s", type(exc).__name__)

    async def _safe_send_card(self, chat_id: str, card: dict[str, Any]) -> str | None:
        if not chat_id:
            return None
        try:
            return await self.api.send_card(chat_id, card)
        except Exception as exc:
            logger.warning("Feishu send_card failed: %s", type(exc).__name__)
            return None

    async def _lock_renew_loop(self, open_id: str, token: str) -> None:
        while True:
            await asyncio.sleep(self.lock_renew_interval_sec)
            ok = await self.store.renew_user_lock(open_id, token)
            if not ok:
                logger.warning("Feishu lock renewal stopped: token lost or redis error")
                return

    def _start_lock_renewal(self, open_id: str, token: str) -> asyncio.Task[Any]:
        return asyncio.create_task(self._lock_renew_loop(open_id, token))

    @staticmethod
    async def _stop_lock_renewal(task: asyncio.Task[Any] | None) -> None:
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    # ---------------- message events ----------------
    async def handle_message_event(self, event: IncomingFeishuMessage) -> None:
        if (event.chat_type or "").strip().lower() != "p2p":
            return
        if not event.open_id or not event.chat_id:
            return

        if not self._is_allowed(event.open_id):
            await self._safe_send_text(event.chat_id, "你目前没有使用权限，请联系管理员把账号加进白名单。")
            return

        if await self.store.is_duplicate_event(event.event_id):
            return

        lock_token = await self.store.acquire_user_lock(event.open_id)
        if lock_token is None:
            await self._safe_send_text(event.chat_id, "上一条问题还在处理中，请稍候")
            return
        renew_task = self._start_lock_renewal(event.open_id, lock_token)
        try:
            parsed = parse_feishu_message(event.msg_type, event.content)
            if parsed.kind == "unsupported":
                await self._safe_send_text(event.chat_id, UNSUPPORTED_MSG)
                return
            if parsed.kind == "command_help":
                await self._safe_send_card(event.chat_id, build_welcome_card())
                return
            if parsed.kind == "command_new":
                await self.store.create_new_conversation(event.open_id, event.chat_id)
                await self._safe_send_text(event.chat_id, "已开启新对话，请直接输入新问题。")
                return

            if parsed.kind == "image" or parsed.kind == "post_image":
                await self._handle_image_question(event, parsed)
            else:
                await self._run_question(
                    open_id=event.open_id,
                    chat_id=event.chat_id,
                    question=parsed.text,
                    vlm_summary=None,
                )
        except Exception as exc:
            logger.warning("Feishu message handling failed: %s", type(exc).__name__)
        finally:
            await self._stop_lock_renewal(renew_task)
            await self.store.release_user_lock(event.open_id, lock_token)

    async def _handle_image_question(self, event: IncomingFeishuMessage, parsed: ParsedFeishuMessage) -> None:
        placeholder_id = await self._safe_send_card(
            event.chat_id,
            build_status_card("正在识别图片内容..."),
        )
        if not placeholder_id:
            return
        if not parsed.image_keys:
            await self._safe_patch(
                placeholder_id,
                build_error_card("识图失败", VLM_UNREADABLE_MSG),
                context="image-key-missing",
            )
            return

        try:
            image_bytes = await self.api.download_message_image(event.message_id, parsed.image_keys[0])
        except (asyncio.TimeoutError, TimeoutError):
            await self._safe_patch(
                placeholder_id,
                build_error_card("识图超时", "图片下载超时了，稍后再试，或者直接打字提问。"),
                context="image-download-timeout",
            )
            return
        except ValueError:
            await self._safe_patch(
                placeholder_id,
                build_error_card("图片过大", "图片太大（超过 10 MB 或像素太高），请压缩或重新截图后再发。"),
                context="image-too-large",
            )
            return
        except Exception as exc:
            logger.warning("Feishu image download failed: %s", type(exc).__name__)
            await self._safe_patch(
                placeholder_id,
                build_error_card("图片下载失败", "图片没下载下来，稍后再试，或者直接打字提问。"),
                context="image-download-failed",
            )
            return

        try:
            result = await extract_question_from_image(
                self.gateway,
                image_bytes,
                user_text=parsed.text,
            )
        except (asyncio.TimeoutError, TimeoutError):
            await self._safe_patch(
                placeholder_id,
                build_error_card("识图超时", "识图超时了，稍后再试，或者补充文字提问。"),
                context="vlm-timeout",
            )
            return
        except Exception as exc:
            logger.warning("Feishu VLM extraction failed: %s", type(exc).__name__)
            await self._safe_patch(
                placeholder_id,
                build_error_card("识图失败", "这张图没识别出来，稍后再试，或者直接打字提问。"),
                context="vlm-error",
            )
            return
        if not result.ok:
            if result.reason == "timeout":
                msg = "识图超时了，稍后再试，或者补充文字提问。"
            elif result.reason == "image_too_large":
                msg = "图片太大（超过 10 MB 或像素太高），请压缩或重新截图后再发。"
            else:
                msg = VLM_UNREADABLE_MSG
                if result.extracted_summary:
                    msg = f"{msg}\n\n原因提示：{result.extracted_summary}"
            await self._safe_patch(
                placeholder_id,
                build_error_card("识图失败", msg),
                context="vlm-failed",
            )
            return

        vlm_summary = result.extracted_summary
        if len(parsed.image_keys) > 1:
            vlm_summary = f"本次只识别了第一张图；{vlm_summary}"
        await self._run_question(
            open_id=event.open_id,
            chat_id=event.chat_id,
            question=result.search_question,
            vlm_summary=vlm_summary,
            existing_card_message_id=placeholder_id,
        )

    async def _run_question(
        self,
        *,
        open_id: str,
        chat_id: str,
        question: str,
        vlm_summary: str | None,
        existing_card_message_id: str | None = None,
    ) -> None:
        try:
            conversation_id, _ = await self.store.get_or_create_conversation(
                open_id,
                chat_id,
                self.settings.feishu_session_timeout_min,
            )
            history = await self.store.get_history(conversation_id)
        except Exception as exc:
            logger.warning("Feishu conversation/history load failed: %s", type(exc).__name__)
            if existing_card_message_id:
                await self._safe_patch(
                    existing_card_message_id,
                    build_error_card("服务暂时不可用", "读取对话记录失败，请稍后再试。"),
                    context="db-load-error",
                )
            else:
                await self._safe_send_text(chat_id, "读取对话记录失败，请稍后再试。")
            return

        card_mid = existing_card_message_id
        if not card_mid:
            card_mid = await self._safe_send_card(
                chat_id,
                build_status_card("正在理解问题...", vlm_summary),
            )
            if not card_mid:
                return
        else:
            await self._safe_patch(
                card_mid,
                build_status_card("正在理解问题...", vlm_summary),
                context="status-initial",
            )

        answer_parts: list[str] = []
        done_data: dict[str, Any] | None = None
        citations_meta: list[dict[str, Any]] = []
        last_patch_ts = self._clock()
        throttle_sec = max(0.0, self.throttle_ms / 1000.0)
        started_at = time.perf_counter()
        stream_patch_task: asyncio.Task[None] | None = None

        async def _run_stream_patch(card_payload: dict[str, Any]) -> None:
            nonlocal last_patch_ts
            try:
                await self._safe_patch(
                    card_mid,
                    card_payload,
                    context="stream-delta",
                )
            finally:
                last_patch_ts = self._clock()

        async def _drain_stream_patch(*, cancel: bool = False) -> None:
            nonlocal stream_patch_task
            if stream_patch_task is None:
                return
            task = stream_patch_task
            stream_patch_task = None
            if cancel and not task.done():
                task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        try:
            async with asyncio.timeout(self.answer_timeout_sec):
                async for ev in self.engine.answer_stream(question=question, history=history):
                    etype = ev.get("event")
                    data = ev.get("data") or {}
                    if etype == "status":
                        stage = str(data.get("stage") or "")
                        stage_text = STAGE_TEXT.get(stage)
                        if stage_text:
                            await _drain_stream_patch()
                            await self._safe_patch(
                                card_mid,
                                build_status_card(stage_text, vlm_summary),
                                context=f"status-{stage}",
                            )
                            last_patch_ts = self._clock()
                    elif etype == "meta":
                        if isinstance(data.get("citations"), list):
                            citations_meta = data["citations"]
                    elif etype == "delta":
                        piece = str(data.get("text") or "")
                        if piece:
                            answer_parts.append(piece)
                            if stream_patch_task is None or stream_patch_task.done():
                                now = self._clock()
                                if throttle_sec <= 0 or (now - last_patch_ts) >= throttle_sec:
                                    stream_patch_task = asyncio.create_task(
                                        _run_stream_patch(
                                            build_streaming_card("".join(answer_parts), vlm_summary)
                                        )
                                    )
                                    await asyncio.sleep(0)
                    elif etype == "done":
                        done_data = data
        except TimeoutError:
            await _drain_stream_patch(cancel=True)
            logger.warning("Feishu answer_stream timed out after %.1fs", self.answer_timeout_sec)
            await self._safe_patch(
                card_mid,
                build_error_card("回答超时", "回答超时了，请把问题拆小一点再试。"),
                context="stream-timeout",
            )
            return
        except Exception as exc:
            await _drain_stream_patch(cancel=True)
            logger.warning("Feishu answer_stream failed: %s", type(exc).__name__)
            await self._safe_patch(
                card_mid,
                build_error_card("回答生成失败", "回答生成出错了，稍后再试。"),
                context="stream-error",
            )
            return

        await _drain_stream_patch()

        if done_data is None:
            await self._safe_patch(
                card_mid,
                build_error_card("回答生成失败", "回答中途断了，稍后再试。"),
                context="stream-empty",
            )
            return

        answer_text = str(done_data.get("answer") or "".join(answer_parts))
        rejected = bool(done_data.get("rejected", False))
        reject_stage = done_data.get("reject_stage")
        diag = dict(done_data.get("diagnostics") or {})
        if not diag.get("total_ms"):
            diag["total_ms"] = int((time.perf_counter() - started_at) * 1000)
        raw_citations = done_data.get("citations")
        if not isinstance(raw_citations, list):
            raw_citations = citations_meta
        raw_citations = [c for c in raw_citations if isinstance(c, dict)]
        mode = resolve_card_mode(
            rejected=rejected,
            reject_stage=reject_stage,
            diagnostics=diag,
            has_citations=bool(raw_citations),
        )
        approximate = mode == "yellow"
        if approximate and not str(diag.get("citation_mode") or ""):
            diag["citation_mode"] = "approximate_reference"

        def _raw_index(target: dict[str, Any]) -> int:
            for idx, item in enumerate(raw_citations):
                if item is target:
                    return idx
            for idx, item in enumerate(raw_citations):
                if item == target:
                    return idx
            return -1

        if approximate:
            selected = select_feishu_citations(answer_text, raw_citations, approximate=True)
        elif mode == "blue":
            selected = select_feishu_citations(answer_text, raw_citations, approximate=False, max_total=5)
        else:
            selected = []

        source_buttons: list[dict[str, Any]] = []
        top1: dict[str, Any] | None = selected[0] if (not approximate and selected) else None
        if approximate:
            for c in selected:
                idx = _raw_index(c)
                if idx >= 0:
                    source_buttons.append({"cite_idx": idx, "label": self._cite_label(c)})
        elif top1 is not None:
            for c in selected[1:]:
                idx = _raw_index(c)
                if idx >= 0:
                    source_buttons.append({"cite_idx": idx, "label": self._cite_label(c)})

        top1_label = self._cite_label(top1) if top1 else None
        top1_cite_idx: int | None = None
        if top1 is not None:
            idx = _raw_index(top1)
            top1_cite_idx = idx if idx >= 0 else None
        top1_md_excerpt: str | None = None
        if top1 and self._is_markdown_citation(top1):
            top1_md_excerpt = excerpt_for_citation(top1)

        feishu_meta: dict[str, Any] = {
            "vlm_query": vlm_summary,
            "top1_image_key": None,
            "top1_label": top1_label,
            "top1_cite_idx": top1_cite_idx,
            "top1_md_excerpt": top1_md_excerpt,
            "source_buttons": source_buttons,
        }

        # Persist the full citation list (with original order) so Web history keeps every
        # inline citation; source_buttons carry the index into this list.
        persist_payload = {
            "answer": answer_text,
            "rewritten_query": done_data.get("rewritten_query"),
            "rejected": rejected,
            "reject_stage": reject_stage,
            "citations": raw_citations if raw_citations else selected,
            "diagnostics": diag,
        }
        try:
            message_id = await self.store.persist_qa_turn(
                conversation_id=conversation_id,
                question=question,
                done_payload=persist_payload,
                feishu_meta=feishu_meta,
            )
        except Exception as exc:
            logger.warning("Feishu persist_qa_turn failed: %s", type(exc).__name__)
            message_id = None

        card = build_final_answer_card(
            message_id=message_id,
            conversation_id=conversation_id,
            answer_md=answer_text,
            rejected=rejected,
            reject_stage=reject_stage,
            diagnostics=diag,
            vlm_summary=vlm_summary,
            top1_image_key=None,
            top1_label=top1_label,
            top1_cite_idx=top1_cite_idx,
            top1_md_excerpt=top1_md_excerpt,
            source_buttons=source_buttons,
            public_web_base_url=self.settings.public_web_base_url,
            feedback_state="idle",
        )
        await self._safe_patch(card_mid, card, context="final")

        # Top-1 highlight image (blue direct answers only; .md already embedded as excerpt)
        if top1 is not None and not self._is_markdown_citation(top1):
            image_key, excerpt = await self._resolve_citation_image(
                top1,
                query=question,
                answer=answer_text,
            )
            if image_key:
                if message_id:
                    await self.store.update_feishu_meta(message_id, {"top1_image_key": image_key})
                feishu_meta["top1_image_key"] = image_key
                card2 = build_final_answer_card(
                    message_id=message_id,
                    conversation_id=conversation_id,
                    answer_md=answer_text,
                    rejected=rejected,
                    reject_stage=reject_stage,
                    diagnostics=diag,
                    vlm_summary=vlm_summary,
                    top1_image_key=image_key,
                    top1_label=top1_label,
                    top1_cite_idx=top1_cite_idx,
                    top1_md_excerpt=None,
                    source_buttons=source_buttons,
                    public_web_base_url=self.settings.public_web_base_url,
                    feedback_state="idle",
                )
                await self._safe_patch(card_mid, card2, context="final-top1-image")
            elif excerpt:
                if message_id:
                    await self.store.update_feishu_meta(message_id, {"top1_md_excerpt": excerpt})
                feishu_meta["top1_md_excerpt"] = excerpt
                card2 = build_final_answer_card(
                    message_id=message_id,
                    conversation_id=conversation_id,
                    answer_md=answer_text,
                    rejected=rejected,
                    reject_stage=reject_stage,
                    diagnostics=diag,
                    vlm_summary=vlm_summary,
                    top1_image_key=None,
                    top1_label=top1_label,
                    top1_cite_idx=top1_cite_idx,
                    top1_md_excerpt=excerpt,
                    source_buttons=source_buttons,
                    public_web_base_url=self.settings.public_web_base_url,
                    feedback_state="idle",
                )
                await self._safe_patch(card_mid, card2, context="final-top1-excerpt")

    @staticmethod
    def _cite_label(c: dict[str, Any]) -> str:
        return f"{c.get('doc_name') or '文档'} {c.get('locator_label') or ''}".strip()

    @staticmethod
    def _is_markdown_citation(c: dict[str, Any]) -> bool:
        return str(c.get("doc_name") or "").lower().endswith(".md")

    async def _get_doc_pages(self, doc_id: str) -> int:
        if not doc_id:
            return 0
        getter = getattr(self.store, "get_cached_doc_pages", None)
        if callable(getter):
            try:
                cached_pages = await getter(doc_id)
                if cached_pages and int(cached_pages) > 0:
                    return int(cached_pages)
            except Exception:
                pass
        try:
            total = int(await self.get_page_count_fn(doc_id, settings=self.settings) or 0)
        except Exception:
            total = 0
        if total > 0:
            setter = getattr(self.store, "set_cached_doc_pages", None)
            if callable(setter):
                try:
                    await setter(doc_id, total)
                except Exception:
                    pass
        return total

    async def _cache_doc_pages(self, doc_id: str, total_pages: int) -> None:
        if not doc_id or total_pages <= 0:
            return
        setter = getattr(self.store, "set_cached_doc_pages", None)
        if callable(setter):
            try:
                await setter(doc_id, total_pages)
            except Exception:
                pass

    async def _resolve_citation_image_with_meta(
        self,
        citation: dict[str, Any],
        *,
        query: str,
        answer: str,
    ) -> tuple[str | None, str, int, int]:
        doc_id = str(citation.get("doc_id") or "")
        fallback_page = _page_from_locator(str(citation.get("locator_label") or "")) or 1
        try:
            chunk_id = int(citation.get("chunk_id"))
        except (TypeError, ValueError):
            chunk_id = 0
        qhash = query_hash(query, answer)
        cached = await self.store.get_cached_image_key(doc_id, chunk_id, qhash)
        if cached:
            total_pages = await self._get_doc_pages(doc_id)
            return cached, "", fallback_page, total_pages
        try:
            render = await self.render_highlight_fn(
                citation,
                query,
                answer,
                settings=self.settings,
            )
        except Exception as exc:
            logger.warning("Feishu highlight render wrapper failed: %s", type(exc).__name__)
            return None, excerpt_for_citation(citation), fallback_page, 0
        matched_page = int(getattr(render, "matched_page", None) or fallback_page)
        total_pages = int(getattr(render, "total_pages", 0) or 0)
        if total_pages > 0:
            await self._cache_doc_pages(doc_id, total_pages)
        if render.mode == "image" and render.image_bytes:
            try:
                file_name = f"highlight_{chunk_id or 'p'}.{render.image_ext or 'png'}"
                image_key = await self.api.upload_image(render.image_bytes, file_name)
            except Exception as exc:
                logger.warning("Feishu highlight upload failed: %s", type(exc).__name__)
                return None, render.excerpt_text or excerpt_for_citation(citation), matched_page, total_pages
            await self.store.set_cached_image_key(doc_id, chunk_id, qhash, image_key)
            return image_key, "", matched_page, total_pages
        return None, render.excerpt_text or excerpt_for_citation(citation), matched_page, total_pages

    async def _resolve_citation_image(
        self,
        citation: dict[str, Any],
        *,
        query: str,
        answer: str,
    ) -> tuple[str | None, str]:
        image_key, excerpt, _, _ = await self._resolve_citation_image_with_meta(
            citation,
            query=query,
            answer=answer,
        )
        return image_key, excerpt

    async def _resolve_plain_page_image(
        self,
        doc_id: str,
        page_no: int,
    ) -> tuple[str | None, int, int]:
        target_page = max(1, int(page_no))
        total_pages = await self._get_doc_pages(doc_id)
        if total_pages > 0:
            target_page = min(target_page, total_pages)
        getter = getattr(self.store, "get_cached_page_image_key", None)
        if callable(getter):
            try:
                cached = await getter(doc_id, target_page)
                if cached:
                    return str(cached), target_page, total_pages
            except Exception:
                pass
        try:
            render = await self.render_page_fn(doc_id, target_page, settings=self.settings)
        except Exception as exc:
            logger.warning("Feishu plain page render failed: %s", type(exc).__name__)
            return None, target_page, total_pages
        actual_page = int(getattr(render, "matched_page", None) or target_page)
        rendered_total = int(getattr(render, "total_pages", 0) or total_pages)
        if rendered_total > 0:
            total_pages = rendered_total
            await self._cache_doc_pages(doc_id, total_pages)
        if render.mode == "image" and render.image_bytes:
            try:
                file_name = f"page_{actual_page}.{render.image_ext or 'png'}"
                image_key = await self.api.upload_image(render.image_bytes, file_name)
            except Exception as exc:
                logger.warning("Feishu plain page upload failed: %s", type(exc).__name__)
                return None, actual_page, total_pages
            setter = getattr(self.store, "set_cached_page_image_key", None)
            if callable(setter):
                try:
                    await setter(doc_id, actual_page, image_key)
                except Exception:
                    pass
            return image_key, actual_page, total_pages
        return None, actual_page, total_pages

    # ---------------- p2p chat entered ----------------
    async def handle_p2p_chat_entered(self, open_id: str, chat_id: str) -> None:
        if not self._is_allowed(open_id):
            return
        seen_before = not await self.store.mark_welcome_seen(open_id)
        if seen_before:
            return
        if await self.store.user_has_conversation(open_id):
            return
        await self._safe_send_card(chat_id, build_welcome_card())

    # ---------------- card action callbacks ----------------
    async def handle_card_action(self, action: IncomingCardAction) -> None:
        if not self._is_allowed(action.open_id):
            return
        if action.event_id and await self.store.is_duplicate_card_event(action.event_id):
            return
        value = action.action_value if isinstance(action.action_value, dict) else {}
        name = str(value.get("action") or "")

        if name == "sample_q":
            await self._handle_sample_question(action, value)
        elif name == "new_conv":
            if not action.open_id or not action.chat_id:
                return
            await self.store.create_new_conversation(action.open_id, action.chat_id)
            await self._safe_send_text(action.chat_id, "已开启新对话，请直接输入新问题。")
        elif name == "view_source":
            await self._handle_view_source(action, value)
        elif name == "page_nav":
            await self._handle_page_nav(action, value)
        elif name == "fb_up":
            await self._handle_feedback_up(action, value)
        elif name == "fb_down_expand":
            await self._handle_feedback_expand(action, value)
        elif name == "fb_down_submit":
            await self._handle_feedback_submit(action, value)

    async def _handle_sample_question(self, action: IncomingCardAction, value: dict[str, Any]) -> None:
        try:
            idx = int(value.get("idx"))
        except (TypeError, ValueError):
            return
        if idx < 0 or idx >= len(SAMPLE_QUESTIONS) or not action.open_id or not action.chat_id:
            return
        token = await self.store.acquire_user_lock(action.open_id)
        if token is None:
            await self._safe_send_text(action.chat_id, "上一条问题还在处理中，请稍候")
            return
        renew_task = self._start_lock_renewal(action.open_id, token)
        try:
            await self._run_question(
                open_id=action.open_id,
                chat_id=action.chat_id,
                question=SAMPLE_QUESTIONS[idx],
                vlm_summary=None,
            )
        except Exception as exc:
            logger.warning("Feishu sample_q handling failed: %s", type(exc).__name__)
        finally:
            await self._stop_lock_renewal(renew_task)
            await self.store.release_user_lock(action.open_id, token)

    @staticmethod
    def _can_access_message(action: IncomingCardAction, msg: dict[str, Any]) -> bool:
        if not action.open_id:
            return False
        owner_open_id = str(msg.get("external_user_id") or "")
        owner_chat_id = str(msg.get("external_chat_id") or "")
        if not owner_open_id or action.open_id != owner_open_id:
            return False
        if not owner_chat_id:
            return False
        if action.chat_id and action.chat_id != owner_chat_id:
            return False
        return True

    async def _handle_view_source(self, action: IncomingCardAction, value: dict[str, Any]) -> None:
        msg_id = str(value.get("msg_id") or "")
        try:
            cite_idx = int(value.get("cite_idx"))
        except (TypeError, ValueError):
            return
        if not msg_id or not action.open_id:
            return
        msg = await self.store.get_message_with_context(msg_id)
        if not msg:
            await self._safe_send_text(action.chat_id, "这条回答记录找不到了，请重新提问。")
            return
        if not self._can_access_message(action, msg):
            logger.warning("Feishu view_source callback ignored: message ownership mismatch")
            return
        citations = msg.get("citations") or []
        if cite_idx < 0 or cite_idx >= len(citations) or not isinstance(citations[cite_idx], dict):
            return
        view_key = f"{action.open_id}:{msg_id}"
        if view_key in self._active_view_sources:
            return
        self._active_view_sources.add(view_key)
        try:
            citation = citations[cite_idx]
            label = self._cite_label(citation)
            chat_id = action.chat_id
            if not chat_id:
                chat_id = await self.store.get_conversation_chat_id(str(msg.get("conversation_id") or ""))
            if not chat_id:
                return

            if self._is_markdown_citation(citation):
                excerpt = excerpt_for_citation(citation)
                await self._safe_send_text(chat_id, f"原文摘录：{label}\n\n{excerpt}")
                return

            image_key, excerpt, matched_page, total_pages = await self._resolve_citation_image_with_meta(
                citation,
                query=str(msg.get("question") or ""),
                answer=str(msg.get("answer") or ""),
            )
            if image_key:
                card = build_source_page_card(
                    message_id=msg_id,
                    cite_idx=cite_idx,
                    doc_name=str(citation.get("doc_name") or "文档"),
                    image_key=image_key,
                    page_no=matched_page,
                    origin_page=matched_page,
                    total_pages=total_pages,
                )
                await self._safe_send_card(chat_id, card)
            else:
                await self._safe_send_text(chat_id, f"原文摘录：{label}\n\n{excerpt}")
        finally:
            self._active_view_sources.discard(view_key)

    async def _handle_page_nav(self, action: IncomingCardAction, value: dict[str, Any]) -> None:
        msg_id = str(value.get("msg_id") or "")
        try:
            cite_idx = int(value.get("cite_idx"))
            target_page = int(value.get("page"))
            origin_page = int(value.get("origin_page"))
        except (TypeError, ValueError):
            return
        if not msg_id or not action.open_id or not action.card_message_id:
            return
        if target_page < 1 or origin_page < 1:
            return
        msg = await self.store.get_message_with_context(msg_id)
        if not msg:
            return
        if not self._can_access_message(action, msg):
            logger.warning("Feishu page_nav callback ignored: message ownership mismatch")
            return
        citations = msg.get("citations") or []
        if cite_idx < 0 or cite_idx >= len(citations) or not isinstance(citations[cite_idx], dict):
            return
        citation = citations[cite_idx]
        if self._is_markdown_citation(citation):
            return
        nav_key = f"{action.open_id}:{action.card_message_id}"
        if nav_key in self._active_page_navs:
            return
        self._active_page_navs.add(nav_key)
        try:
            doc_id = str(citation.get("doc_id") or "")
            doc_name = str(citation.get("doc_name") or "文档")
            if target_page == origin_page:
                image_key, _, actual_page, total_pages = await self._resolve_citation_image_with_meta(
                    citation,
                    query=str(msg.get("question") or ""),
                    answer=str(msg.get("answer") or ""),
                )
            else:
                image_key, actual_page, total_pages = await self._resolve_plain_page_image(
                    doc_id,
                    target_page,
                )
            if not image_key:
                return
            card = build_source_page_card(
                message_id=msg_id,
                cite_idx=cite_idx,
                doc_name=doc_name,
                image_key=image_key,
                page_no=actual_page,
                origin_page=origin_page,
                total_pages=total_pages,
            )
            await self._safe_patch(action.card_message_id, card, context="page-nav")
        finally:
            self._active_page_navs.discard(nav_key)

    async def _load_msg_or_none(
        self,
        action: IncomingCardAction,
        value: dict[str, Any],
    ) -> dict[str, Any] | None:
        msg_id = str(value.get("msg_id") or "")
        if not msg_id or not action.open_id:
            return None
        msg = await self.store.get_message_with_context(msg_id)
        if not msg:
            return None
        if not self._can_access_message(action, msg):
            logger.warning("Feishu feedback callback ignored: message ownership mismatch")
            return None
        return msg

    def _rebuild_card(
        self,
        msg: dict[str, Any],
        *,
        feedback_state: str,
        feedback_reason_label: str = "",
    ) -> dict[str, Any]:
        diag = msg.get("diagnostics") if isinstance(msg.get("diagnostics"), dict) else {}
        fmeta = diag.get("feishu") if isinstance(diag.get("feishu"), dict) else {}
        return build_final_answer_card(
            message_id=str(msg.get("id") or ""),
            conversation_id=str(msg.get("conversation_id") or ""),
            answer_md=str(msg.get("answer") or ""),
            rejected=bool(msg.get("rejected")),
            reject_stage=msg.get("reject_stage"),
            diagnostics=diag,
            vlm_summary=fmeta.get("vlm_query"),
            top1_image_key=fmeta.get("top1_image_key"),
            top1_label=fmeta.get("top1_label"),
            top1_cite_idx=fmeta.get("top1_cite_idx"),
            top1_md_excerpt=fmeta.get("top1_md_excerpt"),
            source_buttons=fmeta.get("source_buttons") or [],
            public_web_base_url=self.settings.public_web_base_url,
            feedback_state=feedback_state,  # type: ignore[arg-type]
            feedback_reason_label=feedback_reason_label,
        )

    async def _save_msg_feedback(
        self,
        msg: dict[str, Any],
        *,
        rating: int,
        reason_tag: str = "",
    ) -> None:
        await self.store.save_feedback(
            message_id=str(msg.get("id") or ""),
            conversation_id=msg.get("conversation_id"),
            rating=rating,
            reason_tag=reason_tag,
            question=str(msg.get("question") or ""),
            rewritten_query=msg.get("rewritten_query"),
            answer_snapshot=str(msg.get("answer") or ""),
            citations=msg.get("citations") or [],
            diagnostics=msg.get("diagnostics") or {},
        )

    async def _resolve_action_chat_id(self, action: IncomingCardAction, msg: dict[str, Any]) -> str:
        if action.chat_id:
            return action.chat_id
        return await self.store.get_conversation_chat_id(str(msg.get("conversation_id") or ""))

    async def _handle_feedback_up(self, action: IncomingCardAction, value: dict[str, Any]) -> None:
        msg = await self._load_msg_or_none(action, value)
        if not msg:
            return
        await self._save_msg_feedback(msg, rating=1)
        card = self._rebuild_card(msg, feedback_state="submitted_up")
        patched = await self._safe_patch(action.card_message_id, card, context="fb-up")
        if not patched:
            chat_id = await self._resolve_action_chat_id(action, msg)
            await self._safe_send_text(chat_id, "已记录反馈：准确")

    async def _handle_feedback_expand(self, action: IncomingCardAction, value: dict[str, Any]) -> None:
        msg = await self._load_msg_or_none(action, value)
        if not msg:
            return
        card = self._rebuild_card(msg, feedback_state="expand_reasons")
        patched = await self._safe_patch(action.card_message_id, card, context="fb-down-expand")
        if not patched:
            chat_id = await self._resolve_action_chat_id(action, msg)
            await self._safe_send_text(
                chat_id,
                "这张旧卡片已不能在原处展开错例原因，请重新提问后再点“有问题”反馈。",
            )

    async def _handle_feedback_submit(self, action: IncomingCardAction, value: dict[str, Any]) -> None:
        reason = str(value.get("reason") or "")
        if reason not in VALID_FEEDBACK_REASONS:
            return
        msg = await self._load_msg_or_none(action, value)
        if not msg:
            return
        await self._save_msg_feedback(msg, rating=-1, reason_tag=reason)
        label = FEEDBACK_REASON_MAP.get(reason, reason)
        card = self._rebuild_card(
            msg,
            feedback_state="submitted_down",
            feedback_reason_label=label,
        )
        patched = await self._safe_patch(action.card_message_id, card, context="fb-down-submit")
        if not patched:
            chat_id = await self._resolve_action_chat_id(action, msg)
            await self._safe_send_text(chat_id, f"已记录到错例监控（{label}）")
