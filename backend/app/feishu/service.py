"""Handle Feishu P2P messages, streaming answer cards, and card button callbacks."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.config import AppSettings
from app.core.logging import get_logger
from app.feishu.answer_finalize import finalize_and_send_answer
from app.feishu.card_actions import FeishuCardActionsMixin
from app.feishu.cards import (
    build_error_card,
    build_status_card,
    build_streaming_card,
    build_welcome_card,
)
from app.feishu.client import FeishuApiClient
from app.feishu.highlight_image import (
    HighlightRenderResult,
    get_document_page_count,
    render_citation_highlight_image,
    render_document_page_image,
)
from app.feishu.parser import (
    ParsedFeishuMessage,
    parse_feishu_message,
)
from app.feishu.store import FeishuStore
from app.feishu.vlm_query import extract_question_from_image
from app.llm_gateway.model_gateway import ModelGateway
from app.rag.engine import RAGEngine

logger = get_logger(__name__)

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


class FeishuBotService(FeishuCardActionsMixin):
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
        except asyncio.CancelledError:
            logger.debug("Feishu lock renewal task cancelled")
        except Exception as exc:
            logger.debug("Feishu lock renewal task ended with error: %s", exc)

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
            except asyncio.CancelledError:
                logger.debug("Feishu stream patch task cancelled")
            except Exception as exc:
                logger.debug("Feishu stream patch task ended with error: %s", exc)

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

        await finalize_and_send_answer(
            self,
            conversation_id=conversation_id,
            card_mid=card_mid,
            question=question,
            vlm_summary=vlm_summary,
            done_data=done_data,
            answer_parts=answer_parts,
            citations_meta=citations_meta,
            started_at=started_at,
        )
