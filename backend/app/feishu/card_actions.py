"""Feishu citation image helpers and interactive card callback handlers (mixin for FeishuBotService)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.core.logging import get_logger
from app.feishu.cards import (
    FEEDBACK_REASON_MAP,
    SAMPLE_QUESTIONS,
    VALID_FEEDBACK_REASONS,
    build_final_answer_card,
    build_source_page_card,
    build_welcome_card,
)
from app.feishu.highlight_image import _page_from_locator, excerpt_for_citation
from app.feishu.store import query_hash

if TYPE_CHECKING:
    from app.feishu.service import IncomingCardAction

logger = get_logger(__name__)


class FeishuCardActionsMixin:
    """Handles citation image rendering/caching, welcome cards, source page browsing, and feedback callbacks."""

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
            except Exception as exc:
                logger.debug("Feishu cached doc pages read failed: %s", exc)
        try:
            total = int(await self.get_page_count_fn(doc_id, settings=self.settings) or 0)
        except Exception as exc:
            logger.debug("Feishu get_page_count failed for %s: %s", doc_id, exc)
            total = 0
        if total > 0:
            setter = getattr(self.store, "set_cached_doc_pages", None)
            if callable(setter):
                try:
                    await setter(doc_id, total)
                except Exception as exc:
                    logger.debug("Feishu cached doc pages write failed: %s", exc)
        return total

    async def _cache_doc_pages(self, doc_id: str, total_pages: int) -> None:
        if not doc_id or total_pages <= 0:
            return
        setter = getattr(self.store, "set_cached_doc_pages", None)
        if callable(setter):
            try:
                await setter(doc_id, total_pages)
            except Exception as exc:
                logger.debug("Feishu cache doc pages failed: %s", exc)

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
            except Exception as exc:
                logger.debug("Feishu cached page image read failed: %s", exc)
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
                except Exception as exc:
                    logger.debug("Feishu cached page image write failed: %s", exc)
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
