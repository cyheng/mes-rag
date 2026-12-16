"""Post-stream answer finalization, citation selection, DB persistence, and Top-1 highlight patching for Feishu."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from app.core.logging import get_logger
from app.feishu.cards import build_final_answer_card, resolve_card_mode
from app.feishu.highlight_image import excerpt_for_citation
from app.feishu.parser import select_feishu_citations

if TYPE_CHECKING:
    from app.feishu.service import FeishuBotService

logger = get_logger(__name__)


def _raw_citation_index(raw_citations: list[dict[str, Any]], target: dict[str, Any]) -> int:
    for idx, item in enumerate(raw_citations):
        if item is target:
            return idx
    for idx, item in enumerate(raw_citations):
        if item == target:
            return idx
    return -1


async def finalize_and_send_answer(
    service: FeishuBotService,
    *,
    conversation_id: str,
    card_mid: str,
    question: str,
    vlm_summary: str | None,
    done_data: dict[str, Any],
    answer_parts: list[str],
    citations_meta: list[dict[str, Any]],
    started_at: float,
) -> None:
    """Persist a completed Feishu QA turn, patch the final answer card, and asynchronously attach Top-1 highlight."""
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
            idx = _raw_citation_index(raw_citations, c)
            if idx >= 0:
                source_buttons.append({"cite_idx": idx, "label": service._cite_label(c)})
    elif top1 is not None:
        for c in selected[1:]:
            idx = _raw_citation_index(raw_citations, c)
            if idx >= 0:
                source_buttons.append({"cite_idx": idx, "label": service._cite_label(c)})

    top1_label = service._cite_label(top1) if top1 else None
    top1_cite_idx: int | None = None
    if top1 is not None:
        idx = _raw_citation_index(raw_citations, top1)
        top1_cite_idx = idx if idx >= 0 else None
    top1_md_excerpt: str | None = None
    if top1 and service._is_markdown_citation(top1):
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
        message_id = await service.store.persist_qa_turn(
            conversation_id=conversation_id,
            question=question,
            done_payload=persist_payload,
            feishu_meta=feishu_meta,
        )
    except Exception as exc:
        logger.warning("Feishu persist_qa_turn failed: %s", type(exc).__name__)
        message_id = None

    def _build_card(*, image_key: str | None, excerpt: str | None) -> dict[str, Any]:
        return build_final_answer_card(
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
            top1_md_excerpt=excerpt,
            source_buttons=source_buttons,
            public_web_base_url=service.settings.public_web_base_url,
            feedback_state="idle",
        )

    await service._safe_patch(
        card_mid,
        _build_card(image_key=None, excerpt=top1_md_excerpt),
        context="final",
    )

    # Top-1 highlight image (blue direct answers only; .md already embedded as excerpt)
    if top1 is not None and not service._is_markdown_citation(top1):
        image_key, excerpt = await service._resolve_citation_image(
            top1,
            query=question,
            answer=answer_text,
        )
        if image_key:
            if message_id:
                await service.store.update_feishu_meta(message_id, {"top1_image_key": image_key})
            feishu_meta["top1_image_key"] = image_key
            await service._safe_patch(
                card_mid,
                _build_card(image_key=image_key, excerpt=None),
                context="final-top1-image",
            )
        elif excerpt:
            if message_id:
                await service.store.update_feishu_meta(message_id, {"top1_md_excerpt": excerpt})
            feishu_meta["top1_md_excerpt"] = excerpt
            await service._safe_patch(
                card_mid,
                _build_card(image_key=None, excerpt=excerpt),
                context="final-top1-excerpt",
            )
