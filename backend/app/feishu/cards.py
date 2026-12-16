"""Build Feishu Card JSON 2.0 payloads for P2P chat (pure functions, no I/O)."""

from __future__ import annotations

from typing import Any, Literal

from app.feishu.card_templates import (
    MAX_ALERT_ITEMS,
    MAX_ALERT_MESSAGE_CHARS,
    MAX_BUTTON_LABEL_CHARS,
    MAX_CARD_BODY_CHARS,
    MAX_CARD_JSON_BYTES,
    MAX_SOURCE_BUTTONS,
    MAX_TOP1_EXCERPT_CHARS,
    MAX_TOP1_LABEL_CHARS,
    SAMPLE_QUESTIONS,
    TRUNCATION_SUFFIX,
    _button,
    _buttons_row,
    _card_bytes,
    _clip_text,
    _fit_card,
    _format_source_button_label,
    _header,
    _hr,
    _md,
    _public_url,
    _truncate_text,
    _vlm_element,
    _wrap_card,
    build_error_card,
    build_source_page_card,
    build_status_card,
    build_streaming_card,
    build_welcome_card,
    format_footer_metrics,
)
from app.feishu.parser import citation_badge, compact_feishu_answer_citations

# Must match frontend/src/components/ChatView.vue FEEDBACK_REASONS
FEEDBACK_REASONS: list[tuple[str, str]] = [
    ("not_retrieved", "未搜到原文"),
    ("hallucination", "存在幻觉"),
    ("wrong_citation", "引用错位"),
    ("false_reject", "误拒答"),
    ("incomplete", "回答不全"),
]
FEEDBACK_REASON_MAP = dict(FEEDBACK_REASONS)
VALID_FEEDBACK_REASONS = set(FEEDBACK_REASON_MAP)

FeedbackState = Literal["idle", "expand_reasons", "submitted_up", "submitted_down"]
CardMode = Literal["blue", "yellow", "grey"]


def resolve_card_mode(
    *,
    rejected: bool,
    reject_stage: str | None,
    diagnostics: dict[str, Any] | None,
    has_citations: bool = False,
) -> CardMode:
    """Decide blue/yellow/grey card state once so service and card rendering stay in sync."""
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    citation_mode = str(diag.get("citation_mode") or "")
    if citation_mode == "approximate_reference":
        return "yellow"
    if rejected and reject_stage == "llm_self_check" and not citation_mode and has_citations:
        return "yellow"
    if rejected or citation_mode == "none":
        return "grey"
    return "blue"


def _soft_alert_messages(diagnostics: dict[str, Any], *, warn_only: bool = False) -> list[str]:
    out: list[str] = []
    alerts = diagnostics.get("soft_alerts") or []
    if isinstance(alerts, list):
        for a in alerts:
            if not isinstance(a, dict):
                continue
            level = str(a.get("level") or "").lower()
            if warn_only and level != "warn":
                continue
            msg = _clip_text(str(a.get("message") or "").strip(), MAX_ALERT_MESSAGE_CHARS)
            if msg and msg not in out:
                out.append(msg)
                if len(out) >= MAX_ALERT_ITEMS:
                    return out
    grounding = diagnostics.get("grounding")
    if isinstance(grounding, dict):
        for w in grounding.get("summary_warnings") or []:
            wstr = _clip_text(str(w).strip(), MAX_ALERT_MESSAGE_CHARS)
            if wstr and wstr not in out:
                out.append(wstr)
                if len(out) >= MAX_ALERT_ITEMS:
                    return out
    return out


def _feedback_elements(
    *,
    message_id: str | None,
    feedback_state: FeedbackState,
    feedback_reason_label: str,
    include_feedback: bool,
    public_web_url: str | None,
) -> list[dict[str, Any]]:
    buttons: list[dict[str, Any]] = []
    extra_elements: list[dict[str, Any]] = []

    if feedback_state == "expand_reasons" and include_feedback and message_id:
        extra_elements.append(_md("哪里不对？点一下直接提交："))
        reason_buttons = [
            _button(
                label,
                {"action": "fb_down_submit", "msg_id": message_id, "reason": code},
                btn_type="default",
            )
            for code, label in FEEDBACK_REASONS
        ]
        extra_elements.append(_buttons_row(reason_buttons, flex_mode="flow"))
    elif feedback_state == "submitted_up":
        extra_elements.append(_md("已反馈：**准确**"))
        buttons.append(_button("准确（已反馈）", disabled=True, btn_type="primary"))
        if include_feedback and message_id:
            buttons.append(
                _button(
                    "有问题",
                    {"action": "fb_down_expand", "msg_id": message_id},
                )
            )
    elif feedback_state == "submitted_down":
        label = _clip_text(feedback_reason_label or "已记录", MAX_BUTTON_LABEL_CHARS)
        extra_elements.append(_md(f"已记录到错例监控（{label}）"))
        if include_feedback and message_id:
            buttons.append(_button("准确", {"action": "fb_up", "msg_id": message_id}))
            buttons.append(_button(f"有问题（{label}）", disabled=True))
    else:
        if include_feedback and message_id:
            buttons.append(
                _button(
                    "准确",
                    {"action": "fb_up", "msg_id": message_id},
                    btn_type="primary",
                )
            )
            buttons.append(
                _button(
                    "有问题",
                    {"action": "fb_down_expand", "msg_id": message_id},
                )
            )

    buttons.append(_button("新对话", {"action": "new_conv"}))
    if public_web_url:
        buttons.append(_button("在 Web 端查看", url=public_web_url))

    if buttons:
        use_flow = len(buttons) > 3 or feedback_state in ("submitted_up", "submitted_down")
        extra_elements.append(_buttons_row(buttons, flex_mode="flow" if use_flow else "none"))
    return extra_elements


def build_final_answer_card(
    *,
    message_id: str | None,
    conversation_id: str | None,
    answer_md: str,
    rejected: bool,
    reject_stage: str | None,
    diagnostics: dict[str, Any],
    vlm_summary: str | None = None,
    top1_image_key: str | None = None,
    top1_label: str | None = None,
    top1_cite_idx: int | None = None,
    top1_md_excerpt: str | None = None,
    source_buttons: list[dict[str, Any]] | None = None,
    public_web_base_url: str = "",
    feedback_state: FeedbackState = "idle",
    feedback_reason_label: str = "",
) -> dict[str, Any]:
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    limited_source_buttons = list(source_buttons or [])[:MAX_SOURCE_BUTTONS]
    safe_top1_label = _clip_text(str(top1_label or ""), MAX_TOP1_LABEL_CHARS)
    safe_top1_excerpt = _clip_text(str(top1_md_excerpt or ""), MAX_TOP1_EXCERPT_CHARS)
    mode = resolve_card_mode(
        rejected=rejected,
        reject_stage=reject_stage,
        diagnostics=diag,
        has_citations=bool(limited_source_buttons),
    )

    if mode == "blue":
        title = "MES-RAG 知识库回答"
        template = "blue"
    elif mode == "yellow":
        title = "未找到直接依据（以下为近似参考）"
        template = "yellow"
    else:
        title = "资料里没找到相关依据"
        template = "grey"

    is_out_of_scope = mode == "grey" and reject_stage in ("input_guard", "llm_scope_check")
    include_feedback = not is_out_of_scope
    # FR-FS-17: whenever a valid PUBLIC_WEB_BASE_URL is configured, every final card
    # (including out-of-scope rejections) exposes the jump link to the Web conversation.
    public_web_url = _public_url(public_web_base_url, conversation_id)

    # Build ordered source labels so inline citations map 1-to-1 to ①..⑤ badges below
    # consistently across both the initial final card and the follow-up Top-1 image patch.
    has_top1_slot = mode == "blue" and bool(top1_label)
    ordered_source_labels: list[str] = []
    if has_top1_slot:
        ordered_source_labels.append(str(top1_label or ""))
    if mode in ("blue", "yellow") and limited_source_buttons and message_id:
        for item in limited_source_buttons:
            ordered_source_labels.append(str(item.get("label") or ""))
    compact_answer_md = compact_feishu_answer_citations(answer_md or "", ordered_source_labels)

    def _factory(answer_text: str) -> dict[str, Any]:
        elements: list[dict[str, Any]] = []
        elements.extend(_vlm_element(vlm_summary))

        if mode == "yellow":
            notes = _soft_alert_messages(diag, warn_only=False)
            if notes:
                elements.append(_md("**提示**：\n" + "\n".join(f"- {n}" for n in notes)))
                elements.append(_hr())
        elif mode == "blue":
            warns = _soft_alert_messages(diag, warn_only=True)
            if warns:
                elements.append(_md("**核对提示**：\n" + "\n".join(f"- {w}" for w in warns)))
                elements.append(_hr())

        elements.append(_md(answer_text))

        if mode == "blue":
            top1_badge = citation_badge(1) if has_top1_slot else ""
            if top1_image_key:
                elements.append(_hr())
                title_prefix = f"{top1_badge} Top-1 标黄原页" if top1_badge else "Top-1 标黄原页"
                elements.append(_md(f"**{title_prefix}**：{safe_top1_label}".strip()))
                elements.append(
                    {
                        "tag": "img",
                        "img_key": top1_image_key,
                        "preview": True,
                        "mode": "fit_horizontal",
                        "alt": {"tag": "plain_text", "content": _clip_text(f"标黄原页：{safe_top1_label or '引用页'}", MAX_BUTTON_LABEL_CHARS)},
                    }
                )
                elements.append(_md("点图片可放大看原页"))
                if message_id and top1_cite_idx is not None:
                    elements.append(
                        _button(
                            "翻看前后页",
                            {
                                "action": "view_source",
                                "msg_id": message_id,
                                "cite_idx": top1_cite_idx,
                            },
                            width="fill",
                        )
                    )
            elif safe_top1_excerpt:
                elements.append(_hr())
                title_prefix = f"{top1_badge} 原文摘录" if top1_badge else "原文摘录"
                elements.append(
                    _md(f"> **{title_prefix}（{safe_top1_label or 'Top-1 来源'}）**\n> {safe_top1_excerpt}")
                )

            if limited_source_buttons and message_id:
                elements.append(_hr())
                elements.append(_md("**更多来源（点击看标黄原页）：**"))
                start_idx = 2 if has_top1_slot else 1
                # Stack source buttons vertically so long filenames + page numbers don't clip on mobile Feishu.
                for offset, item in enumerate(limited_source_buttons):
                    cite_idx = item.get("cite_idx")
                    badge = citation_badge(start_idx + offset)
                    label = _format_source_button_label(
                        str(item.get("label") or f"来源 {cite_idx}"),
                        badge=badge,
                    )
                    elements.append(
                        _button(
                            label,
                            {
                                "action": "view_source",
                                "msg_id": message_id,
                                "cite_idx": cite_idx,
                            },
                            width="fill",
                        )
                    )
        elif mode == "yellow" and limited_source_buttons and message_id:
            elements.append(_hr())
            elements.append(_md("**近似参考（点击对照原页）：**"))
            for offset, item in enumerate(limited_source_buttons):
                cite_idx = item.get("cite_idx")
                badge = citation_badge(1 + offset)
                label = _format_source_button_label(
                    str(item.get("label") or f"来源 {cite_idx}"),
                    badge=badge,
                )
                elements.append(
                    _button(
                        label,
                        {
                            "action": "view_source",
                            "msg_id": message_id,
                            "cite_idx": cite_idx,
                        },
                        width="fill",
                    )
                )

        elements.append(_hr())
        elements.append(_md(format_footer_metrics(diag)))
        elements.extend(
            _feedback_elements(
                message_id=message_id,
                feedback_state=feedback_state,
                feedback_reason_label=feedback_reason_label,
                include_feedback=include_feedback,
                public_web_url=public_web_url,
            )
        )
        return _wrap_card(title=title, template=template, elements=elements)

    return _fit_card(_factory, compact_answer_md)
