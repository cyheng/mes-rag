"""Build Feishu Card JSON 2.0 payloads for P2P chat (pure functions, no I/O)."""

from __future__ import annotations

import json
import re
from typing import Any, Literal
from urllib.parse import quote

from app.feishu.parser import citation_badge, compact_feishu_answer_citations

MAX_CARD_BODY_CHARS = 6000
MAX_CARD_JSON_BYTES = 26_000
TRUNCATION_SUFFIX = "\n\n---\n> 回答内容较长，完整内容请前往 Web 端历史对话查看。"
MAX_ALERT_ITEMS = 4
MAX_ALERT_MESSAGE_CHARS = 240
MAX_BUTTON_LABEL_CHARS = 60
MAX_SOURCE_BUTTONS = 4
MAX_TOP1_LABEL_CHARS = 100
MAX_TOP1_EXCERPT_CHARS = 600

SAMPLE_QUESTIONS: list[str] = [
    "系统分哪些模块和流程？",
    "有哪些硬件型号和配置？",
    "有哪些防错规则和报警？",
]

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


def _header(title: str, template: str) -> dict[str, Any]:
    return {
        "title": {"tag": "plain_text", "content": title},
        "template": template,
    }


def _md(content: str) -> dict[str, Any]:
    return {"tag": "markdown", "content": content}


def _hr() -> dict[str, Any]:
    return {"tag": "hr"}


_TRAILING_LOCATOR_RE = re.compile(
    r"^(?P<doc>.+?)\s+(?P<loc>(?:P\.?\s*\d+(?:\s*-\s*(?:P\.?\s*)?\d+)?|Slide\s+\d+(?:\s*-\s*(?:Slide\s+)?\d+)?|第\s*\d+(?:-\d+)?\s*[页张]|§.+))$",
    re.IGNORECASE,
)


def _clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1].rstrip() + "…"


def _format_source_button_label(label: str, *, badge: str = "") -> str:
    """Keep badge and page/slide locator visible on narrow mobile Feishu buttons."""
    cleaned = " ".join(str(label or "").split())
    prefix = f"{badge} " if badge else ""
    if not cleaned:
        return _clip_text(f"{prefix}查看原页".strip(), MAX_BUTTON_LABEL_CHARS)
    match = _TRAILING_LOCATOR_RE.match(cleaned)
    if match and len(cleaned) > 18:
        doc = match.group("doc").strip()
        loc = match.group("loc").strip()
        return _clip_text(f"{prefix}{loc} | {doc}", MAX_BUTTON_LABEL_CHARS)
    return _clip_text(f"{prefix}{cleaned}", MAX_BUTTON_LABEL_CHARS)


def _button(
    text: str,
    value: dict[str, Any] | None = None,
    *,
    btn_type: str = "default",
    url: str | None = None,
    disabled: bool = False,
    width: str | None = None,
) -> dict[str, Any]:
    btn: dict[str, Any] = {
        "tag": "button",
        "text": {"tag": "plain_text", "content": _clip_text(str(text), MAX_BUTTON_LABEL_CHARS)},
        "type": btn_type,
    }
    if width:
        btn["width"] = width
    if disabled:
        btn["disabled"] = True
    elif url:
        btn["behaviors"] = [{"type": "open_url", "default_url": url}]
    elif value is not None:
        btn["behaviors"] = [{"type": "callback", "value": value}]
    return btn


def _buttons_row(buttons: list[dict[str, Any]], *, flex_mode: str = "none") -> dict[str, Any]:
    return {
        "tag": "column_set",
        "flex_mode": flex_mode,
        "horizontal_spacing": "6px",
        "columns": [
            {"tag": "column", "width": "auto", "elements": [b]} for b in buttons
        ],
    }


def _wrap_card(
    *,
    title: str,
    template: str,
    elements: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": "2.0",
        "config": {"wide_screen_mode": True, "update_multi": True},
        "header": _header(title, template),
        "body": {"elements": elements},
    }


def _truncate_text(text: str, limit: int = MAX_CARD_BODY_CHARS) -> str:
    if len(text) <= limit:
        return text
    if limit <= len(TRUNCATION_SUFFIX):
        return TRUNCATION_SUFFIX[-limit:]
    return text[: limit - len(TRUNCATION_SUFFIX)].rstrip() + TRUNCATION_SUFFIX


def _card_bytes(card: dict[str, Any]) -> int:
    return len(json.dumps(card, ensure_ascii=False).encode("utf-8"))


def _fit_card(card_factory, base_answer: str) -> dict[str, Any]:
    """Apply the 6000-char limit and, if the whole card JSON exceeds 26KB, shrink further."""
    answer = _truncate_text(base_answer, MAX_CARD_BODY_CHARS)
    card = card_factory(answer)
    if _card_bytes(card) <= MAX_CARD_JSON_BYTES:
        return card

    lo, hi = 1, max(1, len(answer))
    best_card = card_factory(_truncate_text(base_answer, lo))
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = card_factory(_truncate_text(base_answer, mid))
        if _card_bytes(candidate) <= MAX_CARD_JSON_BYTES:
            best_card = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best_card


def _vlm_element(vlm_summary: str | None) -> list[dict[str, Any]]:
    if not vlm_summary:
        return []
    summary = vlm_summary.strip()
    if len(summary) > 300:
        summary = summary[:299] + "…"
    return [_md(f"**识图提取**：{summary}"), _hr()]


def format_footer_metrics(diagnostics: dict[str, Any]) -> str:
    total_sec = (int(diagnostics.get("total_ms") or 0)) / 1000.0
    grounding = diagnostics.get("grounding")
    if isinstance(grounding, dict) and grounding.get("has_evidence_block"):
        items = grounding.get("items") or []
        total_q = len(items)
        verified_q = int(grounding.get("verified_quotes") or 0)
        if total_q > 0:
            mismatches = int(grounding.get("entity_mismatches") or 0)
            suffix = f"（实体差异 {mismatches} 处）" if mismatches > 0 else ""
            return f"原话核验 {verified_q}/{total_q} 通过{suffix} | 耗时 {total_sec:.1f}s"
    return f"耗时 {total_sec:.1f}s"


def _public_url(base_url: str, conversation_id: str | None) -> str | None:
    if not base_url or not conversation_id:
        return None
    base = base_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return None
    return f"{base}/?conversation_id={quote(conversation_id)}"


def build_welcome_card() -> dict[str, Any]:
    elements: list[dict[str, Any]] = [
        _md(
            "你好，我是 **MES-RAG 知识库助手**，可以这样用：\n"
            "- 直接发文字查资料，回答会附上标黄原页\n"
            "- 发设备报错截图或铭牌照片，先识图再查资料\n"
            "- 发 `/new` 或 `新对话` 重开一段新对话\n\n"
            "也可以先点下面几个问题试试："
        ),
    ]
    # Stack sample buttons vertically so long text doesn't clip on mobile Feishu.
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        elements.append(_button(q, {"action": "sample_q", "idx": idx}, btn_type="default", width="fill"))
    return _wrap_card(title="MES-RAG 知识库助手", template="blue", elements=elements)


def build_status_card(stage_text: str, vlm_summary: str | None = None) -> dict[str, Any]:
    elements = _vlm_element(vlm_summary)
    elements.append(_md(stage_text or "正在处理中..."))
    return _wrap_card(title="MES-RAG 知识库回答", template="blue", elements=elements)


def build_streaming_card(body_md: str, vlm_summary: str | None = None) -> dict[str, Any]:
    compact_body = compact_feishu_answer_citations(body_md or "")

    def _factory(ans: str) -> dict[str, Any]:
        elements = _vlm_element(vlm_summary)
        elements.append(_md(ans or "正在生成回答..."))
        return _wrap_card(title="MES-RAG 知识库回答", template="blue", elements=elements)

    return _fit_card(_factory, compact_body)


def build_error_card(title: str, message: str) -> dict[str, Any]:
    elements = [_md(message or "处理失败，请稍后重试。")]
    return _wrap_card(title=title or "处理失败", template="grey", elements=elements)


def build_source_page_card(
    *,
    message_id: str,
    cite_idx: int,
    doc_name: str,
    image_key: str,
    page_no: int,
    origin_page: int,
    total_pages: int = 0,
) -> dict[str, Any]:
    """Standalone interactive card for viewing a citation page and flipping to adjacent pages."""
    cur_page = max(1, int(page_no))
    orig_page = max(1, int(origin_page))
    total = max(0, int(total_pages))
    if total > 0:
        cur_page = min(cur_page, total)
        orig_page = min(orig_page, total)
        title = f"原页浏览（第 {cur_page} / {total} 页）"
    else:
        title = f"原页浏览（第 {cur_page} 页）"

    safe_doc = _clip_text(str(doc_name or "文档"), MAX_TOP1_LABEL_CHARS)
    if cur_page == orig_page:
        subtitle = f"**{safe_doc}** | 第 {cur_page} 页（标黄定位页）"
    else:
        subtitle = f"**{safe_doc}** | 第 {cur_page} 页（标黄页在第 {orig_page} 页）"

    prev_btn = _button(
        "上一页",
        {
            "action": "page_nav",
            "msg_id": message_id,
            "cite_idx": cite_idx,
            "page": max(1, cur_page - 1),
            "origin_page": orig_page,
        },
        disabled=(cur_page <= 1),
        width="fill",
    )
    origin_btn = _button(
        "回到标黄页",
        {
            "action": "page_nav",
            "msg_id": message_id,
            "cite_idx": cite_idx,
            "page": orig_page,
            "origin_page": orig_page,
        },
        btn_type="primary" if cur_page != orig_page else "default",
        disabled=(cur_page == orig_page),
        width="fill",
    )
    next_btn = _button(
        "下一页",
        {
            "action": "page_nav",
            "msg_id": message_id,
            "cite_idx": cite_idx,
            "page": cur_page + 1,
            "origin_page": orig_page,
        },
        disabled=(total > 0 and cur_page >= total),
        width="fill",
    )

    elements: list[dict[str, Any]] = [
        _md(subtitle),
        {
            "tag": "img",
            "img_key": image_key,
            "preview": True,
            "mode": "fit_horizontal",
            "alt": {
                "tag": "plain_text",
                "content": _clip_text(f"{safe_doc} P{cur_page}", MAX_BUTTON_LABEL_CHARS),
            },
        },
        _md("点图片可放大看原页"),
        _hr(),
        {
            "tag": "column_set",
            "flex_mode": "bisect",
            "horizontal_spacing": "8px",
            "columns": [
                {"tag": "column", "width": "weighted", "weight": 1, "elements": [prev_btn]},
                {"tag": "column", "width": "weighted", "weight": 1, "elements": [next_btn]},
            ],
        },
        origin_btn,
    ]
    return _wrap_card(title=title, template="blue", elements=elements)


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
