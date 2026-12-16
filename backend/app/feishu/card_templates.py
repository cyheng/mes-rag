"""Shared Feishu Card 2.0 primitives and standalone card templates (welcome, status, streaming, error, page)."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote

from app.feishu.parser import compact_feishu_answer_citations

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

_TRAILING_LOCATOR_RE = re.compile(
    r"^(?P<doc>.+?)\s+(?P<loc>(?:P\.?\s*\d+(?:\s*-\s*(?:P\.?\s*)?\d+)?|Slide\s+\d+(?:\s*-\s*(?:Slide\s+)?\d+)?|第\s*\d+(?:-\d+)?\s*[页张]|§.+))$",
    re.IGNORECASE,
)


def _header(title: str, template: str) -> dict[str, Any]:
    return {
        "title": {"tag": "plain_text", "content": title},
        "template": template,
    }


def _md(content: str) -> dict[str, Any]:
    return {"tag": "markdown", "content": content}


def _hr() -> dict[str, Any]:
    return {"tag": "hr"}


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
