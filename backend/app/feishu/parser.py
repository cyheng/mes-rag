"""Feishu message parsing, command routing and citation selection (pure, zero I/O)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

HELP_COMMANDS = {"帮助", "help", "/help"}
NEW_COMMANDS = {"/new", "新对话", "开启新对话"}

ParsedKind = Literal[
    "text",
    "image",
    "post_image",
    "command_help",
    "command_new",
    "unsupported",
]


@dataclass(frozen=True)
class ParsedFeishuMessage:
    kind: ParsedKind
    text: str = ""
    image_keys: list[str] = field(default_factory=list)
    raw_msg_type: str = ""


def _classify_text(text: str, raw_msg_type: str) -> ParsedFeishuMessage:
    cleaned = (text or "").strip()
    if not cleaned:
        return ParsedFeishuMessage(kind="unsupported", text="", raw_msg_type=raw_msg_type)
    lowered = cleaned.lower()
    if lowered in HELP_COMMANDS:
        return ParsedFeishuMessage(kind="command_help", text=cleaned, raw_msg_type=raw_msg_type)
    if lowered in NEW_COMMANDS:
        return ParsedFeishuMessage(kind="command_new", text=cleaned, raw_msg_type=raw_msg_type)
    return ParsedFeishuMessage(kind="text", text=cleaned, raw_msg_type=raw_msg_type)


def _load_content(content_json: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(content_json, dict):
        return content_json
    if not content_json:
        return {}
    try:
        parsed = json.loads(content_json)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _extract_post_payload(obj: dict[str, Any]) -> tuple[str, list[str]]:
    """Parse both flat {title, content} and locale-wrapped {zh_cn: {title, content}} post JSON."""
    payload = obj if "content" in obj else None
    if payload is None:
        if isinstance(obj.get("zh_cn"), dict) and "content" in obj["zh_cn"]:
            payload = obj["zh_cn"]
        else:
            for value in obj.values():
                if isinstance(value, dict) and "content" in value:
                    payload = value
                    break
    if not isinstance(payload, dict):
        return "", []

    lines: list[str] = []
    title = str(payload.get("title") or "").strip()
    if title:
        lines.append(title)
    image_keys: list[str] = []
    content = payload.get("content")
    if isinstance(content, list):
        for row in content:
            if not isinstance(row, list):
                continue
            row_parts: list[str] = []
            for el in row:
                if not isinstance(el, dict):
                    continue
                tag = str(el.get("tag") or "")
                if tag in ("text", "a"):
                    t = str(el.get("text") or "").strip()
                    if t:
                        row_parts.append(t)
                elif tag == "img":
                    key = str(el.get("image_key") or "").strip()
                    if key and key not in image_keys:
                        image_keys.append(key)
            if row_parts:
                lines.append(" ".join(row_parts))
    return "\n".join(lines).strip(), image_keys


def parse_feishu_message(
    msg_type: str,
    content_json: str | dict[str, Any] | None,
) -> ParsedFeishuMessage:
    raw_type = (msg_type or "").strip().lower()
    content = _load_content(content_json)

    if raw_type == "text":
        return _classify_text(str(content.get("text") or ""), raw_type)

    if raw_type == "image":
        key = str(content.get("image_key") or "").strip()
        if not key:
            return ParsedFeishuMessage(kind="unsupported", raw_msg_type=raw_type)
        return ParsedFeishuMessage(kind="image", image_keys=[key], raw_msg_type=raw_type)

    if raw_type == "post":
        text, image_keys = _extract_post_payload(content)
        if image_keys:
            return ParsedFeishuMessage(
                kind="post_image",
                text=text,
                image_keys=image_keys,
                raw_msg_type=raw_type,
            )
        return _classify_text(text, raw_type)

    return ParsedFeishuMessage(kind="unsupported", raw_msg_type=raw_type)


# Mirrors grounding._RE_INLINE_CITE / frontend citations.ts
_INLINE_CITE_RE = re.compile(
    r"`?\[([^\[\]\n]{2,160}?)\s+"
    r"((?:(?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?)(?:\s+[^\[\]\n]{1,36})?)"
    r"|(?:§[^\[\]\n]{1,60}))\]`?",
    re.IGNORECASE,
)


def _norm_doc(s: str) -> str:
    return re.sub(r"\s+", "", (s or "")).lower()


def _normalize_locator(loc_raw: str) -> str:
    trimmed = (loc_raw or "").strip()
    if trimmed.startswith("§"):
        return re.sub(r"\s+", " ", trimmed)
    m = re.match(
        r"^((?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?))",
        trimmed,
        re.IGNORECASE,
    )
    core = m.group(1) if m else trimmed
    core = re.sub(r"P\.\s*", "P", core, flags=re.IGNORECASE)
    core = re.sub(r"P\s+(\d)", r"P\1", core, flags=re.IGNORECASE)
    core = re.sub(r"\s*-\s*", "-", core)
    return re.sub(r"\s+", " ", core).strip()


def _locator_key(label: str) -> str:
    return re.sub(r"\s+", "", _normalize_locator(label)).lower()


def _dedupe_key(c: dict[str, Any]) -> tuple[str, str]:
    doc_id = str(c.get("doc_id") or "") or _norm_doc(str(c.get("doc_name") or ""))
    loc = _locator_key(str(c.get("locator_label") or ""))
    if not loc:
        loc = str(c.get("chunk_id") or "")
    return doc_id, loc


def _match_citation_index(
    doc_hint: str,
    loc_raw: str,
    citations: list[dict[str, Any]],
) -> int:
    norm_doc = _norm_doc(doc_hint)
    norm_loc = _locator_key(loc_raw)
    for i, c in enumerate(citations):
        c_doc = _norm_doc(str(c.get("doc_name") or ""))
        c_loc = _locator_key(str(c.get("locator_label") or ""))
        if (norm_doc in c_doc or c_doc in norm_doc) and c_loc == norm_loc:
            return i
    for i, c in enumerate(citations):
        c_doc = _norm_doc(str(c.get("doc_name") or ""))
        if norm_loc.startswith("§"):
            if norm_doc in c_doc or c_doc in norm_doc:
                return i
        else:
            c_loc = _locator_key(str(c.get("locator_label") or ""))
            if c_loc == norm_loc:
                return i
    return -1


def select_feishu_citations(
    answer_text: str,
    citations: list[dict[str, Any]],
    *,
    approximate: bool = False,
    max_total: int = 5,
) -> list[dict[str, Any]]:
    """Select deduplicated citations in inline reference order (Top-1 + up to 4 buttons)."""
    if not citations:
        return []
    limit = min(max_total, 3) if approximate else max_total
    if limit <= 0:
        return []

    if approximate:
        ordered = list(citations)
    else:
        matched: list[dict[str, Any]] = []
        for m in _INLINE_CITE_RE.finditer(answer_text or ""):
            idx = _match_citation_index(m.group(1).strip(), _normalize_locator(m.group(2).strip()), citations)
            if idx >= 0:
                matched.append(citations[idx])
        # Prefer citations actually referenced in the answer (appearance order); otherwise fall back
        # to the original retrieval order (matches Web getReferencedCitations).
        ordered = matched if matched else list(citations)

    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for c in ordered:
        if not isinstance(c, dict):
            continue
        key = _dedupe_key(c)
        if key in seen:
            continue
        seen.add(key)
        result.append(c)
        if len(result) >= limit:
            break
    return result


_CIRCLED_NUMS = ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩")
_TRAILING_LABEL_LOC_RE = re.compile(
    r"^(?P<doc>.+?)\s+(?P<loc>(?:P\.?\s*\d+(?:\s*-\s*(?:P\.?\s*)?\d+)?|Slide\s+\d+(?:\s*-\s*(?:Slide\s+)?\d+)?|第\s*\d+(?:-\d+)?\s*[页张]|§.+))$",
    re.IGNORECASE,
)


def citation_badge(index_one_based: int) -> str:
    """Return a compact 1-based badge symbol (①..⑩, then [11]..)."""
    if 1 <= index_one_based <= len(_CIRCLED_NUMS):
        return _CIRCLED_NUMS[index_one_based - 1]
    return f"[{index_one_based}]"


def parse_citation_label(label: str) -> dict[str, str]:
    """Split a formatted citation label ('doc.pdf P14') back into doc_name and locator_label."""
    cleaned = " ".join(str(label or "").split())
    if not cleaned:
        return {"doc_name": "", "locator_label": ""}
    match = _TRAILING_LABEL_LOC_RE.match(cleaned)
    if match:
        return {
            "doc_name": match.group("doc").strip(),
            "locator_label": _normalize_locator(match.group("loc").strip()),
        }
    return {"doc_name": cleaned, "locator_label": ""}


def compact_feishu_answer_citations(
    answer_text: str,
    ordered_labels: list[str] | None = None,
) -> str:
    """Replace verbose `[LongDocName.pdf P142]` markers with compact badges for mobile Feishu cards.

    - Markers matching `ordered_labels[i]` become `` `①` `` .. `` `⑤` `` so they map 1-to-1 to
      the Top-1 highlight image and bottom source buttons.
    - Unmapped markers (or during streaming before final sources are built) collapse to the short
      locator pill `` `P142` `` / `` `Slide 24-28` ``.
    """
    if not answer_text:
        return ""
    cites = [parse_citation_label(lbl) for lbl in (ordered_labels or []) if str(lbl or "").strip()]

    def _replace(m: re.Match[str]) -> str:
        doc_hint = m.group(1).strip()
        loc = _normalize_locator(m.group(2).strip())
        if cites:
            idx = _match_citation_index(doc_hint, loc, cites)
            if idx >= 0:
                return f" `{citation_badge(idx + 1)}` "
        short_loc = loc if len(loc) <= 14 else (loc[:13].rstrip() + "…")
        return f" `{short_loc}` " if short_loc else ""

    out = _INLINE_CITE_RE.sub(_replace, answer_text)
    out = re.sub(r"(`[^`\n]+`)(?:[ \t]*\1)+", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+([，。；：、！？）】.,;:!?])", r"\1", out)
    out = re.sub(r"([（【])[ \t]+", r"\1", out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    return out.strip() if not answer_text.endswith("\n") else out
