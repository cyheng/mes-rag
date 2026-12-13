"""Query-aware, whitespace-tolerant PDF text & diagram highlighter powered by PyMuPDF."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf as fitz

_PUNCT_MAP = str.maketrans({
    "，": ",",
    "。": ".",
    "：": ":",
    "；": ";",
    "（": "(",
    "）": ")",
    "【": "[",
    "】": "]",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "！": "!",
    "？": "?",
    "、": ",",
    "－": "-",
    "—": "-",
    "–": "-",
    "　": " ",
})

_STOP_WORDS = {
    "什么", "哪些", "怎么", "如何", "为何", "为什么", "分为", "包括", "主要", "有什么",
    "是什么", "请问", "一下", "进行", "可以", "通过", "需要", "以及", "或者", "相关",
    "功能", "介绍", "说明", "文档", "方案", "本文", "以下", "步骤", "操作", "使用",
}


def _normalize_text(text: str) -> str:
    """Normalize whitespace, case, and full-width punctuation for tolerant PDF matching."""
    t = text.translate(_PUNCT_MAP).lower()
    return re.sub(r"\s+", "", t)


def _extract_keywords(text: str) -> list[str]:
    """Extract meaningful Chinese & alphanumeric keywords for relevance ranking."""
    if not text:
        return []
    # Strip bracketed citations like [xxx.pdf P32]
    cleaned = re.sub(r"\[[^\]]+\]", " ", text)
    cleaned = cleaned.translate(_PUNCT_MAP)

    kws: list[str] = []
    seen: set[str] = set()

    # Alphanumeric / industrial codes (ERP, MES, WMS, LPN, PLC, S7-300)
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_./-]{1,}", cleaned):
        tl = tok.lower()
        if tl not in seen:
            seen.add(tl)
            kws.append(tl)

    # CJK contiguous spans -> emit full short span + sliding 2-4 char chunks
    for span in re.findall(r"[\u4e00-\u9fff]{2,}", cleaned):
        # Remove obvious leading/trailing filler phrases
        if 2 <= len(span) <= 8 and span not in _STOP_WORDS and span not in seen:
            seen.add(span)
            kws.append(span)
        for n in (4, 3, 2):
            if len(span) >= n:
                for i in range(0, len(span) - n + 1):
                    sub = span[i : i + n]
                    if sub not in _STOP_WORDS and sub not in seen:
                        seen.add(sub)
                        kws.append(sub)
    return kws[:80]


def _score_text_relevance(text: str, query_kws: list[str], answer_kws: list[str]) -> float:
    if not text:
        return 0.0
    norm = _normalize_text(text)
    score = 0.0
    for kw in query_kws:
        if kw in norm:
            # Longer exact query matches (e.g. "后台管理", "物料接收") get strong weight
            score += 3.0 * (len(kw) ** 1.3)
    for kw in answer_kws:
        if kw in norm:
            score += 1.4 * (len(kw) ** 1.15)
    return score


def _is_markdown_table(content: str) -> bool:
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    pipe_lines = [ln for ln in lines if ln.startswith("|") and ln.count("|") >= 2]
    return len(pipe_lines) >= 3


def _parse_markdown_table_rows(content: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in content.splitlines():
        ln = raw.strip()
        if not (ln.startswith("|") and ln.count("|") >= 2):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        # Skip separator rows like | --- | --- |
        if all(re.fullmatch(r"[-:\s]+", c or "-") for c in cells):
            continue
        rows.append(cells)
    # Drop header row if there are data rows
    if len(rows) > 1:
        return rows[1:]
    return rows


def select_highlight_targets(content: str, query: str = "", answer: str = "") -> list[str]:
    """Select clean, query-relevant cell/sentence phrases to highlight in the PDF."""
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", (content or "").strip())
    if not cleaned:
        return []

    query_kws = _extract_keywords(query)
    answer_kws = _extract_keywords(answer)
    has_ctx = bool(query_kws or answer_kws)

    # 1) Markdown table: rank rows by relevance, then highlight individual cells of winning rows!
    if _is_markdown_table(cleaned):
        rows = _parse_markdown_table_rows(cleaned)
        if rows:
            if has_ctx:
                scored = [(idx, row, _score_text_relevance(" ".join(row), query_kws, answer_kws)) for idx, row in enumerate(rows)]
                max_sc = max((s for _, _, s in scored), default=0.0)
                if max_sc > 0:
                    threshold = max(max_sc * 0.35, 3.0)
                    chosen = [row for _, row, s in scored if s >= threshold]
                    if len(chosen) > 6:
                        chosen = [row for _, row, _ in sorted(scored, key=lambda x: x[2], reverse=True)[:6]]
                else:
                    chosen = rows[:5]
            else:
                chosen = rows[:6]

            phrases: list[str] = []
            seen: set[str] = set()
            for row in chosen:
                for cell in row:
                    c = re.sub(r"[#*`]+", "", cell).strip()
                    # Skip bare numbers like "16." or single chars
                    if len(_normalize_text(c)) < 2 or re.fullmatch(r"\d+\.?", c):
                        continue
                    # Split long cell descriptions on sentence boundaries for crisp matching
                    parts = [p.strip(" ,，;；。") for p in re.split(r"[。；;！!?？\n]+", c) if p.strip()]
                    for p in parts or [c]:
                        np = _normalize_text(p)
                        if len(np) >= 2 and np not in seen:
                            seen.add(np)
                            phrases.append(p)
            return phrases[:28]

    # 2) Prose / bullet list
    body = re.sub(r"[#*`]+", "", cleaned)
    raw_lines: list[str] = []
    for ln in body.splitlines():
        s = re.sub(r"^\s*(?:[-•·*]|\d+[.、)](?!\d))\s*", "", ln).strip()
        if not s:
            continue
        # Split very long paragraphs into sentences
        if len(s) > 70:
            for part in re.split(r"(?<=[。！？!?；;])", s):
                p = part.strip()
                if len(_normalize_text(p)) >= 4:
                    raw_lines.append(p)
        elif len(_normalize_text(s)) >= 3:
            raw_lines.append(s)

    if not raw_lines:
        return []

    # For single-page prose/procedure chunks (<= 32 sentences), highlight the full chunk
    # so multi-step procedures (e.g. steps 1..11) are never half-highlighted.
    # For large multi-page prose chunks (> 24 lines) with answer context, prioritize answer-matched lines!
    if (len(raw_lines) <= 24) or not has_ctx:
        return raw_lines[:32]

    scored_lines = [(idx, ln, _score_text_relevance(ln, query_kws, answer_kws)) for idx, ln in enumerate(raw_lines)]
    max_sc = max((s for _, _, s in scored_lines), default=0.0)
    if max_sc > 0:
        top_idxs = {idx for idx, _, s in scored_lines if s >= max_sc * 0.22}
        if len(top_idxs) > 18:
            top_idxs = {idx for idx, _, _ in sorted(scored_lines, key=lambda x: x[2], reverse=True)[:18]}
        return [ln for idx, ln in enumerate(raw_lines) if idx in top_idxs]
    return raw_lines[:18]


def _build_page_char_stream(page: fitz.Page) -> tuple[str, list[tuple[float, float, float, float]], list[int]]:
    """Build whitespace-stripped normalized char stream with exact per-char bbox and line id."""
    raw = page.get_text("rawdict")
    chars: list[str] = []
    bboxes: list[tuple[float, float, float, float]] = []
    line_ids: list[int] = []
    line_counter = 0

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_counter += 1
            for span in line.get("spans", []):
                for ch_obj in span.get("chars", []):
                    c = ch_obj.get("c", "")
                    if not c or c.isspace():
                        continue
                    nc = c.translate(_PUNCT_MAP).lower()
                    if not nc or nc.isspace():
                        continue
                    bbox = ch_obj.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue
                    chars.append(nc)
                    bboxes.append((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
                    line_ids.append(line_counter)

    return "".join(chars), bboxes, line_ids


def _match_phrase_in_stream(
    norm_stream: str,
    bboxes: list[tuple[float, float, float, float]],
    line_ids: list[int],
    phrase: str,
    max_matches: int = 3,
) -> list[fitz.Rect]:
    """Find exact line-grouped bounding rects for phrase ignoring whitespace & line-wrap differences."""
    target = _normalize_text(phrase)
    if len(target) < 2:
        return []

    # Try full normalized phrase first; if not found and long, try clean sub-clauses
    candidates = [target]
    if len(target) > 18:
        clauses = [c for c in re.split(r"[,.;:!?()]+", target) if len(c) >= 5]
        candidates.extend(clauses[:4])

    rects: list[fitz.Rect] = []
    for cand in candidates:
        pos = 0
        found_for_cand = 0
        while found_for_cand < max_matches:
            idx = norm_stream.find(cand, pos)
            if idx == -1:
                break
            end = idx + len(cand)
            # Group matched chars by visual line_id so multi-line matches produce clean line rects
            by_line: dict[int, list[tuple[float, float, float, float]]] = {}
            for k in range(idx, end):
                lid = line_ids[k]
                by_line.setdefault(lid, []).append(bboxes[k])
            for pts in by_line.values():
                x0 = min(b[0] for b in pts)
                y0 = min(b[1] for b in pts)
                x1 = max(b[2] for b in pts)
                y1 = max(b[3] for b in pts)
                if x1 > x0 and y1 > y0:
                    rects.append(fitz.Rect(x0, y0, x1, y1))
            found_for_cand += 1
            pos = end
        if found_for_cand > 0:
            break
    return rects


def _dedupe_rects(rects: list[fitz.Rect]) -> list[fitz.Rect]:
    unique: list[fitz.Rect] = []
    for r in rects:
        if not any(
            abs(r.x0 - u.x0) < 2.0 and abs(r.y0 - u.y0) < 2.0 and abs(r.x1 - u.x1) < 2.0 and abs(r.y1 - u.y1) < 2.0
            for u in unique
        ):
            unique.append(r)
    return unique


def _detect_diagram_region(page: fitz.Page, query: str, answer: str) -> fitz.Rect | None:
    """Detect a flowchart/architecture diagram bounding box on the matched page when relevant."""
    wants_visual = bool(re.search(r"流程|架构|拓扑|图|步骤|分布|界面|示意", f"{query} {answer}"))
    page_rect = page.rect
    pw, ph = page_rect.width, page_rect.height

    # 1) Check explicit "流程图" / "架构图" / "示意图" label inside structured tables (e.g. page P33)
    label_hits = (
        page.search_for("流程图")
        or page.search_for("系统架构图")
        or page.search_for("架构图")
        or page.search_for("网络拓扑")
    )
    if label_hits and wants_visual:
        lbl = label_hits[0]
        # Look for an explicit section label below it (like "流程说明") to bound bottom
        below_hits = page.search_for("流程说明") or page.search_for("功能说明")
        y_top = max(55.0, lbl.y0 - 220.0)
        y_bot = min(ph - 55.0, lbl.y1 + 260.0)
        for bh in below_hits:
            if bh.y0 > lbl.y0 + 20:
                y_bot = min(ph - 55.0, bh.y0 - 10.0)
                break

        # Gather drawings + images inside this vertical band (to the right of label if label is on left column)
        min_x = lbl.x1 + 4.0 if lbl.x1 < pw * 0.35 else 40.0
        comp_rects: list[fitz.Rect] = []
        for img in page.get_images(full=True):
            for ir in page.get_image_rects(img[0]):
                if ir.y0 >= y_top - 40 and ir.y1 <= y_bot + 10 and ir.x0 >= min_x - 20 and ir.width > 20 and ir.height > 20:
                    comp_rects.append(ir)
        for d in page.get_drawings():
            r = d.get("rect")
            if not r:
                continue
            # Ignore huge outer table frames (>80% width)
            if r.width > pw * 0.78 or r.height > ph * 0.78:
                continue
            if r.y0 >= 55.0 and r.y1 <= y_bot + 6.0 and r.x0 >= min_x - 10 and r.width > 12 and r.height > 8:
                comp_rects.append(r)

        if comp_rects:
            ux0 = max(min_x, min(r.x0 for r in comp_rects) - 8.0)
            uy0 = max(55.0, min(r.y0 for r in comp_rects) - 8.0)
            ux1 = min(pw - 36.0, max(r.x1 for r in comp_rects) + 8.0)
            uy1 = min(y_bot, max(r.y1 for r in comp_rects) + 8.0)
            if ux1 - ux0 >= 80 and uy1 - uy0 >= 60:
                return fitz.Rect(ux0, uy0, ux1, uy1)

    # 2) General fallback: large embedded diagram image (excluding headers/footers)
    if wants_visual:
        img_rects: list[fitz.Rect] = []
        for img in page.get_images(full=True):
            for ir in page.get_image_rects(img[0]):
                if ir.y0 < 55.0 and ir.height < 60.0:
                    continue
                if ir.y1 > ph - 55.0 and ir.height < 60.0:
                    continue
                if ir.width >= 140.0 and ir.height >= 90.0:
                    img_rects.append(ir)
        if img_rects:
            # Pick largest diagram image
            largest = max(img_rects, key=lambda r: r.width * r.height)
            return fitz.Rect(largest.x0 - 4, largest.y0 - 4, largest.x1 + 4, largest.y1 + 4)

    return None


def locate_and_highlight_pdf(
    pdf_path: Path,
    content: str,
    page_start: int | None = None,
    page_end: int | None = None,
    query: str = "",
    answer: str = "",
    render_bytes: bool = False,
) -> dict[str, Any]:
    """Locate exact page and optionally burn crisp text highlights + diagram region frame."""
    phrases = select_highlight_targets(content, query=query, answer=answer)
    pdf = fitz.open(str(pdf_path))
    try:
        total_pages = len(pdf)
        if total_pages == 0:
            return {"matched_page": 1, "hit_count": 0, "has_diagram_box": False, "pdf_bytes": pdf.tobytes() if render_bytes else None}

        lo = max(1, (page_start or 1) - 1) if page_start else 1
        hi = min(total_pages, (page_end or page_start or total_pages) + 1) if page_start else total_pages

        page_hits: dict[int, tuple[int, list[fitz.Rect]]] = {}

        def _scan_page(pno: int) -> tuple[int, list[fitz.Rect]]:
            norm_stream, bboxes, line_ids = _build_page_char_stream(pdf[pno - 1])
            rects: list[fitz.Rect] = []
            matched_phrase_count = 0
            for ph in phrases:
                rlist = _match_phrase_in_stream(norm_stream, bboxes, line_ids, ph)
                if rlist:
                    matched_phrase_count += 1
                    rects.extend(rlist)
            return matched_phrase_count, _dedupe_rects(rects)

        if phrases:
            for pno in range(lo, hi + 1):
                mc, rects = _scan_page(pno)
                if rects:
                    page_hits[pno] = (mc, rects)

            # Fallback full-doc scan if shifted page numbers missed the window
            if not page_hits and (lo > 1 or hi < total_pages):
                for pno in range(1, total_pages + 1):
                    if lo <= pno <= hi:
                        continue
                    mc, rects = _scan_page(pno)
                    if rects:
                        page_hits[pno] = (mc, rects)
                        if len(page_hits) >= 2:
                            break

        if page_hits:
            # Prefer page matching the most distinct selected phrases, tie-break by total rects
            best_page = max(
                page_hits.keys(),
                key=lambda p: (page_hits[p][0], len(page_hits[p][1]), -abs(p - (page_start or p))),
            )
            total_hits = sum(len(v[1]) for v in page_hits.values())
        else:
            best_page = max(1, min(total_pages, page_start or 1))
            total_hits = 0

        diagram_rect = _detect_diagram_region(pdf[best_page - 1], query=query, answer=answer)

        if not render_bytes:
            return {
                "matched_page": best_page,
                "hit_count": total_hits,
                "has_diagram_box": diagram_rect is not None,
                "pdf_bytes": None,
            }

        # Burn crisp warm-yellow text highlights on matched pages
        for pno, (_, rects) in page_hits.items():
            page = pdf[pno - 1]
            for r in rects:
                annot = page.add_highlight_annot(r)
                annot.set_colors(stroke=(1.0, 0.90, 0.22))
                annot.set_opacity(0.45)
                annot.update()

        # Draw soft highlight frame around detected flowchart/diagram on best_page
        if diagram_rect is not None:
            page = pdf[best_page - 1]
            shape = page.new_shape()
            shape.draw_rect(diagram_rect)
            shape.finish(
                color=(0.15, 0.39, 0.92),
                fill=(0.93, 0.96, 1.0),
                fill_opacity=0.14,
                width=1.8,
                dashes="[5 3]",
            )
            shape.commit(overlay=True)

        return {
            "matched_page": best_page,
            "hit_count": total_hits,
            "has_diagram_box": diagram_rect is not None,
            "pdf_bytes": pdf.tobytes(),
        }
    finally:
        pdf.close()
