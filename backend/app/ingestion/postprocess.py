"""Five engineering post-processing rules, industrial code tokenizer, and chunker."""

from __future__ import annotations

import re
import statistics
from typing import Any

from app.ingestion.models import ChunkDraft, PageInfo, ParsedDocument, ParsedElement

# Match isolated single spaces between CJK characters (preserve spaces around Latin/digits)
_RE_CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
# Match TOC dotted leader lines (e.g. "5.3 MES与自动化接口 ........ 105")
_RE_TOC_DOTS = re.compile(r"(\.{5,}|…{3,}|。{5,})")
# Numbered heading hierarchy reconstruction for PDF flattened headings
_RE_NUM_HEADING = re.compile(r"^(\d+(?:\.\d+){0,3})[\s、.．]+(.+)$")
_RE_CN_HEADING = re.compile(r"^([一二三四五六七八九十]+)[、.．\s]+(.+)$")
# Industrial codes / models / IPs / protocols / dot-separated material codes
_RE_CODE_TOKEN = re.compile(
    r"(?:"
    r"\b\d{1,3}(?:\.\d{1,3}){3}\b"                          # IPv4 e.g. 192.168.0.1
    r"|\b\d{2,}(?:\.\d{2,}){2,}\b"                          # Material code e.g. 01.61.04.0084548080
    r"|\b[A-Za-z][A-Za-z0-9]{0,11}[-_/][A-Za-z0-9][-A-Za-z0-9_/.]*\b"  # S7-300, PBA430-BB30, IF_MES_003
    r"|\b[A-Za-z]{2,12}\d+[A-Za-z0-9]*\b"                   # BOM000089, KCC150s, IP54, X80, RS232
    r"|\b\d+(?:\.\d+)?[xX×*]\d+(?:\.\d+)?(?:mm|cm|kg|g)?\b" # 762x12.7mm, 1280x1024
    r"|\b[A-Z]{2,8}\b"                                      # MES, SCADA, EBR, PEC, OEE, MTBF, RFID, PLC
    r"|φ\d+(?:-\d+)?mm?"                                    # φ406-1422mm
    r")"
)


def clean_chinese_text(text: str) -> str:
    """Rule 2a: remove spurious spaces between Chinese characters while keeping English spacing."""
    if not text:
        return ""
    lines = []
    for line in text.splitlines():
        cleaned = _RE_CJK_SPACE.sub("", line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def is_toc_noise(text: str) -> bool:
    """Rule 2b: detect TOC dotted leader tables or lines that pollute retrieval."""
    if not text:
        return True
    dot_matches = _RE_TOC_DOTS.findall(text)
    if len(dot_matches) >= 3:
        return True
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines:
        toc_lines = sum(1 for ln in lines if _RE_TOC_DOTS.search(ln))
        if toc_lines >= 2 and toc_lines / len(lines) >= 0.4:
            return True
    return False


def infer_heading_level(text: str, default_level: int | None = None) -> int | None:
    """Rule 3: reconstruct heading hierarchy from numbering patterns."""
    t = text.strip()
    m = _RE_NUM_HEADING.match(t)
    if m:
        depth = len(m.group(1).split("."))
        return min(depth, 4)
    if _RE_CN_HEADING.match(t):
        return 1
    return default_level


def extract_code_tokens(text: str) -> str:
    """Extract lowercase industrial identifiers/codes for exact whitespace BM25 matching."""
    if not text:
        return ""
    seen: set[str] = set()
    tokens: list[str] = []
    for m in _RE_CODE_TOKEN.findall(text):
        tok = m.strip().lower()
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return " ".join(tokens)


def rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    if not headers and not rows:
        return ""
    cols = max([len(headers)] + [len(r) for r in rows])
    hdr = [(headers[i] if i < len(headers) else "").replace("\n", " ").replace("|", "\\|").strip() for i in range(cols)]
    lines = [
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(["---"] * cols) + " |",
    ]
    for r in rows:
        cells = [(r[i] if i < len(r) else "").replace("\n", " ").replace("|", "\\|").strip() for i in range(cols)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _normalize_row(row: list[str]) -> list[str]:
    return [clean_chinese_text(c) for c in row]


def _headers_similar(h1: list[str], h2: list[str]) -> bool:
    if len(h1) != len(h2) or not h1:
        return False
    same = sum(1 for a, b in zip(h1, h2) if a.strip() == b.strip() and a.strip() != "")
    return same >= max(1, int(len(h1) * 0.6))


def _looks_like_data_row(row: list[str]) -> bool:
    """Heuristic: a continuation table's first row often starts with a number or data value rather than header words."""
    if not row:
        return False
    first = row[0].strip()
    if re.match(r"^\d+[\.．、]?$", first):
        return True
    header_words = ("序号", "名称", "房间", "岗位", "设备", "项目", "模块", "术语", "产品", "服务器", "编号")
    if any(w in " ".join(row) for w in header_words):
        return False
    return True


def merge_cross_page_tables(elements: list[ParsedElement]) -> list[ParsedElement]:
    """Rule 4: merge adjacent tables across consecutive pages when column count matches and no new heading intervenes."""
    merged: list[ParsedElement] = []
    for elem in elements:
        if elem.kind != "table" or not elem.table_rows:
            merged.append(elem)
            continue

        # Look back at last element (skip tiny caption/noise text if same/prev page)
        prev_idx: int | None = None
        for idx in range(len(merged) - 1, -1, -1):
            cand = merged[idx]
            if cand.kind == "heading":
                break
            if cand.kind == "table":
                prev_idx = idx
                break
            # Allow short table title / caption between split tables (e.g. "表7.4.1-1 配套硬件清单")
            if cand.kind == "text" and len(cand.text.strip()) <= 45:
                continue
            break

        if prev_idx is not None:
            prev = merged[prev_idx]
            prev_pages = prev.metadata.get("page_numbers") or ([prev.page_no] if prev.page_no else [])
            last_page = max(prev_pages) if prev_pages else None
            same_col_count = (
                prev.table_headers is not None
                and elem.table_headers is not None
                and len(prev.table_headers) == len(elem.table_headers)
                and len(prev.table_headers) >= 2
            )
            consecutive_page = (
                last_page is not None
                and elem.page_no is not None
                and elem.page_no in (last_page, last_page + 1)
            )
            if same_col_count and consecutive_page:
                # Merge rows into prev table
                new_rows = list(elem.table_rows)
                if not _headers_similar(prev.table_headers, elem.table_headers):
                    # Docling put first continuation data row as header -> prepend it as a data row
                    if _looks_like_data_row(elem.table_headers):
                        new_rows = [elem.table_headers] + new_rows
                prev.table_rows = (prev.table_rows or []) + new_rows
                if elem.page_no and elem.page_no not in prev_pages:
                    prev_pages.append(elem.page_no)
                prev.metadata["page_numbers"] = sorted(prev_pages)
                prev.text = rows_to_markdown(prev.table_headers, prev.table_rows)
                continue

        if elem.page_no and "page_numbers" not in elem.metadata:
            elem.metadata["page_numbers"] = [elem.page_no]
        merged.append(elem)

    return merged


def apply_postprocessing_and_chunk(
    parsed: ParsedDocument,
    max_chunk_chars: int = 900,
    chunk_overlap_chars: int = 120,
    max_table_rows_per_chunk: int = 24,
) -> list[ChunkDraft]:
    """Run cleaning, heading tree reconstruction, cross-page table merging, PPT shape detection, and chunking."""
    is_docx = parsed.file_ext.lower() == ".docx"
    is_pptx = parsed.file_ext.lower() == ".pptx"

    # Step 1: Clean elements & filter TOC noise
    cleaned_elements: list[ParsedElement] = []
    heading_stack: list[tuple[int, str]] = []
    page_text_lines: dict[int, list[str]] = {}

    for el in parsed.elements:
        if el.kind == "table":
            headers = _normalize_row(el.table_headers or [])
            rows = [_normalize_row(r) for r in (el.table_rows or [])]
            md = rows_to_markdown(headers, rows)
            if is_toc_noise(md):
                continue
            el.table_headers = headers
            el.table_rows = rows
            el.text = md
        else:
            el.text = clean_chinese_text(el.text)
            if not el.text or is_toc_noise(el.text):
                continue

        if el.page_no is not None and el.kind in ("text", "heading"):
            page_text_lines.setdefault(el.page_no, []).extend(el.text.splitlines())

        if el.kind == "heading":
            lvl = infer_heading_level(el.text, el.heading_level or 2) or 2
            el.heading_level = lvl
            while heading_stack and heading_stack[-1][0] >= lvl:
                heading_stack.pop()
            heading_stack.append((lvl, el.text[:80]))
            el.section_path = " > ".join(t for _, t in heading_stack)
        else:
            el.section_path = " > ".join(t for _, t in heading_stack)

        cleaned_elements.append(el)

    # Step 2: Rule 5 - Detect PPT shape-drawing fragmented pages (>15 short lines & median len < 6)
    if is_pptx:
        for page_no, lines in page_text_lines.items():
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if len(non_empty) > 15:
                med_len = statistics.median(len(ln) for ln in non_empty)
                if med_len < 6:
                    pinfo = parsed.pages.setdefault(page_no, PageInfo(page_no=page_no))
                    if pinfo.page_type == "text":
                        pinfo.page_type = "ppt_shape"
                    pinfo.is_vlm_candidate = True

    # Step 3: Rule 4 - Merge cross-page split tables
    cleaned_elements = merge_cross_page_tables(cleaned_elements)

    # Determine which pages are in "replace mode" (VLM replaces fragmented text)
    replaced_pages: set[int] = {
        pno
        for pno, pinfo in parsed.pages.items()
        if pinfo.vlm_parsed and pinfo.visual_text and pinfo.page_type in ("scan_image", "ppt_shape")
    }

    # Step 4: Build chunks
    chunks: list[ChunkDraft] = []

    def _format_locator(pages: list[int], section_path: str) -> tuple[str, str]:
        if is_docx:
            short_sec = section_path.split(" > ")[-1] if section_path else "正文"
            return "section", f"§{short_sec[:40]}"
        prefix = "Slide " if is_pptx else "P"
        if not pages:
            return ("slide" if is_pptx else "page"), f"{prefix}?"
        uniq = sorted(set(pages))
        if len(uniq) == 1:
            return ("slide" if is_pptx else "page"), f"{prefix}{uniq[0]}"
        return ("slide" if is_pptx else "page"), f"{prefix}{uniq[0]}-{uniq[-1]}"

    def _emit_chunk(
        chunk_type: str,
        content: str,
        section_path: str,
        pages: list[int],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        text_body = content.strip()
        if not text_body:
            return
        # Prepend section_path context for stronger semantic & BM25 recall
        header_prefix = f"[{section_path}]\n" if section_path and not text_body.startswith(f"[{section_path}]") else ""
        full_content = f"{header_prefix}{text_body}"
        loc_type, loc_label = _format_locator(pages, section_path)
        primary_page = pages[0] if pages else None
        pinfo = parsed.pages.get(primary_page) if primary_page is not None else None
        group_id = pinfo.group_id if pinfo else None
        img_path = pinfo.image_rel_path if pinfo else None

        chunks.append(
            ChunkDraft(
                chunk_index=len(chunks),
                chunk_type=chunk_type,
                content=full_content,
                code_tokens=extract_code_tokens(full_content),
                section_path=section_path,
                locator_type=loc_type,
                locator_label=loc_label,
                page_numbers=sorted(set(pages)),
                primary_page_no=primary_page,
                group_id=group_id,
                image_rel_path=img_path,
                metadata=metadata or {},
            )
        )

    # Accumulate narrative text within same section/page window
    buf_texts: list[str] = []
    buf_pages: list[int] = []
    buf_section: str = ""
    buf_len = 0

    def _flush_text() -> None:
        nonlocal buf_texts, buf_pages, buf_section, buf_len
        if not buf_texts:
            return
        combined = "\n".join(buf_texts)
        if len(combined) <= max_chunk_chars:
            _emit_chunk("text", combined, buf_section, buf_pages)
        else:
            # Split long narrative with overlap
            start = 0
            while start < len(combined):
                end = min(len(combined), start + max_chunk_chars)
                piece = combined[start:end]
                _emit_chunk("text", piece, buf_section, buf_pages)
                if end >= len(combined):
                    break
                start = max(start + 1, end - chunk_overlap_chars)
        buf_texts = []
        buf_pages = []
        buf_len = 0

    for el in cleaned_elements:
        if el.page_no in replaced_pages and el.kind != "table":
            # Replace mode: drop fragmented/garbage text on scan or PPT shape pages when VLM succeeded
            continue

        if el.kind == "table" and el.table_rows is not None:
            _flush_text()
            pages = el.metadata.get("page_numbers") or ([el.page_no] if el.page_no else [])
            headers = el.table_headers or []
            rows = el.table_rows
            if len(rows) <= max_table_rows_per_chunk:
                _emit_chunk(
                    "table",
                    rows_to_markdown(headers, rows),
                    el.section_path,
                    pages,
                    metadata={"table_rows": len(rows), "table_cols": len(headers)},
                )
            else:
                # Split very large tables by row windows while repeating headers
                for i in range(0, len(rows), max_table_rows_per_chunk):
                    part_rows = rows[i : i + max_table_rows_per_chunk]
                    _emit_chunk(
                        "table",
                        rows_to_markdown(headers, part_rows),
                        el.section_path,
                        pages,
                        metadata={
                            "table_rows": len(part_rows),
                            "table_cols": len(headers),
                            "table_part": f"{i + 1}-{i + len(part_rows)}/{len(rows)}",
                        },
                    )
            continue

        # Narrative heading / text / note
        if el.kind == "heading":
            _flush_text()
            buf_section = el.section_path
            if el.page_no is not None:
                buf_pages.append(el.page_no)
            buf_texts.append(el.text)
            buf_len += len(el.text)
            continue

        # Flush if section changed or buffer exceeds limit (or slide changed on PPTX with different group)
        same_section = (el.section_path == buf_section)
        if not same_section or (buf_len + len(el.text) > max_chunk_chars and buf_len > 150):
            _flush_text()
            buf_section = el.section_path

        buf_texts.append(el.text)
        buf_len += len(el.text)
        if el.page_no is not None:
            buf_pages.append(el.page_no)

    _flush_text()

    # Step 5: Emit visual chunks from VLM-parsed pages
    for page_no in sorted(parsed.pages.keys()):
        pinfo = parsed.pages[page_no]
        if pinfo.vlm_parsed and pinfo.visual_text:
            sec = pinfo.page_title or f"图示页 {page_no}"
            _emit_chunk(
                "visual",
                pinfo.visual_text,
                sec,
                [page_no],
                metadata={
                    "page_type": pinfo.page_type,
                    "vlm_mode": "replace" if page_no in replaced_pages else "coexist",
                    "triage_reason": pinfo.vlm_triage_reason,
                },
            )

    return chunks
