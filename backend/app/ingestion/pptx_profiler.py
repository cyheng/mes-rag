"""PPTX slide visual profiling, resilient python-pptx fallback extraction, and Markdown parsing."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pptx import Presentation

from app.core.logging import get_logger
from app.ingestion.models import PageInfo, ParsedDocument, ParsedElement

logger = get_logger(__name__)


def profile_pptx(
    file_path: Path, extract_visual_profile: bool = True, skip_hidden: bool = True
) -> tuple[int, dict[int, PageInfo], dict[int, str]]:
    """Profile visible PPTX slides: detect pictures (including inside groups), vector diagrams, SmartArt/charts, notes."""
    prs = Presentation(str(file_path))
    visible_slides = [
        s for s in prs.slides
        if not (skip_hidden and s._element.get("show") == "0")
    ]
    if not visible_slides:
        visible_slides = list(prs.slides)
    total = len(visible_slides)
    slide_w = float(prs.slide_width or 1)
    slide_h = float(prs.slide_height or 1)
    slide_area = max(1.0, slide_w * slide_h)

    # First pass: recursively scan pictures (including inside GROUP shapes) + vector diagram geometry
    img_hash_counts: Counter[str] = Counter()
    slide_imgs: dict[int, list[tuple[str, float]]] = {}
    slide_geom: dict[int, dict[str, int]] = {}
    if extract_visual_profile:
        for idx, slide in enumerate(visible_slides, start=1):
            seen_on_slide: set[str] = set()
            entries: list[tuple[str, float]] = []
            geom = {"auto": 0, "conn": 0, "grp": 0, "chart": 0, "smartart": 0}

            def _walk_shapes(shapes: Any) -> None:
                for shape in shapes:
                    stype = int(shape.shape_type) if shape.shape_type is not None else -1
                    if stype == 6:  # MSO_SHAPE_TYPE.GROUP
                        geom["grp"] += 1
                        try:
                            _walk_shapes(shape.shapes)
                        except Exception as exc:
                            logger.debug("Skipping unreadable PPTX group shapes on slide %d: %s", idx, exc)
                    elif stype == 13:  # MSO_SHAPE_TYPE.PICTURE
                        try:
                            blob = shape.image.blob
                            sample = blob if len(blob) <= 8192 else (blob[:4096] + blob[-4096:])
                            h = f"{len(blob)}:{hashlib.sha1(sample).hexdigest()[:16]}"
                            area_ratio = float((shape.width or 0) * (shape.height or 0)) / slide_area
                            entries.append((h, area_ratio))
                            if h not in seen_on_slide:
                                img_hash_counts[h] += 1
                                seen_on_slide.add(h)
                        except Exception:
                            continue
                    elif stype in (1, 7):  # AUTO_SHAPE / FREEFORM
                        geom["auto"] += 1
                    elif stype == 9:  # LINE / CONNECTOR
                        geom["conn"] += 1
                    elif stype in (3, 12):  # CHART / EMBEDDED_OLE_OBJECT
                        geom["chart"] += 1
                    else:
                        try:
                            if "dgm:relIds" in getattr(shape._element, "xml", ""):
                                geom["smartart"] += 1
                        except Exception as exc:
                            logger.debug("PPTX SmartArt XML probe failed on slide %d: %s", idx, exc)

            _walk_shapes(slide.shapes)
            slide_imgs[idx] = entries
            slide_geom[idx] = geom

    logo_threshold = max(3, int(total * 0.25))
    template_hashes = {h for h, cnt in img_hash_counts.items() if cnt >= logo_threshold}

    pages: dict[int, PageInfo] = {}
    notes_map: dict[int, str] = {}
    prev_norm_title = ""
    current_group_idx = 0

    for idx, slide in enumerate(visible_slides, start=1):
        # Safely extract title (handles PlaceholderPicture / PlaceholderGraphicFrame & whitespace-only titles)
        title_text = ""
        title_shape = slide.shapes.title
        if title_shape is not None and getattr(title_shape, "has_text_frame", False):
            t_lines = [ln.strip() for ln in (title_shape.text_frame.text or "").splitlines() if ln.strip()]
            if t_lines:
                title_text = t_lines[0][:80]

        # Count text chars (including grouped shapes) & fallback title
        all_texts: list[str] = []

        def _collect_texts(shapes: Any) -> None:
            for shape in shapes:
                if getattr(shape, "shape_type", None) == 6:
                    try:
                        _collect_texts(shape.shapes)
                    except Exception as exc:
                        logger.debug("Skipping unreadable PPTX group text on slide %d: %s", idx, exc)
                elif getattr(shape, "has_text_frame", False):
                    t = (shape.text_frame.text or "").strip()
                    if t:
                        all_texts.append(t)

        _collect_texts(slide.shapes)
        if not title_text and all_texts:
            # Prefer the first meaningful non-numeric line as slide title
            for cand in all_texts:
                fb_lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
                for ln in fb_lines:
                    if len(ln) >= 2 and not re.fullmatch(r"[\d.\-/]+", ln):
                        title_text = ln[:80]
                        break
                if title_text:
                    break
        char_count = sum(len(re.sub(r"\s+", "", t)) for t in all_texts)

        # Group consecutive slides sharing the same normalized title (FR-A5)
        norm_title = re.sub(r"[\s\-—_：:（()）\d]+$", "", title_text).strip()
        if norm_title and norm_title == prev_norm_title:
            group_id = f"g{current_group_idx:03d}"
        else:
            current_group_idx += 1
            group_id = f"g{current_group_idx:03d}" if norm_title else None
            prev_norm_title = norm_title

        # Speaker notes (FR-A4)
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                nt = (slide.notes_slide.notes_text_frame.text or "").strip()
                if nt:
                    notes_map[idx] = nt
        except Exception as exc:
            logger.debug("Skipping unreadable PPTX notes on slide %d: %s", idx, exc)

        # Language-agnostic structural visual detection:
        # 1) Single non-template image >= 10% area (inside groups too)
        # 2) Multiple non-template images whose combined area >= 12%
        # 3) Embedded Chart / SmartArt / OLE diagram
        # 4) Native PowerPoint vector architecture/flowchart (>= 6 AutoShapes + connectors)
        imgs = slide_imgs.get(idx, [])
        geom = slide_geom.get(idx, {})
        has_single_pic = any(
            (h not in template_hashes and 0.10 <= ratio <= 0.92)
            for h, ratio in imgs
        )
        has_multi_pic = (
            sum(ratio for h, ratio in imgs if h not in template_hashes and 0.005 <= ratio <= 0.92) >= 0.12
        )
        has_chart_or_smartart = (geom.get("chart", 0) >= 1 or geom.get("smartart", 0) >= 1)
        has_vector_diagram = (geom.get("auto", 0) + geom.get("conn", 0)) >= 6
        is_candidate = has_single_pic or has_multi_pic or has_chart_or_smartart or has_vector_diagram

        if has_vector_diagram or has_chart_or_smartart:
            page_type = "diagram"
        elif is_candidate:
            page_type = "mixed"
        else:
            page_type = "text"

        pages[idx] = PageInfo(
            page_no=idx,
            page_title=title_text,
            group_id=group_id,
            page_type=page_type,
            raw_char_count=char_count,
            is_vlm_candidate=is_candidate,
        )

    return total, pages, notes_map


def fallback_parse_pptx(
    file_path: Path,
    pages: dict[int, PageInfo],
    pptx_notes: dict[int, str],
) -> ParsedDocument:
    """Resilient python-pptx fallback when Docling SimplePipeline fails on malformed PPTX XML shapes."""
    prs = Presentation(str(file_path))
    elements: list[ParsedElement] = []
    for idx, slide in enumerate(prs.slides, start=1):
        pinfo = pages.setdefault(idx, PageInfo(page_no=idx))
        if pinfo.page_title:
            elements.append(ParsedElement(kind="heading", text=pinfo.page_title, page_no=idx, heading_level=2))
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                try:
                    tbl = shape.table
                    rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
                    if rows:
                        elements.append(
                            ParsedElement(
                                kind="table",
                                text="",
                                page_no=idx,
                                table_headers=rows[0],
                                table_rows=rows[1:],
                            )
                        )
                except Exception:
                    continue
            elif getattr(shape, "has_text_frame", False):
                txt = (shape.text_frame.text or "").strip()
                if txt and txt != pinfo.page_title:
                    elements.append(ParsedElement(kind="text", text=txt, page_no=idx))
        if idx in pptx_notes:
            elements.append(ParsedElement(kind="note", text=f"[演讲者备注] {pptx_notes[idx]}", page_no=idx))
    return ParsedDocument(
        file_name=file_path.name,
        file_ext=".pptx",
        page_count=len(prs.slides),
        elements=elements,
        pages=pages,
    )


def parse_markdown(file_path: Path) -> ParsedDocument:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    elements: list[ParsedElement] = []
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        if buf:
            elements.append(ParsedElement(kind="text", text="\n".join(buf), page_no=1))
            buf = []

    for line in raw.splitlines():
        m = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if m:
            _flush()
            elements.append(
                ParsedElement(
                    kind="heading",
                    text=m.group(2).strip(),
                    page_no=1,
                    heading_level=len(m.group(1)),
                )
            )
        else:
            buf.append(line)
    _flush()
    return ParsedDocument(
        file_name=file_path.name,
        file_ext=".md",
        page_count=1,
        elements=elements,
        pages={1: PageInfo(page_no=1, raw_char_count=len(raw))},
    )
