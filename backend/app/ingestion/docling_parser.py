"""Docling-based structured parser using iterate_items(), PyMuPDF page profiling, and python-pptx notes/logo dedup."""

from __future__ import annotations

import gc
import hashlib
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf as fitz
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.document import PictureItem, SectionHeaderItem, TableItem, TextItem
from pptx import Presentation

from app.ingestion.models import PageInfo, ParsedDocument, ParsedElement


class LocalDoclingParser:
    """Singleton-friendly parser wrapping Docling with bounded batching & segmented PDF parsing."""

    def __init__(
        self,
        do_ocr: bool = False,
        do_table_structure: bool = True,
        device: str = "cpu",
        num_threads: int = 4,
        batch_size: int = 2,
        page_chunk_size: int = 20,
    ) -> None:
        self.device = (device or "cpu").lower()
        self.page_chunk_size = max(5, int(page_chunk_size))
        dev_map = {
            "cpu": AcceleratorDevice.CPU,
            "cuda": AcceleratorDevice.CUDA,
            "mps": AcceleratorDevice.MPS,
            "auto": AcceleratorDevice.AUTO,
        }
        accel = AcceleratorOptions(
            num_threads=max(1, int(num_threads)),
            device=dev_map.get(self.device, AcceleratorDevice.CPU),
        )
        bs = max(1, int(batch_size))
        pdf_options = PdfPipelineOptions(
            do_ocr=do_ocr,
            do_table_structure=do_table_structure,
            accelerator_options=accel,
            layout_batch_size=bs,
            table_batch_size=bs,
            ocr_batch_size=bs,
            queue_max_size=max(4, bs * 2),
        )
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            }
        )

    def _release_memory(self) -> None:
        gc.collect()
        if self.device in ("cuda", "auto"):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _extract_doc_elements(
        self,
        doc: Any,
        pages: dict[int, PageInfo],
        seen_pages: set[int],
    ) -> list[ParsedElement]:
        out: list[ParsedElement] = []
        for item, level in doc.iterate_items():
            page_no: int | None = None
            prov = getattr(item, "prov", None)
            if prov and len(prov) > 0:
                page_no = getattr(prov[0], "page_no", None)
            if page_no is not None:
                seen_pages.add(page_no)
                pages.setdefault(page_no, PageInfo(page_no=page_no))

            if isinstance(item, PictureItem):
                # Language-agnostic layout-model visual figure detection (replaces regex/vector heuristics)
                if page_no is not None and prov:
                    bb = getattr(prov[0], "bbox", None)
                    pg = doc.pages.get(page_no) if hasattr(doc, "pages") else None
                    if bb is not None:
                        pw = float(pg.size.width) if pg and getattr(pg, "size", None) else 595.0
                        ph = float(pg.size.height) if pg and getattr(pg, "size", None) else 842.0
                        w = abs(float(bb.r) - float(bb.l))
                        h = abs(float(bb.t) - float(bb.b))
                        area_ratio = (w * h) / max(1.0, pw * ph)
                        # Filter out tiny header/footer logos (~0.4% area); keep real figures/diagrams (>= 6% area)
                        if area_ratio >= 0.06 and w >= 100.0 and h >= 70.0:
                            pinfo = pages.setdefault(page_no, PageInfo(page_no=page_no))
                            pinfo.is_vlm_candidate = True
                            if pinfo.page_type != "scan_image":
                                pinfo.page_type = "diagram"
            elif isinstance(item, TableItem):
                headers, rows = self._extract_table_grid(item, doc)
                if headers or rows:
                    out.append(
                        ParsedElement(
                            kind="table",
                            text="",
                            page_no=page_no,
                            table_headers=headers,
                            table_rows=rows,
                        )
                    )
            elif isinstance(item, SectionHeaderItem):
                txt = (getattr(item, "text", "") or "").strip()
                if txt:
                    out.append(
                        ParsedElement(
                            kind="heading",
                            text=txt,
                            page_no=page_no,
                            heading_level=getattr(item, "level", None) or max(1, level),
                        )
                    )
            elif isinstance(item, TextItem):
                txt = (getattr(item, "text", "") or "").strip()
                if txt:
                    out.append(
                        ParsedElement(
                            kind="text",
                            text=txt,
                            page_no=page_no,
                        )
                    )
        return out

    def parse(
        self,
        file_path: Path,
        extract_visual_profile: bool = True,
        progress_cb: Callable[[int, int, int], None] | None = None,
    ) -> ParsedDocument:
        """Parse a document. `progress_cb(done_pages, total_pages, next_segment_end)` is invoked (from the
        calling thread) before each Docling segment starts and once more after the last one finishes."""

        def _report(done: int, total: int, next_end: int) -> None:
            if progress_cb is None:
                return
            try:
                progress_cb(done, total, next_end)
            except Exception:
                pass

        ext = file_path.suffix.lower()
        if ext == ".md":
            return self._parse_markdown(file_path)

        pages: dict[int, PageInfo] = {}
        pptx_notes: dict[int, str] = {}
        page_count = 0

        if ext == ".pdf":
            page_count, pages = self._profile_pdf(file_path)
        elif ext == ".pptx":
            page_count, pages, pptx_notes = self._profile_pptx(
                file_path, extract_visual_profile=extract_visual_profile
            )

        # If PDF is 100% pure scan pages (all pages < 30 chars), skip heavy Docling layout run
        if ext == ".pdf" and page_count > 0 and all(p.page_type == "scan_image" for p in pages.values()):
            return ParsedDocument(
                file_name=file_path.name,
                file_ext=ext,
                page_count=page_count,
                elements=[],
                pages=pages,
            )

        elements: list[ParsedElement] = []
        seen_pages: set[int] = set()

        # Segment long PDFs (e.g. 147-page manuals) into bounded page chunks to cap RAM/VRAM strictly
        if ext == ".pdf" and page_count > self.page_chunk_size:
            for start_p in range(1, page_count + 1, self.page_chunk_size):
                end_p = min(page_count, start_p + self.page_chunk_size - 1)
                _report(start_p - 1, page_count, end_p)
                result = self._converter.convert(str(file_path), page_range=(start_p, end_p))
                elements.extend(self._extract_doc_elements(result.document, pages, seen_pages))
                del result
                self._release_memory()
            _report(page_count, page_count, page_count)
        else:
            # page_count == 0 (e.g. DOCX) signals "unknown size" to the progress tracker
            _report(0, page_count, page_count)
            try:
                result = self._converter.convert(str(file_path))
            except Exception as conv_err:
                if ext == ".pptx":
                    print(f"[WARN] Docling PPTX failed on {file_path.name} ({conv_err}), falling back to python-pptx extractor.")
                    return self._fallback_parse_pptx(file_path, pages, pptx_notes)
                raise
            elements.extend(self._extract_doc_elements(result.document, pages, seen_pages))
            del result
            self._release_memory()

        # Append PPTX speaker notes if extracted by python-pptx (FR-A4)
        if ext == ".pptx" and pptx_notes:
            for pno, note_txt in sorted(pptx_notes.items()):
                elements.append(
                    ParsedElement(
                        kind="note",
                        text=f"[演讲者备注] {note_txt}",
                        page_no=pno,
                    )
                )

        if page_count == 0:
            page_count = max(seen_pages) if seen_pages else 0

        return ParsedDocument(
            file_name=file_path.name,
            file_ext=ext,
            page_count=page_count,
            elements=elements,
            pages=pages,
        )

    @staticmethod
    def _extract_table_grid(item: TableItem, doc: Any) -> tuple[list[str], list[list[str]]]:
        try:
            df = item.export_to_dataframe(doc=doc)
            headers = [str(c).strip() for c in df.columns.tolist()]
            rows = [[str(v).strip() for v in row] for row in df.values.tolist()]
            # Handle multi-row headers where Docling outputs integer column names 0,1,2...
            if headers and all(re.fullmatch(r"\d+", h) for h in headers) and rows:
                headers = rows[0]
                rows = rows[1:]
            return headers, rows
        except Exception:
            # Fallback to raw markdown split if dataframe export fails
            md = item.export_to_markdown(doc=doc)
            lines = [ln.strip() for ln in md.splitlines() if ln.strip().startswith("|")]
            if len(lines) < 2:
                return [], []
            headers = [c.strip() for c in lines[0].strip("|").split("|")]
            rows = []
            for ln in lines[2:]:
                rows.append([c.strip() for c in ln.strip("|").split("|")])
            return headers, rows

    @staticmethod
    def _profile_pdf(file_path: Path) -> tuple[int, dict[int, PageInfo]]:
        """Lightweight PDF pre-profile: page count, clean title, and pure-scan detection only.
        Real figure/diagram detection is delegated to Docling's RT-DETR PictureItem layout model."""
        pages: dict[int, PageInfo] = {}
        doc = fitz.open(str(file_path))
        try:
            total = len(doc)
            for idx, page in enumerate(doc, start=1):
                text = (page.get_text("text") or "").strip()
                char_count = len(re.sub(r"\s+", "", text))
                has_images = len(page.get_images(full=False)) > 0
                has_drawings = len(page.get_drawings()) > 10

                page_type = "text"
                is_candidate = False
                if char_count < 30 and (has_images or has_drawings):
                    page_type = "scan_image"
                    is_candidate = True

                raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                clean_title = ""
                for ln in raw_lines[:4]:
                    cleaned = re.sub(r"^[\uf000-\uf8ff•·\-–—\s]+", "", ln).strip()
                    if len(cleaned) >= 2 and not re.fullmatch(r"[\d.]+", cleaned):
                        clean_title = cleaned[:80]
                        break
                pages[idx] = PageInfo(
                    page_no=idx,
                    page_title=clean_title,
                    page_type=page_type,
                    raw_char_count=char_count,
                    is_vlm_candidate=is_candidate,
                )
            return total, pages
        finally:
            doc.close()

    @staticmethod
    def detect_pdf_picture_pages(file_path: Path, page_chunk_size: int = 20, num_threads: int = 4) -> dict[int, PageInfo]:
        """Run fast layout-only Docling (no TableFormer/OCR) to find PictureItem diagram pages cleanly."""
        _, pages = LocalDoclingParser._profile_pdf(file_path)
        if not pages or all(p.page_type == "scan_image" for p in pages.values()):
            return pages
        layout_parser = LocalDoclingParser(
            do_ocr=False,
            do_table_structure=False,
            device="cpu",
            num_threads=num_threads,
            batch_size=2,
            page_chunk_size=page_chunk_size,
        )
        parsed = layout_parser.parse(file_path, extract_visual_profile=True)
        return parsed.pages

    @staticmethod
    def _profile_pptx(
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
                            except Exception:
                                pass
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
                            except Exception:
                                pass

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
                        except Exception:
                            pass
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
            except Exception:
                pass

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

    @staticmethod
    def _fallback_parse_pptx(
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

    @staticmethod
    def _parse_markdown(file_path: Path) -> ParsedDocument:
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
