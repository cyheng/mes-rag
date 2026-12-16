"""Docling-based structured parser using iterate_items(), PyMuPDF page profiling, and python-pptx notes/logo dedup."""

from __future__ import annotations

import gc
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf as fitz
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.document import PictureItem, SectionHeaderItem, TableItem, TextItem

from app.core.logging import get_logger
from app.ingestion.models import PageInfo, ParsedDocument, ParsedElement
from app.ingestion.pptx_profiler import fallback_parse_pptx, parse_markdown, profile_pptx

logger = get_logger(__name__)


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
            except Exception as exc:
                logger.debug("CUDA cache release skipped: %s", exc)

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
            except Exception as exc:
                logger.debug("Docling parse progress callback failed: %s", exc)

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
                    logger.warning(
                        "Docling PPTX failed on %s (%s), falling back to python-pptx extractor.",
                        file_path.name,
                        conv_err,
                    )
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
        return profile_pptx(file_path, extract_visual_profile=extract_visual_profile, skip_hidden=skip_hidden)

    @staticmethod
    def _fallback_parse_pptx(
        file_path: Path,
        pages: dict[int, PageInfo],
        pptx_notes: dict[int, str],
    ) -> ParsedDocument:
        return fallback_parse_pptx(file_path, pages, pptx_notes)

    @staticmethod
    def _parse_markdown(file_path: Path) -> ParsedDocument:
        return parse_markdown(file_path)
