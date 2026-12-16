"""End-to-end single-document ingestion pipeline with SHA-256 dedup, failure isolation, profiling, and quota guard."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import math
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import torch

from app.core.config import AppSettings, get_settings
from app.core.db import run_db
from app.core.logging import get_logger
from app.llm_gateway.model_gateway import ModelGateway, QuotaExceededError
from app.repositories import ingestion_repository as ingest_repo

logger = get_logger(__name__)
from app.ingestion.docling_parser import LocalDoclingParser
from app.ingestion.postprocess import apply_postprocessing_and_chunk
from app.ingestion.renderer import PageRenderer
from app.ingestion.vlm_pipeline import run_two_stage_vlm

# on_progress(stage, fraction_of_ingest_file_work in [0, 1], detail) -> awaitable
ProgressCallback = Callable[[str, float, dict[str, Any]], Awaitable[None]]

# Share of ingest_file()'s own work assigned to each sub-stage (start, end), used to drive a smooth progress bar.
PROGRESS_SPANS: dict[str, tuple[float, float]] = {
    "parsing": (0.02, 0.50),
    "rendering": (0.50, 0.56),
    "vlm_triage": (0.56, 0.64),
    "vlm_extract": (0.64, 0.80),
    "chunking": (0.80, 0.82),
    "embedding": (0.82, 0.96),
    "indexing": (0.96, 1.00),
}


def _span(stage: str, sub_fraction: float = 0.0) -> float:
    lo, hi = PROGRESS_SPANS[stage]
    return lo + (hi - lo) * max(0.0, min(1.0, sub_fraction))


class ParseProgressTracker:
    """Bridges Docling segment callbacks (worker thread) to an event-loop ticker.

    The parser thread calls `update(done_pages, total_pages, next_segment_end)`; the ticker reads `fraction()`,
    which is the real completed share plus an asymptotic creep inside the current segment window (estimated from
    the observed seconds-per-page), so the bar keeps moving even during a single long Docling convert() call.
    """

    CREEP_CAP = 0.9  # never creep past 90% of the in-flight segment window

    def __init__(self, default_sec_per_page: float = 1.5, unknown_size_sec: float = 30.0) -> None:
        self.default_sec_per_page = default_sec_per_page
        self.unknown_size_sec = unknown_size_sec
        now = time.perf_counter()
        self._t0 = now
        # Single tuple assignment keeps cross-thread reads consistent under the GIL
        self._state: tuple[int, int, int, float] | None = None  # (done, total, next_end, segment_started_at)

    def update(self, done: int, total: int, next_end: int) -> None:
        self._state = (int(done), int(total), int(next_end), time.perf_counter())

    def fraction(self, now: float | None = None) -> float:
        st = self._state
        if st is None:
            return 0.0
        done, total, next_end, seg_t = st
        now = time.perf_counter() if now is None else now
        elapsed = max(0.0, now - seg_t)
        if total <= 0:
            # Unknown page count (e.g. DOCX): pure time-based creep
            return self.CREEP_CAP * (1.0 - math.exp(-elapsed / self.unknown_size_sec))
        base = min(1.0, done / total)
        window_pages = max(0, min(total, next_end) - done)
        if window_pages <= 0:
            return base
        sec_per_page = (seg_t - self._t0) / done if done > 0 else self.default_sec_per_page
        expected = max(2.0, sec_per_page * window_pages)
        creep = (window_pages / total) * self.CREEP_CAP * (1.0 - math.exp(-elapsed / expected))
        return min(1.0, base + creep)

    def progress_text(self) -> str:
        st = self._state
        if st is None:
            return ""
        done, total, next_end, _ = st
        if total <= 0:
            return ""
        if done >= total:
            return f"共 {total} 页"
        if done == 0 and next_end >= total:
            return f"共 {total} 页"
        return f"第 {done + 1}-{min(total, next_end)} / {total} 页"


@dataclass
class IngestResult:
    doc_id: str | None
    file_name: str
    status: str  # ready / skipped / needs_vlm / failed / quota_stopped
    chunk_count: int = 0
    page_count: int = 0
    vlm_pages_used: int = 0
    elapsed_sec: float = 0.0
    error: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)


def normalize_doc_key(rel_path: str | None, file_name: str) -> str:
    """Stable logical document identity used for v1 -> v2 incremental versioning."""
    raw = (rel_path or file_name or "").replace("\\", "/").strip("/")
    return raw.lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _proc_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def _gpu_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return 0.0


class IngestionPipeline:
    def __init__(
        self,
        settings: AppSettings | None = None,
        gateway: ModelGateway | None = None,
        parser: LocalDoclingParser | None = None,
        use_batch_db_insert: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or ModelGateway(self.settings)
        self.parser = parser or LocalDoclingParser(
            do_ocr=self.settings.parser.docling_do_ocr,
            do_table_structure=self.settings.parser.docling_do_table_structure,
            device=self.settings.parser.docling_device,
            num_threads=self.settings.parser.docling_num_threads,
            batch_size=self.settings.parser.docling_batch_size,
            page_chunk_size=self.settings.parser.docling_page_chunk_size,
        )
        self.renderer = PageRenderer(self.settings.parser.libreoffice_bin)
        self.use_batch_db_insert = use_batch_db_insert

    async def ingest_file(
        self,
        file_path: Path,
        category: str = "MES",
        rel_path: str | None = None,
        vlm_enabled: bool = True,
        vlm_budget_limit: int = 10,
        render_all_candidates: bool = True,
        force: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> IngestResult:
        t0 = time.perf_counter()

        async def _report(stage: str, fraction: float, progress_text: str = "", **extra: Any) -> None:
            if on_progress is None:
                return
            detail: dict[str, Any] = dict(extra)
            if progress_text:
                detail["progress_text"] = progress_text
            try:
                await on_progress(stage, max(0.0, min(1.0, fraction)), detail)
            except Exception as exc:
                logger.debug("Ingestion progress callback failed at stage %s: %s", stage, exc)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        file_path = file_path.resolve()
        rel_str = rel_path or file_path.name
        doc_key = normalize_doc_key(rel_str, file_path.name)
        file_hash = sha256_file(file_path)
        file_size = file_path.stat().st_size
        timings: dict[str, Any] = {"size_mb": round(file_size / (1024 * 1024), 2)}

        # 1. SHA-256 dedup + Logical doc_key versioning (v1 -> v2 soft-archiving on atomic commit)
        doc_id, is_reingest, prev_status, skipped_pages = await run_db(
            ingest_repo.prepare_document_row,
            self.settings.psycopg_dsn,
            file_hash=file_hash,
            file_name=file_path.name,
            rel_str=rel_str,
            source_abs_path=str(file_path),
            category=category,
            file_ext=file_path.suffix.lower(),
            file_size=file_size,
            vlm_enabled=vlm_enabled,
            vlm_budget_limit=vlm_budget_limit,
            parser_provider=self.settings.parser.provider,
            doc_key=doc_key,
            force=force,
        )
        if skipped_pages is not None:
            return IngestResult(
                doc_id=doc_id,
                file_name=file_path.name,
                status="skipped",
                page_count=skipped_pages,
                elapsed_sec=round(time.perf_counter() - t0, 2),
                timings=timings,
            )

        try:
            # 2. Structural parse (in background thread so FastAPI event loop stays responsive)
            t_parse = time.perf_counter()
            await _report("parsing", _span("parsing"))
            tracker = ParseProgressTracker()
            stop_tick = asyncio.Event()

            async def _tick_parse() -> None:
                while not stop_tick.is_set():
                    try:
                        await asyncio.wait_for(stop_tick.wait(), timeout=1.5)
                    except asyncio.TimeoutError:
                        await _report("parsing", _span("parsing", tracker.fraction()), tracker.progress_text())

            ticker = asyncio.create_task(_tick_parse()) if on_progress is not None else None
            try:
                parsed = await asyncio.to_thread(
                    self.parser.parse,
                    file_path,
                    (vlm_enabled or render_all_candidates),
                    tracker.update,
                )
            finally:
                if ticker is not None:
                    # Graceful stop (not cancel) so an in-flight progress write is never torn mid-update
                    stop_tick.set()
                    await ticker
            timings["parse_sec"] = round(time.perf_counter() - t_parse, 3)
            await _report("parsing", _span("parsing", 1.0), f"共 {parsed.page_count} 页" if parsed.page_count else "")

            # 3. Office preview PDF cache + candidate page rendering (single LibreOffice pass for PPTX/DOCX)
            t_render = time.perf_counter()
            await _report("rendering", _span("rendering"))
            ext_lower = file_path.suffix.lower()
            cached_pdf: Path | None = None
            if ext_lower in (".pptx", ".docx", ".ppt", ".doc"):
                dest_pdf = self.settings.storage_root / "docs" / doc_id / "preview.pdf"
                try:
                    if not (dest_pdf.is_file() and dest_pdf.stat().st_size > 0):
                        await asyncio.to_thread(self.renderer.convert_office_to_pdf, file_path, dest_pdf)
                    if dest_pdf.is_file() and dest_pdf.stat().st_size > 0:
                        cached_pdf = dest_pdf
                except Exception as conv_err:
                    logger.warning("Office preview PDF generation skipped for %s: %s", file_path.name, conv_err)

            candidate_pages = [p.page_no for p in parsed.pages.values() if p.is_vlm_candidate]
            if render_all_candidates and candidate_pages and ext_lower in (".pdf", ".pptx"):
                max_render = max(vlm_budget_limit * 3, 24)
                pages_to_render = sorted(candidate_pages)[:max_render]
                out_dir = self.settings.storage_root / "docs" / doc_id / "pages"
                await _report("rendering", _span("rendering", 0.3), f"渲染 {len(pages_to_render)} 个候选页")
                try:
                    rendered_map = await asyncio.to_thread(
                        self.renderer.render_document_pages,
                        file_path,
                        pages_to_render,
                        out_dir,
                        160,
                        cached_pdf,
                    )
                    for pno, (hd_path, thumb_path) in rendered_map.items():
                        pinfo = parsed.pages[pno]
                        pinfo.image_rel_path = str(hd_path.relative_to(self.settings.storage_root)).replace("\\", "/")
                        pinfo.thumb_rel_path = str(thumb_path.relative_to(self.settings.storage_root)).replace("\\", "/")
                except Exception as render_err:
                    logger.warning("Page rendering skipped for %s: %s", file_path.name, render_err)
            timings["render_sec"] = round(time.perf_counter() - t_render, 3)
            await _report("rendering", _span("rendering", 1.0))

            # 4. Two-stage VLM
            t_vlm = time.perf_counter()
            vlm_used = 0
            if vlm_enabled and vlm_budget_limit > 0:
                await run_db(self._update_doc_status, doc_id, "vlm_processing")

                async def _on_vlm(phase: str, done: int, total: int) -> None:
                    stage = "vlm_triage" if phase == "triage" else "vlm_extract"
                    label = "筛选" if phase == "triage" else "精读"
                    sub = (done / total) if total > 0 else 1.0
                    await _report(stage, _span(stage, sub), f"{label} {done}/{total} 页")

                vlm_used = await run_two_stage_vlm(
                    gateway=self.gateway,
                    pages=parsed.pages,
                    storage_root=self.settings.storage_root,
                    budget_limit=vlm_budget_limit,
                    on_progress=_on_vlm,
                )
            timings["vlm_sec"] = round(time.perf_counter() - t_vlm, 3)

            # 5. Post-processing & chunking
            t_chunk = time.perf_counter()
            await _report("chunking", _span("chunking"))
            chunks = apply_postprocessing_and_chunk(parsed)
            timings["chunk_sec"] = round(time.perf_counter() - t_chunk, 3)

            if not chunks:
                # Pure scan PDF with VLM disabled -> gracefully mark needs_vlm instead of hard failure
                is_pure_scan = parsed.page_count > 0 and any(p.page_type == "scan_image" for p in parsed.pages.values())
                if is_pure_scan and not vlm_enabled:
                    await run_db(
                        self._update_doc_status,
                        doc_id,
                        "needs_vlm",
                        f"纯图/扫描版文档（共 {parsed.page_count} 页无文字层），开启 VLM 看图即可提取入库",
                        parsed.page_count,
                    )
                    timings["rss_mb"] = _proc_rss_mb()
                    timings["vram_mb"] = _gpu_vram_mb()
                    return IngestResult(
                        doc_id=doc_id,
                        file_name=file_path.name,
                        status="needs_vlm",
                        page_count=parsed.page_count,
                        elapsed_sec=round(time.perf_counter() - t0, 2),
                        timings=timings,
                    )
                raise RuntimeError("Parsed 0 valid chunks from document.")

            # 6. Batch Embedding (clip to 4500 chars to stay safely inside 8192 token limit)
            await run_db(self._update_doc_status, doc_id, "embedding")
            t_emb = time.perf_counter()
            embed_texts = [c.content[:4500] for c in chunks]
            await _report("embedding", _span("embedding"), f"0/{len(embed_texts)} 切片")

            async def _on_embed(done: int, total: int) -> None:
                await _report("embedding", _span("embedding", done / max(1, total)), f"{done}/{total} 切片")

            embed_res = await self.gateway.embed(
                embed_texts, role="embedding", scene="ingest_embed", on_batch_done=_on_embed
            )
            timings["embed_sec"] = round(time.perf_counter() - t_emb, 3)
            timings["embed_tokens"] = embed_res.prompt_tokens

            if len(embed_res.vectors) != len(chunks):
                raise RuntimeError(f"Embedding count mismatch: {len(embed_res.vectors)} vs {len(chunks)}")

            # 7. Atomic transaction commit to ParadeDB
            t_db = time.perf_counter()
            await _report("indexing", _span("indexing"), f"写入 {len(chunks)} 切片")
            page_rows = [
                (
                    doc_id,
                    p.page_no,
                    p.page_title[:250],
                    p.group_id,
                    p.page_type,
                    p.raw_char_count,
                    p.is_vlm_candidate,
                    p.vlm_triage_keep,
                    p.vlm_triage_reason,
                    p.vlm_parsed,
                    p.thumb_rel_path,
                    p.image_rel_path,
                )
                for pno in sorted(parsed.pages.keys())
                for p in [parsed.pages[pno]]
            ]
            chunk_rows = [
                (
                    doc_id,
                    ch.chunk_index,
                    ch.chunk_type,
                    ch.content,
                    ch.code_tokens,
                    ch.section_path,
                    ch.locator_type,
                    ch.locator_label,
                    ch.page_numbers,
                    ch.primary_page_no,
                    ch.group_id,
                    ch.image_rel_path,
                    category,
                    json.dumps(ch.metadata, ensure_ascii=False),
                    "[" + ",".join(f"{x:.6f}" for x in vec) + "]",
                )
                for ch, vec in zip(chunks, embed_res.vectors)
            ]

            await run_db(
                ingest_repo.commit_ingested_document_atomic,
                self.settings.psycopg_dsn,
                doc_id=doc_id,
                doc_key=doc_key,
                is_reingest=is_reingest,
                use_batch_db_insert=self.use_batch_db_insert,
                page_rows=page_rows,
                chunk_rows=chunk_rows,
                page_count=parsed.page_count,
                vlm_used=vlm_used,
            )
            timings["db_sec"] = round(time.perf_counter() - t_db, 3)

            del parsed
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            timings["rss_mb"] = _proc_rss_mb()
            timings["vram_mb"] = _gpu_vram_mb()
            elapsed_total = round(time.perf_counter() - t0, 2)

            metrics_payload = {
                "total_ms": int(round(elapsed_total * 1000)),
                "parse_ms": int(round(timings.get("parse_sec", 0) * 1000)),
                "render_ms": int(round(timings.get("render_sec", 0) * 1000)),
                "vlm_ms": int(round(timings.get("vlm_sec", 0) * 1000)),
                "chunk_ms": int(round(timings.get("chunk_sec", 0) * 1000)),
                "embed_ms": int(round(timings.get("embed_sec", 0) * 1000)),
                "db_ms": int(round(timings.get("db_sec", 0) * 1000)),
                "rss_mb": timings["rss_mb"],
                "vram_mb": timings["vram_mb"],
                "embed_tokens": timings.get("embed_tokens", 0),
            }

            await run_db(ingest_repo.save_ingest_metrics, self.settings.psycopg_dsn, doc_id, metrics_payload)
            await _report("indexing", 1.0, f"写入 {len(chunks)} 切片")

            return IngestResult(
                doc_id=doc_id,
                file_name=file_path.name,
                status="ready",
                chunk_count=len(chunks),
                page_count=len(page_rows),
                vlm_pages_used=vlm_used,
                elapsed_sec=elapsed_total,
                timings=timings,
            )

        except QuotaExceededError as qerr:
            if not (is_reingest and prev_status == "ready"):
                await run_db(self._update_doc_status, doc_id, "failed", f"QUOTA_EXCEEDED: {str(qerr)[:400]}")
            raise
        except Exception as exc:
            if not (is_reingest and prev_status == "ready"):
                await run_db(self._update_doc_status, doc_id, "failed", str(exc)[:1000])
            gc.collect()
            timings["rss_mb"] = _proc_rss_mb()
            timings["vram_mb"] = _gpu_vram_mb()
            return IngestResult(
                doc_id=doc_id,
                file_name=file_path.name,
                status="failed",
                elapsed_sec=round(time.perf_counter() - t0, 2),
                error=str(exc),
                timings=timings,
            )

    def _update_doc_status(
        self,
        doc_id: str,
        status: str,
        error_message: str | None = None,
        page_count: int | None = None,
    ) -> None:
        ingest_repo.update_document_status(
            self.settings.psycopg_dsn,
            doc_id,
            status,
            error_message=error_message,
            page_count=page_count,
        )
