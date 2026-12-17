"""Document preview, PDF highlight location, page rendering, and VLM page analysis routes."""

from __future__ import annotations

import asyncio
import mimetypes
import time
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse, Response

from app.api.deps import (
    apply_dispatch_headers,
    aresolve_doc_source_file,
    ensure_preview_pdf,
    get_app_settings,
    get_gateway,
    load_chunk_for_highlight,
    process_uploaded_batch,
    run_lightweight_vlm_backfill,
)
from app.core.config import AppSettings
from app.core.db import run_db
from app.ingestion.highlighter import locate_and_highlight_pdf
from app.ingestion.postprocess import extract_code_tokens
from app.ingestion.preview import libreoffice_lock as preview_libreoffice_lock
from app.ingestion.renderer import PageRenderer
from app.ingestion.vlm_pipeline import HD_EXTRACT_PROMPT, _encode_image_data_url, backfill_document_vlm
from app.llm_gateway.model_gateway import ModelGateway
from app.repositories import document_repository as doc_repo
from app.repositories import settings_repository as settings_repo
from app.repositories import task_repository as task_repo
from app.repositories.common import RecordNotFoundError
from app.schemas.documents import (
    DocumentPagesResponse,
    DocumentPreviewResponse,
    LocateHighlightResponse,
    ManualPageVlmResponse,
    RefreshDiagramsResponse,
    RenderPagesResponse,
    RunVlmResponse,
)
from app.studio.summarizer import generate_document_preview
from app.workers.dispatcher import QueueUnavailableError, dispatch_arq_job
from app.workers.progress import acreate_job_record

router = APIRouter(tags=["document-viewer"])


@router.get("/api/documents/{doc_id}/file")
async def serve_original_document(doc_id: str, download: bool = False) -> FileResponse:
    """Stream original PDF inline for browser PDF viewer, or download original DOCX/PPTX."""
    fp, fname, _, _ = await aresolve_doc_source_file(doc_id)
    media_type, _ = mimetypes.guess_type(str(fp))
    if fp.suffix.lower() == ".pdf":
        media_type = "application/pdf"
    disp = "attachment" if download else "inline"
    encoded = quote(fname)
    return FileResponse(
        path=fp,
        media_type=media_type or "application/octet-stream",
        headers={"Content-Disposition": f"{disp}; filename*=UTF-8''{encoded}"},
    )


@router.get("/api/documents/{doc_id}/locate-highlight")
async def locate_document_highlight(
    doc_id: str,
    chunk_id: int | None = None,
    snippet: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    q: str = "",
    a: str = "",
) -> LocateHighlightResponse:
    """Find the exact page inside a PDF/PPTX/DOCX matching a citation chunk & question context."""
    target_pdf, _ = await ensure_preview_pdf(doc_id)
    text = snippet or ""
    p_start, p_end = page_start, page_end
    if chunk_id is not None:
        c_text, c_start, c_end = await run_db(load_chunk_for_highlight, doc_id, chunk_id)
        if c_text:
            text = c_text
        if p_start is None:
            p_start = c_start
        if p_end is None:
            p_end = c_end

    res = await asyncio.to_thread(
        locate_and_highlight_pdf, target_pdf, text, p_start, p_end, q, a, False
    )
    return LocateHighlightResponse(
        doc_id=doc_id,
        matched_page=res["matched_page"],
        hit_count=res["hit_count"],
        has_diagram_box=res["has_diagram_box"],
    )


@router.get("/api/documents/{doc_id}/preview-pdf")
async def serve_document_preview_pdf(
    doc_id: str,
    chunk_id: int | None = None,
    highlight: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    q: str = "",
    a: str = "",
) -> Response:
    """Serve high-fidelity inline PDF preview for PDF/PPTX/DOCX, with query-aware exact highlighting."""
    target_pdf, fname = await ensure_preview_pdf(doc_id)
    pdf_name = f"{Path(fname).stem}.pdf"
    encoded = quote(pdf_name)

    if chunk_id is not None or (highlight and highlight.strip()):
        text = highlight or ""
        p_start, p_end = page_start, page_end
        if chunk_id is not None:
            c_text, c_start, c_end = await run_db(load_chunk_for_highlight, doc_id, chunk_id)
            if c_text:
                text = c_text
            if p_start is None:
                p_start = c_start
            if p_end is None:
                p_end = c_end
        res = await asyncio.to_thread(
            locate_and_highlight_pdf, target_pdf, text, p_start, p_end, q, a, True
        )
        return Response(
            content=res["pdf_bytes"] or b"",
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"inline; filename*=UTF-8''{encoded}",
                "X-Matched-Page": str(res["matched_page"]),
                "X-Highlight-Hits": str(res["hit_count"]),
                "X-Diagram-Box": "1" if res["has_diagram_box"] else "0",
                "Cache-Control": "no-store",
            },
        )

    return FileResponse(
        path=target_pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{encoded}",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.post("/api/documents/{doc_id}/render-pages")
async def render_document_pages_on_demand(
    doc_id: str,
    max_pages: int = 30,
    settings: AppSettings = Depends(get_app_settings),
) -> RenderPagesResponse:
    """On-demand render candidate diagram/visual pages for existing documents that lacked render cache."""
    fp, _fname, _, _ = await aresolve_doc_source_file(doc_id)
    ext = fp.suffix.lower()
    if ext not in (".pdf", ".pptx"):
        raise HTTPException(status_code=400, detail="仅支持为 PDF 或 PPTX 生成图示页预览")

    t0 = time.perf_counter()
    page_rows = await run_db(doc_repo.list_page_render_candidates, settings.psycopg_dsn, doc_id)

    candidates = [r[0] for r in page_rows if r[1] or r[2] in ("diagram", "scan_image", "vector_diagram", "ppt_shape", "mixed")]
    if not candidates and ext == ".pptx":
        from app.ingestion.docling_parser import LocalDoclingParser

        _, profiled, _ = await asyncio.to_thread(LocalDoclingParser._profile_pptx, fp, True)
        candidates = [pno for pno, pi in sorted(profiled.items()) if pi.is_vlm_candidate]
    if not candidates:
        candidates = [r[0] for r in page_rows][: min(max_pages, 16)] or list(range(1, min(max_pages, 16) + 1))

    pages_to_render = sorted(set(candidates))[:max_pages]
    renderer = PageRenderer(settings.parser.libreoffice_bin)
    out_dir = settings.storage_root / "docs" / doc_id / "pages"
    cached_pdf = settings.storage_root / "docs" / doc_id / "preview.pdf"
    if ext == ".pptx" and not (cached_pdf.is_file() and cached_pdf.stat().st_size > 0):
        async with preview_libreoffice_lock:
            if not (cached_pdf.is_file() and cached_pdf.stat().st_size > 0):
                await asyncio.to_thread(renderer.convert_office_to_pdf, fp, cached_pdf)
    rendered_map = await asyncio.to_thread(
        renderer.render_document_pages, fp, pages_to_render, out_dir, 160, cached_pdf if cached_pdf.is_file() else None
    )
    render_ms = int((time.perf_counter() - t0) * 1000)

    await run_db(
        doc_repo.save_rendered_pages,
        settings.psycopg_dsn,
        doc_id,
        rendered_map,
        settings.storage_root,
        render_ms,
    )
    return RenderPagesResponse(ok=True, rendered_count=len(rendered_map), render_ms=render_ms)


@router.post("/api/documents/{doc_id}/refresh-diagrams")
async def refresh_document_diagrams(
    doc_id: str,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> RefreshDiagramsResponse:
    """Re-detect business diagrams via Docling PictureItem + cloud VLM triage/extraction (keeps text/table chunks)."""
    ingest_cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)
    fp, fname, _, _ = await aresolve_doc_source_file(doc_id)
    ext = fp.suffix.lower()
    if ext not in (".pdf", ".pptx"):
        raise HTTPException(status_code=400, detail="仅支持对 PDF 或 PPTX 重新识别图示")
    budget = int(ingest_cfg.get("vlm_budget_limit", 10))
    res = await backfill_document_vlm(doc_id, fp, settings=settings, gateway=gateway, budget_limit=budget, reset=True)
    return RefreshDiagramsResponse.model_validate({"ok": True, "file_name": fname, **res})


@router.post("/api/documents/{doc_id}/run-vlm")
async def trigger_doc_vlm_reingest(
    doc_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
    settings: AppSettings = Depends(get_app_settings),
) -> RunVlmResponse:
    """Run lightweight cloud-VLM backfill via ai_queue (ready docs) or full VLM ingest via parse_queue (needs_vlm/failed)."""
    ingest_cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)
    fp, fname, rel_path, category = await aresolve_doc_source_file(doc_id)
    budget = int(ingest_cfg.get("vlm_budget_limit", 10))
    cur_status = await run_db(doc_repo.get_document_status, settings.psycopg_dsn, doc_id)

    if cur_status == "ready":
        job_id = await acreate_job_record(
            "ai_queue",
            "vlm_backfill",
            target_id=doc_id,
            detail={"file_name": fname, "category": category},
            settings=settings,
        )
        try:
            result = await dispatch_arq_job(
                "ai_queue",
                "vlm_backfill_job",
                job_id,
                doc_id,
                str(fp),
                budget,
                False,
                job_id=job_id,
                settings=settings,
            )
        except QueueUnavailableError as exc:
            await run_db(task_repo.delete_jobs, settings.psycopg_dsn, [job_id])
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if result.use_in_process:
            background_tasks.add_task(run_lightweight_vlm_backfill, doc_id, fp, job_id, budget)
        apply_dispatch_headers(response, result)
        return RunVlmResponse(
            ok=True,
            job_id=job_id,
            file_name=fname,
            mode="lightweight_vlm",
            dispatch_mode=result.dispatch_mode,
            degraded=result.degraded,
            warning=result.warning,
        )

    auto_summary = bool(ingest_cfg.get("auto_generate_summary", True))
    job_id = await acreate_job_record(
        "parse_queue",
        "ingest_doc",
        target_id=doc_id,
        detail={
            "file_name": fname,
            "category": category,
            "file_path": str(fp),
            "rel_path": rel_path,
            "vlm_enabled": True,
            "vlm_budget_limit": budget,
            "render_pages": True,
            "auto_summary": auto_summary,
        },
        settings=settings,
    )
    try:
        result = await dispatch_arq_job(
            "parse_queue",
            "ingest_document_job",
            job_id,
            str(fp),
            category,
            True,
            budget,
            True,
            rel_path,
            True,
            auto_summary,
            job_id=job_id,
            settings=settings,
        )
    except QueueUnavailableError as exc:
        await run_db(task_repo.delete_jobs, settings.psycopg_dsn, [job_id])
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if result.use_in_process:
        background_tasks.add_task(
            process_uploaded_batch,
            [(fp, category, rel_path, job_id)],
            True,
            True,
            auto_summary,
            budget,
            True,
        )
    apply_dispatch_headers(response, result)
    return RunVlmResponse(
        ok=True,
        job_id=job_id,
        file_name=fname,
        mode="full_ingest",
        dispatch_mode=result.dispatch_mode,
        degraded=result.degraded,
        warning=result.warning,
    )


@router.get("/api/documents/{doc_id}/preview")
async def get_or_create_preview(
    doc_id: str,
    refresh: bool = False,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> DocumentPreviewResponse:
    if not refresh:
        try:
            cached = await run_db(doc_repo.get_document_preview_json, settings.psycopg_dsn, doc_id)
        except RecordNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if cached:
            return DocumentPreviewResponse(doc_id=doc_id, preview=cached, cached=True)
    preview = await generate_document_preview(doc_id, settings=settings, gateway=gateway)
    return DocumentPreviewResponse(doc_id=doc_id, preview=preview, cached=False)


@router.get("/api/documents/{doc_id}/pages")
async def list_document_pages(
    doc_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentPagesResponse:
    pages = await run_db(doc_repo.list_document_pages, settings.psycopg_dsn, doc_id)
    return DocumentPagesResponse.model_validate({"doc_id": doc_id, "pages": pages})


@router.post("/api/documents/{doc_id}/pages/{page_no}/vlm")
async def manual_parse_page_vlm(
    doc_id: str,
    page_no: int,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> ManualPageVlmResponse:
    """FR-A8: Manually trigger HD VLM extraction for a specific skipped page and index it."""
    try:
        img_rel, page_title, group_id, file_ext, category = await run_db(
            doc_repo.get_page_for_manual_vlm, settings.psycopg_dsn, doc_id, page_no
        )
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    img_path = settings.storage_root / img_rel
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="本地原图文件不存在")

    data_url = _encode_image_data_url(img_path)
    res = await gateway.chat(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": HD_EXTRACT_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        role="vlm_hd",
        temperature=0.1,
        max_tokens=1600,
        scene="vlm_manual_page",
    )
    visual_text = res.content.strip()
    emb = await gateway.embed([visual_text[:6000]], role="embedding", scene="vlm_manual_embed")
    vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb.vectors[0]) + "]"

    is_pptx = file_ext == ".pptx"
    locator = f"Slide {page_no}" if is_pptx else f"P{page_no}"
    section = page_title or f"图示页 {page_no}"
    content = f"[{section}]\n{visual_text}"

    chunk_id = await run_db(
        doc_repo.save_manual_vlm_chunk,
        settings.psycopg_dsn,
        doc_id=doc_id,
        page_no=page_no,
        content=content,
        code_tokens=extract_code_tokens(content),
        section=section,
        locator_type="slide" if is_pptx else "page",
        locator=locator,
        group_id=group_id,
        img_rel=img_rel,
        category=category,
        vec_literal=vec_literal,
    )
    return ManualPageVlmResponse(ok=True, chunk_id=chunk_id, locator=locator, visual_text=visual_text)
