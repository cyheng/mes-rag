"""Document library listing, folder tree, upload, local ingest, versioning, and deletion routes."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from arq import create_pool
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile

from app.api.deps import get_app_settings, process_uploaded_batch
from app.core.config import AppSettings
from app.core.db import run_db
from app.core.security import require_admin
from app.core.storage import StorageManager
from app.repositories import document_repository as doc_repo
from app.repositories import settings_repository as settings_repo
from app.repositories import task_repository as task_repo
from app.repositories.common import InvalidStateError, RecordNotFoundError
from app.schemas.documents import (
    DocumentActivateResponse,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentTreeResponse,
    DocumentUploadResponse,
    DocumentVersionsResponse,
    EnqueuedJobDTO,
    FolderTreeNodeDTO,
    LocalIngestRequest,
    LocalIngestResponse,
)
from app.workers.progress import acreate_job_record, get_arq_redis_settings, try_enqueue_arq_job

router = APIRouter(tags=["documents"])


def _normalize_folder_path(rel_path: str, category: str) -> str:
    norm = (rel_path or "").replace("\\", "/").strip("/")
    if "/" in norm:
        return norm.rsplit("/", 1)[0]
    return (category or "未分类").strip("/") or "未分类"


def _is_within_roots(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved.is_relative_to(r.resolve()) for r in roots)


@router.get("/api/documents")
async def list_documents(
    category: str | None = Query(default=None),
    status: str | None = Query(default=None),
    q: str | None = Query(default=None),
    notebook_id: str | None = Query(default=None),
    include_archived: bool = Query(default=False),
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentListResponse:
    res = await run_db(
        doc_repo.list_documents,
        settings.psycopg_dsn,
        category=category,
        status=status,
        q=q,
        notebook_id=notebook_id,
        include_archived=include_archived,
    )
    return DocumentListResponse.model_validate(res)


@router.get("/api/documents/tree")
async def get_documents_tree(
    include_archived: bool = Query(default=False),
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentTreeResponse:
    """Return nested folder tree + flat list with active version metadata."""
    rows = await run_db(
        doc_repo.fetch_document_tree_rows,
        settings.psycopg_dsn,
        include_archived=include_archived,
    )

    root_node: dict[str, Any] = {"name": "全部资料", "path": "", "children": {}, "doc_count": 0, "total_bytes": 0}
    docs: list[dict[str, Any]] = []

    for r in rows:
        folder_path = _normalize_folder_path(r[2], r[3])
        doc_obj = {
            "id": r[0],
            "file_name": r[1],
            "rel_path": r[2],
            "folder_path": folder_path,
            "category": r[3],
            "file_ext": r[4],
            "file_size_bytes": r[5],
            "page_count": r[6],
            "status": r[7],
            "error_message": r[8],
            "vlm_pages_used": r[9],
            "has_preview": r[10],
            "chunk_count": r[11],
            "created_at": r[12].isoformat(),
            "has_source_file": bool(r[13]),
            "rendered_pages_count": int(r[14] or 0),
            "ingest_metrics": r[15] or {},
            "doc_key": r[16] or "",
            "version": int(r[17] or 1),
            "is_active": bool(r[18]),
            "version_count": int(r[19] or 1),
        }
        docs.append(doc_obj)

        # Build nested folder tree
        root_node["doc_count"] += 1
        root_node["total_bytes"] += r[5] or 0
        cur_node = root_node
        acc_parts: list[str] = []
        for seg in [s for s in folder_path.split("/") if s]:
            acc_parts.append(seg)
            seg_path = "/".join(acc_parts)
            if seg not in cur_node["children"]:
                cur_node["children"][seg] = {
                    "name": seg,
                    "path": seg_path,
                    "children": {},
                    "doc_count": 0,
                    "total_bytes": 0,
                }
            cur_node = cur_node["children"][seg]
            cur_node["doc_count"] += 1
            cur_node["total_bytes"] += r[5] or 0

    def _serialize_node(node: dict[str, Any]) -> FolderTreeNodeDTO:
        children_list = [_serialize_node(c) for _, c in sorted(node["children"].items(), key=lambda kv: kv[0])]
        return FolderTreeNodeDTO(
            name=node["name"],
            path=node["path"],
            doc_count=node["doc_count"],
            total_bytes=node["total_bytes"],
            children=children_list,
        )

    return DocumentTreeResponse.model_validate({"tree": _serialize_node(root_node), "documents": docs})


@router.post("/api/documents/upload", dependencies=[Depends(require_admin)])
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    relative_paths: list[str] = Form(default=[]),
    target_folder: str = Form(default=""),
    vlm_enabled: bool | None = Form(default=None),
    render_pages: bool | None = Form(default=None),
    vlm_budget_limit: int | None = Form(default=None),
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentUploadResponse:
    """Accept dragged files or entire folder hierarchies, dispatch onto ARQ parse_queue (with dev fallback)."""
    ingest_cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)
    eff_vlm = ingest_cfg["auto_vlm_enabled"] if vlm_enabled is None else vlm_enabled
    eff_render = ingest_cfg["auto_render_pages"] if render_pages is None else render_pages
    eff_summary = bool(ingest_cfg.get("auto_generate_summary", True))
    eff_budget = ingest_cfg["vlm_budget_limit"] if vlm_budget_limit is None else vlm_budget_limit

    storage = StorageManager(settings)
    allowed_exts = {".pdf", ".pptx", ".docx", ".md"}
    batch_id = uuid.uuid4().hex[:10]
    batch_dir = storage.root / "uploads" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    saved_items: list[tuple[Path, str, str, str]] = []
    skipped: list[str] = []

    for idx, uf in enumerate(files):
        raw_rel = relative_paths[idx] if idx < len(relative_paths) and relative_paths[idx] else (uf.filename or f"file_{idx}")
        clean_rel = raw_rel.replace("\\", "/").lstrip("/")
        if target_folder.strip("/"):
            clean_rel = f"{target_folder.strip('/')}/{clean_rel}"

        fname = Path(clean_rel).name
        ext = Path(fname).suffix.lower()
        if ext not in allowed_exts or fname.startswith("~$") or fname.startswith("."):
            skipped.append(fname)
            continue

        safe_parts = [p for p in Path(clean_rel).parts if p not in ("..", ".", "/", "\\")]
        dest = batch_dir.joinpath(*safe_parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = await uf.read()
        dest.write_bytes(content)

        rel_str = "/".join(safe_parts)
        category = safe_parts[0] if len(safe_parts) > 1 else (target_folder.strip("/").split("/")[0] if target_folder.strip("/") else "上传资料")
        job_id = await acreate_job_record(
            "parse_queue",
            "ingest_doc",
            detail={
                "file_name": fname,
                "category": category,
                "file_path": str(dest),
                "rel_path": rel_str,
                "vlm_enabled": eff_vlm,
                "vlm_budget_limit": eff_budget,
                "render_pages": eff_render,
                "auto_summary": eff_summary,
            },
            settings=settings,
        )
        saved_items.append((dest, category, rel_str, job_id))

    if not saved_items:
        raise HTTPException(status_code=400, detail="未检测到支持的文档格式（仅支持 PDF / PPTX / DOCX / MD）")

    fallback_items: list[tuple[Path, str, str, str]] = []
    arq_enqueued = 0
    for fp, cat, rel_str, job_id in saved_items:
        arq_id = await try_enqueue_arq_job(
            "parse_queue",
            "ingest_document_job",
            job_id,
            str(fp),
            cat,
            eff_vlm,
            eff_budget,
            False,
            rel_str,
            eff_render,
            eff_summary,
            job_id=job_id,
            settings=settings,
        )
        if arq_id is not None:
            arq_enqueued += 1
        else:
            fallback_items.append((fp, cat, rel_str, job_id))

    if fallback_items:
        background_tasks.add_task(
            process_uploaded_batch, fallback_items, eff_vlm, eff_render, eff_summary, eff_budget, False
        )

    dispatch_mode = "arq_parse_queue" if arq_enqueued == len(saved_items) else "in_process_fallback"
    return DocumentUploadResponse(
        accepted=len(saved_items),
        skipped=len(skipped),
        files=[rel for _, _, rel, _ in saved_items],
        job_ids=[jid for _, _, _, jid in saved_items],
        dispatch_mode=dispatch_mode,
    )


@router.post("/api/documents/ingest-local", dependencies=[Depends(require_admin)])
async def enqueue_local_ingest(
    req: LocalIngestRequest,
    settings: AppSettings = Depends(get_app_settings),
) -> LocalIngestResponse:
    """Scan local folder/file inside allowed roots and enqueue single-file jobs onto ARQ parse_queue."""
    allowed_roots = [r.resolve() for r in settings.local_ingest_roots]
    target = Path(req.path).resolve()
    if not allowed_roots or not _is_within_roots(target, allowed_roots):
        raise HTTPException(status_code=403, detail="路径不在允许的本地导入白名单目录内")
    if not target.exists():
        raise HTTPException(status_code=400, detail=f"路径不存在：{req.path}")

    exts = {".pdf", ".pptx", ".docx", ".md"}
    files: list[tuple[Path, str, str]] = []
    if target.is_file():
        if target.suffix.lower() not in exts:
            raise HTTPException(status_code=400, detail="仅支持 .pdf/.pptx/.docx/.md 文件")
        files.append((target, req.category or target.parent.name, target.name))
    else:
        for f in sorted(target.rglob("*")):
            if (
                f.is_file()
                and f.suffix.lower() in exts
                and not f.name.startswith("~$")
                and _is_within_roots(f, allowed_roots)
            ):
                rel = f.relative_to(target)
                cat = req.category or (rel.parts[0] if len(rel.parts) > 1 else target.name)
                files.append((f, cat, str(rel).replace("\\", "/")))

    if not files:
        raise HTTPException(status_code=400, detail="未发现支持的 .pdf/.pptx/.docx/.md 文件")

    redis_pool = await create_pool(get_arq_redis_settings(settings))
    enqueued_jobs: list[EnqueuedJobDTO] = []
    try:
        for fp, cat, rel_str in files:
            job_id = await acreate_job_record(
                "parse_queue",
                "ingest_doc",
                detail={
                    "file_name": fp.name,
                    "category": cat,
                    "file_path": str(fp),
                    "rel_path": rel_str,
                    "vlm_enabled": req.vlm_enabled,
                    "vlm_budget_limit": req.vlm_budget_limit,
                    "render_pages": True,
                    "auto_summary": True,
                },
                settings=settings,
            )
            arq_job = await redis_pool.enqueue_job(
                "ingest_document_job",
                job_id,
                str(fp),
                cat,
                req.vlm_enabled,
                req.vlm_budget_limit,
                req.force,
                rel_str,
                True,
                True,
                _queue_name="parse_queue",
            )
            arq_id = arq_job.job_id if arq_job else None
            if arq_id:
                await run_db(task_repo.set_arq_job_id, settings.psycopg_dsn, job_id, arq_id)
            enqueued_jobs.append(EnqueuedJobDTO(job_id=job_id, arq_job_id=arq_id, file_name=fp.name))
    finally:
        await redis_pool.aclose()

    return LocalIngestResponse(enqueued=len(enqueued_jobs), jobs=enqueued_jobs)


@router.get("/api/documents/{doc_id}/versions")
async def list_document_versions(
    doc_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentVersionsResponse:
    """Return all versions sharing the same logical doc_key (newest version first)."""
    try:
        doc_key, versions = await run_db(doc_repo.list_document_versions, settings.psycopg_dsn, doc_id)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DocumentVersionsResponse.model_validate({"doc_id": doc_id, "doc_key": doc_key, "versions": versions})


@router.post("/api/documents/{doc_id}/activate")
async def activate_document_version(
    doc_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentActivateResponse:
    """Atomically roll back or switch active version within the same logical doc_key."""
    try:
        res = await run_db(doc_repo.activate_document_version, settings.psycopg_dsn, doc_id)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DocumentActivateResponse.model_validate(res)


@router.delete("/api/documents/{doc_id}", dependencies=[Depends(require_admin)])
async def delete_document(
    doc_id: str,
    background_tasks: BackgroundTasks,
    settings: AppSettings = Depends(get_app_settings),
) -> DocumentDeleteResponse:
    """FR-A9: Atomic DB cascade deletion first, then async filesystem cleanup."""
    storage = StorageManager(settings)
    try:
        deleted_name = await run_db(doc_repo.delete_document, settings.psycopg_dsn, doc_id)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    background_tasks.add_task(storage.delete_doc_assets, doc_id)
    return DocumentDeleteResponse(ok=True, deleted_doc=deleted_name)
