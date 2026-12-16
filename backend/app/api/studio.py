"""Studio routes: notes, template note generation, Mermaid flowcharts, and quiz generation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.deps import get_app_settings, get_gateway
from app.core.config import AppSettings
from app.core.db import run_db
from app.core.security import rate_limit_studio, require_admin
from app.llm_gateway.model_gateway import ModelGateway
from app.rag.engine import RAGEngine
from app.rag.guard import InputRejected, ensure_topic_allowed
from app.rag.models import ScopeFilter
from app.repositories import document_repository as doc_repo
from app.repositories import note_repository as note_repo
from app.repositories.common import RecordNotFoundError
from app.schemas.common import OkResponse
from app.schemas.studio import (
    DocFlowchartDeleteResponse,
    DocFlowchartGenerateResponse,
    DocFlowchartRequest,
    DocFlowchartsResponse,
    MermaidRequest,
    NoteCreate,
    NoteCreateResponse,
    NoteGenerateResponse,
    NoteItemDTO,
    NoteListResponse,
    NoteTemplateRequest,
    QuizRequest,
    SaveFlowchartNoteResponse,
    StudioMermaidResponse,
    StudioQuizResponse,
)
from app.studio.mermaid import generate_mermaid_flowchart, suggest_doc_flowchart_topics
from app.studio.notes import generate_template_note, generate_template_note_stream
from app.studio.quiz import generate_quiz

router = APIRouter(tags=["studio"])


async def _load_doc_preview_or_404(dsn: str, doc_id: str) -> tuple[str, dict[str, Any]]:
    try:
        return await run_db(doc_repo.load_document_preview, dsn, doc_id)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/notes")
async def list_notes(
    notebook_id: str | None = None,
    note_type: str | None = None,
    settings: AppSettings = Depends(get_app_settings),
) -> NoteListResponse:
    items = await run_db(note_repo.list_notes, settings.psycopg_dsn, notebook_id, note_type)
    return NoteListResponse.model_validate({"notes": items})


@router.post("/api/notes")
async def create_note(
    req: NoteCreate,
    settings: AppSettings = Depends(get_app_settings),
) -> NoteCreateResponse:
    nid, ts = await run_db(
        note_repo.create_note,
        settings.psycopg_dsn,
        notebook_id=req.notebook_id,
        title=req.title,
        note_type=req.note_type,
        content_md=req.content_md,
        structured_json=req.structured_json,
        mermaid_code=req.mermaid_code,
        source_doc_ids=req.source_doc_ids,
    )
    return NoteCreateResponse(
        id=nid,
        title=req.title,
        note_type=req.note_type,
        structured_json=req.structured_json,
        created_at=ts.isoformat(),
    )


@router.delete("/api/notes/{note_id}", dependencies=[Depends(require_admin)])
async def delete_note(
    note_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> OkResponse:
    await run_db(note_repo.delete_note, settings.psycopg_dsn, note_id)
    return OkResponse(ok=True)


@router.post("/api/notes/generate", dependencies=[Depends(rate_limit_studio)])
async def generate_note_from_template(
    req: NoteTemplateRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> NoteGenerateResponse:
    try:
        res = await generate_template_note(
            template_type=req.template_type,
            doc_ids=req.doc_ids,
            notebook_id=req.notebook_id,
            custom_topic=req.custom_topic,
            settings=settings,
            gateway=gateway,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return NoteGenerateResponse.model_validate(res)


@router.post("/api/notes/generate/stream", dependencies=[Depends(rate_limit_studio)])
async def generate_note_from_template_stream(
    req: NoteTemplateRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> StreamingResponse:
    """SSE streaming template note generation with real-time progress and citation metadata."""

    async def event_gen():
        try:
            async for ev in generate_template_note_stream(
                template_type=req.template_type,
                doc_ids=req.doc_ids,
                notebook_id=req.notebook_id,
                custom_topic=req.custom_topic,
                settings=settings,
                gateway=gateway,
            ):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_data = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {err_data}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.get("/api/documents/{doc_id}/flowcharts")
async def get_document_flowcharts(
    doc_id: str,
    refresh_topics: bool = False,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> DocFlowchartsResponse:
    """Return suggested flowchart topics (auto-generated & cached) and saved doc-level flowcharts."""
    file_name, preview = await _load_doc_preview_or_404(settings.psycopg_dsn, doc_id)

    topics = preview.get("suggested_flow_topics")
    if refresh_topics or not isinstance(topics, list) or not topics:
        topics = await suggest_doc_flowchart_topics(doc_id, settings=settings, gateway=gateway)
        preview["suggested_flow_topics"] = topics
        await run_db(doc_repo.save_document_preview, settings.psycopg_dsn, doc_id, preview)

    flowcharts = preview.get("flowcharts")
    if not isinstance(flowcharts, list):
        flowcharts = []
    return DocFlowchartsResponse(
        doc_id=doc_id,
        file_name=file_name,
        suggested_topics=topics,
        flowcharts=flowcharts,
    )


@router.post("/api/documents/{doc_id}/flowcharts/generate", dependencies=[Depends(rate_limit_studio)])
async def generate_document_flowchart(
    doc_id: str,
    req: DocFlowchartRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> DocFlowchartGenerateResponse:
    """Generate a single-document interactive flowchart with node->page provenance and cache it on the doc."""
    topic = req.topic.strip()
    try:
        await ensure_topic_allowed(topic, gateway, settings.llm_guard_mode)
    except InputRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _, preview = await _load_doc_preview_or_404(settings.psycopg_dsn, doc_id)
    existing_list = preview.get("flowcharts") if isinstance(preview.get("flowcharts"), list) else []

    if not req.force_refresh:
        for item in existing_list:
            if (
                isinstance(item, dict)
                and item.get("topic", "").strip().lower() == topic.lower()
                and item.get("direction", "TD") == req.direction
                and item.get("drawable")
                and (item.get("mermaid_code") or item.get("fallback_markdown"))
            ):
                return DocFlowchartGenerateResponse(cached=True, flowchart=item, flowcharts=existing_list)

    engine = RAGEngine(settings, gateway)
    scope = ScopeFilter(mode="docs", doc_ids=[doc_id])
    chunks, diag = await engine.retrieve_and_rerank(
        query=topic,
        scope=scope,
        recall_k=24,
        final_k=10,
        enable_decomposition=False,
    )
    if not chunks or (diag.get("top1_score") or 0.0) < settings.models.rerank.reject_threshold:
        return DocFlowchartGenerateResponse(
            cached=False,
            flowchart={
                "drawable": False,
                "topic": topic,
                "reason": "当前文档中未检索到与该主题相关的流程步骤",
                "mermaid_code": None,
                "node_meta": {},
            },
            flowcharts=existing_list,
        )

    result = await generate_mermaid_flowchart(
        chunks=chunks,
        topic=topic,
        direction=req.direction,
        settings=settings,
        gateway=gateway,
    )
    if not result.get("drawable"):
        return DocFlowchartGenerateResponse(
            cached=False,
            flowchart={**result, "topic": topic, "direction": req.direction},
            flowcharts=existing_list,
        )

    flow_entry = {
        "id": str(uuid.uuid4()),
        "doc_id": doc_id,
        "topic": topic,
        "title": result.get("title") or topic,
        "direction": result.get("direction") or req.direction,
        "drawable": True,
        "degraded": bool(result.get("degraded", False)),
        "reason": result.get("reason"),
        "mermaid_code": result.get("mermaid_code"),
        "node_meta": result.get("node_meta") or {},
        "citations": result.get("citations") or [],
        "graph_json": result.get("graph_json"),
        "fallback_markdown": result.get("fallback_markdown"),
        "note_id": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    updated_list = [
        item
        for item in existing_list
        if not (isinstance(item, dict) and item.get("topic", "").strip().lower() == topic.lower())
    ]
    updated_list.insert(0, flow_entry)
    preview["flowcharts"] = updated_list[:10]
    await run_db(doc_repo.save_document_preview, settings.psycopg_dsn, doc_id, preview)

    return DocFlowchartGenerateResponse(cached=False, flowchart=flow_entry, flowcharts=preview["flowcharts"])


@router.delete("/api/documents/{doc_id}/flowcharts/{flow_id}", dependencies=[Depends(require_admin)])
async def delete_document_flowchart(
    doc_id: str,
    flow_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> DocFlowchartDeleteResponse:
    _, preview = await _load_doc_preview_or_404(settings.psycopg_dsn, doc_id)
    existing_list = preview.get("flowcharts") if isinstance(preview.get("flowcharts"), list) else []
    preview["flowcharts"] = [
        item for item in existing_list if not (isinstance(item, dict) and item.get("id") == flow_id)
    ]
    await run_db(doc_repo.save_document_preview, settings.psycopg_dsn, doc_id, preview)
    return DocFlowchartDeleteResponse(ok=True, flowcharts=preview["flowcharts"])


@router.post("/api/documents/{doc_id}/flowcharts/{flow_id}/save-note")
async def save_document_flowchart_as_note(
    doc_id: str,
    flow_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> SaveFlowchartNoteResponse:
    """Persist a cached document flowchart into the user's Notes library with node provenance."""
    _, preview = await _load_doc_preview_or_404(settings.psycopg_dsn, doc_id)
    existing_list = preview.get("flowcharts") if isinstance(preview.get("flowcharts"), list) else []
    target = next((item for item in existing_list if isinstance(item, dict) and item.get("id") == flow_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="未找到对应的流程图记录")

    title = target.get("title") or target.get("topic") or "业务流程图"
    mermaid_code = target.get("mermaid_code")
    content_md = target.get("fallback_markdown") or (f"```mermaid\n{mermaid_code}\n```" if mermaid_code else "")
    structured = {
        "doc_id": doc_id,
        "topic": target.get("topic", ""),
        "direction": target.get("direction", "TD"),
        "graph_json": target.get("graph_json"),
        "node_meta": target.get("node_meta") or {},
        "citations": target.get("citations") or [],
    }

    note_id, created_at = await run_db(
        note_repo.create_note,
        settings.psycopg_dsn,
        notebook_id=None,
        title=title,
        note_type="mermaid_flow",
        content_md=content_md,
        structured_json=structured,
        mermaid_code=mermaid_code,
        source_doc_ids=[doc_id],
    )
    target["note_id"] = note_id
    preview["flowcharts"] = existing_list
    await run_db(doc_repo.save_document_preview, settings.psycopg_dsn, doc_id, preview)

    return SaveFlowchartNoteResponse(
        ok=True,
        note=NoteItemDTO(
            id=note_id,
            title=title,
            note_type="mermaid_flow",
            content_md=content_md,
            structured_json=structured,
            mermaid_code=mermaid_code,
            source_doc_ids=[doc_id],
            created_at=created_at.isoformat(),
        ),
        flowcharts=existing_list,
    )


@router.post("/api/studio/mermaid", dependencies=[Depends(rate_limit_studio)])
async def studio_mermaid(
    req: MermaidRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> StudioMermaidResponse:
    try:
        await ensure_topic_allowed(req.topic, gateway, settings.llm_guard_mode)
    except InputRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    engine = RAGEngine(settings, gateway)
    scope = ScopeFilter(mode="docs", doc_ids=req.doc_ids) if req.doc_ids else ScopeFilter(mode="all")
    chunks, diag = await engine.retrieve_and_rerank(
        query=req.topic,
        scope=scope,
        recall_k=24,
        final_k=10,
        enable_decomposition=False,
    )
    if not chunks or (diag.get("top1_score") or 0.0) < settings.models.rerank.reject_threshold:
        return StudioMermaidResponse(drawable=False, reason="未检索到与该主题相关的文档内容")
    result = await generate_mermaid_flowchart(
        chunks=chunks,
        topic=req.topic,
        direction=req.direction,
        settings=settings,
        gateway=gateway,
    )

    if req.save_as_note and result.get("drawable"):
        structured = {
            "graph_json": result.get("graph_json"),
            "node_meta": result.get("node_meta") or {},
            "citations": result.get("citations") or [],
        }
        note_id, _ = await run_db(
            note_repo.create_note,
            settings.psycopg_dsn,
            notebook_id=req.notebook_id,
            title=result.get("title") or req.topic,
            note_type="mermaid_flow",
            content_md=result.get("fallback_markdown") or f"```mermaid\n{result.get('mermaid_code', '')}\n```",
            structured_json=structured,
            mermaid_code=result.get("mermaid_code"),
            source_doc_ids=req.doc_ids,
        )
        result["note_id"] = note_id
    return StudioMermaidResponse.model_validate(result)


@router.post("/api/studio/quiz", dependencies=[Depends(rate_limit_studio)])
async def studio_quiz(
    req: QuizRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> StudioQuizResponse:
    try:
        res = await generate_quiz(
            doc_ids=req.doc_ids,
            topic=req.topic,
            count=req.count,
            notebook_id=req.notebook_id,
            settings=settings,
            gateway=gateway,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return StudioQuizResponse.model_validate(res)
