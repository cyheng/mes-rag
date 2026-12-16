"""Conversations and streaming hybrid RAG chat routes."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import get_app_settings, get_gateway
from app.core.config import AppSettings
from app.core.db import run_db
from app.core.security import rate_limit_chat
from app.llm_gateway.model_gateway import ModelGateway
from app.rag.engine import RAGEngine
from app.rag.models import ScopeFilter
from app.repositories import chat_repository as chat_repo
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationCreateResponse,
    ConversationListResponse,
    MessageListResponse,
)

router = APIRouter(tags=["chat"])


def _resolve_scope(req: ChatRequest) -> ScopeFilter:
    if req.doc_ids:
        return ScopeFilter(mode="docs", doc_ids=req.doc_ids, include_archived=req.include_archived)
    if req.categories:
        return ScopeFilter(mode="categories", categories=req.categories, include_archived=req.include_archived)
    if req.notebook_id:
        return ScopeFilter(mode="notebook", notebook_id=req.notebook_id, include_archived=req.include_archived)
    return ScopeFilter(mode="all", include_archived=req.include_archived)


@router.get("/api/conversations")
async def list_conversations(
    notebook_id: str | None = None,
    settings: AppSettings = Depends(get_app_settings),
) -> ConversationListResponse:
    items = await run_db(chat_repo.list_conversations, settings.psycopg_dsn, notebook_id)
    return ConversationListResponse.model_validate({"conversations": items})


@router.post("/api/conversations")
async def create_conversation(
    req: ConversationCreate,
    settings: AppSettings = Depends(get_app_settings),
) -> ConversationCreateResponse:
    created = await run_db(
        chat_repo.create_conversation,
        settings.psycopg_dsn,
        notebook_id=req.notebook_id,
        title=req.title,
        scope_filter=req.scope_filter,
    )
    return ConversationCreateResponse.model_validate(created)


@router.get("/api/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> MessageListResponse:
    items = await run_db(chat_repo.list_conversation_messages, settings.psycopg_dsn, conversation_id)
    return MessageListResponse.model_validate({"messages": items})


@router.post("/api/chat", dependencies=[Depends(rate_limit_chat)])
async def chat_endpoint(
    req: ChatRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> ChatResponse:
    engine = RAGEngine(settings, gateway)
    history = await run_db(chat_repo.load_conversation_history, settings.psycopg_dsn, req.conversation_id)
    res = await engine.answer(
        question=req.question,
        history=history,
        scope=_resolve_scope(req),
        retrieval_mode=req.retrieval_mode,
        use_rerank=True,
    )
    payload: dict[str, Any] = {
        "answer": res.answer,
        "rewritten_query": res.rewritten_query,
        "rejected": res.rejected,
        "reject_stage": res.reject_stage,
        "citations": res.citations,
        "diagnostics": res.diagnostics,
    }
    msg_id = await run_db(chat_repo.persist_qa_turn, settings.psycopg_dsn, req.conversation_id, req.question, payload)
    if msg_id:
        payload["message_id"] = msg_id
    return ChatResponse.model_validate(payload)


@router.post("/api/chat/stream", dependencies=[Depends(rate_limit_chat)])
async def chat_stream_endpoint(
    req: ChatRequest,
    settings: AppSettings = Depends(get_app_settings),
    gateway: ModelGateway = Depends(get_gateway),
) -> StreamingResponse:
    """SSE Streaming Hybrid RAG Chat endpoint."""
    history = await run_db(chat_repo.load_conversation_history, settings.psycopg_dsn, req.conversation_id)

    async def event_gen():
        engine = RAGEngine(settings, gateway)
        try:
            async for ev in engine.answer_stream(
                question=req.question,
                history=history,
                scope=_resolve_scope(req),
                retrieval_mode=req.retrieval_mode,
                use_rerank=True,
            ):
                if ev["event"] == "done":
                    msg_id = await run_db(
                        chat_repo.persist_qa_turn, settings.psycopg_dsn, req.conversation_id, req.question, ev["data"]
                    )
                    if msg_id:
                        ev["data"]["message_id"] = msg_id
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_data = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {err_data}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
