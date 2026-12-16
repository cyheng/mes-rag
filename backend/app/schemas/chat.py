"""Request and response DTOs for conversations and hybrid RAG chat APIs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ConversationCreate(BaseModel):
    notebook_id: str | None = None
    title: str = "新对话"
    scope_filter: dict[str, Any] = Field(default_factory=lambda: {"mode": "all"})


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    notebook_id: str | None = None
    retrieval_mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    use_rerank: bool = True
    include_archived: bool = False


class ConversationItemDTO(BaseModel):
    id: str
    title: str
    scope_filter: dict[str, Any]
    updated_at: str
    source: str = "web"


class ConversationListResponse(BaseModel):
    conversations: list[ConversationItemDTO]


class ConversationCreateResponse(BaseModel):
    id: str
    title: str
    created_at: str


class MessageFeedbackBriefDTO(BaseModel):
    rating: int
    reason_tag: str = ""
    comment: str = ""


class MessageItemDTO(BaseModel):
    id: str
    role: str
    content: str
    rewritten_query: str | None = None
    rejected: bool = False
    reject_stage: str | None = None
    citations: list[dict[str, Any]] | None = None
    diagnostics: dict[str, Any] | None = None
    created_at: str
    feedback: MessageFeedbackBriefDTO | None = None


class MessageListResponse(BaseModel):
    messages: list[MessageItemDTO]


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str | None = None
    rejected: bool
    reject_stage: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    message_id: str | None = None
