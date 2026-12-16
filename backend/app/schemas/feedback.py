"""Request and response DTOs for feedback APIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FeedbackCreate(BaseModel):
    message_id: str | None = None
    conversation_id: str | None = None
    rating: int = Field(..., ge=-1, le=1)
    reason_tag: str = ""
    comment: str = ""
    question: str = ""
    rewritten_query: str | None = None
    answer_snapshot: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class FeedbackSubmitResponse(BaseModel):
    ok: bool = True
    id: str
    message_id: str | None = None
    rating: int
    reason_tag: str = ""
    comment: str = ""
    created_at: str


class FeedbackReasonCountDTO(BaseModel):
    reason_tag: str
    count: int


class FeedbackSourceCountDTO(BaseModel):
    source: str
    count: int


class FeedbackSummaryDTO(BaseModel):
    total: int
    positive: int
    negative: int
    by_reason: list[FeedbackReasonCountDTO]
    by_source: list[FeedbackSourceCountDTO]


class FeedbackItemDTO(BaseModel):
    id: str
    message_id: str | None = None
    conversation_id: str | None = None
    rating: int
    reason_tag: str = ""
    comment: str = ""
    question: str = ""
    rewritten_query: str | None = None
    answer_snapshot: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    source: str = "web"


class FeedbackListResponse(BaseModel):
    summary: FeedbackSummaryDTO
    items: list[FeedbackItemDTO]
