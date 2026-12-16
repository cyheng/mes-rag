"""Request and response DTOs for Studio notes, flowcharts, Mermaid, and quiz APIs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class NoteCreate(BaseModel):
    notebook_id: str | None = None
    title: str
    note_type: str = "chat_clip"
    content_md: str
    structured_json: dict[str, Any] | None = None
    mermaid_code: str | None = None
    source_doc_ids: list[str] = Field(default_factory=list)


class NoteTemplateRequest(BaseModel):
    template_type: str  # glossary / interface_table / chapter_note
    doc_ids: list[str] = Field(default_factory=list)
    notebook_id: str | None = None
    custom_topic: str = Field(default="", max_length=200)


class MermaidRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    doc_ids: list[str] = Field(default_factory=list)
    notebook_id: str | None = None
    direction: Literal["TD", "LR"] = "TD"
    save_as_note: bool = False


class DocFlowchartRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=120)
    direction: Literal["TD", "LR"] = "TD"
    force_refresh: bool = False


class QuizRequest(BaseModel):
    topic: str = Field(default="核心工艺、系统接口与关键参数", max_length=200)
    doc_ids: list[str] = Field(default_factory=list)
    notebook_id: str | None = None
    count: int = Field(default=6, ge=1, le=20)


class NoteItemDTO(BaseModel):
    id: str
    title: str
    note_type: str
    content_md: str
    structured_json: dict[str, Any] | None = None
    mermaid_code: str | None = None
    source_doc_ids: list[str] = Field(default_factory=list)
    created_at: str


class NoteListResponse(BaseModel):
    notes: list[NoteItemDTO]


class NoteCreateResponse(BaseModel):
    id: str
    title: str
    note_type: str
    structured_json: dict[str, Any] | None = None
    created_at: str


class NoteGenerateResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    note_type: str
    content_md: str


class DocFlowchartsResponse(BaseModel):
    doc_id: str
    file_name: str
    suggested_topics: list[str]
    flowcharts: list[dict[str, Any]]


class DocFlowchartGenerateResponse(BaseModel):
    cached: bool
    flowchart: dict[str, Any]
    flowcharts: list[dict[str, Any]]


class DocFlowchartDeleteResponse(BaseModel):
    ok: bool = True
    flowcharts: list[dict[str, Any]]


class SaveFlowchartNoteResponse(BaseModel):
    ok: bool = True
    note: NoteItemDTO
    flowcharts: list[dict[str, Any]]


class StudioMermaidResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    drawable: bool
    reason: str | None = None
    mermaid_code: str | None = None


class StudioQuizResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    note_type: str
    quiz: dict[str, Any]
    citations: list[dict[str, Any]] = Field(default_factory=list)
    content_md: str
    created_at: str
