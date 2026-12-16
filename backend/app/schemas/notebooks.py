"""Request and response DTOs for notebooks APIs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class NotebookCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""


class NotebookDocAttach(BaseModel):
    doc_ids: list[str]


class NotebookItemDTO(BaseModel):
    id: str
    name: str
    description: str
    doc_count: int
    created_at: str


class NotebookListResponse(BaseModel):
    notebooks: list[NotebookItemDTO]


class NotebookCreateResponse(BaseModel):
    id: str
    name: str
    description: str
    created_at: str


class NotebookAttachResponse(BaseModel):
    ok: bool = True
    attached: int
