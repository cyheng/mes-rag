"""Request and response DTOs for document management and viewer APIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LocalIngestRequest(BaseModel):
    path: str
    category: str | None = None
    vlm_enabled: bool = True
    vlm_budget_limit: int = 8
    force: bool = False


class CategoryCountDTO(BaseModel):
    name: str
    count: int


class DocumentItemDTO(BaseModel):
    id: str
    file_name: str
    rel_path: str
    category: str
    file_ext: str
    file_size_bytes: int
    page_count: int
    status: str
    error_message: str | None = None
    vlm_pages_used: int
    has_preview: bool
    chunk_count: int
    created_at: str
    doc_key: str
    version: int
    is_active: bool
    version_count: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentItemDTO]
    categories: list[CategoryCountDTO]


class DocumentTreeDocDTO(DocumentItemDTO):
    folder_path: str
    has_source_file: bool
    rendered_pages_count: int
    ingest_metrics: dict[str, Any] = Field(default_factory=dict)


class FolderTreeNodeDTO(BaseModel):
    name: str
    path: str
    doc_count: int
    total_bytes: int
    children: list[FolderTreeNodeDTO] = Field(default_factory=list)


class DocumentTreeResponse(BaseModel):
    tree: FolderTreeNodeDTO
    documents: list[DocumentTreeDocDTO]


class DocumentUploadResponse(BaseModel):
    accepted: int
    skipped: int
    files: list[str]
    job_ids: list[str]
    dispatch_mode: str
    degraded: bool = False
    warning: str | None = None


class EnqueuedJobDTO(BaseModel):
    job_id: str
    arq_job_id: str | None = None
    file_name: str


class LocalIngestResponse(BaseModel):
    enqueued: int
    jobs: list[EnqueuedJobDTO]
    dispatch_mode: str = "arq_parse_queue"
    warning: str | None = None


class DocumentVersionDTO(BaseModel):
    id: str
    file_name: str
    version: int
    is_active: bool
    status: str
    sha256_short: str
    page_count: int
    file_size_bytes: int
    chunk_count: int
    created_at: str


class DocumentVersionsResponse(BaseModel):
    doc_id: str
    doc_key: str
    versions: list[DocumentVersionDTO]


class DocumentActivateResponse(BaseModel):
    ok: bool = True
    doc_id: str
    doc_key: str
    version: int
    file_name: str


class DocumentDeleteResponse(BaseModel):
    ok: bool = True
    deleted_doc: str


class LocateHighlightResponse(BaseModel):
    doc_id: str
    matched_page: int
    hit_count: int
    has_diagram_box: bool


class RenderPagesResponse(BaseModel):
    ok: bool = True
    rendered_count: int
    render_ms: int


class RefreshDiagramsResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    file_name: str


class RunVlmResponse(BaseModel):
    ok: bool = True
    job_id: str
    file_name: str
    mode: str
    dispatch_mode: str
    degraded: bool = False
    warning: str | None = None


class DocumentPreviewResponse(BaseModel):
    doc_id: str
    preview: dict[str, Any]
    cached: bool


class DocumentPageItemDTO(BaseModel):
    page_no: int
    page_title: str | None = None
    page_type: str | None = None
    is_vlm_candidate: bool
    vlm_triage_keep: bool | None = None
    vlm_triage_reason: str | None = None
    vlm_parsed: bool
    image_url: str | None = None
    thumb_url: str | None = None
    vlm_caption: str | None = None


class DocumentPagesResponse(BaseModel):
    doc_id: str
    pages: list[DocumentPageItemDTO]


class ManualPageVlmResponse(BaseModel):
    ok: bool = True
    chunk_id: int
    locator: str
    visual_text: str
