from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScopeFilter:
    mode: str = "all"  # all / categories / docs / notebook
    categories: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    notebook_id: str | None = None
    include_archived: bool = False  # Default False: only query active (latest) document versions


@dataclass
class RetrievedChunk:
    chunk_id: int
    doc_id: str
    doc_name: str
    category: str
    chunk_type: str
    content: str
    section_path: str
    locator_label: str
    page_numbers: list[int]
    primary_page_no: int | None
    group_id: str | None
    image_rel_path: str | None
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    related_images: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RAGResponse:
    answer: str
    rewritten_query: str
    rejected: bool
    reject_stage: str | None
    citations: list[dict[str, Any]]
    diagnostics: dict[str, Any]
