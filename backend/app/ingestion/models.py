from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParsedElement:
    kind: str  # heading / text / table / note
    text: str
    page_no: int | None = None
    heading_level: int | None = None
    section_path: str = ""
    table_rows: list[list[str]] | None = None
    table_headers: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PageInfo:
    page_no: int
    page_title: str = ""
    group_id: str | None = None
    page_type: str = "text"  # text / scan_image / vector_diagram / ppt_shape / mixed
    raw_char_count: int = 0
    is_vlm_candidate: bool = False
    vlm_triage_keep: bool | None = None
    vlm_triage_reason: str | None = None
    vlm_parsed: bool = False
    thumb_rel_path: str | None = None
    image_rel_path: str | None = None
    visual_text: str | None = None


@dataclass
class ChunkDraft:
    chunk_index: int
    chunk_type: str  # text / table / visual
    content: str
    code_tokens: str
    section_path: str
    locator_type: str  # page / slide / section
    locator_label: str
    page_numbers: list[int] = field(default_factory=list)
    primary_page_no: int | None = None
    group_id: str | None = None
    image_rel_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    file_name: str
    file_ext: str
    page_count: int
    elements: list[ParsedElement] = field(default_factory=list)
    pages: dict[int, PageInfo] = field(default_factory=dict)
