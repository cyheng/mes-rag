"""Response DTOs for observability statistics API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import ArqWorkersStatusDTO, FeishuWorkerStatusDTO


class LlmTotalsDTO(BaseModel):
    calls: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_cny: float
    avg_latency_ms: int


class LlmSceneStatDTO(BaseModel):
    scene: str
    model: str
    calls: int
    tokens: int
    avg_ms: int
    p95_ms: int
    cost_cny: float


class StorageStatDTO(BaseModel):
    docs_ready: int
    docs_needs_vlm: int
    docs_failed: int
    total_chunks: int
    db_size: str


class IngestSummaryDTO(BaseModel):
    measured_docs: int
    avg_total_ms: int
    p95_total_ms: int
    stage_totals_ms: dict[str, int]
    stage_avgs_ms: dict[str, int]


class IngestHistoryItemDTO(BaseModel):
    id: str
    file_name: str
    file_ext: str
    size_mb: float
    page_count: int
    status: str
    vlm_pages_used: int
    chunk_count: int
    metrics: dict[str, Any] = Field(default_factory=dict)
    updated_at: str


class ObservabilityStatsResponse(BaseModel):
    totals: LlmTotalsDTO
    by_scene: list[LlmSceneStatDTO]
    storage: StorageStatDTO
    ingest_summary: IngestSummaryDTO
    ingest_history: list[IngestHistoryItemDTO]
    feishu: FeishuWorkerStatusDTO
    workers: ArqWorkersStatusDTO
