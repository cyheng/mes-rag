"""Common response DTOs shared across API modules."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class OkResponse(BaseModel):
    ok: bool = True


class FeishuWorkerStatusDTO(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool
    status: str
    updated_at: float | int | None = None
    detail: str = ""


class ArqQueueStatusDTO(BaseModel):
    queue_name: str
    status: str
    alive: bool
    queued_jobs: int = 0
    detail: str = ""


class ArqWorkersStatusDTO(BaseModel):
    dispatch_mode: str
    overall: str
    redis_ok: bool | None = None
    parse_queue: ArqQueueStatusDTO
    ai_queue: ArqQueueStatusDTO


class HealthResponse(BaseModel):
    status: str
    deployment_mode: str
    arq_dispatch_mode: str
    parser_provider: str
    llm_chat: str
    embedding: str
    rerank_model: str
    reject_threshold: float
    vue_frontend_built: bool
    feishu: FeishuWorkerStatusDTO
    workers: ArqWorkersStatusDTO
