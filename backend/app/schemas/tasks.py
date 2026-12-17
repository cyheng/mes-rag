"""Response DTOs for async tasks APIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TaskItemDTO(BaseModel):
    id: str
    queue_name: str
    job_type: str
    target_id: str | None = None
    status: str
    stage: str
    progress_pct: int
    detail: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    updated_at: str


class TaskListResponse(BaseModel):
    tasks: list[TaskItemDTO]


class TaskRetryResponse(BaseModel):
    ok: bool = True
    job_id: str
    file_name: str
    dispatch_mode: str
    degraded: bool = False
    warning: str | None = None


class TaskSkippedItemDTO(BaseModel):
    job_id: str
    file_name: str
    reason: str


class TaskRetryAllResponse(BaseModel):
    ok: bool = True
    retried: int
    skipped: list[TaskSkippedItemDTO] = Field(default_factory=list)
    job_ids: list[str] = Field(default_factory=list)
    dispatch_mode: str = "none"
    degraded: bool = False
    warning: str | None = None
