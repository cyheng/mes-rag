"""Request and response DTOs for settings and model configuration APIs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestionSettingsUpdate(BaseModel):
    auto_vlm_enabled: bool = True
    auto_render_pages: bool = True
    auto_generate_summary: bool = True
    vlm_budget_limit: int = Field(default=10, ge=1, le=60)


class IngestionSettingsDTO(BaseModel):
    auto_vlm_enabled: bool
    auto_render_pages: bool
    auto_generate_summary: bool
    vlm_budget_limit: int


class AppSettingsResponse(BaseModel):
    ingestion: IngestionSettingsDTO


class ModelRoleUpdate(BaseModel):
    provider: str = "openai_compatible"
    base_url: str
    model: str
    api_key_env: str = "OLLAMA_API_KEY"
    api_key: str | None = None
    timeout_sec: int = Field(default=60, ge=5, le=600)
    max_concurrency: int = Field(default=5, ge=1, le=32)
    reasoning_effort: str | None = None
    dimensions: int | None = None
    batch_size: int | None = None
    top_k: int | None = None
    reject_threshold: float | None = Field(default=None, ge=0.1, le=0.95)


class ParserSettingsUpdate(BaseModel):
    docling_device: str = "cpu"
    docling_num_threads: int = Field(default=4, ge=1, le=16)
    docling_page_chunk_size: int = Field(default=20, ge=5, le=100)


class ModelsConfigUpdate(BaseModel):
    deployment_mode: str = "cloud"
    parser: ParserSettingsUpdate | None = None
    models: dict[str, ModelRoleUpdate]


class ModelTestRequest(BaseModel):
    role: str
    provider: str = "openai_compatible"
    base_url: str
    model: str
    api_key_env: str = "OLLAMA_API_KEY"
    api_key: str | None = None
    reasoning_effort: str | None = None


class ModelRoleDTO(BaseModel):
    provider: str
    base_url: str
    model: str
    api_key_env: str
    api_key_masked: str
    api_key_set: bool
    timeout_sec: int
    max_concurrency: int
    reasoning_effort: str = ""
    dimensions: int | None = None
    batch_size: int | None = None
    top_k: int | None = None
    reject_threshold: float | None = None


class ParserSettingsDTO(BaseModel):
    docling_device: str
    docling_num_threads: int
    docling_page_chunk_size: int


class ModelsConfigResponse(BaseModel):
    deployment_mode: str
    parser: ParserSettingsDTO
    models: dict[str, ModelRoleDTO]


class ModelTestResponse(BaseModel):
    ok: bool
    latency_ms: int
    detail: str
