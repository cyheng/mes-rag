from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx
import psycopg
import redis.asyncio as aioredis
import yaml
from arq import create_pool
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.core.config import AppSettings, PROJECT_ROOT, get_settings
from app.core.db import aclose_db_pool, db_connection, init_db_pool, run_db
from app.core.security import (
    is_origin_allowed_for_stored_key,
    rate_limit_chat,
    rate_limit_studio,
    require_admin,
    validate_api_key_env_name,
    validate_env_value,
    validate_model_base_url,
)
from app.core.storage import StorageManager
from app.feishu.status import get_feishu_worker_status
from app.gateway.model_gateway import ModelGateway
from app.ingestion.highlighter import locate_and_highlight_pdf
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.preview import (
    DocumentNotFoundError,
    PreviewConversionError,
    SourceFileMissingError,
    UnsupportedPreviewFormatError,
    ensure_preview_pdf as preview_ensure_preview_pdf,
    libreoffice_lock as preview_libreoffice_lock,
    load_chunk_for_highlight as preview_load_chunk_for_highlight,
    resolve_doc_source_file as preview_resolve_doc_source_file,
)
from app.ingestion.postprocess import extract_code_tokens
from app.ingestion.renderer import PageRenderer
from app.ingestion.vlm_pipeline import HD_EXTRACT_PROMPT, _encode_image_data_url, backfill_document_vlm
from app.rag.engine import RAGEngine
from app.rag.guard import InputRejected, ensure_topic_allowed
from app.rag.models import ScopeFilter
from app.studio.mermaid import generate_mermaid_flowchart, suggest_doc_flowchart_topics
from app.studio.notes import generate_template_note, generate_template_note_stream
from app.studio.quiz import generate_quiz
from app.studio.summarizer import generate_document_preview
from app.workers.progress import (
    JobProgressReporter,
    acreate_job_record,
    emit_job_progress,
    get_arq_redis_settings,
    try_enqueue_arq_job,
)

_gateway: ModelGateway | None = None


def _is_undefined_column(exc: Exception) -> bool:
    if (
        isinstance(exc, psycopg.errors.UndefinedColumn)
        or getattr(exc, "sqlstate", None) == "42703"
        or exc.__class__.__name__ == "UndefinedColumn"
    ):
        return True
    msg = str(exc).lower()
    return "source" in msg and "column" in msg and ("does not exist" in msg or "undefined" in msg)


def _rollback_quietly(conn: Any) -> None:
    rollback = getattr(conn, "rollback", None)
    if callable(rollback):
        rollback()


def get_gateway() -> ModelGateway:
    """Return the process-wide ModelGateway singleton so per-role asyncio.Semaphore limits take effect."""
    global _gateway
    if _gateway is None:
        _gateway = ModelGateway(get_settings())
    return _gateway


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _gateway
    settings = get_settings()
    try:
        await run_db(init_db_pool, settings.psycopg_dsn)
    except Exception as exc:
        print(f"[WARN] DB pool startup deferred ({exc}); will initialize lazily on first request.")
    _gateway = ModelGateway(settings)
    try:
        yield
    finally:
        if _gateway is not None:
            await _gateway.close()
            _gateway = None
        await aclose_db_pool()


app = FastAPI(title="MES-RAG Knowledge Workbench", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Token"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "ui-assets").exists():
    app.mount("/ui-assets", StaticFiles(directory=str(FRONTEND_DIST / "ui-assets")), name="ui-assets")


# ============================================================
# Pydantic Request Schemas
# ============================================================
class NotebookCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""


class NotebookDocAttach(BaseModel):
    doc_ids: list[str]


class LocalIngestRequest(BaseModel):
    path: str
    category: str | None = None
    vlm_enabled: bool = True
    vlm_budget_limit: int = 8
    force: bool = False


class ConversationCreate(BaseModel):
    notebook_id: str | None = None
    title: str = "新对话"
    scope_filter: dict[str, Any] = Field(default_factory=lambda: {"mode": "all"})


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    notebook_id: str | None = None
    retrieval_mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    use_rerank: bool = True
    include_archived: bool = False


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


class IngestionSettingsUpdate(BaseModel):
    auto_vlm_enabled: bool = True
    auto_render_pages: bool = True
    auto_generate_summary: bool = True
    vlm_budget_limit: int = Field(default=10, ge=1, le=60)


DEFAULT_INGESTION_SETTINGS: dict[str, Any] = {
    "auto_vlm_enabled": True,
    "auto_render_pages": True,
    "auto_generate_summary": True,
    "vlm_budget_limit": 10,
}


def _load_ingestion_settings() -> dict[str, Any]:
    settings = get_settings()
    try:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT value_json FROM app_settings WHERE key = 'ingestion';")
                row = cur.fetchone()
                if row and isinstance(row[0], dict):
                    return {**DEFAULT_INGESTION_SETTINGS, **row[0]}
    except Exception:
        pass
    return dict(DEFAULT_INGESTION_SETTINGS)


@app.get("/api/settings", dependencies=[Depends(require_admin)])
async def get_app_settings_api() -> dict[str, Any]:
    return {"ingestion": await run_db(_load_ingestion_settings)}


@app.put("/api/settings", dependencies=[Depends(require_admin)])
async def update_app_settings_api(req: IngestionSettingsUpdate) -> dict[str, Any]:
    settings = get_settings()
    val = req.model_dump()

    def _save() -> None:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at)
                    VALUES ('ingestion', %s::jsonb, now())
                    ON CONFLICT (key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = now();
                    """,
                    (json.dumps(val, ensure_ascii=False),),
                )

    await run_db(_save)
    return {"ingestion": val}


_MODEL_ROLES = ("llm_chat", "llm_fast", "vlm_triage", "vlm_hd", "embedding", "rerank")


def _mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return s[:2] + "****"
    return f"{s[:4]}****{s[-4:]}"


def _models_yaml_path() -> Path:
    rel = os.getenv("MODELS_CONFIG_PATH", "config/models.yaml")
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _upsert_env_var(env_key: str, new_value: str) -> None:
    """Safely update or append a model API key in project .env and current process environment."""
    clean_key = validate_api_key_env_name(env_key)
    val = validate_env_value(new_value)
    os.environ[clean_key] = val
    env_path = PROJECT_ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    updated = False
    out_lines: list[str] = []
    prefix = f"{clean_key}="
    for ln in lines:
        if ln.strip().startswith(prefix):
            out_lines.append(f"{clean_key}={val}")
            updated = True
        else:
            out_lines.append(ln)
    if not updated:
        out_lines.append(f"{clean_key}={val}")
    env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


class ModelRoleUpdate(BaseModel):
    provider: str = "openai_compatible"
    base_url: str
    model: str
    api_key_env: str = "OLLAMA_API_KEY"
    api_key: str | None = None  # Only updated if user provides a non-empty new key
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


def _serialize_models_config() -> dict[str, Any]:
    settings = get_settings()
    roles_out: dict[str, Any] = {}
    for role in _MODEL_ROLES:
        cfg = getattr(settings.models, role)
        raw_key = os.getenv(cfg.api_key_env, "").strip()
        item: dict[str, Any] = {
            "provider": cfg.provider,
            "base_url": cfg.base_url,
            "model": cfg.model,
            "api_key_env": cfg.api_key_env,
            "api_key_masked": _mask_secret(raw_key),
            "api_key_set": bool(raw_key),
            "timeout_sec": cfg.timeout_sec,
            "max_concurrency": cfg.max_concurrency,
            "reasoning_effort": cfg.reasoning_effort or "",
        }
        if role == "embedding":
            item["dimensions"] = cfg.dimensions or 1024
            item["batch_size"] = cfg.batch_size
        if role == "rerank":
            item["top_k"] = cfg.top_k
            item["reject_threshold"] = cfg.reject_threshold
        roles_out[role] = item

    return {
        "deployment_mode": settings.deployment_mode,
        "parser": {
            "docling_device": settings.parser.docling_device,
            "docling_num_threads": settings.parser.docling_num_threads,
            "docling_page_chunk_size": settings.parser.docling_page_chunk_size,
        },
        "models": roles_out,
    }


@app.get("/api/settings/models", dependencies=[Depends(require_admin)])
async def get_models_settings_api() -> dict[str, Any]:
    return _serialize_models_config()


@app.put("/api/settings/models", dependencies=[Depends(require_admin)])
async def update_models_settings_api(req: ModelsConfigUpdate) -> dict[str, Any]:
    global _shared_parser
    settings = get_settings()
    cfg_path = _models_yaml_path()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw["deployment_mode"] = req.deployment_mode if req.deployment_mode in ("cloud", "private") else "cloud"

    parser_changed = False
    if req.parser is not None:
        p_raw = raw.setdefault("parser", {})
        new_dev = req.parser.docling_device if req.parser.docling_device in ("cpu", "cuda", "auto") else "cpu"
        if (
            p_raw.get("docling_device") != new_dev
            or p_raw.get("docling_num_threads") != req.parser.docling_num_threads
            or p_raw.get("docling_page_chunk_size") != req.parser.docling_page_chunk_size
        ):
            parser_changed = True
        p_raw["docling_device"] = new_dev
        p_raw["docling_num_threads"] = req.parser.docling_num_threads
        p_raw["docling_page_chunk_size"] = req.parser.docling_page_chunk_size

    # 先校验全部角色参数，任何一项不合法都不落盘
    validated_roles: dict[str, tuple[ModelRoleUpdate, str, str, str | None]] = {}
    for role, upd in req.models.items():
        if role not in _MODEL_ROLES:
            continue
        cur_env = raw.get("models", {}).get(role, {}).get("api_key_env", "OLLAMA_API_KEY")
        clean_url = validate_model_base_url(upd.base_url, allow_private=settings.allow_private_model_urls)
        clean_env = validate_api_key_env_name(upd.api_key_env or cur_env)
        clean_key = validate_env_value(upd.api_key) if (upd.api_key and upd.api_key.strip()) else None
        validated_roles[role] = (upd, clean_url, clean_env, clean_key)

    m_raw = raw.setdefault("models", {})
    for role, (upd, clean_url, clean_env, clean_key) in validated_roles.items():
        cur = m_raw.setdefault(role, {})
        cur["provider"] = upd.provider.strip() or cur.get("provider", "openai_compatible")
        cur["base_url"] = clean_url
        cur["model"] = upd.model.strip()
        cur["api_key_env"] = clean_env
        cur["timeout_sec"] = upd.timeout_sec
        cur["max_concurrency"] = upd.max_concurrency
        if upd.reasoning_effort is not None:
            re_val = upd.reasoning_effort.strip()
            if re_val:
                cur["reasoning_effort"] = re_val
            else:
                cur.pop("reasoning_effort", None)
        if role == "embedding":
            if upd.dimensions is not None:
                cur["dimensions"] = upd.dimensions
            if upd.batch_size is not None:
                cur["batch_size"] = upd.batch_size
        if role == "rerank":
            if upd.top_k is not None:
                cur["top_k"] = upd.top_k
            if upd.reject_threshold is not None:
                cur["reject_threshold"] = round(float(upd.reject_threshold), 3)
        if clean_key is not None:
            _upsert_env_var(clean_env, clean_key)

    cfg_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    get_settings.cache_clear()
    if _gateway is not None:
        await _gateway.reload(get_settings())
    if parser_changed:
        _shared_parser = None
    return _serialize_models_config()


@app.post("/api/settings/models/test", dependencies=[Depends(require_admin)])
async def test_model_endpoint_api(req: ModelTestRequest) -> dict[str, Any]:
    """Run a tiny live connectivity probe against the specified model endpoint."""
    t0 = time.perf_counter()
    settings = get_settings()
    base_url = validate_model_base_url(req.base_url, allow_private=settings.allow_private_model_urls)
    model = req.model.strip()
    if not model:
        return {"ok": False, "latency_ms": 0, "detail": "请先填写接口地址与模型名称"}

    env_name = validate_api_key_env_name(req.api_key_env)
    if req.api_key and req.api_key.strip():
        api_key = validate_env_value(req.api_key)
    else:
        stored_key = os.getenv(env_name, "").strip()
        if stored_key and not is_origin_allowed_for_stored_key(base_url, env_name, settings):
            raise HTTPException(
                status_code=400,
                detail="更换接口地址时请重新填写 API Key，系统不会将服务端已有密钥发送到新地址",
            )
        api_key = stored_key or "ollama"

    try:
        if req.role == "embedding":
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=20.0, max_retries=0)
            try:
                resp = await client.embeddings.create(model=model, input=["智能制造连通性测试"])
                dim = len(resp.data[0].embedding)
                ms = int((time.perf_counter() - t0) * 1000)
                return {"ok": True, "latency_ms": ms, "detail": f"连接成功，输出向量 {dim} 维（{ms}ms）"}
            finally:
                await client.close()

        if req.role == "rerank":
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as hc:
                r = await hc.post(
                    base_url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "query": "MES系统", "documents": ["MES制造执行系统生产管控"], "top_n": 1},
                )
                ms = int((time.perf_counter() - t0) * 1000)
                if r.status_code >= 400:
                    return {"ok": False, "latency_ms": ms, "detail": f"HTTP {r.status_code}: {r.text[:160]}"}
                return {"ok": True, "latency_ms": ms, "detail": f"精排接口连接成功（{ms}ms）"}

        # Chat / Vision roles
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=25.0, max_retries=0)
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": "Reply OK"}],
                "max_tokens": 16,
                "temperature": 0,
            }
            if req.reasoning_effort and req.reasoning_effort.strip():
                kwargs["reasoning_effort"] = req.reasoning_effort.strip()
            resp = await client.chat.completions.create(**kwargs)
            ms = int((time.perf_counter() - t0) * 1000)
            sample = (resp.choices[0].message.content or "").strip()[:24]
            return {"ok": True, "latency_ms": ms, "detail": f"连接成功（{ms}ms，返回：{sample or 'OK'}）"}
        finally:
            await client.close()
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return {"ok": False, "latency_ms": ms, "detail": f"连接失败：{str(exc)[:180]}"}


# ============================================================
# Health & Frontend Entry
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    vue_index = FRONTEND_DIST / "index.html"
    if vue_index.exists():
        return HTMLResponse(vue_index.read_text(encoding="utf-8"))
    fallback = STATIC_DIR / "index.html"
    if fallback.exists():
        return HTMLResponse(fallback.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>MES-RAG Backend Running</h1>")


@app.get("/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "deployment_mode": settings.deployment_mode,
        "arq_dispatch_mode": settings.arq_dispatch_mode,
        "parser_provider": settings.parser.provider,
        "llm_chat": settings.models.llm_chat.model,
        "embedding": settings.models.embedding.model,
        "rerank_model": settings.models.rerank.model,
        "reject_threshold": settings.models.rerank.reject_threshold,
        "vue_frontend_built": (FRONTEND_DIST / "index.html").exists(),
        "feishu": await get_feishu_worker_status(settings),
    }


# ============================================================
# Notebooks (FR-B1)
# ============================================================
@app.get("/api/notebooks")
async def list_notebooks() -> dict[str, Any]:
    settings = get_settings()

    def _q() -> list[dict[str, Any]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT n.id::text, n.name, n.description,
                           (SELECT count(*) FROM notebook_documents nd WHERE nd.notebook_id = n.id) AS doc_count,
                           n.created_at
                    FROM notebooks n
                    ORDER BY n.created_at DESC;
                    """
                )
                return [
                    {
                        "id": r[0],
                        "name": r[1],
                        "description": r[2],
                        "doc_count": r[3],
                        "created_at": r[4].isoformat(),
                    }
                    for r in cur.fetchall()
                ]

    return {"notebooks": await run_db(_q)}


@app.post("/api/notebooks")
async def create_notebook(req: NotebookCreate) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> tuple[str, Any]:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO notebooks (name, description) VALUES (%s, %s) RETURNING id::text, created_at;",
                    (req.name, req.description),
                )
                return cur.fetchone()

    nid, ts = await run_db(_q)
    return {"id": nid, "name": req.name, "description": req.description, "created_at": ts.isoformat()}


@app.post("/api/notebooks/{notebook_id}/documents")
async def attach_docs_to_notebook(notebook_id: str, req: NotebookDocAttach) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> None:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                for did in req.doc_ids:
                    cur.execute(
                        """
                        INSERT INTO notebook_documents (notebook_id, doc_id)
                        VALUES (%s, %s) ON CONFLICT DO NOTHING;
                        """,
                        (notebook_id, did),
                    )

    await run_db(_q)
    return {"ok": True, "attached": len(req.doc_ids)}


@app.delete("/api/notebooks/{notebook_id}", dependencies=[Depends(require_admin)])
async def delete_notebook(notebook_id: str) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> None:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM notebooks WHERE id = %s;", (notebook_id,))

    await run_db(_q)
    return {"ok": True}


# ============================================================
# Documents, Ingestion Queue, Deletion & Versioning (Module A & B)
# ============================================================
@app.get("/api/documents")
async def list_documents(
    category: str | None = Query(default=None),
    status: str | None = Query(default=None),
    q: str | None = Query(default=None),
    notebook_id: str | None = Query(default=None),
    include_archived: bool = Query(default=False),
) -> dict[str, Any]:
    settings = get_settings()
    where = ["1=1"]
    params: list[Any] = []
    if not include_archived:
        where.append("d.is_active = TRUE")
    if category:
        where.append("d.category = %s")
        params.append(category)
    if status:
        where.append("d.status = %s")
        params.append(status)
    if q:
        where.append("d.file_name ILIKE %s")
        params.append(f"%{q}%")
    if notebook_id:
        where.append("EXISTS (SELECT 1 FROM notebook_documents nd WHERE nd.doc_id = d.id AND nd.notebook_id = %s)")
        params.append(notebook_id)

    sql = f"""
        SELECT
            d.id::text, d.file_name, d.rel_path, d.category, d.file_ext,
            d.file_size_bytes, d.page_count, d.status, d.error_message,
            d.vlm_pages_used, (d.preview_json IS NOT NULL) AS has_preview,
            (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count,
            d.created_at,
            d.doc_key, d.version, d.is_active,
            (SELECT count(*) FROM documents d2 WHERE d2.doc_key = d.doc_key) AS version_count
        FROM documents d
        WHERE {' AND '.join(where)}
        ORDER BY d.category ASC, d.created_at DESC;
    """

    def _q() -> dict[str, Any]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                docs = [
                    {
                        "id": r[0],
                        "file_name": r[1],
                        "rel_path": r[2],
                        "category": r[3],
                        "file_ext": r[4],
                        "file_size_bytes": r[5],
                        "page_count": r[6],
                        "status": r[7],
                        "error_message": r[8],
                        "vlm_pages_used": r[9],
                        "has_preview": r[10],
                        "chunk_count": r[11],
                        "created_at": r[12].isoformat(),
                        "doc_key": r[13] or "",
                        "version": int(r[14] or 1),
                        "is_active": bool(r[15]),
                        "version_count": int(r[16] or 1),
                    }
                    for r in cur.fetchall()
                ]
                cur.execute("SELECT category, count(*) FROM documents WHERE is_active = TRUE GROUP BY category ORDER BY count(*) DESC;")
                categories = [{"name": r[0], "count": r[1]} for r in cur.fetchall()]
        return {"documents": docs, "categories": categories}

    return await run_db(_q)


def _normalize_folder_path(rel_path: str, category: str) -> str:
    norm = (rel_path or "").replace("\\", "/").strip("/")
    if "/" in norm:
        return norm.rsplit("/", 1)[0]
    return (category or "未分类").strip("/") or "未分类"


@app.get("/api/documents/tree")
async def get_documents_tree(
    include_archived: bool = Query(default=False),
) -> dict[str, Any]:
    """Return nested folder tree + flat list with active version metadata."""
    settings = get_settings()

    def _fetch_rows() -> list[tuple]:
        where_sql = "1=1" if include_archived else "d.is_active = TRUE"
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT
                        d.id::text, d.file_name, d.rel_path, d.category, d.file_ext,
                        d.file_size_bytes, d.page_count, d.status, d.error_message,
                        d.vlm_pages_used, (d.preview_json IS NOT NULL) AS has_preview,
                        (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count,
                        d.created_at,
                        (d.source_abs_path IS NOT NULL) AS has_source_file,
                        (SELECT count(*) FROM document_pages p WHERE p.doc_id = d.id AND p.image_rel_path IS NOT NULL) AS rendered_pages_count,
                        d.ingest_metrics_json,
                        d.doc_key, d.version, d.is_active,
                        (SELECT count(*) FROM documents d2 WHERE d2.doc_key = d.doc_key) AS version_count
                    FROM documents d
                    WHERE {where_sql}
                    ORDER BY d.rel_path ASC, d.file_name ASC, d.version DESC;
                    """
                )
                return cur.fetchall()

    rows = await run_db(_fetch_rows)

    root_node: dict[str, Any] = {"name": "全部资料", "path": "", "children": {}, "doc_count": 0, "total_bytes": 0}
    docs: list[dict[str, Any]] = []

    for r in rows:
        folder_path = _normalize_folder_path(r[2], r[3])
        doc_obj = {
            "id": r[0],
            "file_name": r[1],
            "rel_path": r[2],
            "folder_path": folder_path,
            "category": r[3],
            "file_ext": r[4],
            "file_size_bytes": r[5],
            "page_count": r[6],
            "status": r[7],
            "error_message": r[8],
            "vlm_pages_used": r[9],
            "has_preview": r[10],
            "chunk_count": r[11],
            "created_at": r[12].isoformat(),
            "has_source_file": bool(r[13]),
            "rendered_pages_count": int(r[14] or 0),
            "ingest_metrics": r[15] or {},
            "doc_key": r[16] or "",
            "version": int(r[17] or 1),
            "is_active": bool(r[18]),
            "version_count": int(r[19] or 1),
        }
        docs.append(doc_obj)

        # Insert into nested folder tree
        root_node["doc_count"] += 1
        root_node["total_bytes"] += r[5] or 0
        cur_node = root_node
        acc_parts: list[str] = []
        for seg in [s for s in folder_path.split("/") if s]:
            acc_parts.append(seg)
            seg_path = "/".join(acc_parts)
            if seg not in cur_node["children"]:
                cur_node["children"][seg] = {
                    "name": seg,
                    "path": seg_path,
                    "children": {},
                    "doc_count": 0,
                    "total_bytes": 0,
                }
            cur_node = cur_node["children"][seg]
            cur_node["doc_count"] += 1
            cur_node["total_bytes"] += r[5] or 0

    def _serialize_node(node: dict[str, Any]) -> dict[str, Any]:
        children_list = [_serialize_node(c) for _, c in sorted(node["children"].items(), key=lambda kv: kv[0])]
        return {
            "name": node["name"],
            "path": node["path"],
            "doc_count": node["doc_count"],
            "total_bytes": node["total_bytes"],
            "children": children_list,
        }

    return {"tree": _serialize_node(root_node), "documents": docs}


# Serialize background uploaded-file parsing in-process to protect 8GB GPU VRAM
_upload_parse_lock = asyncio.Lock()
_shared_parser = None


async def _process_uploaded_batch(
    saved_items: list[tuple[Path, str, str, str]],
    vlm_enabled: bool,
    render_pages: bool,
    auto_summary: bool,
    vlm_budget_limit: int,
    force: bool = False,
) -> None:
    global _shared_parser
    settings = get_settings()
    async with _upload_parse_lock:
        if _shared_parser is None:
            from app.ingestion.docling_parser import LocalDoclingParser

            _shared_parser = LocalDoclingParser(
                do_ocr=settings.parser.docling_do_ocr,
                do_table_structure=settings.parser.docling_do_table_structure,
                device=settings.parser.docling_device,
                num_threads=settings.parser.docling_num_threads,
                batch_size=settings.parser.docling_batch_size,
                page_chunk_size=settings.parser.docling_page_chunk_size,
            )
        gw = get_gateway()
        pipe = IngestionPipeline(settings=settings, gateway=gw, parser=_shared_parser, use_batch_db_insert=True)
        for fp, cat, rel, job_id in saved_items:
            await emit_job_progress(job_id, "running", "parsing", 5, {"file_name": fp.name}, settings=settings)
            # Same progress budget as the ARQ parse_worker: ingest 5..88, summary 90, done 100
            reporter = JobProgressReporter(job_id, 5, 88, base_detail={"file_name": fp.name}, settings=settings)
            res = await pipe.ingest_file(
                file_path=fp,
                category=cat,
                rel_path=rel,
                vlm_enabled=vlm_enabled,
                vlm_budget_limit=vlm_budget_limit,
                render_all_candidates=render_pages,
                force=force,
                on_progress=reporter,
            )
            if res.status == "failed":
                await emit_job_progress(
                    job_id, "failed", "failed", 100, {"file_name": fp.name}, error_message=res.error, settings=settings
                )
                continue

            summary_ms = 0
            if res.status == "ready" and res.doc_id and auto_summary:
                await emit_job_progress(
                    job_id,
                    "running",
                    "summarizing",
                    90,
                    {"file_name": fp.name, "doc_id": res.doc_id, "chunks": res.chunk_count},
                    settings=settings,
                )
                t_sum = time.perf_counter()
                try:
                    await generate_document_preview(res.doc_id, settings=settings, gateway=gw)
                    summary_ms = int((time.perf_counter() - t_sum) * 1000)

                    def _save_sum_metrics(did: str = res.doc_id, sms: int = summary_ms, esec: float = res.elapsed_sec) -> None:
                        with db_connection(settings.psycopg_dsn, autocommit=True) as conn_s:
                            with conn_s.cursor() as cur_s:
                                cur_s.execute(
                                    """
                                    UPDATE documents
                                    SET ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb
                                    WHERE id = %s;
                                    """,
                                    (
                                        json.dumps(
                                            {
                                                "summary_ms": sms,
                                                "total_ms": int(round(esec * 1000)) + sms,
                                            }
                                        ),
                                        did,
                                    ),
                                )

                    await run_db(_save_sum_metrics)
                except Exception:
                    pass

            await emit_job_progress(
                job_id,
                "succeeded",
                "ready",
                100,
                {
                    "file_name": fp.name,
                    "doc_id": res.doc_id,
                    "status": res.status,
                    "chunks": res.chunk_count,
                    "vlm_pages": res.vlm_pages_used,
                    "elapsed_sec": round(res.elapsed_sec + summary_ms / 1000.0, 2),
                    "timings": {**res.timings, "summary_sec": round(summary_ms / 1000.0, 2)},
                },
                settings=settings,
            )


@app.post("/api/documents/upload", dependencies=[Depends(require_admin)])
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    relative_paths: list[str] = Form(default=[]),
    target_folder: str = Form(default=""),
    vlm_enabled: bool | None = Form(default=None),
    render_pages: bool | None = Form(default=None),
    vlm_budget_limit: int | None = Form(default=None),
) -> dict[str, Any]:
    """Accept dragged files or entire folder hierarchies, dispatch onto ARQ parse_queue (with dev fallback)."""
    settings = get_settings()
    ingest_cfg = await run_db(_load_ingestion_settings)
    eff_vlm = ingest_cfg["auto_vlm_enabled"] if vlm_enabled is None else vlm_enabled
    eff_render = ingest_cfg["auto_render_pages"] if render_pages is None else render_pages
    eff_summary = bool(ingest_cfg.get("auto_generate_summary", True))
    eff_budget = ingest_cfg["vlm_budget_limit"] if vlm_budget_limit is None else vlm_budget_limit

    storage = StorageManager(settings)
    allowed_exts = {".pdf", ".pptx", ".docx", ".md"}
    batch_id = uuid.uuid4().hex[:10]
    batch_dir = storage.root / "uploads" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    saved_items: list[tuple[Path, str, str, str]] = []
    skipped: list[str] = []

    for idx, uf in enumerate(files):
        raw_rel = relative_paths[idx] if idx < len(relative_paths) and relative_paths[idx] else (uf.filename or f"file_{idx}")
        clean_rel = raw_rel.replace("\\", "/").lstrip("/")
        if target_folder.strip("/"):
            clean_rel = f"{target_folder.strip('/')}/{clean_rel}"

        fname = Path(clean_rel).name
        ext = Path(fname).suffix.lower()
        if ext not in allowed_exts or fname.startswith("~$") or fname.startswith("."):
            skipped.append(fname)
            continue

        safe_parts = [p for p in Path(clean_rel).parts if p not in ("..", ".", "/", "\\")]
        dest = batch_dir.joinpath(*safe_parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = await uf.read()
        dest.write_bytes(content)

        rel_str = "/".join(safe_parts)
        category = safe_parts[0] if len(safe_parts) > 1 else (target_folder.strip("/").split("/")[0] if target_folder.strip("/") else "上传资料")
        job_id = await acreate_job_record(
            "parse_queue",
            "ingest_doc",
            detail={
                "file_name": fname,
                "category": category,
                "file_path": str(dest),
                "rel_path": rel_str,
                "vlm_enabled": eff_vlm,
                "vlm_budget_limit": eff_budget,
                "render_pages": eff_render,
                "auto_summary": eff_summary,
            },
            settings=settings,
        )
        saved_items.append((dest, category, rel_str, job_id))

    if not saved_items:
        raise HTTPException(status_code=400, detail="未检测到支持的文档格式（仅支持 PDF / PPTX / DOCX / MD）")

    # Prefer ARQ parse_queue when worker is alive (or ARQ_DISPATCH_MODE=always); fall back in-process for standalone dev
    fallback_items: list[tuple[Path, str, str, str]] = []
    arq_enqueued = 0
    for fp, cat, rel_str, job_id in saved_items:
        arq_id = await try_enqueue_arq_job(
            "parse_queue",
            "ingest_document_job",
            job_id,
            str(fp),
            cat,
            eff_vlm,
            eff_budget,
            False,
            rel_str,
            eff_render,
            eff_summary,
            job_id=job_id,
            settings=settings,
        )
        if arq_id is not None:
            arq_enqueued += 1
        else:
            fallback_items.append((fp, cat, rel_str, job_id))

    if fallback_items:
        background_tasks.add_task(
            _process_uploaded_batch, fallback_items, eff_vlm, eff_render, eff_summary, eff_budget, False
        )

    dispatch_mode = "arq_parse_queue" if arq_enqueued == len(saved_items) else "in_process_fallback"
    return {
        "accepted": len(saved_items),
        "skipped": len(skipped),
        "files": [rel for _, _, rel, _ in saved_items],
        "job_ids": [jid for _, _, _, jid in saved_items],
        "dispatch_mode": dispatch_mode,
    }


def _resolve_doc_source_file(doc_id: str) -> tuple[Path, str, str, str]:
    try:
        return preview_resolve_doc_source_file(doc_id, get_settings())
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="文档不存在") from exc
    except SourceFileMissingError as exc:
        raise HTTPException(status_code=404, detail="本地原文件未找到或已被移动") from exc


async def _aresolve_doc_source_file(doc_id: str) -> tuple[Path, str, str, str]:
    return await run_db(_resolve_doc_source_file, doc_id)


@app.get("/api/documents/{doc_id}/file")
async def serve_original_document(doc_id: str, download: bool = False) -> FileResponse:
    """Stream original PDF inline for browser PDF viewer, or download original DOCX/PPTX."""
    fp, fname, _, _ = await _aresolve_doc_source_file(doc_id)
    media_type, _ = mimetypes.guess_type(str(fp))
    if fp.suffix.lower() == ".pdf":
        media_type = "application/pdf"
    disp = "attachment" if download else "inline"
    encoded = quote(fname)
    return FileResponse(
        path=fp,
        media_type=media_type or "application/octet-stream",
        headers={"Content-Disposition": f"{disp}; filename*=UTF-8''{encoded}"},
    )


async def _ensure_preview_pdf(doc_id: str) -> tuple[Path, str]:
    """Resolve or lazily convert/cache a high-fidelity PDF for PDF/PPTX/DOCX preview."""
    try:
        return await preview_ensure_preview_pdf(doc_id, get_settings())
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail="文档不存在") from exc
    except SourceFileMissingError as exc:
        raise HTTPException(status_code=404, detail="本地原文件未找到或已被移动") from exc
    except UnsupportedPreviewFormatError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PreviewConversionError as exc:
        raise HTTPException(status_code=500, detail=f"文档预览转换失败：{exc}") from exc


def _load_chunk_for_highlight(doc_id: str, chunk_id: int) -> tuple[str, int | None, int | None]:
    return preview_load_chunk_for_highlight(doc_id, chunk_id, get_settings())


@app.get("/api/documents/{doc_id}/locate-highlight")
async def locate_document_highlight(
    doc_id: str,
    chunk_id: int | None = None,
    snippet: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    q: str = "",
    a: str = "",
) -> dict[str, Any]:
    """Find the exact page inside a PDF/PPTX/DOCX matching a citation chunk & question context."""
    target_pdf, _ = await _ensure_preview_pdf(doc_id)
    text = snippet or ""
    p_start, p_end = page_start, page_end
    if chunk_id is not None:
        c_text, c_start, c_end = await run_db(_load_chunk_for_highlight, doc_id, chunk_id)
        if c_text:
            text = c_text
        if p_start is None:
            p_start = c_start
        if p_end is None:
            p_end = c_end

    res = await asyncio.to_thread(
        locate_and_highlight_pdf, target_pdf, text, p_start, p_end, q, a, False
    )
    return {
        "doc_id": doc_id,
        "matched_page": res["matched_page"],
        "hit_count": res["hit_count"],
        "has_diagram_box": res["has_diagram_box"],
    }


@app.get("/api/documents/{doc_id}/preview-pdf")
async def serve_document_preview_pdf(
    doc_id: str,
    chunk_id: int | None = None,
    highlight: str | None = None,
    page_start: int | None = None,
    page_end: int | None = None,
    q: str = "",
    a: str = "",
) -> Response:
    """Serve high-fidelity inline PDF preview for PDF/PPTX/DOCX, with query-aware exact highlighting."""
    target_pdf, fname = await _ensure_preview_pdf(doc_id)
    pdf_name = f"{Path(fname).stem}.pdf"
    encoded = quote(pdf_name)

    if chunk_id is not None or (highlight and highlight.strip()):
        text = highlight or ""
        p_start, p_end = page_start, page_end
        if chunk_id is not None:
            c_text, c_start, c_end = await run_db(_load_chunk_for_highlight, doc_id, chunk_id)
            if c_text:
                text = c_text
            if p_start is None:
                p_start = c_start
            if p_end is None:
                p_end = c_end
        res = await asyncio.to_thread(
            locate_and_highlight_pdf, target_pdf, text, p_start, p_end, q, a, True
        )
        return Response(
            content=res["pdf_bytes"] or b"",
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"inline; filename*=UTF-8''{encoded}",
                "X-Matched-Page": str(res["matched_page"]),
                "X-Highlight-Hits": str(res["hit_count"]),
                "X-Diagram-Box": "1" if res["has_diagram_box"] else "0",
                "Cache-Control": "no-store",
            },
        )

    return FileResponse(
        path=target_pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{encoded}",
            "Cache-Control": "private, max-age=3600",
        },
    )


@app.post("/api/documents/{doc_id}/render-pages")
async def render_document_pages_on_demand(doc_id: str, max_pages: int = 30) -> dict[str, Any]:
    """On-demand render candidate diagram/visual pages for existing documents that lacked render cache."""
    settings = get_settings()
    fp, fname, _, _ = await _aresolve_doc_source_file(doc_id)
    ext = fp.suffix.lower()
    if ext not in (".pdf", ".pptx"):
        raise HTTPException(status_code=400, detail="仅支持为 PDF 或 PPTX 生成图示页预览")

    t0 = time.perf_counter()

    def _load_page_rows() -> list[tuple]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT page_no, is_vlm_candidate, page_type
                    FROM document_pages
                    WHERE doc_id = %s
                    ORDER BY page_no ASC;
                    """,
                    (doc_id,),
                )
                return cur.fetchall()

    page_rows = await run_db(_load_page_rows)

    # Prefer candidate/diagram pages; if none flagged yet, profile or pick key pages
    candidates = [r[0] for r in page_rows if r[1] or r[2] in ("diagram", "scan_image", "vector_diagram", "ppt_shape", "mixed")]
    if not candidates and ext == ".pptx":
        from app.ingestion.docling_parser import LocalDoclingParser

        _, profiled, _ = await asyncio.to_thread(LocalDoclingParser._profile_pptx, fp, True)
        candidates = [pno for pno, pi in sorted(profiled.items()) if pi.is_vlm_candidate]
    if not candidates:
        candidates = [r[0] for r in page_rows][: min(max_pages, 16)] or list(range(1, min(max_pages, 16) + 1))

    pages_to_render = sorted(set(candidates))[:max_pages]
    renderer = PageRenderer(settings.parser.libreoffice_bin)
    out_dir = settings.storage_root / "docs" / doc_id / "pages"
    cached_pdf = settings.storage_root / "docs" / doc_id / "preview.pdf"
    if ext == ".pptx" and not (cached_pdf.is_file() and cached_pdf.stat().st_size > 0):
        async with preview_libreoffice_lock:
            if not (cached_pdf.is_file() and cached_pdf.stat().st_size > 0):
                await asyncio.to_thread(renderer.convert_office_to_pdf, fp, cached_pdf)
    rendered_map = await asyncio.to_thread(
        renderer.render_document_pages, fp, pages_to_render, out_dir, 160, cached_pdf if cached_pdf.is_file() else None
    )
    render_ms = int((time.perf_counter() - t0) * 1000)

    def _save_rendered() -> None:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                for pno, (hd_path, thumb_path) in rendered_map.items():
                    hd_rel = str(hd_path.relative_to(settings.storage_root)).replace("\\", "/")
                    th_rel = str(thumb_path.relative_to(settings.storage_root)).replace("\\", "/")
                    cur.execute(
                        """
                        INSERT INTO document_pages (doc_id, page_no, is_vlm_candidate, image_rel_path, thumb_rel_path)
                        VALUES (%s, %s, TRUE, %s, %s)
                        ON CONFLICT (doc_id, page_no)
                        DO UPDATE SET image_rel_path = EXCLUDED.image_rel_path, thumb_rel_path = EXCLUDED.thumb_rel_path, is_vlm_candidate = TRUE;
                        """,
                        (doc_id, pno, hd_rel, th_rel),
                    )
                    cur.execute(
                        "UPDATE chunks SET image_rel_path = %s WHERE doc_id = %s AND primary_page_no = %s AND image_rel_path IS NULL;",
                        (hd_rel, doc_id, pno),
                    )
                cur.execute(
                    "UPDATE documents SET ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb WHERE id = %s;",
                    (json.dumps({"render_ms": render_ms}), doc_id),
                )
            conn.commit()

    await run_db(_save_rendered)

    return {"ok": True, "rendered_count": len(rendered_map), "render_ms": render_ms}


@app.post("/api/documents/{doc_id}/refresh-diagrams")
async def refresh_document_diagrams(doc_id: str) -> dict[str, Any]:
    """Re-detect business diagrams via Docling PictureItem + cloud VLM triage/extraction (keeps text/table chunks)."""
    settings = get_settings()
    ingest_cfg = await run_db(_load_ingestion_settings)
    fp, fname, _, _ = await _aresolve_doc_source_file(doc_id)
    ext = fp.suffix.lower()
    if ext not in (".pdf", ".pptx"):
        raise HTTPException(status_code=400, detail="仅支持对 PDF 或 PPTX 重新识别图示")
    budget = int(ingest_cfg.get("vlm_budget_limit", 10))
    res = await backfill_document_vlm(doc_id, fp, settings=settings, gateway=get_gateway(), budget_limit=budget, reset=True)
    return {"ok": True, "file_name": fname, **res}


async def _run_lightweight_vlm_backfill(doc_id: str, fp: Path, job_id: str, budget_limit: int) -> None:
    settings = get_settings()
    try:
        await emit_job_progress(job_id, "running", "vlm_backfill", 30, {"file_name": fp.name, "doc_id": doc_id}, settings=settings)
        res = await backfill_document_vlm(doc_id, fp, settings=settings, gateway=get_gateway(), budget_limit=budget_limit)
        await emit_job_progress(job_id, "succeeded", "ready", 100, {"file_name": fp.name, "doc_id": doc_id, **res}, settings=settings)
    except Exception as exc:
        await emit_job_progress(job_id, "failed", "failed", 100, {"file_name": fp.name, "doc_id": doc_id}, error_message=str(exc), settings=settings)


@app.post("/api/documents/{doc_id}/run-vlm")
async def trigger_doc_vlm_reingest(doc_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Run lightweight cloud-VLM backfill via ai_queue (ready docs) or full VLM ingest via parse_queue (needs_vlm/failed)."""
    settings = get_settings()
    ingest_cfg = await run_db(_load_ingestion_settings)
    fp, fname, rel_path, category = await _aresolve_doc_source_file(doc_id)
    budget = int(ingest_cfg.get("vlm_budget_limit", 10))

    def _get_status() -> str:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT status FROM documents WHERE id = %s;", (doc_id,))
                srow = cur.fetchone()
                return srow[0] if srow else ""

    cur_status = await run_db(_get_status)

    if cur_status == "ready":
        job_id = await acreate_job_record(
            "ai_queue",
            "vlm_backfill",
            target_id=doc_id,
            detail={"file_name": fname, "category": category},
            settings=settings,
        )
        arq_id = await try_enqueue_arq_job(
            "ai_queue",
            "vlm_backfill_job",
            job_id,
            doc_id,
            str(fp),
            budget,
            False,
            job_id=job_id,
            settings=settings,
        )
        if arq_id is None:
            background_tasks.add_task(_run_lightweight_vlm_backfill, doc_id, fp, job_id, budget)
        return {
            "ok": True,
            "job_id": job_id,
            "file_name": fname,
            "mode": "lightweight_vlm",
            "dispatch_mode": "arq_ai_queue" if arq_id is not None else "in_process_fallback",
        }

    auto_summary = bool(ingest_cfg.get("auto_generate_summary", True))
    job_id = await acreate_job_record(
        "parse_queue",
        "ingest_doc",
        target_id=doc_id,
        detail={
            "file_name": fname,
            "category": category,
            "file_path": str(fp),
            "rel_path": rel_path,
            "vlm_enabled": True,
            "vlm_budget_limit": budget,
            "render_pages": True,
            "auto_summary": auto_summary,
        },
        settings=settings,
    )
    arq_id = await try_enqueue_arq_job(
        "parse_queue",
        "ingest_document_job",
        job_id,
        str(fp),
        category,
        True,
        budget,
        True,
        rel_path,
        True,
        auto_summary,
        job_id=job_id,
        settings=settings,
    )
    if arq_id is None:
        background_tasks.add_task(
            _process_uploaded_batch,
            [(fp, category, rel_path, job_id)],
            True,
            True,
            auto_summary,
            budget,
            True,
        )
    return {
        "ok": True,
        "job_id": job_id,
        "file_name": fname,
        "mode": "full_ingest",
        "dispatch_mode": "arq_parse_queue" if arq_id is not None else "in_process_fallback",
    }


def _is_within_roots(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved.is_relative_to(r.resolve()) for r in roots)


@app.post("/api/documents/ingest-local", dependencies=[Depends(require_admin)])
async def enqueue_local_ingest(req: LocalIngestRequest) -> dict[str, Any]:
    """Scan local folder/file inside allowed roots and enqueue single-file jobs onto ARQ parse_queue."""
    settings = get_settings()
    allowed_roots = [r.resolve() for r in settings.local_ingest_roots]
    target = Path(req.path).resolve()
    if not allowed_roots or not _is_within_roots(target, allowed_roots):
        raise HTTPException(status_code=403, detail="路径不在允许的本地导入白名单目录内")
    if not target.exists():
        raise HTTPException(status_code=400, detail=f"路径不存在：{req.path}")

    exts = {".pdf", ".pptx", ".docx", ".md"}
    files: list[tuple[Path, str, str]] = []
    if target.is_file():
        if target.suffix.lower() not in exts:
            raise HTTPException(status_code=400, detail="仅支持 .pdf/.pptx/.docx/.md 文件")
        files.append((target, req.category or target.parent.name, target.name))
    else:
        for f in sorted(target.rglob("*")):
            if (
                f.is_file()
                and f.suffix.lower() in exts
                and not f.name.startswith("~$")
                and _is_within_roots(f, allowed_roots)
            ):
                rel = f.relative_to(target)
                cat = req.category or (rel.parts[0] if len(rel.parts) > 1 else target.name)
                files.append((f, cat, str(rel).replace("\\", "/")))

    if not files:
        raise HTTPException(status_code=400, detail="未发现支持的 .pdf/.pptx/.docx/.md 文件")

    redis_pool = await create_pool(get_arq_redis_settings(settings))
    enqueued_jobs: list[dict[str, Any]] = []
    try:
        for fp, cat, rel_str in files:
            job_id = await acreate_job_record(
                "parse_queue",
                "ingest_doc",
                detail={
                    "file_name": fp.name,
                    "category": cat,
                    "file_path": str(fp),
                    "rel_path": rel_str,
                    "vlm_enabled": req.vlm_enabled,
                    "vlm_budget_limit": req.vlm_budget_limit,
                    "render_pages": True,
                    "auto_summary": True,
                },
                settings=settings,
            )
            arq_job = await redis_pool.enqueue_job(
                "ingest_document_job",
                job_id,
                str(fp),
                cat,
                req.vlm_enabled,
                req.vlm_budget_limit,
                req.force,
                rel_str,
                True,
                True,
                _queue_name="parse_queue",
            )
            arq_id = arq_job.job_id if arq_job else None
            if arq_id:
                def _set_arq_id(jid: str = job_id, aid: str = arq_id) -> None:
                    with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
                        with conn.cursor() as cur:
                            cur.execute("UPDATE async_jobs SET arq_job_id = %s WHERE id = %s;", (aid, jid))

                await run_db(_set_arq_id)
            enqueued_jobs.append({"job_id": job_id, "arq_job_id": arq_id, "file_name": fp.name})
    finally:
        await redis_pool.aclose()

    return {"enqueued": len(enqueued_jobs), "jobs": enqueued_jobs}


@app.get("/api/documents/{doc_id}/versions")
async def list_document_versions(doc_id: str) -> dict[str, Any]:
    """Return all versions sharing the same logical doc_key (newest version first)."""
    settings = get_settings()

    def _q() -> tuple[str, list[dict[str, Any]]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT doc_key FROM documents WHERE id = %s;", (doc_id,))
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail="文档不存在")
                dk = row[0]
                cur.execute(
                    """
                    SELECT d.id::text, d.file_name, d.version, d.is_active, d.status,
                           d.sha256, d.page_count, d.file_size_bytes,
                           (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count,
                           d.created_at
                    FROM documents d
                    WHERE d.doc_key = %s
                    ORDER BY d.version DESC, d.created_at DESC;
                    """,
                    (dk,),
                )
                items = [
                    {
                        "id": r[0],
                        "file_name": r[1],
                        "version": int(r[2] or 1),
                        "is_active": bool(r[3]),
                        "status": r[4],
                        "sha256_short": (r[5] or "")[:12],
                        "page_count": r[6],
                        "file_size_bytes": r[7],
                        "chunk_count": r[8],
                        "created_at": r[9].isoformat(),
                    }
                    for r in cur.fetchall()
                ]
                return dk, items

    doc_key, versions = await run_db(_q)
    return {"doc_id": doc_id, "doc_key": doc_key, "versions": versions}


@app.post("/api/documents/{doc_id}/activate")
async def activate_document_version(doc_id: str) -> dict[str, Any]:
    """Atomically roll back or switch active version within the same logical doc_key."""
    settings = get_settings()

    def _activate() -> dict[str, Any]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT doc_key, version, file_name, status FROM documents WHERE id = %s;", (doc_id,))
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail="文档不存在")
                dk, ver, fname, st = row
                if st != "ready":
                    raise HTTPException(status_code=400, detail=f"仅可激活已就绪版本（当前状态：{st}）")
                cur.execute(
                    "UPDATE documents SET is_active = FALSE, updated_at = now() WHERE doc_key = %s AND id <> %s;",
                    (dk, doc_id),
                )
                cur.execute(
                    "UPDATE documents SET is_active = TRUE, updated_at = now() WHERE id = %s;",
                    (doc_id,),
                )
            conn.commit()
            return {"ok": True, "doc_id": doc_id, "doc_key": dk, "version": int(ver or 1), "file_name": fname}

    return await run_db(_activate)


@app.delete("/api/documents/{doc_id}", dependencies=[Depends(require_admin)])
async def delete_document(doc_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """FR-A9: Atomic DB cascade deletion first, then async filesystem cleanup."""
    settings = get_settings()
    storage = StorageManager(settings)

    def _delete_row() -> str:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE id = %s RETURNING file_name;", (doc_id,))
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail="Document not found")
            conn.commit()
            return row[0]

    deleted_name = await run_db(_delete_row)
    background_tasks.add_task(storage.delete_doc_assets, doc_id)
    return {"ok": True, "deleted_doc": deleted_name}


@app.get("/api/documents/{doc_id}/preview")
async def get_or_create_preview(doc_id: str, refresh: bool = False) -> dict[str, Any]:
    settings = get_settings()
    if not refresh:
        def _load_preview() -> Any:
            with db_connection(settings.psycopg_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT preview_json FROM documents WHERE id = %s;", (doc_id,))
                    row = cur.fetchone()
                    if not row:
                        raise HTTPException(status_code=404, detail="Document not found")
                    return row[0]

        cached = await run_db(_load_preview)
        if cached:
            return {"doc_id": doc_id, "preview": cached, "cached": True}
    preview = await generate_document_preview(doc_id, settings=settings, gateway=get_gateway())
    return {"doc_id": doc_id, "preview": preview, "cached": False}


@app.get("/api/documents/{doc_id}/pages")
async def list_document_pages(doc_id: str) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> list[dict[str, Any]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT primary_page_no, content
                    FROM chunks
                    WHERE doc_id = %s AND chunk_type = 'visual' AND primary_page_no IS NOT NULL
                    ORDER BY chunk_index ASC;
                    """,
                    (doc_id,),
                )
                captions_by_page: dict[int, str] = {}
                for pno, txt in cur.fetchall():
                    if pno is not None and txt:
                        captions_by_page[pno] = (
                            f"{captions_by_page[pno]}\n\n{txt.strip()}"
                            if pno in captions_by_page
                            else txt.strip()
                        )

                cur.execute(
                    """
                    SELECT page_no, page_title, page_type, is_vlm_candidate, vlm_triage_keep,
                           vlm_triage_reason, vlm_parsed, image_rel_path, thumb_rel_path
                    FROM document_pages
                    WHERE doc_id = %s
                    ORDER BY page_no ASC;
                    """,
                    (doc_id,),
                )
                return [
                    {
                        "page_no": r[0],
                        "page_title": r[1],
                        "page_type": r[2],
                        "is_vlm_candidate": r[3],
                        "vlm_triage_keep": r[4],
                        "vlm_triage_reason": r[5],
                        "vlm_parsed": r[6],
                        "image_url": f"/assets/{r[7]}" if r[7] else None,
                        "thumb_url": f"/assets/{r[8]}" if r[8] else None,
                        "vlm_caption": captions_by_page.get(r[0]),
                    }
                    for r in cur.fetchall()
                ]

    return {"doc_id": doc_id, "pages": await run_db(_q)}


@app.post("/api/documents/{doc_id}/pages/{page_no}/vlm")
async def manual_parse_page_vlm(doc_id: str, page_no: int) -> dict[str, Any]:
    """FR-A8: Manually trigger HD VLM extraction for a specific skipped page and index it."""
    settings = get_settings()

    def _load_page() -> tuple[Any, ...]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT p.image_rel_path, p.page_title, p.group_id, d.file_ext, d.category
                    FROM document_pages p
                    JOIN documents d ON d.id = p.doc_id
                    WHERE p.doc_id = %s AND p.page_no = %s;
                    """,
                    (doc_id, page_no),
                )
                row = cur.fetchone()
                if not row or not row[0]:
                    raise HTTPException(status_code=404, detail="该页未找到已渲染的高清原图，无法手动看图")
                return row

    img_rel, page_title, group_id, file_ext, category = await run_db(_load_page)

    img_path = settings.storage_root / img_rel
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="本地原图文件不存在")

    gw = get_gateway()
    data_url = _encode_image_data_url(img_path)
    res = await gw.chat(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": HD_EXTRACT_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        role="vlm_hd",
        temperature=0.1,
        max_tokens=1600,
        scene="vlm_manual_page",
    )
    visual_text = res.content.strip()
    emb = await gw.embed([visual_text[:6000]], role="embedding", scene="vlm_manual_embed")
    vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb.vectors[0]) + "]"

    is_pptx = file_ext == ".pptx"
    locator = f"Slide {page_no}" if is_pptx else f"P{page_no}"
    section = page_title or f"图示页 {page_no}"
    content = f"[{section}]\n{visual_text}"

    def _save_visual() -> int:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(MAX(chunk_index), 0) + 1 FROM chunks WHERE doc_id = %s;", (doc_id,))
                next_idx = cur.fetchone()[0]
                cur.execute(
                    """
                    INSERT INTO chunks (
                        doc_id, chunk_index, chunk_type, content, code_tokens,
                        section_path, locator_type, locator_label, page_numbers,
                        primary_page_no, group_id, image_rel_path, category, metadata, embedding
                    )
                    VALUES (%s, %s, 'visual', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, '{"manual_vlm": true}'::jsonb, %s::vector)
                    RETURNING id;
                    """,
                    (
                        doc_id,
                        next_idx,
                        content,
                        extract_code_tokens(content),
                        section,
                        "slide" if is_pptx else "page",
                        locator,
                        [page_no],
                        page_no,
                        group_id,
                        img_rel,
                        category,
                        vec_literal,
                    ),
                )
                cid = cur.fetchone()[0]
                cur.execute(
                    "UPDATE document_pages SET vlm_parsed = TRUE, vlm_triage_keep = TRUE, vlm_triage_reason = 'manual' WHERE doc_id = %s AND page_no = %s;",
                    (doc_id, page_no),
                )
                cur.execute("UPDATE documents SET vlm_pages_used = vlm_pages_used + 1 WHERE id = %s;", (doc_id,))
            conn.commit()
            return cid

    chunk_id = await run_db(_save_visual)
    return {"ok": True, "chunk_id": chunk_id, "locator": locator, "visual_text": visual_text}


# ============================================================
# Conversations & Streaming Hybrid RAG Chat (Module C)
# ============================================================
@app.get("/api/conversations")
async def list_conversations(notebook_id: str | None = None) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> list[dict[str, Any]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                try:
                    if notebook_id:
                        cur.execute(
                            "SELECT id::text, title, scope_filter, updated_at, COALESCE(source, 'web') FROM conversations WHERE notebook_id = %s ORDER BY updated_at DESC LIMIT 50;",
                            (notebook_id,),
                        )
                    else:
                        cur.execute(
                            "SELECT id::text, title, scope_filter, updated_at, COALESCE(source, 'web') FROM conversations ORDER BY updated_at DESC LIMIT 50;"
                        )
                    rows = cur.fetchall()
                    return [
                        {
                            "id": r[0],
                            "title": r[1],
                            "scope_filter": r[2],
                            "updated_at": r[3].isoformat(),
                            "source": r[4] or "web",
                        }
                        for r in rows
                    ]
                except Exception as exc:
                    if not _is_undefined_column(exc):
                        raise
                    # Migration 004 not applied yet: keep old databases working as all-web.
                    _rollback_quietly(conn)
                    if notebook_id:
                        cur.execute(
                            "SELECT id::text, title, scope_filter, updated_at FROM conversations WHERE notebook_id = %s ORDER BY updated_at DESC LIMIT 50;",
                            (notebook_id,),
                        )
                    else:
                        cur.execute(
                            "SELECT id::text, title, scope_filter, updated_at FROM conversations ORDER BY updated_at DESC LIMIT 50;"
                        )
                    return [
                        {
                            "id": r[0],
                            "title": r[1],
                            "scope_filter": r[2],
                            "updated_at": r[3].isoformat(),
                            "source": "web",
                        }
                        for r in cur.fetchall()
                    ]

    return {"conversations": await run_db(_q)}


@app.post("/api/conversations")
async def create_conversation(req: ConversationCreate) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> tuple[str, Any]:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO conversations (notebook_id, title, scope_filter)
                    VALUES (%s, %s, %s::jsonb) RETURNING id::text, created_at;
                    """,
                    (req.notebook_id, req.title, json.dumps(req.scope_filter, ensure_ascii=False)),
                )
                return cur.fetchone()

    cid, ts = await run_db(_q)
    return {"id": cid, "title": req.title, "created_at": ts.isoformat()}


@app.get("/api/conversations/{conversation_id}/messages")
async def get_conversation_messages(conversation_id: str) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> list[dict[str, Any]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT m.id::text, m.role, m.content, m.rewritten_query, m.rejected, m.reject_stage,
                           m.citations_json, m.diagnostics_json, m.created_at,
                           f.rating, f.reason_tag, f.comment
                    FROM messages m
                    LEFT JOIN message_feedback f ON f.message_id = m.id
                    WHERE m.conversation_id = %s
                    ORDER BY m.created_at ASC;
                    """,
                    (conversation_id,),
                )
                return [
                    {
                        "id": r[0],
                        "role": r[1],
                        "content": r[2],
                        "rewritten_query": r[3],
                        "rejected": r[4],
                        "reject_stage": r[5],
                        "citations": r[6],
                        "diagnostics": r[7],
                        "created_at": r[8].isoformat(),
                        "feedback": (
                            {"rating": int(r[9]), "reason_tag": r[10] or "", "comment": r[11] or ""}
                            if r[9] is not None
                            else None
                        ),
                    }
                    for r in cur.fetchall()
                ]

    return {"messages": await run_db(_q)}


def _resolve_scope(req: ChatRequest) -> ScopeFilter:
    if req.doc_ids:
        return ScopeFilter(mode="docs", doc_ids=req.doc_ids, include_archived=req.include_archived)
    if req.categories:
        return ScopeFilter(mode="categories", categories=req.categories, include_archived=req.include_archived)
    if req.notebook_id:
        return ScopeFilter(mode="notebook", notebook_id=req.notebook_id, include_archived=req.include_archived)
    return ScopeFilter(mode="all", include_archived=req.include_archived)


def _persist_qa_turn(
    conversation_id: str | None,
    question: str,
    done_payload: dict[str, Any],
) -> str | None:
    if not conversation_id:
        return None
    settings = get_settings()
    try:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s);",
                    (conversation_id, question),
                )
                cur.execute(
                    """
                    INSERT INTO messages (
                        conversation_id, role, content, rewritten_query,
                        rejected, reject_stage, citations_json, diagnostics_json
                    )
                    VALUES (%s, 'assistant', %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                    RETURNING id::text;
                    """,
                    (
                        conversation_id,
                        done_payload.get("answer", ""),
                        done_payload.get("rewritten_query"),
                        bool(done_payload.get("rejected", False)),
                        done_payload.get("reject_stage"),
                        json.dumps(done_payload.get("citations", []), ensure_ascii=False),
                        json.dumps(done_payload.get("diagnostics", {}), ensure_ascii=False),
                    ),
                )
                asst_msg_id = cur.fetchone()[0]
                cur.execute(
                    "UPDATE conversations SET title = CASE WHEN title = '新对话' THEN %s ELSE title END, updated_at = now() WHERE id = %s;",
                    (question[:40], conversation_id),
                )
            conn.commit()
            return asst_msg_id
    except Exception:
        return None


def _load_conversation_history_sync(
    dsn: str, conversation_id: str | None, limit: int = 6
) -> list[dict[str, str]]:
    """从数据库读取最近若干条会话消息，避免信任客户端传入的 history。"""
    if not conversation_id:
        return []
    try:
        with db_connection(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = %s AND role IN ('user', 'assistant')
                    ORDER BY created_at DESC
                    LIMIT %s;
                    """,
                    (conversation_id, limit),
                )
                rows = cur.fetchall()
        return [{"role": str(r[0]), "content": str(r[1] or "")} for r in reversed(rows)]
    except Exception:
        return []


@app.post("/api/chat", dependencies=[Depends(rate_limit_chat)])
async def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
    settings = get_settings()
    engine = RAGEngine(settings, get_gateway())
    history = await run_db(_load_conversation_history_sync, settings.psycopg_dsn, req.conversation_id)
    res = await engine.answer(
        question=req.question,
        history=history,
        scope=_resolve_scope(req),
        retrieval_mode=req.retrieval_mode,
        use_rerank=True,
    )
    payload: dict[str, Any] = {
        "answer": res.answer,
        "rewritten_query": res.rewritten_query,
        "rejected": res.rejected,
        "reject_stage": res.reject_stage,
        "citations": res.citations,
        "diagnostics": res.diagnostics,
    }
    msg_id = await run_db(_persist_qa_turn, req.conversation_id, req.question, payload)
    if msg_id:
        payload["message_id"] = msg_id
    return payload


@app.post("/api/chat/stream", dependencies=[Depends(rate_limit_chat)])
async def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
    """SSE Streaming Hybrid RAG Chat endpoint."""
    settings = get_settings()
    history = await run_db(_load_conversation_history_sync, settings.psycopg_dsn, req.conversation_id)

    async def event_gen():
        engine = RAGEngine(settings, get_gateway())
        try:
            async for ev in engine.answer_stream(
                question=req.question,
                history=history,
                scope=_resolve_scope(req),
                retrieval_mode=req.retrieval_mode,
                use_rerank=True,
            ):
                if ev["event"] == "done":
                    msg_id = await run_db(_persist_qa_turn, req.conversation_id, req.question, ev["data"])
                    if msg_id:
                        ev["data"]["message_id"] = msg_id
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_data = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {err_data}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ============================================================
# Online Badcase Feedback Flywheel (Data Flywheel)
# ============================================================
@app.post("/api/feedback")
async def submit_feedback(req: FeedbackCreate) -> dict[str, Any]:
    """Record or update thumbs-up / thumbs-down + reason tag linked to message diagnostics."""
    if req.rating not in (-1, 1):
        raise HTTPException(status_code=400, detail="rating 只能为 1（赞）或 -1（踩）")
    settings = get_settings()

    def _save() -> dict[str, Any]:
        conv_id = req.conversation_id
        question = req.question.strip()
        rewritten = req.rewritten_query
        answer = req.answer_snapshot
        citations = req.citations
        diagnostics = req.diagnostics

        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                if req.message_id:
                    cur.execute(
                        """
                        SELECT conversation_id::text, content, rewritten_query, citations_json, diagnostics_json, created_at
                        FROM messages
                        WHERE id = %s;
                        """,
                        (req.message_id,),
                    )
                    mrow = cur.fetchone()
                    if mrow:
                        conv_id = conv_id or mrow[0]
                        answer = answer or (mrow[1] or "")
                        rewritten = rewritten or mrow[2]
                        if not citations and mrow[3]:
                            citations = mrow[3]
                        if not diagnostics and mrow[4]:
                            diagnostics = mrow[4]
                        if not question:
                            cur.execute(
                                """
                                SELECT content FROM messages
                                WHERE conversation_id = %s AND role = 'user' AND created_at <= %s
                                ORDER BY created_at DESC LIMIT 1;
                                """,
                                (mrow[0], mrow[5]),
                            )
                            qrow = cur.fetchone()
                            if qrow:
                                question = qrow[0] or ""

                    cur.execute(
                        """
                        INSERT INTO message_feedback (
                            message_id, conversation_id, rating, reason_tag, comment,
                            question, rewritten_query, answer_snapshot, citations_json, diagnostics_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                        ON CONFLICT (message_id) WHERE message_id IS NOT NULL
                        DO UPDATE SET
                            rating = EXCLUDED.rating,
                            reason_tag = EXCLUDED.reason_tag,
                            comment = EXCLUDED.comment,
                            question = CASE WHEN EXCLUDED.question <> '' THEN EXCLUDED.question ELSE message_feedback.question END,
                            updated_at = now()
                        RETURNING id::text, created_at;
                        """,
                        (
                            req.message_id,
                            conv_id,
                            req.rating,
                            req.reason_tag.strip()[:64],
                            req.comment.strip()[:1000],
                            question,
                            rewritten,
                            answer,
                            json.dumps(citations, ensure_ascii=False),
                            json.dumps(diagnostics, ensure_ascii=False),
                        ),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO message_feedback (
                            conversation_id, rating, reason_tag, comment,
                            question, rewritten_query, answer_snapshot, citations_json, diagnostics_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                        RETURNING id::text, created_at;
                        """,
                        (
                            conv_id,
                            req.rating,
                            req.reason_tag.strip()[:64],
                            req.comment.strip()[:1000],
                            question,
                            rewritten,
                            answer,
                            json.dumps(citations, ensure_ascii=False),
                            json.dumps(diagnostics, ensure_ascii=False),
                        ),
                    )
                fid, ts = cur.fetchone()
            conn.commit()
            return {
                "ok": True,
                "id": fid,
                "message_id": req.message_id,
                "rating": req.rating,
                "reason_tag": req.reason_tag.strip(),
                "comment": req.comment.strip(),
                "created_at": ts.isoformat(),
            }

    return await run_db(_save)


@app.get("/api/feedback")
async def list_feedback(
    rating: int | None = Query(default=None),
    reason_tag: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    """List online user feedback + summary counts for the Badcase Flywheel panel."""
    settings = get_settings()
    source_filter: str | None = None
    if isinstance(source, str) and source.strip():
        source_filter = source.strip().lower()
        if source_filter not in ("web", "feishu"):
            raise HTTPException(status_code=400, detail="source 仅支持 web 或 feishu")

    def _run_queries(cur: Any, *, with_source: bool) -> dict[str, Any]:
        where = ["1=1"]
        params: list[Any] = []
        if rating in (-1, 1):
            where.append("rating = %s")
            params.append(rating)
        if isinstance(reason_tag, str) and reason_tag:
            where.append("reason_tag = %s")
            params.append(reason_tag)
        if source_filter:
            if with_source:
                where.append("source = %s")
                params.append(source_filter)
            elif source_filter == "feishu":
                # Old DB has no source column, so every existing row counts as web.
                where.append("FALSE")
        where_sql = " AND ".join(where)
        item_params = [*params, limit]

        cur.execute(
            f"""
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE rating = 1) AS pos_cnt,
                COUNT(*) FILTER (WHERE rating = -1) AS neg_cnt
            FROM message_feedback
            WHERE {where_sql};
            """,
            params,
        )
        srow = cur.fetchone()
        cur.execute(
            f"""
            SELECT COALESCE(NULLIF(reason_tag, ''), 'unspecified') AS tag, COUNT(*)
            FROM message_feedback
            WHERE {where_sql} AND rating = -1
            GROUP BY tag
            ORDER BY COUNT(*) DESC;
            """,
            params,
        )
        by_reason = [{"reason_tag": r[0], "count": r[1]} for r in cur.fetchall()]
        if with_source:
            cur.execute(
                """
                SELECT COALESCE(source, 'web') AS src, COUNT(*)
                FROM message_feedback
                GROUP BY src
                ORDER BY COUNT(*) DESC;
                """
            )
            by_source = [{"source": r[0], "count": r[1]} for r in cur.fetchall()]
            cur.execute(
                f"""
                SELECT id::text, message_id::text, conversation_id::text, rating, reason_tag, comment,
                       question, rewritten_query, answer_snapshot, citations_json, diagnostics_json,
                       created_at, COALESCE(source, 'web')
                FROM message_feedback
                WHERE {where_sql}
                ORDER BY updated_at DESC
                LIMIT %s;
                """,
                item_params,
            )
            items = [
                {
                    "id": r[0],
                    "message_id": r[1],
                    "conversation_id": r[2],
                    "rating": int(r[3]),
                    "reason_tag": r[4] or "",
                    "comment": r[5] or "",
                    "question": r[6] or "",
                    "rewritten_query": r[7],
                    "answer_snapshot": r[8] or "",
                    "citations": r[9] or [],
                    "diagnostics": r[10] or {},
                    "created_at": r[11].isoformat(),
                    "source": r[12] or "web",
                }
                for r in cur.fetchall()
            ]
        else:
            by_source = [{"source": "web", "count": int(srow[0])}] if srow and srow[0] else []
            cur.execute(
                f"""
                SELECT id::text, message_id::text, conversation_id::text, rating, reason_tag, comment,
                       question, rewritten_query, answer_snapshot, citations_json, diagnostics_json,
                       created_at
                FROM message_feedback
                WHERE {where_sql}
                ORDER BY updated_at DESC
                LIMIT %s;
                """,
                item_params,
            )
            items = [
                {
                    "id": r[0],
                    "message_id": r[1],
                    "conversation_id": r[2],
                    "rating": int(r[3]),
                    "reason_tag": r[4] or "",
                    "comment": r[5] or "",
                    "question": r[6] or "",
                    "rewritten_query": r[7],
                    "answer_snapshot": r[8] or "",
                    "citations": r[9] or [],
                    "diagnostics": r[10] or {},
                    "created_at": r[11].isoformat(),
                    "source": "web",
                }
                for r in cur.fetchall()
            ]
        return {
            "summary": {
                "total": srow[0],
                "positive": srow[1],
                "negative": srow[2],
                "by_reason": by_reason,
                "by_source": by_source,
            },
            "items": items,
        }

    def _q() -> dict[str, Any]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                try:
                    return _run_queries(cur, with_source=True)
                except Exception as exc:
                    if not _is_undefined_column(exc):
                        raise
                    _rollback_quietly(conn)
                    return _run_queries(cur, with_source=False)

    return await run_db(_q)


@app.get("/api/feedback/export-eval")
async def export_feedback_eval_dataset(
    include_positive: bool = False,
    source: str | None = Query(default=None),
) -> Response:
    """Export collected Badcases directly into eval_ablation.py Golden Dataset JSON schema."""
    from datetime import datetime, timezone

    settings = get_settings()
    source_filter: str | None = None
    if isinstance(source, str) and source.strip():
        source_filter = source.strip().lower()
        if source_filter not in ("web", "feishu"):
            raise HTTPException(status_code=400, detail="source 仅支持 web 或 feishu")

    def _load() -> tuple[list[tuple], bool]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                clauses = ["1=1" if include_positive else "rating = -1"]
                params: list[Any] = []
                if source_filter:
                    clauses.append("source = %s")
                    params.append(source_filter)
                try:
                    cur.execute(
                        f"""
                        SELECT id::text, rating, reason_tag, comment, question, rewritten_query,
                               answer_snapshot, citations_json, diagnostics_json, created_at,
                               COALESCE(source, 'web')
                        FROM message_feedback
                        WHERE {' AND '.join(clauses)}
                        ORDER BY created_at DESC;
                        """,
                        params,
                    )
                    return cur.fetchall(), True
                except Exception as exc:
                    if not _is_undefined_column(exc):
                        raise
                    _rollback_quietly(conn)
                    legacy_clauses = ["1=1" if include_positive else "rating = -1"]
                    if source_filter == "feishu":
                        legacy_clauses.append("FALSE")
                    cur.execute(
                        f"""
                        SELECT id::text, rating, reason_tag, comment, question, rewritten_query,
                               answer_snapshot, citations_json, diagnostics_json, created_at
                        FROM message_feedback
                        WHERE {' AND '.join(legacy_clauses)}
                        ORDER BY created_at DESC;
                        """
                    )
                    return cur.fetchall(), False

    rows, with_source = await run_db(_load)
    items: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        if with_source:
            (
                fid,
                rating,
                reason_tag,
                comment,
                question,
                rewritten,
                answer_snap,
                citations,
                diag,
                created_at,
                source_val,
            ) = r
        else:
            (
                fid,
                rating,
                reason_tag,
                comment,
                question,
                rewritten,
                answer_snap,
                citations,
                diag,
                created_at,
            ) = r
            source_val = "web"
        retrieved_sources = [
            {
                "doc_name": c.get("doc_name", ""),
                "locator": c.get("locator_label", ""),
                "matched_chunk_ids": [c["chunk_id"]] if c.get("chunk_id") else [],
            }
            for c in (citations or [])
            if isinstance(c, dict)
        ]
        items.append(
            {
                "id": f"FB{idx:03d}",
                "feedback_id": fid,
                "category": f"badcase_{reason_tag or 'general'}" if rating == -1 else "positive_sample",
                "question": question,
                "rewritten_query": rewritten,
                "should_reject": False,
                "expected_key_facts": [],
                "sources": retrieved_sources,
                "badcase_meta": {
                    "rating": int(rating),
                    "reason_tag": reason_tag or "",
                    "comment": comment or "",
                    "source": source_val or "web",
                    "model_answer_snapshot": (answer_snap or "")[:1200],
                    "top1_score": (diag or {}).get("top1_score"),
                    "sub_queries": (diag or {}).get("sub_queries", []),
                    "created_at": created_at.isoformat(),
                },
            }
        )

    payload = {
        "dataset_name": "MES-RAG Online Badcase Flywheel Export (Pending Annotation)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_items": len(items),
        "items": items,
    }
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    return Response(
        content=body,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="mesrag_badcases_eval.json"'},
    )


# ============================================================
# Studio: Notes, Mermaid, Quiz (Module D)
# ============================================================
@app.get("/api/notes")
async def list_notes(notebook_id: str | None = None, note_type: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    where = ["1=1"]
    params: list[Any] = []
    if notebook_id:
        where.append("notebook_id = %s")
        params.append(notebook_id)
    if note_type:
        where.append("note_type = %s")
        params.append(note_type)

    def _q() -> list[dict[str, Any]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id::text, title, note_type, content_md, structured_json, mermaid_code, source_doc_ids, created_at
                    FROM notes WHERE {' AND '.join(where)}
                    ORDER BY created_at DESC LIMIT 100;
                    """,
                    params,
                )
                return [
                    {
                        "id": r[0],
                        "title": r[1],
                        "note_type": r[2],
                        "content_md": r[3],
                        "structured_json": r[4],
                        "mermaid_code": r[5],
                        "source_doc_ids": [str(x) for x in (r[6] or [])],
                        "created_at": r[7].isoformat(),
                    }
                    for r in cur.fetchall()
                ]

    return {"notes": await run_db(_q)}


@app.post("/api/notes")
async def create_note(req: NoteCreate) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> tuple[str, Any]:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO notes (notebook_id, title, note_type, content_md, structured_json, mermaid_code, source_doc_ids)
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::uuid[])
                    RETURNING id::text, created_at;
                    """,
                    (
                        req.notebook_id,
                        req.title,
                        req.note_type,
                        req.content_md,
                        json.dumps(req.structured_json, ensure_ascii=False) if req.structured_json is not None else None,
                        req.mermaid_code,
                        req.source_doc_ids,
                    ),
                )
                return cur.fetchone()

    nid, ts = await run_db(_q)
    return {
        "id": nid,
        "title": req.title,
        "note_type": req.note_type,
        "structured_json": req.structured_json,
        "created_at": ts.isoformat(),
    }


@app.delete("/api/notes/{note_id}", dependencies=[Depends(require_admin)])
async def delete_note(note_id: str) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> None:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM notes WHERE id = %s;", (note_id,))

    await run_db(_q)
    return {"ok": True}


@app.post("/api/notes/generate", dependencies=[Depends(rate_limit_studio)])
async def generate_note_from_template(req: NoteTemplateRequest) -> dict[str, Any]:
    try:
        return await generate_template_note(
            template_type=req.template_type,
            doc_ids=req.doc_ids,
            notebook_id=req.notebook_id,
            custom_topic=req.custom_topic,
            settings=get_settings(),
            gateway=get_gateway(),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/notes/generate/stream", dependencies=[Depends(rate_limit_studio)])
async def generate_note_from_template_stream(req: NoteTemplateRequest) -> StreamingResponse:
    """SSE streaming template note generation with real-time progress and citation metadata."""
    settings = get_settings()

    async def event_gen():
        try:
            async for ev in generate_template_note_stream(
                template_type=req.template_type,
                doc_ids=req.doc_ids,
                notebook_id=req.notebook_id,
                custom_topic=req.custom_topic,
                settings=settings,
                gateway=get_gateway(),
            ):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_data = json.dumps({"message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {err_data}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def _load_doc_preview_sync(dsn: str, doc_id: str) -> tuple[str, dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT file_name, preview_json FROM documents WHERE id = %s;", (doc_id,))
            row = cur.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="文档不存在")
            preview = dict(row[1]) if isinstance(row[1], dict) else {}
            return str(row[0]), preview


def _save_doc_preview_sync(dsn: str, doc_id: str, preview: dict[str, Any]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE documents SET preview_json = %s::jsonb, updated_at = now() WHERE id = %s;",
                (json.dumps(preview, ensure_ascii=False), doc_id),
            )


@app.get("/api/documents/{doc_id}/flowcharts")
async def get_document_flowcharts(doc_id: str, refresh_topics: bool = False) -> dict[str, Any]:
    """Return suggested flowchart topics (auto-generated & cached) and saved doc-level flowcharts."""
    settings = get_settings()
    file_name, preview = await run_db(_load_doc_preview_sync, settings.psycopg_dsn, doc_id)

    topics = preview.get("suggested_flow_topics")
    if refresh_topics or not isinstance(topics, list) or not topics:
        topics = await suggest_doc_flowchart_topics(doc_id, settings=settings, gateway=get_gateway())
        preview["suggested_flow_topics"] = topics
        await run_db(_save_doc_preview_sync, settings.psycopg_dsn, doc_id, preview)

    flowcharts = preview.get("flowcharts")
    if not isinstance(flowcharts, list):
        flowcharts = []
    return {
        "doc_id": doc_id,
        "file_name": file_name,
        "suggested_topics": topics,
        "flowcharts": flowcharts,
    }


@app.post("/api/documents/{doc_id}/flowcharts/generate", dependencies=[Depends(rate_limit_studio)])
async def generate_document_flowchart(doc_id: str, req: DocFlowchartRequest) -> dict[str, Any]:
    """Generate a single-document interactive flowchart with node->page provenance and cache it on the doc."""
    settings = get_settings()
    gw = get_gateway()
    topic = req.topic.strip()
    try:
        await ensure_topic_allowed(topic, gw, settings.llm_guard_mode)
    except InputRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _, preview = await run_db(_load_doc_preview_sync, settings.psycopg_dsn, doc_id)
    existing_list = preview.get("flowcharts") if isinstance(preview.get("flowcharts"), list) else []

    if not req.force_refresh:
        for item in existing_list:
            if (
                isinstance(item, dict)
                and item.get("topic", "").strip().lower() == topic.lower()
                and item.get("direction", "TD") == req.direction
                and item.get("drawable")
                and (item.get("mermaid_code") or item.get("fallback_markdown"))
            ):
                return {"cached": True, "flowchart": item, "flowcharts": existing_list}

    engine = RAGEngine(settings, gw)
    scope = ScopeFilter(mode="docs", doc_ids=[doc_id])
    chunks, diag = await engine.retrieve_and_rerank(
        query=topic,
        scope=scope,
        recall_k=24,
        final_k=10,
        enable_decomposition=False,
    )
    if not chunks or (diag.get("top1_score") or 0.0) < settings.models.rerank.reject_threshold:
        return {
            "cached": False,
            "flowchart": {
                "drawable": False,
                "topic": topic,
                "reason": "当前文档中未检索到与该主题相关的流程步骤",
                "mermaid_code": None,
                "node_meta": {},
            },
            "flowcharts": existing_list,
        }

    result = await generate_mermaid_flowchart(
        chunks=chunks,
        topic=topic,
        direction=req.direction,
        settings=settings,
        gateway=gw,
    )
    if not result.get("drawable"):
        return {
            "cached": False,
            "flowchart": {**result, "topic": topic, "direction": req.direction},
            "flowcharts": existing_list,
        }

    flow_entry = {
        "id": str(uuid.uuid4()),
        "doc_id": doc_id,
        "topic": topic,
        "title": result.get("title") or topic,
        "direction": result.get("direction") or req.direction,
        "drawable": True,
        "degraded": bool(result.get("degraded", False)),
        "reason": result.get("reason"),
        "mermaid_code": result.get("mermaid_code"),
        "node_meta": result.get("node_meta") or {},
        "citations": result.get("citations") or [],
        "graph_json": result.get("graph_json"),
        "fallback_markdown": result.get("fallback_markdown"),
        "note_id": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # Replace same-topic entry if regenerating, keep newest first, cap at 10 per doc
    updated_list = [
        item
        for item in existing_list
        if not (isinstance(item, dict) and item.get("topic", "").strip().lower() == topic.lower())
    ]
    updated_list.insert(0, flow_entry)
    preview["flowcharts"] = updated_list[:10]
    await run_db(_save_doc_preview_sync, settings.psycopg_dsn, doc_id, preview)

    return {"cached": False, "flowchart": flow_entry, "flowcharts": preview["flowcharts"]}


@app.delete("/api/documents/{doc_id}/flowcharts/{flow_id}", dependencies=[Depends(require_admin)])
async def delete_document_flowchart(doc_id: str, flow_id: str) -> dict[str, Any]:
    settings = get_settings()
    _, preview = await run_db(_load_doc_preview_sync, settings.psycopg_dsn, doc_id)
    existing_list = preview.get("flowcharts") if isinstance(preview.get("flowcharts"), list) else []
    preview["flowcharts"] = [
        item for item in existing_list if not (isinstance(item, dict) and item.get("id") == flow_id)
    ]
    await run_db(_save_doc_preview_sync, settings.psycopg_dsn, doc_id, preview)
    return {"ok": True, "flowcharts": preview["flowcharts"]}


@app.post("/api/documents/{doc_id}/flowcharts/{flow_id}/save-note")
async def save_document_flowchart_as_note(doc_id: str, flow_id: str) -> dict[str, Any]:
    """Persist a cached document flowchart into the user's Notes library with node provenance."""
    settings = get_settings()
    _, preview = await run_db(_load_doc_preview_sync, settings.psycopg_dsn, doc_id)
    existing_list = preview.get("flowcharts") if isinstance(preview.get("flowcharts"), list) else []
    target = next((item for item in existing_list if isinstance(item, dict) and item.get("id") == flow_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="未找到对应的流程图记录")

    title = target.get("title") or target.get("topic") or "业务流程图"
    mermaid_code = target.get("mermaid_code")
    content_md = target.get("fallback_markdown") or (f"```mermaid\n{mermaid_code}\n```" if mermaid_code else "")
    structured = {
        "doc_id": doc_id,
        "topic": target.get("topic", ""),
        "direction": target.get("direction", "TD"),
        "graph_json": target.get("graph_json"),
        "node_meta": target.get("node_meta") or {},
        "citations": target.get("citations") or [],
    }

    def _insert_note() -> tuple[str, Any]:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO notes (notebook_id, title, note_type, content_md, structured_json, mermaid_code, source_doc_ids)
                    VALUES (%s, %s, 'mermaid_flow', %s, %s::jsonb, %s, %s::uuid[])
                    RETURNING id::text, created_at;
                    """,
                    (
                        None,
                        title,
                        content_md,
                        json.dumps(structured, ensure_ascii=False),
                        mermaid_code,
                        [doc_id],
                    ),
                )
                return cur.fetchone()

    note_id, created_at = await run_db(_insert_note)
    target["note_id"] = note_id
    preview["flowcharts"] = existing_list
    await run_db(_save_doc_preview_sync, settings.psycopg_dsn, doc_id, preview)

    return {
        "ok": True,
        "note": {
            "id": note_id,
            "title": title,
            "note_type": "mermaid_flow",
            "content_md": content_md,
            "structured_json": structured,
            "mermaid_code": mermaid_code,
            "source_doc_ids": [doc_id],
            "created_at": created_at.isoformat(),
        },
        "flowcharts": existing_list,
    }


@app.post("/api/studio/mermaid", dependencies=[Depends(rate_limit_studio)])
async def studio_mermaid(req: MermaidRequest) -> dict[str, Any]:
    settings = get_settings()
    gw = get_gateway()
    try:
        await ensure_topic_allowed(req.topic, gw, settings.llm_guard_mode)
    except InputRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    engine = RAGEngine(settings, gw)
    scope = ScopeFilter(mode="docs", doc_ids=req.doc_ids) if req.doc_ids else ScopeFilter(mode="all")
    chunks, diag = await engine.retrieve_and_rerank(
        query=req.topic,
        scope=scope,
        recall_k=24,
        final_k=10,
        enable_decomposition=False,
    )
    if not chunks or (diag.get("top1_score") or 0.0) < settings.models.rerank.reject_threshold:
        return {"drawable": False, "reason": "未检索到与该主题相关的文档内容"}
    result = await generate_mermaid_flowchart(
        chunks=chunks,
        topic=req.topic,
        direction=req.direction,
        settings=settings,
        gateway=gw,
    )

    if req.save_as_note and result.get("drawable"):
        structured = {
            "graph_json": result.get("graph_json"),
            "node_meta": result.get("node_meta") or {},
            "citations": result.get("citations") or [],
        }

        def _save_note() -> str:
            with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO notes (notebook_id, title, note_type, content_md, structured_json, mermaid_code, source_doc_ids)
                        VALUES (%s, %s, 'mermaid_flow', %s, %s::jsonb, %s, %s::uuid[])
                        RETURNING id::text;
                        """,
                        (
                            req.notebook_id,
                            result.get("title") or req.topic,
                            result.get("fallback_markdown") or f"```mermaid\n{result.get('mermaid_code', '')}\n```",
                            json.dumps(structured, ensure_ascii=False),
                            result.get("mermaid_code"),
                            req.doc_ids,
                        ),
                    )
                    return cur.fetchone()[0]

        result["note_id"] = await run_db(_save_note)
    return result


@app.post("/api/studio/quiz", dependencies=[Depends(rate_limit_studio)])
async def studio_quiz(req: QuizRequest) -> dict[str, Any]:
    try:
        return await generate_quiz(
            doc_ids=req.doc_ids,
            topic=req.topic,
            count=req.count,
            notebook_id=req.notebook_id,
            settings=get_settings(),
            gateway=get_gateway(),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================
# Async Tasks Center, SSE Progress & Observability (Module E)
# ============================================================
@app.get("/api/tasks")
async def list_tasks(limit: int = 30) -> dict[str, Any]:
    settings = get_settings()

    def _q() -> list[dict[str, Any]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, queue_name, job_type, target_id::text, status, stage,
                           progress_pct, detail_json, error_message, updated_at
                    FROM async_jobs
                    ORDER BY updated_at DESC LIMIT %s;
                    """,
                    (limit,),
                )
                return [
                    {
                        "id": r[0],
                        "queue_name": r[1],
                        "job_type": r[2],
                        "target_id": r[3],
                        "status": r[4],
                        "stage": r[5],
                        "progress_pct": r[6],
                        "detail": r[7],
                        "error_message": r[8],
                        "updated_at": r[9].isoformat(),
                    }
                    for r in cur.fetchall()
                ]

    return {"tasks": await run_db(_q)}


def _find_uploaded_file_by_name(uploads_root: Path, file_name: str) -> tuple[Path, str] | None:
    """Fallback lookup for legacy failed jobs created before file_path was persisted in detail_json."""
    if not file_name or not uploads_root.exists():
        return None
    matches = [p for p in uploads_root.rglob(file_name) if p.is_file()]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    fp = matches[0]
    try:
        rel_parts = fp.relative_to(uploads_root).parts
        # uploads/<batch_id>/<rel_path...> -> strip leading batch_id folder
        rel_str = "/".join(rel_parts[1:]) if len(rel_parts) > 1 else fp.name
    except ValueError:
        rel_str = fp.name
    return fp, rel_str


async def _retry_single_task_impl(
    job_id: str,
    background_tasks: BackgroundTasks,
    settings: AppSettings,
) -> dict[str, Any]:
    def _load_job() -> tuple[Any, ...] | None:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, queue_name, job_type, target_id::text, status, detail_json
                    FROM async_jobs
                    WHERE id = %s;
                    """,
                    (job_id,),
                )
                return cur.fetchone()

    row = await run_db(_load_job)
    if not row:
        raise HTTPException(status_code=404, detail="任务不存在")

    _, _queue_name, job_type, target_id, status, raw_detail = row
    if status != "failed":
        raise HTTPException(status_code=400, detail=f"当前任务状态为 {status}，仅支持重试失败任务")

    detail = dict(raw_detail) if isinstance(raw_detail, dict) else {}
    fname = str(detail.get("file_name") or "").strip()
    ingest_cfg = await run_db(_load_ingestion_settings)

    if job_type == "vlm_backfill" and target_id:
        fp, doc_fname, _rel, _cat = await _aresolve_doc_source_file(target_id)
        budget = int(detail.get("vlm_budget_limit") or ingest_cfg.get("vlm_budget_limit", 10))
        reset_flag = bool(detail.get("reset", False))
        new_detail = {
            **{k: v for k, v in detail.items() if k not in ("progress_text", "elapsed_sec", "vlm_parsed")},
            "file_name": doc_fname,
            "retry_count": int(detail.get("retry_count", 0)) + 1,
        }
        await _reset_job_for_retry(job_id, new_detail, settings)
        arq_id = await try_enqueue_arq_job(
            "ai_queue",
            "vlm_backfill_job",
            job_id,
            target_id,
            str(fp),
            budget,
            reset_flag,
            job_id=job_id,
            settings=settings,
        )
        if arq_id is None:
            background_tasks.add_task(_run_lightweight_vlm_backfill, target_id, fp, job_id, budget)
        return {
            "ok": True,
            "job_id": job_id,
            "file_name": doc_fname,
            "dispatch_mode": "arq_ai_queue" if arq_id is not None else "in_process_fallback",
        }

    # Default: ingest_doc retry
    fp_str = str(detail.get("file_path") or "").strip()
    rel_path = str(detail.get("rel_path") or "").strip()
    category = str(detail.get("category") or "").strip()
    fp: Path | None = Path(fp_str) if fp_str and Path(fp_str).is_file() else None

    if fp is None and target_id:
        try:
            fp, doc_fname, doc_rel, doc_cat = await _aresolve_doc_source_file(target_id)
            fname = fname or doc_fname
            rel_path = rel_path or doc_rel
            category = category or doc_cat
        except HTTPException:
            fp = None

    if fp is None and fname:
        found = await asyncio.to_thread(_find_uploaded_file_by_name, settings.storage_root / "uploads", fname)
        if found is not None:
            fp, found_rel = found
            rel_path = rel_path or found_rel

    if fp is None or not fp.is_file():
        raise HTTPException(status_code=400, detail=f"源文件未找到（{fname or job_id}），请重新上传该文档")

    fname = fname or fp.name
    rel_path = rel_path or fname
    if not category:
        parts = Path(rel_path).parts
        category = parts[0] if len(parts) > 1 else "上传资料"

    eff_vlm = bool(detail.get("vlm_enabled", ingest_cfg.get("auto_vlm_enabled", True)))
    eff_render = bool(detail.get("render_pages", ingest_cfg.get("auto_render_pages", True)))
    eff_summary = bool(detail.get("auto_summary", ingest_cfg.get("auto_generate_summary", True)))
    eff_budget = int(detail.get("vlm_budget_limit") or ingest_cfg.get("vlm_budget_limit", 10))

    new_detail = {
        "file_name": fname,
        "category": category,
        "file_path": str(fp),
        "rel_path": rel_path,
        "vlm_enabled": eff_vlm,
        "vlm_budget_limit": eff_budget,
        "render_pages": eff_render,
        "auto_summary": eff_summary,
        "retry_count": int(detail.get("retry_count", 0)) + 1,
    }
    await _reset_job_for_retry(job_id, new_detail, settings)

    arq_id = await try_enqueue_arq_job(
        "parse_queue",
        "ingest_document_job",
        job_id,
        str(fp),
        category,
        eff_vlm,
        eff_budget,
        True,
        rel_path,
        eff_render,
        eff_summary,
        job_id=job_id,
        settings=settings,
    )
    if arq_id is None:
        background_tasks.add_task(
            _process_uploaded_batch,
            [(fp, category, rel_path, job_id)],
            eff_vlm,
            eff_render,
            eff_summary,
            eff_budget,
            True,
        )

    return {
        "ok": True,
        "job_id": job_id,
        "file_name": fname,
        "dispatch_mode": "arq_parse_queue" if arq_id is not None else "in_process_fallback",
    }


async def _reset_job_for_retry(job_id: str, detail: dict[str, Any], settings: AppSettings) -> None:
    def _reset_sync() -> None:
        with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE async_jobs
                    SET status = 'queued',
                        stage = 'queued',
                        progress_pct = 0,
                        detail_json = %s::jsonb,
                        error_message = NULL,
                        updated_at = now()
                    WHERE id = %s;
                    """,
                    (json.dumps(detail, ensure_ascii=False), job_id),
                )

    await run_db(_reset_sync)


@app.post("/api/tasks/{job_id}/retry")
async def retry_task_api(job_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    """Re-enqueue a single failed async job (ingest_doc or vlm_backfill) without re-uploading."""
    settings = get_settings()
    return await _retry_single_task_impl(job_id, background_tasks, settings)


@app.post("/api/tasks/retry-failed")
async def retry_all_failed_tasks_api(background_tasks: BackgroundTasks, limit: int = 50) -> dict[str, Any]:
    """Re-enqueue all failed async jobs in FIFO order."""
    settings = get_settings()

    def _list_failed() -> list[tuple[str, str]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, COALESCE(detail_json->>'file_name', job_type)
                    FROM async_jobs
                    WHERE status = 'failed'
                    ORDER BY created_at ASC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                return [(r[0], r[1]) for r in cur.fetchall()]

    failed_rows = await run_db(_list_failed)
    retried_ids: list[str] = []
    skipped: list[dict[str, str]] = []
    for jid, fname in failed_rows:
        try:
            await _retry_single_task_impl(jid, background_tasks, settings)
            retried_ids.append(jid)
        except HTTPException as exc:
            skipped.append({"job_id": jid, "file_name": fname, "reason": str(exc.detail)})
        except Exception as exc:
            skipped.append({"job_id": jid, "file_name": fname, "reason": str(exc)[:120]})

    return {
        "ok": True,
        "retried": len(retried_ids),
        "skipped": skipped,
        "job_ids": retried_ids,
    }


@app.get("/api/tasks/{job_id}/events")
async def stream_task_events(job_id: str) -> StreamingResponse:
    """FR-E2: SSE live progress push subscribed to Redis Pub/Sub."""
    settings = get_settings()

    def _load_job_snap() -> tuple[Any, ...] | None:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, stage, progress_pct, detail_json, error_message FROM async_jobs WHERE id = %s;",
                    (job_id,),
                )
                return cur.fetchone()

    async def gen():
        # Emit current DB state immediately
        row = await run_db(_load_job_snap)
        if row:
            snap = {"job_id": job_id, "status": row[0], "stage": row[1], "progress_pct": row[2], "detail": row[3], "error_message": row[4]}
            yield f"event: progress\ndata: {json.dumps(snap, ensure_ascii=False)}\n\n"
            if row[0] in ("succeeded", "failed"):
                return

        r = aioredis.from_url(settings.redis_url)
        pubsub = r.pubsub()
        await pubsub.subscribe(f"job_events:{job_id}")
        try:
            async for msg in pubsub.listen():
                if msg["type"] != "message":
                    continue
                data_str = msg["data"].decode("utf-8") if isinstance(msg["data"], bytes) else str(msg["data"])
                yield f"event: progress\ndata: {data_str}\n\n"
                parsed = json.loads(data_str)
                if parsed.get("status") in ("succeeded", "failed"):
                    break
        finally:
            await pubsub.unsubscribe(f"job_events:{job_id}")
            await r.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/observability/stats")
async def observability_stats() -> dict[str, Any]:
    """Full lifecycle timing & cost observability (upload/parse/render/vlm/embed/db/summary + model calls)."""
    settings = get_settings()

    def _load_stats() -> tuple[Any, list[dict[str, Any]], Any, list[tuple]]:
        with db_connection(settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS calls,
                        COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                        COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                        COALESCE(SUM(estimated_cost_cny), 0)::float AS total_cost_cny,
                        COALESCE(AVG(latency_ms), 0)::int AS avg_latency_ms
                    FROM llm_usage_logs;
                    """
                )
                tot_row = cur.fetchone()
                cur.execute(
                    """
                    SELECT scene, model_name, COUNT(*) AS calls,
                           COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens,
                           COALESCE(AVG(latency_ms), 0)::int AS avg_ms,
                           COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0)::int AS p95_ms,
                           COALESCE(SUM(estimated_cost_cny), 0)::float AS cost_cny
                    FROM llm_usage_logs
                    GROUP BY scene, model_name
                    ORDER BY calls DESC;
                    """
                )
                scene_rows = [
                    {
                        "scene": r[0],
                        "model": r[1],
                        "calls": r[2],
                        "tokens": r[3],
                        "avg_ms": r[4],
                        "p95_ms": r[5],
                        "cost_cny": round(r[6], 4),
                    }
                    for r in cur.fetchall()
                ]
                cur.execute(
                    """
                    SELECT
                        (SELECT count(*) FROM documents WHERE status = 'ready') AS docs_ready,
                        (SELECT count(*) FROM documents WHERE status = 'needs_vlm') AS docs_needs_vlm,
                        (SELECT count(*) FROM documents WHERE status = 'failed') AS docs_failed,
                        (SELECT count(*) FROM chunks) AS total_chunks,
                        pg_size_pretty(pg_database_size(current_database())) AS db_size;
                    """
                )
                db_row = cur.fetchone()

                # Per-document ingestion stage timings
                cur.execute(
                    """
                    SELECT id::text, file_name, file_ext, file_size_bytes, page_count, status,
                           vlm_pages_used, ingest_metrics_json, updated_at,
                           (SELECT count(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count
                    FROM documents d
                    WHERE ingest_metrics_json <> '{}'::jsonb
                    ORDER BY updated_at DESC;
                    """
                )
                ing_rows = cur.fetchall()
        return tot_row, scene_rows, db_row, ing_rows

    tot, by_scene, db_stat, ingest_rows = await run_db(_load_stats)

    ingest_history: list[dict[str, Any]] = []
    stage_totals = {"parse_ms": 0, "render_ms": 0, "vlm_ms": 0, "chunk_ms": 0, "embed_ms": 0, "db_ms": 0, "summary_ms": 0}
    total_ms_list: list[int] = []
    for r in ingest_rows:
        m = r[7] or {}
        t_ms = int(m.get("total_ms", 0))
        if t_ms > 0:
            total_ms_list.append(t_ms)
        for k in stage_totals:
            stage_totals[k] += int(m.get(k, 0))
        ingest_history.append(
            {
                "id": r[0],
                "file_name": r[1],
                "file_ext": r[2],
                "size_mb": round((r[3] or 0) / (1024 * 1024), 2),
                "page_count": r[4],
                "status": r[5],
                "vlm_pages_used": r[6],
                "chunk_count": r[9],
                "metrics": m,
                "updated_at": r[8].isoformat(),
            }
        )

    n_docs = max(1, len(total_ms_list))
    sorted_t = sorted(total_ms_list)
    p95_doc_ms = sorted_t[int(len(sorted_t) * 0.95)] if sorted_t else 0
    ingest_summary = {
        "measured_docs": len(total_ms_list),
        "avg_total_ms": int(sum(total_ms_list) / n_docs) if total_ms_list else 0,
        "p95_total_ms": p95_doc_ms,
        "stage_totals_ms": stage_totals,
        "stage_avgs_ms": {k: int(v / n_docs) for k, v in stage_totals.items()},
    }

    return {
        "totals": {
            "calls": tot[0],
            "prompt_tokens": tot[1],
            "completion_tokens": tot[2],
            "estimated_cost_cny": round(tot[3], 4),
            "avg_latency_ms": tot[4],
        },
        "by_scene": by_scene,
        "storage": {
            "docs_ready": db_stat[0],
            "docs_needs_vlm": db_stat[1],
            "docs_failed": db_stat[2],
            "total_chunks": db_stat[3],
            "db_size": db_stat[4],
        },
        "ingest_summary": ingest_summary,
        "ingest_history": ingest_history,
        "feishu": await get_feishu_worker_status(settings),
    }


@app.get("/assets/{rel_path:path}")
async def serve_asset(rel_path: str) -> FileResponse:
    settings = get_settings()
    root = settings.storage_root.resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(target)
