"""FastAPI application entrypoint: lifecycle, middleware, static assets, and router wiring."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.deps import close_gateway, get_app_settings, get_gateway, init_gateway
from app.api.document_viewer import router as document_viewer_router
from app.api.documents import router as documents_router
from app.api.feedback import router as feedback_router
from app.api.notebooks import router as notebooks_router
from app.api.observability import router as observability_router
from app.api.settings import router as settings_router
from app.api.studio import router as studio_router
from app.api.tasks import router as tasks_router
from app.core.config import PROJECT_ROOT, AppSettings, get_settings
from app.core.db import aclose_db_pool, init_db_pool, run_db
from app.core.logging import get_logger, setup_logging
from app.feishu.status import get_feishu_worker_status
from app.schemas.common import HealthResponse
from app.workers.dispatcher import get_arq_workers_status

logger = get_logger(__name__)

__all__ = ["app", "get_gateway", "health"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    setup_logging()
    settings = get_settings()
    logger.info("ARQ dispatch mode: %s", settings.arq_dispatch_mode)
    if settings.arq_dispatch_mode == "auto":
        logger.warning(
            "ARQ_DISPATCH_MODE=auto is intended for local development only; "
            "set ARQ_DISPATCH_MODE=always in production/Docker."
        )
    try:
        await run_db(init_db_pool, settings.psycopg_dsn)
    except Exception as exc:
        logger.warning("DB pool startup deferred (%s); will initialize lazily on first request.", exc)
    init_gateway(settings)
    try:
        yield
    finally:
        await close_gateway()
        await aclose_db_pool()


app = FastAPI(title="MES-RAG Knowledge Workbench", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Admin-Token"],
)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "ui-assets").exists():
    app.mount("/ui-assets", StaticFiles(directory=str(FRONTEND_DIST / "ui-assets")), name="ui-assets")

# Register domain routers
app.include_router(settings_router)
app.include_router(notebooks_router)
app.include_router(documents_router)
app.include_router(document_viewer_router)
app.include_router(chat_router)
app.include_router(feedback_router)
app.include_router(studio_router)
app.include_router(tasks_router)
app.include_router(observability_router)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    vue_index = FRONTEND_DIST / "index.html"
    if vue_index.exists():
        return HTMLResponse(vue_index.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>MES-RAG Backend Running</h1>")


@app.get("/health")
async def health(settings: AppSettings = Depends(get_app_settings)) -> HealthResponse:
    feishu_status, workers_status = await asyncio.gather(
        get_feishu_worker_status(settings),
        get_arq_workers_status(settings),
    )
    return HealthResponse(
        status="ok",
        deployment_mode=settings.deployment_mode,
        arq_dispatch_mode=settings.arq_dispatch_mode,
        parser_provider=settings.parser.provider,
        llm_chat=settings.models.llm_chat.model,
        embedding=settings.models.embedding.model,
        rerank_model=settings.models.rerank.model,
        reject_threshold=settings.models.rerank.reject_threshold,
        vue_frontend_built=(FRONTEND_DIST / "index.html").exists(),
        feishu=feishu_status,
        workers=workers_status,
    )


@app.get("/assets/{rel_path:path}")
async def serve_asset(
    rel_path: str,
    settings: AppSettings = Depends(get_app_settings),
) -> FileResponse:
    root = settings.storage_root.resolve()
    target = (root / rel_path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(target)
