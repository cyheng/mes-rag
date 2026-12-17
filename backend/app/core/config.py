from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class ParserConfig(BaseModel):
    provider: str = "local_docling"
    docling_device: str = "cpu"
    docling_num_threads: int = 4
    docling_batch_size: int = 2
    docling_page_chunk_size: int = 20
    docling_do_ocr: bool = False
    docling_do_table_structure: bool = True
    libreoffice_bin: str = "auto"
    max_online_upload_pages: int = 0


class ModelEndpointConfig(BaseModel):
    provider: str
    base_url: str
    api_key_env: str
    model: str
    timeout_sec: int = 60
    max_concurrency: int = 5
    # Optional role-specific fields
    dimensions: int | None = None
    batch_size: int = 32
    top_k: int = 6
    reject_threshold: float = 0.25
    reasoning_effort: str | None = None

    @property
    def api_key(self) -> str:
        val = os.getenv(self.api_key_env, "").strip()
        if not val:
            if self.provider in ("ollama", "ollama_local", "vllm", "local", "openai_compatible"):
                return "ollama"
            raise RuntimeError(f"Missing required environment variable: {self.api_key_env}")
        return val


class ModelsBundleConfig(BaseModel):
    llm_chat: ModelEndpointConfig
    llm_fast: ModelEndpointConfig
    vlm_triage: ModelEndpointConfig
    vlm_hd: ModelEndpointConfig
    embedding: ModelEndpointConfig
    rerank: ModelEndpointConfig


class AppSettings(BaseModel):
    deployment_mode: str = "cloud"
    database_url: str
    redis_url: str
    storage_root: Path
    parser: ParserConfig
    models: ModelsBundleConfig
    corpus_fallback_dirs: list[Path] = Field(default_factory=list)
    arq_dispatch_mode: str = "auto"  # auto | always | disabled
    db_pool_min_size: int = 2
    db_pool_max_size: int = 20
    # Input guard for user questions / Studio topics: llm (pattern + llm_fast scope check) | pattern | off
    llm_guard_mode: str = "llm"
    # Directories that POST /api/documents/ingest-local is allowed to read from
    local_ingest_roots: list[Path] = Field(default_factory=list)
    # Optional admin token protecting /api/settings/*, upload, delete, and ingest-local
    admin_api_key: str = ""
    # Allowed browser origins for CORS (comma-separated via CORS_ALLOWED_ORIGINS)
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )
    # Whether model base_url may point to private/loopback addresses (auto-enabled in private deployment_mode)
    allow_private_model_urls: bool = False
    # Per-IP per-minute rate limits (0 disables)
    rate_limit_chat_per_min: int = 30
    rate_limit_studio_per_min: int = 15
    # Feishu (Lark) P2P bot via WebSocket long connection (disabled by default)
    feishu_enabled: bool = False
    feishu_app_id: str = ""
    feishu_app_secret: str = Field(default="", repr=False)
    feishu_allowed_open_ids: list[str] = Field(default_factory=list)
    feishu_session_timeout_min: int = 30
    public_web_base_url: str = ""

    @property
    def psycopg_dsn(self) -> str:
        """Convert SQLAlchemy-style URL to standard psycopg3 DSN."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Models config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    config_rel = os.getenv("MODELS_CONFIG_PATH", "config/models.yaml")
    config_path = Path(config_rel)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    raw = _load_yaml(config_path)
    storage_rel = os.getenv("STORAGE_ROOT", "storage")
    storage_root = Path(storage_rel)
    if not storage_root.is_absolute():
        storage_root = PROJECT_ROOT / storage_root

    db_url = os.getenv("DATABASE_URL", "postgresql+psycopg://mesrag:mesrag_dev_pass@127.0.0.1:5432/mesrag")
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")

    parser_raw = dict(raw.get("parser", {}))
    env_lo = os.getenv("LIBREOFFICE_BIN", "").strip()
    if env_lo:
        parser_raw["libreoffice_bin"] = env_lo

    raw_fallbacks = os.getenv("CORPUS_FALLBACK_DIRS", "").strip()
    fallback_dirs = [Path(p.strip()) for p in raw_fallbacks.split(os.pathsep) if p.strip()]

    raw_arq_mode = os.getenv("ARQ_DISPATCH_MODE")
    if raw_arq_mode is None or not raw_arq_mode.strip():
        arq_mode = "auto"
    else:
        arq_mode = raw_arq_mode.strip().lower()
        if arq_mode not in ("auto", "always", "disabled"):
            raise ValueError(
                f"Invalid ARQ_DISPATCH_MODE={arq_mode!r}; expected one of: auto, always, disabled"
            )

    guard_mode = os.getenv("LLM_GUARD_MODE", "llm").strip().lower()
    if guard_mode not in ("llm", "pattern", "off"):
        guard_mode = "llm"

    raw_ingest_roots = os.getenv("LOCAL_INGEST_ROOTS", "").strip()
    ingest_roots: list[Path] = []
    for p in raw_ingest_roots.split(os.pathsep):
        p = p.strip()
        if not p:
            continue
        root = Path(p)
        ingest_roots.append(root if root.is_absolute() else PROJECT_ROOT / root)
    if not ingest_roots:
        ingest_roots = [PROJECT_ROOT / "data"]

    admin_api_key = os.getenv("ADMIN_API_KEY", "").strip()

    raw_cors = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    if raw_cors:
        cors_origins = [o.strip().rstrip("/") for o in raw_cors.split(",") if o.strip() and o.strip() != "*"]
    else:
        cors_origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]

    dep_mode = raw.get("deployment_mode", "cloud")
    raw_allow_private = os.getenv("ALLOW_PRIVATE_MODEL_URLS", "").strip().lower()
    if raw_allow_private in ("1", "true", "yes", "on"):
        allow_private_urls = True
    elif raw_allow_private in ("0", "false", "no", "off"):
        allow_private_urls = False
    else:
        allow_private_urls = dep_mode == "private"

    feishu_enabled = os.getenv("FEISHU_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
    feishu_app_id = os.getenv("FEISHU_APP_ID", "").strip()
    feishu_app_secret = os.getenv("FEISHU_APP_SECRET", "").strip()
    raw_allowed = os.getenv("FEISHU_ALLOWED_OPEN_IDS", "").strip()
    feishu_allowed_open_ids = [x.strip() for x in raw_allowed.split(",") if x.strip()]
    try:
        feishu_session_timeout_min = max(1, int(os.getenv("FEISHU_SESSION_TIMEOUT_MIN", "30").strip() or "30"))
    except ValueError:
        feishu_session_timeout_min = 30
    public_web_base_url = os.getenv("PUBLIC_WEB_BASE_URL", "").strip().rstrip("/")
    if not public_web_base_url.startswith(("http://", "https://")):
        public_web_base_url = ""

    return AppSettings(
        deployment_mode=dep_mode,
        database_url=db_url,
        redis_url=redis_url,
        storage_root=storage_root,
        parser=ParserConfig(**parser_raw),
        models=ModelsBundleConfig(**raw["models"]),
        corpus_fallback_dirs=fallback_dirs,
        arq_dispatch_mode=arq_mode,
        db_pool_min_size=max(1, int(os.getenv("DB_POOL_MIN_SIZE", "2"))),
        db_pool_max_size=max(2, int(os.getenv("DB_POOL_MAX_SIZE", "20"))),
        llm_guard_mode=guard_mode,
        local_ingest_roots=ingest_roots,
        admin_api_key=admin_api_key,
        cors_allowed_origins=cors_origins,
        allow_private_model_urls=allow_private_urls,
        rate_limit_chat_per_min=max(0, int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "30"))),
        rate_limit_studio_per_min=max(0, int(os.getenv("RATE_LIMIT_STUDIO_PER_MIN", "15"))),
        feishu_enabled=feishu_enabled,
        feishu_app_id=feishu_app_id,
        feishu_app_secret=feishu_app_secret,
        feishu_allowed_open_ids=feishu_allowed_open_ids,
        feishu_session_timeout_min=feishu_session_timeout_min,
        public_web_base_url=public_web_base_url,
    )
