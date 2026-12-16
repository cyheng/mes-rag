"""Application ingestion settings and model endpoint configuration routes."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import APIRouter, Depends, HTTPException
from openai import AsyncOpenAI

from app.api.deps import get_app_settings, reload_gateway, reset_shared_parser
from app.core.config import PROJECT_ROOT, AppSettings, get_settings
from app.core.db import run_db
from app.core.security import (
    is_origin_allowed_for_stored_key,
    require_admin,
    validate_api_key_env_name,
    validate_env_value,
    validate_model_base_url,
)
from app.repositories import settings_repository as settings_repo
from app.schemas.settings import (
    AppSettingsResponse,
    IngestionSettingsDTO,
    IngestionSettingsUpdate,
    ModelRoleDTO,
    ModelRoleUpdate,
    ModelsConfigResponse,
    ModelsConfigUpdate,
    ModelTestRequest,
    ModelTestResponse,
    ParserSettingsDTO,
)

router = APIRouter(tags=["settings"])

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


def _serialize_models_config(settings: AppSettings) -> ModelsConfigResponse:
    roles_out: dict[str, ModelRoleDTO] = {}
    for role in _MODEL_ROLES:
        cfg = getattr(settings.models, role)
        raw_key = os.getenv(cfg.api_key_env, "").strip()
        roles_out[role] = ModelRoleDTO(
            provider=cfg.provider,
            base_url=cfg.base_url,
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            api_key_masked=_mask_secret(raw_key),
            api_key_set=bool(raw_key),
            timeout_sec=cfg.timeout_sec,
            max_concurrency=cfg.max_concurrency,
            reasoning_effort=cfg.reasoning_effort or "",
            dimensions=(cfg.dimensions or 1024) if role == "embedding" else None,
            batch_size=cfg.batch_size if role == "embedding" else None,
            top_k=cfg.top_k if role == "rerank" else None,
            reject_threshold=cfg.reject_threshold if role == "rerank" else None,
        )

    return ModelsConfigResponse(
        deployment_mode=settings.deployment_mode,
        parser=ParserSettingsDTO(
            docling_device=settings.parser.docling_device,
            docling_num_threads=settings.parser.docling_num_threads,
            docling_page_chunk_size=settings.parser.docling_page_chunk_size,
        ),
        models=roles_out,
    )


@router.get("/api/settings", dependencies=[Depends(require_admin)])
async def get_app_settings_api(settings: AppSettings = Depends(get_app_settings)) -> AppSettingsResponse:
    cfg = await run_db(settings_repo.load_ingestion_settings, settings.psycopg_dsn)
    return AppSettingsResponse(ingestion=IngestionSettingsDTO.model_validate(cfg))


@router.put("/api/settings", dependencies=[Depends(require_admin)])
async def update_app_settings_api(
    req: IngestionSettingsUpdate,
    settings: AppSettings = Depends(get_app_settings),
) -> AppSettingsResponse:
    val = req.model_dump()
    await run_db(settings_repo.save_ingestion_settings, settings.psycopg_dsn, val)
    return AppSettingsResponse(ingestion=IngestionSettingsDTO.model_validate(val))


@router.get("/api/settings/models", dependencies=[Depends(require_admin)])
async def get_models_settings_api(settings: AppSettings = Depends(get_app_settings)) -> ModelsConfigResponse:
    return _serialize_models_config(settings)


@router.put("/api/settings/models", dependencies=[Depends(require_admin)])
async def update_models_settings_api(
    req: ModelsConfigUpdate,
    settings: AppSettings = Depends(get_app_settings),
) -> ModelsConfigResponse:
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
    reloaded = get_settings()
    await reload_gateway(reloaded)
    if parser_changed:
        reset_shared_parser()
    return _serialize_models_config(reloaded)


@router.post("/api/settings/models/test", dependencies=[Depends(require_admin)])
async def test_model_endpoint_api(
    req: ModelTestRequest,
    settings: AppSettings = Depends(get_app_settings),
) -> ModelTestResponse:
    """Run a tiny live connectivity probe against the specified model endpoint."""
    t0 = time.perf_counter()
    base_url = validate_model_base_url(req.base_url, allow_private=settings.allow_private_model_urls)
    model = req.model.strip()
    if not model:
        return ModelTestResponse(ok=False, latency_ms=0, detail="请先填写接口地址与模型名称")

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
                return ModelTestResponse(ok=True, latency_ms=ms, detail=f"连接成功，输出向量 {dim} 维（{ms}ms）")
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
                    return ModelTestResponse(ok=False, latency_ms=ms, detail=f"HTTP {r.status_code}: {r.text[:160]}")
                return ModelTestResponse(ok=True, latency_ms=ms, detail=f"精排接口连接成功（{ms}ms）")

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
            return ModelTestResponse(ok=True, latency_ms=ms, detail=f"连接成功（{ms}ms，返回：{sample or 'OK'}）")
        finally:
            await client.close()
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return ModelTestResponse(ok=False, latency_ms=ms, detail=f"连接失败：{str(exc)[:180]}")
