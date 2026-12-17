"""Lifecycle latency, cost, storage, and Feishu worker observability routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings
from app.core.config import AppSettings
from app.core.db import run_db
from app.feishu.status import get_feishu_worker_status
from app.repositories import observability_repository as obs_repo
from app.schemas.observability import ObservabilityStatsResponse
from app.workers.dispatcher import get_arq_workers_status

router = APIRouter(tags=["observability"])


@router.get("/api/observability/stats")
async def observability_stats(
    settings: AppSettings = Depends(get_app_settings),
) -> ObservabilityStatsResponse:
    """Full lifecycle timing & cost observability (upload/parse/render/vlm/embed/db/summary + model calls)."""
    tot, by_scene, db_stat, ingest_rows = await run_db(obs_repo.load_observability_stats, settings.psycopg_dsn)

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

    feishu_status, workers_status = await asyncio.gather(
        get_feishu_worker_status(settings),
        get_arq_workers_status(settings),
    )
    return ObservabilityStatsResponse.model_validate(
        {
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
            "feishu": feishu_status,
            "workers": workers_status,
        }
    )
