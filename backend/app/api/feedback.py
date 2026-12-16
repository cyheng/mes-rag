"""Online feedback collection and badcase evaluation dataset export routes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from app.api.deps import get_app_settings
from app.core.config import AppSettings
from app.core.db import run_db
from app.repositories import feedback_repository as feedback_repo
from app.schemas.feedback import FeedbackCreate, FeedbackListResponse, FeedbackSubmitResponse

router = APIRouter(tags=["feedback"])


def _parse_source_filter(source: str | None) -> str | None:
    if isinstance(source, str) and source.strip():
        source_filter = source.strip().lower()
        if source_filter not in ("web", "feishu"):
            raise HTTPException(status_code=400, detail="source 仅支持 web 或 feishu")
        return source_filter
    return None


@router.post("/api/feedback")
async def submit_feedback(
    req: FeedbackCreate,
    settings: AppSettings = Depends(get_app_settings),
) -> FeedbackSubmitResponse:
    """Record or update thumbs-up / thumbs-down + reason tag linked to message diagnostics."""
    if req.rating not in (-1, 1):
        raise HTTPException(status_code=400, detail="rating 只能为 1（赞）或 -1（踩）")
    res = await run_db(
        feedback_repo.upsert_feedback,
        settings.psycopg_dsn,
        message_id=req.message_id,
        conversation_id=req.conversation_id,
        rating=req.rating,
        reason_tag=req.reason_tag,
        comment=req.comment,
        question=req.question,
        rewritten_query=req.rewritten_query,
        answer_snapshot=req.answer_snapshot,
        citations=req.citations,
        diagnostics=req.diagnostics,
    )
    return FeedbackSubmitResponse.model_validate(res)


@router.get("/api/feedback")
async def list_feedback(
    rating: int | None = Query(default=None),
    reason_tag: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    settings: AppSettings = Depends(get_app_settings),
) -> FeedbackListResponse:
    """List online user feedback + summary counts for the Badcase Flywheel panel."""
    source_filter = _parse_source_filter(source)
    res = await run_db(
        feedback_repo.list_feedback,
        settings.psycopg_dsn,
        rating=rating,
        reason_tag=reason_tag,
        source_filter=source_filter,
        limit=limit,
    )
    return FeedbackListResponse.model_validate(res)


@router.get("/api/feedback/export-eval")
async def export_feedback_eval_dataset(
    include_positive: bool = False,
    source: str | None = Query(default=None),
    settings: AppSettings = Depends(get_app_settings),
) -> Response:
    """Export collected Badcases directly into eval_ablation.py Golden Dataset JSON schema."""
    source_filter = _parse_source_filter(source)
    rows, with_source = await run_db(
        feedback_repo.fetch_feedback_for_export,
        settings.psycopg_dsn,
        include_positive=include_positive,
        source_filter=source_filter,
    )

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
