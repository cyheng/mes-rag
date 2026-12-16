"""Unit tests for RAGEngine: comparison balancing, query decomposition, and two-tier rejection."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import get_settings
from app.llm_gateway.model_gateway import ChatResult, RerankItem, RerankResult
from app.rag.engine import (
    STANDARD_REJECT_MSG,
    RAGEngine,
    _balance_candidates_by_doc,
    _balance_reranked_for_compare,
)
from app.rag.models import RetrievedChunk


def _chunk(
    cid: int,
    doc_id: str,
    doc_name: str,
    rrf: float = 0.02,
    rerank: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id=doc_id,
        doc_name=doc_name,
        category="MES",
        chunk_type="text",
        content=f"内容片段 {cid} 来自 {doc_name}",
        section_path="1.1 架构",
        locator_label=f"P{cid}",
        page_numbers=[cid],
        primary_page_no=cid,
        group_id=None,
        image_rel_path=None,
        rrf_score=rrf,
        rerank_score=rerank,
    )


def test_balance_candidates_by_doc_interleaves_top_docs() -> None:
    cands = [
        _chunk(1, "dA", "方案A.pdf", rrf=0.050),
        _chunk(2, "dA", "方案A.pdf", rrf=0.049),
        _chunk(3, "dA", "方案A.pdf", rrf=0.048),
        _chunk(4, "dB", "方案B.pdf", rrf=0.030),
        _chunk(5, "dB", "方案B.pdf", rrf=0.029),
    ]
    balanced = _balance_candidates_by_doc(cands, limit=4, max_docs=2)
    doc_ids = [c.doc_id for c in balanced]
    assert doc_ids.count("dA") == 2
    assert doc_ids.count("dB") == 2


def test_balance_reranked_for_compare_preserves_secondary_doc() -> None:
    reranked = [
        _chunk(1, "dA", "方案A.pdf", rerank=0.92),
        _chunk(2, "dA", "方案A.pdf", rerank=0.88),
        _chunk(3, "dA", "方案A.pdf", rerank=0.85),
        _chunk(4, "dA", "方案A.pdf", rerank=0.82),
        _chunk(5, "dB", "方案B.pdf", rerank=0.61),
        _chunk(6, "dB", "方案B.pdf", rerank=0.55),
    ]
    selected = _balance_reranked_for_compare(reranked, top_k=4, max_docs=2)
    docs = {c.doc_id for c in selected}
    assert docs == {"dA", "dB"}


def test_detect_llm_rejection_flags_head_marker_and_keeps_normal_answer() -> None:
    assert RAGEngine._detect_llm_rejection(f"{STANDARD_REJECT_MSG}\n原因：未提及报价。") is True
    assert RAGEngine._detect_llm_rejection("资料中未提及该故障码。") is True
    normal = (
        "方案A采用 OPC UA 与 PLC 集成 [方案A.pdf P42]；方案B未提及该项细节，其余指标详见 P18。"
        + "补充说明" * 60
    )
    assert RAGEngine._detect_llm_rejection(normal) is False


@pytest.mark.asyncio
async def test_decompose_query_parses_json_array_and_handles_fallback() -> None:
    gw = MagicMock()
    gw.chat = AsyncMock(
        return_value=ChatResult(
            content='["方案A固体制剂MES ERP集成方式", "方案B钢管厂MES ERP集成方式"]',
            model="glm-5.3-flash",
            prompt_tokens=80,
            completion_tokens=30,
            latency_ms=120,
        )
    )
    engine = RAGEngine(settings=get_settings(), gateway=gw)
    sub_qs, ms = await engine.decompose_query("对比方案A与方案B在 ERP 集成方式上的区别")
    assert sub_qs == ["方案A固体制剂MES ERP集成方式", "方案B钢管厂MES ERP集成方式"]
    assert ms == 120

    gw.chat = AsyncMock(
        return_value=ChatResult(content="not-json", model="glm-5.3-flash", prompt_tokens=10, completion_tokens=5, latency_ms=50)
    )
    fallback_qs, _ = await engine.decompose_query("对比方案A与方案B")
    assert fallback_qs == ["对比方案A与方案B"]


@pytest.mark.asyncio
async def test_tier1_rerank_threshold_rejection_short_circuits_llm() -> None:
    gw = MagicMock()
    gw.rerank = AsyncMock(
        return_value=RerankResult(items=[RerankItem(index=0, score=0.08)], model="cohere/rerank-v3.5", latency_ms=90)
    )
    gw.chat = AsyncMock()
    settings = get_settings().model_copy(update={"llm_guard_mode": "pattern"})
    engine = RAGEngine(settings=settings, gateway=gw)
    engine.retriever.retrieve = AsyncMock(return_value=([_chunk(1, "dA", "方案A.pdf")], {"embed_ms": 10, "db_ms": 5}))
    engine.retriever.attach_related_group_images_async = AsyncMock()

    resp = await engine.answer(question="西门子 S7-1500 报错 F-99999 的报价是多少？", reject_threshold_override=0.35)
    assert resp.rejected is True
    assert resp.reject_stage == "rerank_threshold"
    assert resp.answer == STANDARD_REJECT_MSG
    gw.chat.assert_not_awaited()
