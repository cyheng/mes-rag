"""Regression tests for local-rank RRF fusion in HybridRetriever."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.config import get_settings
from app.llm_gateway.model_gateway import EmbedResult
from app.rag.retriever import (
    ROUTED_DOC_BOOST,
    HybridRetriever,
    RankedRow,
    fuse_rrf_candidates,
    tag_ranked_rows,
)


def _row(
    cid: int,
    doc_id: str,
    doc_name: str,
    score: float,
) -> tuple[Any, ...]:
    """Build a DB row tuple matching HybridRetriever._run_queries SELECT columns."""
    return (
        cid,
        doc_id,
        doc_name,
        "MES",
        "text",
        f"chunk {cid} from {doc_name}",
        "1.1 架构",
        f"P{cid}",
        [cid],
        cid,
        None,
        None,
        score,
    )


def test_routed_doc_order_swap_keeps_equal_top1_rrf() -> None:
    """Case (a): swapping concatenation order of two routed docs must not bias their #1 RRF scores."""
    doc_a_bm25 = [_row(100 + i, "docA", "方案A.pdf", 10.0 - i * 0.1) for i in range(1, 13)]
    doc_b_bm25 = [_row(200 + i, "docB", "方案B.pdf", 10.0 - i * 0.1) for i in range(1, 13)]
    doc_a_vec = [_row(100 + i, "docA", "方案A.pdf", 0.95 - i * 0.01) for i in range(1, 13)]
    doc_b_vec = [_row(200 + i, "docB", "方案B.pdf", 0.95 - i * 0.01) for i in range(1, 13)]

    tagged_a_b = tag_ranked_rows("routed:docA", doc_a_bm25)
    tagged_b_b = tag_ranked_rows("routed:docB", doc_b_bm25)
    tagged_a_v = tag_ranked_rows("routed:docA", doc_a_vec)
    tagged_b_v = tag_ranked_rows("routed:docB", doc_b_vec)

    res_ab, b_hits_ab, v_hits_ab = fuse_rrf_candidates(
        [*tagged_a_b, *tagged_b_b],
        [*tagged_a_v, *tagged_b_v],
        routed_doc_ids=["docA", "docB"],
        top_k=24,
        rrf_k=60,
    )
    res_ba, b_hits_ba, v_hits_ba = fuse_rrf_candidates(
        [*tagged_b_b, *tagged_a_b],
        [*tagged_b_v, *tagged_a_v],
        routed_doc_ids=["docB", "docA"],
        top_k=24,
        rrf_k=60,
    )

    scores_ab = {c.chunk_id: c.rrf_score for c in res_ab}
    scores_ba = {c.chunk_id: c.rrf_score for c in res_ba}

    expected_top1 = 2.0 * ROUTED_DOC_BOOST / (60 + 1)
    assert scores_ab[101] == pytest.approx(expected_top1)
    assert scores_ab[201] == pytest.approx(expected_top1)
    assert scores_ab[101] == pytest.approx(scores_ab[201])

    # Every chunk's RRF score is invariant to group concatenation order
    assert scores_ab == pytest.approx(scores_ba)
    assert (b_hits_ab, v_hits_ab) == (24, 24)
    assert (b_hits_ba, v_hits_ba) == (24, 24)


def test_global_fallback_top1_uses_local_rank_one() -> None:
    """Case (b): global fallback #1 must be scored at local_rank=1, not post-concatenation rank."""
    doc_a_rows = [_row(100 + i, "docA", "方案A.pdf", 8.0 - i * 0.1) for i in range(1, 13)]
    doc_b_rows = [_row(200 + i, "docB", "方案B.pdf", 8.0 - i * 0.1) for i in range(1, 13)]
    fallback_rows = [
        _row(301, "docC", "未提及方案C.pdf", 9.5),
        _row(302, "docC", "未提及方案C.pdf", 7.2),
    ]

    bm25_cands = [
        *tag_ranked_rows("routed:docA", doc_a_rows),
        *tag_ranked_rows("routed:docB", doc_b_rows),
        *tag_ranked_rows("global_fallback", fallback_rows),
    ]
    vec_cands = [
        *tag_ranked_rows("routed:docA", doc_a_rows),
        *tag_ranked_rows("routed:docB", doc_b_rows),
        *tag_ranked_rows("global_fallback", fallback_rows),
    ]

    results, bm25_hits, vec_hits = fuse_rrf_candidates(
        bm25_cands,
        vec_cands,
        routed_doc_ids=["docA", "docB"],
        top_k=30,
        rrf_k=60,
    )
    by_id = {c.chunk_id: c for c in results}

    # Unrouted global fallback #1 uses boost=1.0 and local_rank=1 on both channels (not rank=25)
    assert by_id[301].rrf_score == pytest.approx(2.0 * (1.0 / (60 + 1)))
    assert by_id[302].rrf_score == pytest.approx(2.0 * (1.0 / (60 + 2)))
    # Routed doc #1 still gets 1.35 boost at local_rank=1
    assert by_id[101].rrf_score == pytest.approx(2.0 * (ROUTED_DOC_BOOST / (60 + 1)))
    assert by_id[201].rrf_score == pytest.approx(2.0 * (ROUTED_DOC_BOOST / (60 + 1)))
    assert (bm25_hits, vec_hits) == (26, 26)


def test_duplicate_chunk_across_groups_uses_best_local_rank_without_double_counting_or_rank_pollution() -> None:
    """Case (c): duplicate chunks contribute once with min(local_rank) and never pollute later ranks."""
    # Chunk 102 is local_rank=2 in routed:docA (score 5.0) and local_rank=1 in global_fallback (score 6.5).
    # Chunk 301 is local_rank=2 in global_fallback; chunk 201 is local_rank=1 in routed:docB.
    doc_a = [
        _row(101, "docA", "方案A.pdf", 8.0),
        _row(102, "docA", "方案A.pdf", 5.0),
    ]
    doc_b = [
        _row(201, "docB", "方案B.pdf", 7.0),
        _row(202, "docB", "方案B.pdf", 6.0),
    ]
    global_fb = [
        _row(102, "docA", "方案A.pdf", 6.5),  # duplicate of routed:docA chunk 102, better local rank=1
        _row(301, "docC", "方案C.pdf", 6.0),  # local rank=2 in global_fallback
    ]

    bm25_cands = [
        *tag_ranked_rows("routed:docA", doc_a),
        *tag_ranked_rows("routed:docB", doc_b),
        *tag_ranked_rows("global_fallback", global_fb),
    ]
    # Vector channel only returns chunk 102 (local_rank=1) to also verify cross-channel summation
    vec_cands = tag_ranked_rows("routed:docA", [_row(102, "docA", "方案A.pdf", 0.91)])

    results, bm25_hits, vec_hits = fuse_rrf_candidates(
        bm25_cands,
        vec_cands,
        routed_doc_ids=["docA", "docB"],
        top_k=10,
        rrf_k=60,
    )
    by_id = {c.chunk_id: c for c in results}

    # Chunk 102: BM25 min(2, 1) = 1 (counted ONCE) + vector rank 1, both with 1.35 boost
    assert by_id[102].rrf_score == pytest.approx(
        ROUTED_DOC_BOOST / (60 + 1) + ROUTED_DOC_BOOST / (60 + 1)
    )
    assert by_id[102].bm25_score == pytest.approx(6.5)
    assert by_id[102].vector_score == pytest.approx(0.91)

    # Chunk 201 (routed:docB #1) and chunk 301 (global_fallback #2) are unpolluted by earlier groups
    assert by_id[201].rrf_score == pytest.approx(ROUTED_DOC_BOOST / (60 + 1))
    assert by_id[301].rrf_score == pytest.approx(1.0 / (60 + 2))

    # Deduplicated hit counts: 5 unique BM25 chunks (101, 102, 201, 202, 301), 1 vector chunk (102)
    assert bm25_hits == 5
    assert vec_hits == 1


def test_tag_ranked_rows_skips_intra_group_duplicate_without_consuming_rank_slot() -> None:
    """Case (c) intra-group guard: duplicate chunk inside one list must not shift following local ranks."""
    rows = [
        _row(10, "docA", "方案A.pdf", 9.0),
        _row(10, "docA", "方案A.pdf", 8.5),  # duplicate within same group
        _row(11, "docA", "方案A.pdf", 8.0),
    ]
    tagged = tag_ranked_rows("global", rows)
    assert [(t.row[0], t.local_rank, t.source) for t in tagged] == [
        (10, 1, "global"),
        (11, 2, "global"),
    ]


def test_single_group_non_routed_recall_unchanged() -> None:
    """Case (d): standard non-routed single-group recall preserves exact RRF scores, ordering, and top_k."""
    bm25_rows = [
        _row(1, "doc1", "文档1.pdf", 9.0),
        _row(2, "doc2", "文档2.pdf", 7.0),
        _row(3, "doc3", "文档3.pdf", 5.0),
    ]
    vec_rows = [
        _row(2, "doc2", "文档2.pdf", 0.92),
        _row(4, "doc4", "文档4.pdf", 0.88),
        _row(1, "doc1", "文档1.pdf", 0.80),
    ]

    results, bm25_hits, vec_hits = fuse_rrf_candidates(
        tag_ranked_rows("global", bm25_rows),
        tag_ranked_rows("global", vec_rows),
        routed_doc_ids=[],
        top_k=3,
        rrf_k=60,
    )

    assert bm25_hits == 3
    assert vec_hits == 3
    assert len(results) == 3

    # Chunk 2: BM25 rank 2 + Vec rank 1 = 1/62 + 1/61
    # Chunk 1: BM25 rank 1 + Vec rank 3 = 1/61 + 1/63
    # Chunk 4: Vec rank 2 = 1/62
    # Chunk 3: BM25 rank 3 = 1/63 (truncated by top_k=3)
    assert [c.chunk_id for c in results] == [2, 1, 4]
    assert results[0].rrf_score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert results[1].rrf_score == pytest.approx(1.0 / 61 + 1.0 / 63)
    assert results[2].rrf_score == pytest.approx(1.0 / 62)


def test_fuse_rrf_candidates_rejects_invalid_local_rank() -> None:
    bad = [RankedRow(source="global", local_rank=0, row=_row(1, "d1", "a.pdf", 1.0))]
    with pytest.raises(ValueError, match="local_rank must be >= 1"):
        fuse_rrf_candidates(bad, [])


class _FakeCursor:
    def __init__(self, responses: list[list[tuple[Any, ...]]]) -> None:
        self._responses = list(responses)

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        return None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._responses.pop(0)


class _FakeConn:
    def __init__(self, responses: list[list[tuple[Any, ...]]]) -> None:
        self._cursor = _FakeCursor(responses)

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def rollback(self) -> None:
        return None


@pytest.mark.asyncio
async def test_hybrid_retriever_retrieve_routed_vs_non_routed_end_to_end() -> None:
    """End-to-end test of HybridRetriever.retrieve() verifying DB group tagging and stats."""
    gw = MagicMock()
    gw.embed = AsyncMock(
        return_value=EmbedResult(vectors=[[0.1, 0.2]], model="embed-test", prompt_tokens=10, latency_ms=12)
    )
    retriever = HybridRetriever(settings=get_settings(), gateway=gw)

    # Routed scenario: 2 routed docs (docA, docB) + global fallback (with overlap on chunk 101)
    doc_a_bm25 = [_row(100 + i, "docA", "方案A.pdf", 10.0 - i) for i in range(1, 5)]
    doc_a_vec = [_row(100 + i, "docA", "方案A.pdf", 0.9 - i * 0.05) for i in range(1, 5)]
    doc_b_bm25 = [_row(200 + i, "docB", "方案B.pdf", 10.0 - i) for i in range(1, 5)]
    doc_b_vec = [_row(200 + i, "docB", "方案B.pdf", 0.9 - i * 0.05) for i in range(1, 5)]
    fb_bm25 = [_row(301, "docC", "方案C.pdf", 9.0), _row(101, "docA", "方案A.pdf", 8.5)]
    fb_vec = [_row(301, "docC", "方案C.pdf", 0.88), _row(201, "docB", "方案B.pdf", 0.86)]

    responses = [doc_a_bm25, doc_a_vec, doc_b_bm25, doc_b_vec, fb_bm25, fb_vec]

    @contextmanager
    def _fake_db(_dsn: str):
        yield _FakeConn(responses)

    with (
        patch("app.repositories.retrieval_repository.db_connection", side_effect=_fake_db),
        patch.object(retriever, "_detect_mentioned_docs", return_value=["docA", "docB"]),
    ):
        chunks, stats = await retriever.retrieve(query="对比方案A和方案B", top_k=10, rrf_k=60)

    by_id = {c.chunk_id: c for c in chunks}
    assert by_id[101].rrf_score == pytest.approx(by_id[201].rrf_score)
    assert by_id[101].rrf_score == pytest.approx(2.0 * ROUTED_DOC_BOOST / 61)
    assert by_id[301].rrf_score == pytest.approx(2.0 * 1.0 / 61)
    # 4 (docA) + 4 (docB) + 1 new (docC 301); duplicates 101 / 201 not double-counted
    assert stats["bm25_hits"] == 9
    assert stats["vector_hits"] == 9
    assert stats["routed_docs_count"] == 2
    assert stats["fused_count"] == 9

    # Non-routed single-group scenario
    single_responses = [
        [_row(1, "doc1", "文档1.pdf", 5.0), _row(2, "doc2", "文档2.pdf", 4.0)],
        [_row(2, "doc2", "文档2.pdf", 0.9), _row(1, "doc1", "文档1.pdf", 0.8)],
    ]

    @contextmanager
    def _fake_db_single(_dsn: str):
        yield _FakeConn(single_responses)

    with (
        patch("app.repositories.retrieval_repository.db_connection", side_effect=_fake_db_single),
        patch.object(retriever, "_detect_mentioned_docs", return_value=[]),
    ):
        chunks_single, stats_single = await retriever.retrieve(query="MES 架构", top_k=5, rrf_k=60)

    assert len(chunks_single) == 2
    assert chunks_single[0].rrf_score == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert chunks_single[1].rrf_score == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert stats_single["bm25_hits"] == 2
    assert stats_single["vector_hits"] == 2
    assert stats_single["routed_docs_count"] == 0
