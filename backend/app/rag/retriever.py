"""ParadeDB Hybrid Retriever: pg_search BM25 (jieba + code_tokens) + pgvector HNSW + RRF fusion."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from app.core.config import AppSettings, get_settings
from app.core.db import run_db
from app.core.logging import get_logger
from app.llm_gateway.model_gateway import ModelGateway
from app.repositories import retrieval_repository as retrieval_repo

logger = get_logger(__name__)
from app.ingestion.postprocess import extract_code_tokens
from app.rag.grounding import ScopeDocMeta
from app.rag.models import RetrievedChunk, ScopeFilter

ROUTED_DOC_BOOST = 1.35


@dataclass(frozen=True)
class RankedRow:
    """Single recall hit tagged with its source group and 1-based local rank."""

    source: str
    local_rank: int
    row: tuple[Any, ...]


def tag_ranked_rows(source: str, rows: Sequence[tuple[Any, ...]]) -> list[RankedRow]:
    """Attach source group and 1-based local rank to a single recall group's rows.

    Duplicate chunk IDs within the same group are skipped without consuming a rank slot.
    """
    tagged: list[RankedRow] = []
    seen_in_group: set[int] = set()
    local_rank = 0
    for row in rows:
        cid = int(row[0])
        if cid in seen_in_group:
            continue
        seen_in_group.add(cid)
        local_rank += 1
        tagged.append(RankedRow(source=source, local_rank=local_rank, row=row))
    return tagged


def fuse_rrf_candidates(
    bm25_candidates: Sequence[RankedRow],
    vec_candidates: Sequence[RankedRow],
    *,
    routed_doc_ids: Sequence[str] = (),
    top_k: int = 20,
    rrf_k: int = 60,
    routed_boost: float = ROUTED_DOC_BOOST,
) -> tuple[list[RetrievedChunk], int, int]:
    """Fuse multi-group BM25 and vector recall hits using per-group local ranks.

    Within each retrieval channel (BM25 / vector), a chunk appearing in multiple
    recall groups contributes to RRF only once using its best (minimum) local rank.
    Returns ``(fused_chunks[:top_k], unique_bm25_hits, unique_vector_hits)``.
    """
    routed_set = set(routed_doc_ids)
    merged: dict[int, RetrievedChunk] = {}

    def _ensure(row: tuple[Any, ...]) -> RetrievedChunk:
        cid = int(row[0])
        if cid not in merged:
            merged[cid] = RetrievedChunk(
                chunk_id=cid,
                doc_id=row[1],
                doc_name=row[2],
                category=row[3],
                chunk_type=row[4],
                content=row[5],
                section_path=row[6],
                locator_label=row[7],
                page_numbers=list(row[8] or []),
                primary_page_no=row[9],
                group_id=row[10],
                image_rel_path=row[11],
            )
        return merged[cid]

    best_bm25_rank: dict[int, int] = {}
    for cand in bm25_candidates:
        if cand.local_rank < 1:
            raise ValueError(f"local_rank must be >= 1, got {cand.local_rank}")
        cid = int(cand.row[0])
        ch = _ensure(cand.row)
        ch.bm25_score = max(ch.bm25_score, float(cand.row[12] or 0.0))
        prev = best_bm25_rank.get(cid)
        if prev is None or cand.local_rank < prev:
            best_bm25_rank[cid] = cand.local_rank

    for cid, rank in best_bm25_rank.items():
        ch = merged[cid]
        boost = routed_boost if ch.doc_id in routed_set else 1.0
        ch.rrf_score += boost / (rrf_k + rank)

    best_vec_rank: dict[int, int] = {}
    for cand in vec_candidates:
        if cand.local_rank < 1:
            raise ValueError(f"local_rank must be >= 1, got {cand.local_rank}")
        cid = int(cand.row[0])
        ch = _ensure(cand.row)
        ch.vector_score = max(ch.vector_score, float(cand.row[12] or 0.0))
        prev = best_vec_rank.get(cid)
        if prev is None or cand.local_rank < prev:
            best_vec_rank[cid] = cand.local_rank

    for cid, rank in best_vec_rank.items():
        ch = merged[cid]
        boost = routed_boost if ch.doc_id in routed_set else 1.0
        ch.rrf_score += boost / (rrf_k + rank)

    results = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)[:top_k]
    return results, len(best_bm25_rank), len(best_vec_rank)


class HybridRetriever:
    def __init__(self, settings: AppSettings | None = None, gateway: ModelGateway | None = None) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or ModelGateway(self.settings)

    def _resolve_doc_ids(
        self,
        conn: psycopg.Connection,
        scope: ScopeFilter | None,
    ) -> list[str] | None:
        return retrieval_repo.resolve_scope_doc_ids(
            conn,
            mode=scope.mode if scope else "all",
            doc_ids=scope.doc_ids if scope else None,
            categories=scope.categories if scope else None,
            notebook_id=scope.notebook_id if scope else None,
            include_archived=bool(scope and scope.include_archived),
        )

    def _detect_mentioned_docs(
        self,
        conn: psycopg.Connection,
        query: str,
        include_archived: bool = False,
    ) -> list[str]:
        """IDF-weighted filename entity routing: boosts rare project/factory terms while down-weighting frequent brand words."""
        import math
        import re
        from collections import Counter

        all_docs = retrieval_repo.list_ready_doc_names(conn, include_archived=include_archived)
        if not all_docs:
            return []

        q_lower = query.lower()
        stop_words = {
            "mes", "erp", "wms", "qms", "plm", "aps", "eam", "scada", "iot",
            "系统", "方案", "解决", "解决方案", "技术", "项目", "介绍", "培训", "管理",
            "制造", "智能", "生产", "企业", "需求", "整体", "通用", "文件", "设备",
            "集团", "工厂", "车间", "信息", "信息化", "工艺", "质量", "物流", "标准",
            "ppt", "pdf", "pptx", "docx",
        }

        def _doc_terms(fname: str) -> set[str]:
            stem = re.sub(r"\.(pdf|pptx|docx|md)$", "", fname, flags=re.I)
            raw_parts = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_.-]{3,}", stem)
            terms: set[str] = set()
            for part in raw_parts:
                pl = part.lower()
                if pl in stop_words or re.fullmatch(r"\d+(?:\.\d+)?", pl) or re.fullmatch(r"共\d+[页张]", pl):
                    continue
                if len(pl) <= 8:
                    terms.add(pl)
                if re.fullmatch(r"[\u4e00-\u9fff]+", pl) and len(pl) >= 4:
                    for sub_len in (4, 3, 2):
                        for i in range(0, len(pl) - sub_len + 1):
                            sub = pl[i : i + sub_len]
                            if sub not in stop_words:
                                terms.add(sub)
            return terms

        doc_term_map: dict[str, set[str]] = {}
        df: Counter[str] = Counter()
        for did, fname in all_docs:
            tset = _doc_terms(fname)
            doc_term_map[did] = tset
            for t in tset:
                df[t] += 1

        total_docs = len(all_docs)
        scored: list[tuple[float, str]] = []
        for did, tset in doc_term_map.items():
            matched = [t for t in tset if t in q_lower]
            if not matched:
                continue
            # Keep longest non-redundant matched terms so "固体制剂" isn't double-counted with "固体" + "制剂"
            matched.sort(key=len, reverse=True)
            kept: list[str] = []
            for t in matched:
                if not any(t in longer for longer in kept):
                    kept.append(t)

            score = 0.0
            for t in kept:
                idf = math.log((total_docs + 1) / (df[t] + 1)) + 1.0
                score += idf * (1.0 + 0.35 * min(len(t), 6))
            if score >= 4.2:
                scored.append((score, did))

        if not scored:
            return []
        scored.sort(key=lambda x: x[0], reverse=True)
        top_score = scored[0][0]
        return [did for sc, did in scored if sc >= max(4.2, top_score * 0.52)][:3]

    async def retrieve(
        self,
        query: str,
        scope: ScopeFilter | None = None,
        mode: str = "hybrid",  # vector | bm25 | hybrid
        top_k: int = 20,
        rrf_k: int = 60,
        exclude_visual: bool = False,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        t0 = time.perf_counter()
        query_vec_literal: str | None = None
        embed_ms = 0

        if mode in ("vector", "hybrid"):
            emb_res = await self.gateway.embed([query], role="embedding")
            embed_ms = emb_res.latency_ms
            if emb_res.vectors:
                query_vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb_res.vectors[0]) + "]"

        code_q = extract_code_tokens(query)
        include_archived = bool(scope and scope.include_archived)
        t_db = time.perf_counter()

        def _query_db() -> tuple[list[RankedRow], list[RankedRow], list[str], bool]:
            b_groups, v_groups, routed, empty = retrieval_repo.run_hybrid_recall(
                self.settings.psycopg_dsn,
                query=query,
                code_q=code_q,
                query_vec_literal=query_vec_literal,
                scope_mode=scope.mode if scope else "all",
                scope_doc_ids=scope.doc_ids if scope else None,
                scope_categories=scope.categories if scope else None,
                scope_notebook_id=scope.notebook_id if scope else None,
                include_archived=include_archived,
                mode=mode,
                top_k=top_k,
                exclude_visual=exclude_visual,
                detect_mentioned_docs_fn=lambda conn: self._detect_mentioned_docs(
                    conn,
                    query,
                    include_archived=include_archived,
                ),
            )
            if empty:
                return [], [], [], True
            b_all: list[RankedRow] = []
            for source, rows in b_groups:
                b_all.extend(tag_ranked_rows(source, rows))
            v_all: list[RankedRow] = []
            for source, rows in v_groups:
                v_all.extend(tag_ranked_rows(source, rows))
            return b_all, v_all, routed, False

        bm25_candidates, vec_candidates, routed_doc_ids, empty_scope = await run_db(_query_db)
        if empty_scope:
            return [], {"embed_ms": embed_ms, "db_ms": 0, "bm25_hits": 0, "vector_hits": 0}

        db_ms = int((time.perf_counter() - t_db) * 1000)

        # 3. Reciprocal Rank Fusion (RRF) using per-group local ranks + mild boost for filename-routed docs
        results, bm25_hits, vec_hits = fuse_rrf_candidates(
            bm25_candidates,
            vec_candidates,
            routed_doc_ids=routed_doc_ids,
            top_k=top_k,
            rrf_k=rrf_k,
        )
        total_ms = int((time.perf_counter() - t0) * 1000)
        stats = {
            "mode": mode,
            "embed_ms": embed_ms,
            "db_ms": db_ms,
            "retrieve_total_ms": total_ms,
            "bm25_hits": bm25_hits,
            "vector_hits": vec_hits,
            "fused_count": len(results),
            "routed_docs_count": len(routed_doc_ids),
            "code_tokens_query": code_q,
        }
        return results, stats

    def attach_related_group_images(self, chunks: list[RetrievedChunk]) -> None:
        """FR-A5 + FR-C3: attach sibling slide screenshots from same (doc_id, group_id) for visual verification."""
        group_keys = {(c.doc_id, c.group_id) for c in chunks if c.group_id}
        if not group_keys:
            return
        imgs_by_group = retrieval_repo.fetch_group_page_images(self.settings.psycopg_dsn, group_keys)
        for (doc_id, gid), imgs in imgs_by_group.items():
            for c in chunks:
                if c.doc_id == doc_id and c.group_id == gid:
                    c.related_images = imgs

    async def attach_related_group_images_async(self, chunks: list[RetrievedChunk]) -> None:
        if not any(c.group_id for c in chunks):
            return
        await run_db(self.attach_related_group_images, chunks)

    def fetch_scope_doc_metas(self, scope: ScopeFilter | None) -> list[ScopeDocMeta]:
        """Fetch lightweight metadata (file_name, category, rel_path) of active ready docs in scope."""
        rows = retrieval_repo.fetch_scope_doc_meta_rows(
            self.settings.psycopg_dsn,
            scope_mode=scope.mode if scope else "all",
            scope_doc_ids=scope.doc_ids if scope else None,
            scope_categories=scope.categories if scope else None,
            scope_notebook_id=scope.notebook_id if scope else None,
            include_archived=bool(scope and scope.include_archived),
        )
        return [
            ScopeDocMeta(doc_id=r[0], file_name=r[1], category=r[2], rel_path=r[3])
            for r in rows
        ]

    async def fetch_scope_doc_metas_async(self, scope: ScopeFilter | None) -> list[ScopeDocMeta]:
        return await run_db(self.fetch_scope_doc_metas, scope)
