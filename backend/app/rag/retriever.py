"""ParadeDB Hybrid Retriever: pg_search BM25 (jieba + code_tokens) + pgvector HNSW + RRF fusion."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from app.core.config import AppSettings, get_settings
from app.core.db import db_connection, run_db
from app.gateway.model_gateway import ModelGateway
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
        include_archived = bool(scope and scope.include_archived)
        active_clause = "" if include_archived else " AND d.is_active = TRUE"

        if scope is None or scope.mode == "all":
            return None
        if scope.mode == "docs":
            return scope.doc_ids or []
        with conn.cursor() as cur:
            if scope.mode == "categories" and scope.categories:
                cur.execute(
                    f"SELECT d.id::text FROM documents d WHERE d.status = 'ready' AND d.category = ANY(%s){active_clause};",
                    (scope.categories,),
                )
                return [r[0] for r in cur.fetchall()]
            if scope.mode == "notebook" and scope.notebook_id:
                cur.execute(
                    f"""
                    SELECT d.id::text FROM documents d
                    JOIN notebook_documents nd ON nd.doc_id = d.id
                    WHERE d.status = 'ready' AND nd.notebook_id = %s{active_clause};
                    """,
                    (scope.notebook_id,),
                )
                return [r[0] for r in cur.fetchall()]
        return None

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

        where_sql = "status = 'ready'" if include_archived else "status = 'ready' AND is_active = TRUE"
        with conn.cursor() as cur:
            cur.execute(f"SELECT id::text, file_name FROM documents WHERE {where_sql};")
            all_docs = cur.fetchall()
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
            b_all: list[RankedRow] = []
            v_all: list[RankedRow] = []
            routed: list[str] = []

            with db_connection(self.settings.psycopg_dsn) as conn:
                allowed_docs = self._resolve_doc_ids(conn, scope)
                if allowed_docs is not None and len(allowed_docs) == 0:
                    return [], [], [], True

                # Filename-aware soft routing when searching whole corpus or large scope (>5 docs)
                if allowed_docs is None or len(allowed_docs) > 5:
                    mentioned = self._detect_mentioned_docs(
                        conn,
                        query,
                        include_archived=include_archived,
                    )
                    if allowed_docs is not None:
                        mentioned = [d for d in mentioned if d in allowed_docs]
                    routed = mentioned

                def _run_queries(doc_filter: list[str] | None, limit_k: int) -> tuple[list[tuple], list[tuple]]:
                    b_rows: list[tuple] = []
                    v_rows: list[tuple] = []
                    w_clauses: list[str] = ["d.status = 'ready'"]
                    b_params: list[Any] = []
                    if not include_archived:
                        w_clauses.append("d.is_active = TRUE")
                    if doc_filter is not None:
                        w_clauses.append("c.doc_id = ANY(%s::uuid[])")
                        b_params.append(doc_filter)
                    if exclude_visual:
                        w_clauses.append("c.chunk_type <> 'visual'")
                    b_where = " AND ".join(w_clauses)

                    with conn.cursor() as cur:
                        if mode in ("bm25", "hybrid"):
                            if code_q:
                                bm25_cond = "(c.content ||| %s::pdb.jieba OR c.code_tokens ||| %s::pdb.whitespace)"
                                bm25_params = [query, code_q, *b_params, limit_k]
                            else:
                                bm25_cond = "(c.content ||| %s::pdb.jieba)"
                                bm25_params = [query, *b_params, limit_k]

                            bm25_sql = f"""
                                SELECT
                                    c.id, c.doc_id::text, d.file_name, c.category, c.chunk_type,
                                    c.content, c.section_path, c.locator_label, c.page_numbers,
                                    c.primary_page_no, c.group_id, c.image_rel_path,
                                    pdb.score(c.id) AS bm25_score
                                FROM chunks c
                                JOIN documents d ON d.id = c.doc_id
                                WHERE {bm25_cond} AND {b_where}
                                ORDER BY bm25_score DESC
                                LIMIT %s;
                            """
                            try:
                                cur.execute(bm25_sql, bm25_params)
                                b_rows = cur.fetchall()
                            except Exception as e:
                                print(f"[WARN] BM25 query failed, falling back to vector: {e}")
                                conn.rollback()

                        if mode in ("vector", "hybrid") and query_vec_literal is not None:
                            vec_sql = f"""
                                SELECT
                                    c.id, c.doc_id::text, d.file_name, c.category, c.chunk_type,
                                    c.content, c.section_path, c.locator_label, c.page_numbers,
                                    c.primary_page_no, c.group_id, c.image_rel_path,
                                    (1.0 - (c.embedding <=> %s::vector)) AS vec_score
                                FROM chunks c
                                JOIN documents d ON d.id = c.doc_id
                                WHERE c.embedding IS NOT NULL AND {b_where}
                                ORDER BY c.embedding <=> %s::vector
                                LIMIT %s;
                            """
                            cur.execute(vec_sql, [query_vec_literal, *b_params, query_vec_literal, limit_k])
                            v_rows = cur.fetchall()
                    return b_rows, v_rows

                if routed:
                    # Per-mentioned-doc dedicated recall ensures each named doc gets rich candidate coverage
                    per_doc_k = max(8, top_k // len(routed) + 4)
                    for rdid in routed:
                        br, vr = _run_queries([rdid], per_doc_k)
                        source = f"routed:{rdid}"
                        b_all.extend(tag_ranked_rows(source, br))
                        v_all.extend(tag_ranked_rows(source, vr))
                    # Also mix a small global fallback in case user asked an unmentioned doc
                    br_g, vr_g = _run_queries(allowed_docs, max(6, top_k // 3))
                    b_all.extend(tag_ranked_rows("global_fallback", br_g))
                    v_all.extend(tag_ranked_rows("global_fallback", vr_g))
                else:
                    br, vr = _run_queries(allowed_docs, top_k)
                    b_all.extend(tag_ranked_rows("global", br))
                    v_all.extend(tag_ranked_rows("global", vr))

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
        with db_connection(self.settings.psycopg_dsn) as conn:
            with conn.cursor() as cur:
                for doc_id, gid in group_keys:
                    cur.execute(
                        """
                        SELECT page_no, page_title, image_rel_path
                        FROM document_pages
                        WHERE doc_id = %s AND group_id = %s AND image_rel_path IS NOT NULL
                        ORDER BY page_no;
                        """,
                        (doc_id, gid),
                    )
                    imgs = [
                        {"page_no": r[0], "page_title": r[1], "image_url": f"/assets/{r[2]}"}
                        for r in cur.fetchall()
                    ]
                    if imgs:
                        for c in chunks:
                            if c.doc_id == doc_id and c.group_id == gid:
                                c.related_images = imgs

    async def attach_related_group_images_async(self, chunks: list[RetrievedChunk]) -> None:
        if not any(c.group_id for c in chunks):
            return
        await run_db(self.attach_related_group_images, chunks)

    def fetch_scope_doc_metas(self, scope: ScopeFilter | None) -> list[ScopeDocMeta]:
        """Fetch lightweight metadata (file_name, category, rel_path) of active ready docs in scope."""
        include_archived = bool(scope and scope.include_archived)
        active_clause = "" if include_archived else " AND d.is_active = TRUE"
        with db_connection(self.settings.psycopg_dsn) as conn:
            allowed_docs = self._resolve_doc_ids(conn, scope)
            if allowed_docs is not None and len(allowed_docs) == 0:
                return []
            with conn.cursor() as cur:
                if allowed_docs is not None:
                    cur.execute(
                        f"""
                        SELECT d.id::text, d.file_name, COALESCE(d.category, ''), COALESCE(d.rel_path, '')
                        FROM documents d
                        WHERE d.status = 'ready' AND d.id = ANY(%s::uuid[]){active_clause};
                        """,
                        (allowed_docs,),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT d.id::text, d.file_name, COALESCE(d.category, ''), COALESCE(d.rel_path, '')
                        FROM documents d
                        WHERE d.status = 'ready'{active_clause};
                        """
                    )
                return [
                    ScopeDocMeta(doc_id=r[0], file_name=r[1], category=r[2], rel_path=r[3])
                    for r in cur.fetchall()
                ]

    async def fetch_scope_doc_metas_async(self, scope: ScopeFilter | None) -> list[ScopeDocMeta]:
        return await run_db(self.fetch_scope_doc_metas, scope)
