"""RAG response post-processing: multi-subquery interleaving, rejection gating, and grounding finalization."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from app.rag.grounding import SoftAlert, parse_evidence_response, verify_grounding
from app.rag.guard import OUT_OF_SCOPE_MSG
from app.rag.models import RetrievedChunk, ScopeFilter
from app.rag.prompts import STANDARD_REJECT_MSG


def aggregate_subquery_stats(
    retrieval_mode: str,
    sub_results: Sequence[tuple[list[RetrievedChunk], dict[str, Any]]],
) -> dict[str, Any]:
    return {
        "mode": retrieval_mode,
        "embed_ms": max((st.get("embed_ms", 0) for _, st in sub_results), default=0),
        "db_ms": max((st.get("db_ms", 0) for _, st in sub_results), default=0),
        "retrieve_total_ms": max((st.get("retrieve_total_ms", 0) for _, st in sub_results), default=0),
        "bm25_hits": sum(st.get("bm25_hits", 0) for _, st in sub_results),
        "vector_hits": sum(st.get("vector_hits", 0) for _, st in sub_results),
        "fused_count": sum(len(cands) for cands, _ in sub_results),
        "routed_docs_count": sum(st.get("routed_docs_count", 0) for _, st in sub_results),
    }


def interleave_reranked_subqueries(
    rr_lists: Sequence[list[RetrievedChunk]],
    top_k: int,
) -> tuple[list[RetrievedChunk], float]:
    """Round-robin fair interleaving across sub-query reranked lists so every compared entity is represented."""
    selected: list[RetrievedChunk] = []
    seen_ids: set[int] = set()
    non_empty = [lst for lst in rr_lists if lst]
    max_depth = max((len(lst) for lst in non_empty), default=0)
    for depth in range(max_depth):
        for lst in non_empty:
            if depth < len(lst):
                ch = lst[depth]
                if ch.chunk_id not in seen_ids and len(selected) < top_k:
                    # Keep top-2 per subquery even with moderate score; filter tail noise
                    if depth < 2 or (ch.rerank_score or 0.0) >= 0.12:
                        selected.append(ch)
                        seen_ids.add(ch.chunk_id)
    selected.sort(key=lambda c: (c.rerank_score or 0.0), reverse=True)
    top1_score = selected[0].rerank_score if selected else 0.0
    return selected, float(top1_score or 0.0)


def interleave_candidate_subqueries(
    cand_lists: Sequence[list[RetrievedChunk]],
    top_k: int,
) -> tuple[list[RetrievedChunk], float]:
    """Retrieval-only merge via round-robin interleaving across sub-queries."""
    selected: list[RetrievedChunk] = []
    seen_ids: set[int] = set()
    non_empty = [lst for lst in cand_lists if lst]
    max_depth = max((len(lst) for lst in non_empty), default=0)
    for depth in range(max_depth):
        for lst in non_empty:
            if depth < len(lst):
                ch = lst[depth]
                if ch.chunk_id not in seen_ids and len(selected) < top_k:
                    selected.append(ch)
                    seen_ids.add(ch.chunk_id)
    top1_score = selected[0].rrf_score if selected else 0.0
    return selected, float(top1_score or 0.0)


def detect_out_of_scope(answer_text: str) -> bool:
    return OUT_OF_SCOPE_MSG[:12] in answer_text[:60]


def detect_llm_rejection(answer_text: str) -> bool:
    if detect_out_of_scope(answer_text):
        return True
    head = answer_text[:45]
    return "未找到相关依据" in head or (
        len(answer_text) <= 180 and ("未找到相关依据" in answer_text or "资料中未提及" in answer_text)
    )


def llm_reject_stage(answer_text: str) -> str:
    return "llm_scope_check" if detect_out_of_scope(answer_text) else "llm_self_check"


def gate_rejection(
    selected: Sequence[RetrievedChunk],
    diag: dict[str, Any],
    use_rerank: bool,
    threshold: float,
) -> str | None:
    """相关性闸门，返回拒答阶段名；None 表示放行。

    不做 rerank 就没有可信的相关性分数，这种情况一律拒答（fail closed），
    不能因为 use_rerank=False 跳过阈值检查。
    """
    if not selected:
        return "empty_retrieval"
    if not use_rerank:
        return "rerank_disabled"
    if (diag.get("top1_score") or 0.0) < threshold:
        return "rerank_threshold"
    return None


def finalize_generation(
    raw_or_body_text: str,
    selected: Sequence[RetrievedChunk],
    citations: list[dict[str, Any]],
    soft_alerts: Sequence[SoftAlert],
    *,
    preparsed_evidence: dict[str, Any] | None = None,
    preparsed_error: str | None = None,
    already_stripped: bool = False,
) -> tuple[str, bool, str | None, list[dict[str, Any]], dict[str, Any]]:
    if already_stripped:
        evidence_obj = preparsed_evidence
        parse_error = preparsed_error
        answer_text = raw_or_body_text.strip()
    else:
        evidence_obj, answer_text, parse_error = parse_evidence_response(raw_or_body_text)

    grounding = verify_grounding(evidence_obj, parse_error, answer_text, selected)
    out_of_scope = detect_out_of_scope(answer_text)
    text_rejected = detect_llm_rejection(answer_text)
    verdict_rejected = grounding.model_verdict == "unanswerable"
    llm_rejected = out_of_scope or text_rejected or verdict_rejected

    if out_of_scope:
        final_answer = OUT_OF_SCOPE_MSG
        reject_stage: str | None = "llm_scope_check"
        final_citations: list[dict[str, Any]] = []
        citation_mode = "none"
    elif llm_rejected:
        if not text_rejected:
            final_answer = f"{STANDARD_REJECT_MSG}\n\n{answer_text}" if answer_text else STANDARD_REJECT_MSG
        else:
            final_answer = answer_text
        reject_stage = "llm_self_check"
        # Keep top 3 closest chunks strictly labeled as approximate references rather than direct citations
        final_citations = citations[:3]
        citation_mode = "approximate_reference" if final_citations else "none"
    else:
        final_answer = answer_text
        reject_stage = None
        final_citations = citations
        citation_mode = "direct"

    extra_diag = {
        "soft_alerts": [a.to_dict() for a in soft_alerts],
        "grounding": grounding.to_dict(),
        "citation_mode": citation_mode,
    }
    return final_answer, llm_rejected, reject_stage, final_citations, extra_diag


def apply_rerank_items(
    pool: Sequence[RetrievedChunk],
    items: Sequence[Any],
) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for item in items:
        if 0 <= item.index < len(pool):
            ch = pool[item.index]
            ch.rerank_score = item.score
            out.append(ch)
    return out


def build_retrieval_diagnostics(
    *,
    ret_stats: dict[str, Any],
    is_compare: bool,
    sub_queries: list[str],
    decompose_ms: int,
    use_rerank: bool,
    rerank_ms: int,
    top1_score: float | None,
    reject_threshold: float,
    selected: Sequence[RetrievedChunk],
) -> dict[str, Any]:
    return {
        **ret_stats,
        "is_compare_query": is_compare,
        "sub_queries": sub_queries if len(sub_queries) >= 2 else [],
        "decompose_ms": decompose_ms,
        "use_rerank": use_rerank,
        "rerank_ms": rerank_ms,
        "top1_score": top1_score,
        "reject_threshold": reject_threshold,
        "selected": [
            {
                "chunk_id": c.chunk_id,
                "doc_name": c.doc_name,
                "locator_label": c.locator_label,
                "chunk_type": c.chunk_type,
                "bm25_score": round(c.bm25_score, 4),
                "vector_score": round(c.vector_score, 4),
                "rrf_score": round(c.rrf_score, 5),
                "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
            }
            for c in selected
        ],
    }


def build_rejected_sse_events(
    *,
    answer: str,
    rewritten_query: str,
    reject_stage: str,
    diagnostics: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {"event": "meta", "data": {"rewritten_query": rewritten_query, "citations": [], "diagnostics": diagnostics}},
        {"event": "delta", "data": {"text": answer}},
        {
            "event": "done",
            "data": {
                "answer": answer,
                "rewritten_query": rewritten_query,
                "rejected": True,
                "reject_stage": reject_stage,
                "citations": [],
                "diagnostics": diagnostics,
            },
        },
    ]


def build_preliminary_stream_meta(
    *,
    evidence_obj: dict[str, Any] | None,
    rewritten: str,
    citations: list[dict[str, Any]],
    diag: dict[str, Any],
) -> dict[str, Any]:
    pre_verdict = (
        str(evidence_obj.get("verdict", "")).strip().lower()
        if isinstance(evidence_obj, dict)
        else ""
    )
    if pre_verdict == "unanswerable":
        pre_cites = citations[:3]
        diag["citation_mode"] = "approximate_reference" if pre_cites else "none"
    else:
        pre_cites = citations
        diag["citation_mode"] = "direct"
    return {"rewritten_query": rewritten, "citations": pre_cites, "diagnostics": dict(diag)}


async def retrieve_multi_subqueries(
    *,
    retriever: Any,
    gateway: Any,
    sub_queries: list[str],
    scope: ScopeFilter | None,
    retrieval_mode: str,
    use_rerank: bool,
    recall_k: int,
    final_k: int | None,
    default_top_k: int,
    exclude_visual: bool,
) -> tuple[list[RetrievedChunk], dict[str, Any], int, float]:
    """Parallel multi-subquery retrieval + per-subquery reranking and fair round-robin interleaving."""
    per_sub_recall = max(16, recall_k // 2 + 6)
    sub_results = await asyncio.gather(
        *[
            retriever.retrieve(
                query=sq,
                scope=scope,
                mode=retrieval_mode,
                top_k=per_sub_recall,
                exclude_visual=exclude_visual,
            )
            for sq in sub_queries
        ]
    )
    top_k = final_k or max(default_top_k, len(sub_queries) * 4)
    rerank_ms = 0
    ret_stats = aggregate_subquery_stats(retrieval_mode, sub_results)

    if use_rerank:
        async def _rerank_sub(sq: str, cands: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], int]:
            if not cands:
                return [], 0
            pool = cands[:14]
            docs_for_rr = [f"{c.doc_name} | {c.section_path}\n{c.content[:2000]}" for c in pool]
            rr_res = await gateway.rerank(
                query=sq,
                documents=docs_for_rr,
                top_n=min(len(pool), max(5, top_k // len(sub_queries) + 2)),
            )
            return apply_rerank_items(pool, rr_res.items), rr_res.latency_ms

        rr_sub_results = await asyncio.gather(
            *[_rerank_sub(sq, cands) for sq, (cands, _) in zip(sub_queries, sub_results)]
        )
        rerank_ms = max((ms for _, ms in rr_sub_results), default=0)
        selected, top1_score = interleave_reranked_subqueries([lst for lst, _ in rr_sub_results], top_k)
    else:
        selected, top1_score = interleave_candidate_subqueries([cands for cands, _ in sub_results], top_k)

    return selected, ret_stats, rerank_ms, top1_score
