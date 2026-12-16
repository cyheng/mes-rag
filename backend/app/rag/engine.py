"""RAG Engine: multi-turn query rewrite, cross-doc diversity recall, reranking, two-tier rejection, and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from app.core.config import AppSettings, get_settings
from app.core.logging import get_logger
from app.llm_gateway.model_gateway import ModelGateway
from app.rag.grounding import (
    EvidenceStreamSplitter,
    ScopeDocMeta,
    SoftAlert,
    detect_soft_alerts,
)
from app.rag.guard import (
    OUT_OF_SCOPE_MSG,
    GuardVerdict,
    check_user_input,
    match_injection,
    neutralize_tags,
)
from app.rag.models import RAGResponse, RetrievedChunk, ScopeFilter
from app.rag.postprocess import (
    apply_rerank_items,
    build_preliminary_stream_meta,
    build_rejected_sse_events,
    build_retrieval_diagnostics,
    detect_llm_rejection,
    detect_out_of_scope,
    finalize_generation,
    gate_rejection,
    llm_reject_stage,
    retrieve_multi_subqueries,
)
from app.rag.prompts import (
    DECOMPOSE_PROMPT,
    MAX_REWRITE_CHARS,
    RAG_SYSTEM_PROMPT,
    RE_COMPARE_INTENT as _RE_COMPARE_INTENT,
    REWRITE_PROMPT,
    STANDARD_REJECT_MSG,
    balance_candidates_by_doc as _balance_candidates_by_doc,
    balance_reranked_for_compare as _balance_reranked_for_compare,
    build_citations_and_prompt,
)
from app.rag.retriever import HybridRetriever

logger = get_logger(__name__)


class RAGEngine:
    def __init__(self, settings: AppSettings | None = None, gateway: ModelGateway | None = None) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or ModelGateway(self.settings)
        self.retriever = HybridRetriever(self.settings, self.gateway)

    async def rewrite_query(self, question: str, history: list[dict[str, str]] | None) -> tuple[str, int]:
        if not history:
            return question, 0
        recent = [m for m in history if m.get("role") in ("user", "assistant")][-6:]
        if not recent:
            return question, 0
        hist_text = "\n".join(f"{m['role']}: {neutralize_tags(str(m.get('content', ''))[:300])}" for m in recent)
        res = await self.gateway.chat(
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {
                    "role": "user",
                    "content": f"<history>\n{hist_text}\n</history>\n\n<question>\n{neutralize_tags(question)}\n</question>",
                },
            ],
            role="llm_fast",
            temperature=0.0,
            max_tokens=150,
            scene="qa_rewrite",
        )
        rewritten = res.content.strip()
        # 改写结果只用于检索。异常长或带注入话术时退回原问题，避免被伪造上下文带偏。
        if not rewritten or len(rewritten) > MAX_REWRITE_CHARS or match_injection(rewritten):
            rewritten = question
        return rewritten, res.latency_ms

    async def _guarded_rewrite(
        self, question: str, history: list[dict[str, str]] | None
    ) -> tuple[GuardVerdict, str, int]:
        """输入审核与查询改写并行执行，审核不增加串行延迟。"""
        verdict, (rewritten, rewrite_ms) = await asyncio.gather(
            check_user_input(question, self.gateway, self.settings.llm_guard_mode),
            self.rewrite_query(question, history),
        )
        return verdict, rewritten, rewrite_ms

    async def decompose_query(self, query: str) -> tuple[list[str], int]:
        """Split a multi-entity / cross-document comparison query into 2-3 focused sub-queries."""
        try:
            res = await self.gateway.chat(
                messages=[
                    {"role": "system", "content": DECOMPOSE_PROMPT},
                    {"role": "user", "content": query},
                ],
                role="llm_fast",
                temperature=0.0,
                max_tokens=240,
                scene="qa_decompose",
            )
            m = re.search(r"\[.*\]", res.content.strip(), re.DOTALL)
            if m:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    cleaned: list[str] = []
                    for item in arr:
                        s = str(item).strip()
                        if s and s not in cleaned:
                            cleaned.append(s)
                    if len(cleaned) >= 2:
                        return cleaned[:3], res.latency_ms
            return [query], res.latency_ms
        except Exception:
            return [query], 0

    async def retrieve_and_rerank(
        self,
        query: str,
        scope: ScopeFilter | None = None,
        retrieval_mode: str = "hybrid",
        use_rerank: bool = True,
        recall_k: int = 24,
        final_k: int | None = None,
        exclude_visual: bool = False,
        enable_decomposition: bool = True,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        is_compare = bool(_RE_COMPARE_INTENT.search(query))
        sub_queries: list[str] = [query]
        decompose_ms = 0

        if is_compare and enable_decomposition:
            sub_queries, decompose_ms = await self.decompose_query(query)

        # Multi-subquery parallel retrieval + per-subquery reranking for cross-doc comparison
        if len(sub_queries) >= 2:
            selected, ret_stats, rerank_ms, top1_score = await retrieve_multi_subqueries(
                retriever=self.retriever,
                gateway=self.gateway,
                sub_queries=sub_queries,
                scope=scope,
                retrieval_mode=retrieval_mode,
                use_rerank=use_rerank,
                recall_k=recall_k,
                final_k=final_k,
                default_top_k=self.settings.models.rerank.top_k,
                exclude_visual=exclude_visual,
            )
        else:
            effective_recall = max(recall_k, 36) if is_compare else recall_k

            candidates, ret_stats = await self.retriever.retrieve(
                query=query,
                scope=scope,
                mode=retrieval_mode,
                top_k=effective_recall,
                exclude_visual=exclude_visual,
            )
            top_k = final_k or (max(self.settings.models.rerank.top_k, 10) if is_compare else self.settings.models.rerank.top_k)

            if is_compare and candidates:
                candidates = _balance_candidates_by_doc(candidates, limit=24)

            rerank_ms = 0
            top1_score = None

            if use_rerank and candidates:
                docs_for_rr = [f"{c.doc_name} | {c.section_path}\n{c.content[:2000]}" for c in candidates]
                rr_res = await self.gateway.rerank(
                    query=query,
                    documents=docs_for_rr,
                    top_n=min(len(candidates), max(top_k + 4, 12)),
                )
                rerank_ms = rr_res.latency_ms
                reranked = apply_rerank_items(candidates, rr_res.items)
                selected = _balance_reranked_for_compare(reranked, top_k) if is_compare else reranked[:top_k]
                top1_score = selected[0].rerank_score if selected else 0.0
            else:
                selected = candidates[:top_k]
                top1_score = selected[0].rrf_score if selected else 0.0

        await self.retriever.attach_related_group_images_async(selected)

        diag = build_retrieval_diagnostics(
            ret_stats=ret_stats,
            is_compare=is_compare,
            sub_queries=sub_queries,
            decompose_ms=decompose_ms,
            use_rerank=use_rerank,
            rerank_ms=rerank_ms,
            top1_score=top1_score,
            reject_threshold=self.settings.models.rerank.reject_threshold,
            selected=selected,
        )
        return selected, diag

    @staticmethod
    def _build_citations_and_prompt(
        question: str,
        selected: list[RetrievedChunk],
        soft_alerts: Sequence[SoftAlert] = (),
    ) -> tuple[list[dict[str, Any]], str]:
        return build_citations_and_prompt(question, selected, soft_alerts)

    async def _fetch_scope_docs_safe(self, scope: ScopeFilter | None) -> list[ScopeDocMeta]:
        """Best-effort fetch of active document metadata in scope; never fails or blocks QA if DB is unavailable."""
        try:
            return await asyncio.wait_for(self.retriever.fetch_scope_doc_metas_async(scope), timeout=2.0)
        except Exception as exc:
            logger.debug("Scope doc metadata lookup skipped: %s", exc)
            return []

    @staticmethod
    def _build_soft_alerts(
        question: str,
        rewritten: str,
        selected: Sequence[RetrievedChunk],
        scope_docs: Sequence[ScopeDocMeta],
    ) -> list[SoftAlert]:
        combined_q = question if (not rewritten or rewritten == question) else f"{question}\n{rewritten}"
        return detect_soft_alerts(combined_q, selected, scope_docs=scope_docs)

    @classmethod
    def _finalize_generation(
        cls,
        raw_or_body_text: str,
        selected: Sequence[RetrievedChunk],
        citations: list[dict[str, Any]],
        soft_alerts: Sequence[SoftAlert],
        *,
        preparsed_evidence: dict[str, Any] | None = None,
        preparsed_error: str | None = None,
        already_stripped: bool = False,
    ) -> tuple[str, bool, str | None, list[dict[str, Any]], dict[str, Any]]:
        return finalize_generation(
            raw_or_body_text,
            selected,
            citations,
            soft_alerts,
            preparsed_evidence=preparsed_evidence,
            preparsed_error=preparsed_error,
            already_stripped=already_stripped,
        )

    @staticmethod
    def _detect_out_of_scope(answer_text: str) -> bool:
        return detect_out_of_scope(answer_text)

    @staticmethod
    def _detect_llm_rejection(answer_text: str) -> bool:
        return detect_llm_rejection(answer_text)

    @staticmethod
    def _llm_reject_stage(answer_text: str) -> str:
        return llm_reject_stage(answer_text)

    def _gate_rejection(
        self,
        selected: list[RetrievedChunk],
        diag: dict[str, Any],
        use_rerank: bool,
        threshold: float,
    ) -> str | None:
        return gate_rejection(selected, diag, use_rerank, threshold)

    async def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        scope: ScopeFilter | None = None,
        retrieval_mode: str = "hybrid",
        use_rerank: bool = True,
        exclude_visual: bool = False,
        reject_threshold_override: float | None = None,
    ) -> RAGResponse:
        t_start = time.perf_counter()
        verdict, rewritten, rewrite_ms = await self._guarded_rewrite(question, history)
        if not verdict.allowed:
            return RAGResponse(
                answer=OUT_OF_SCOPE_MSG,
                rewritten_query=question,
                rejected=True,
                reject_stage="input_guard",
                citations=[],
                diagnostics={
                    "guard": verdict.as_diag(),
                    "rewrite_ms": rewrite_ms,
                    "llm_ms": 0,
                    "total_ms": int((time.perf_counter() - t_start) * 1000),
                },
            )

        selected, diag = await self.retrieve_and_rerank(
            query=rewritten,
            scope=scope,
            retrieval_mode=retrieval_mode,
            use_rerank=use_rerank,
            exclude_visual=exclude_visual,
        )
        diag["rewrite_ms"] = rewrite_ms
        diag["guard"] = verdict.as_diag()

        threshold = (
            reject_threshold_override
            if reject_threshold_override is not None
            else self.settings.models.rerank.reject_threshold
        )

        reject_stage = self._gate_rejection(selected, diag, use_rerank, threshold)
        if reject_stage:
            diag["llm_ms"] = 0
            diag["total_ms"] = int((time.perf_counter() - t_start) * 1000)
            return RAGResponse(
                answer=STANDARD_REJECT_MSG,
                rewritten_query=rewritten,
                rejected=True,
                reject_stage=reject_stage,
                citations=[],
                diagnostics=diag,
            )

        scope_docs = await self._fetch_scope_docs_safe(scope)
        soft_alerts = self._build_soft_alerts(question, rewritten, selected, scope_docs)
        citations, user_prompt = self._build_citations_and_prompt(question, selected, soft_alerts=soft_alerts)
        chat_res = await self.gateway.chat(
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            role="llm_chat",
            temperature=0.1,
            max_tokens=2400,
            scene="qa_answer",
        )
        final_answer, llm_rejected, final_reject_stage, final_citations, extra_diag = self._finalize_generation(
            chat_res.content,
            selected,
            citations,
            soft_alerts,
        )

        diag.update(extra_diag)
        diag["llm_ms"] = chat_res.latency_ms
        diag["prompt_tokens"] = chat_res.prompt_tokens
        diag["completion_tokens"] = chat_res.completion_tokens
        diag["total_ms"] = int((time.perf_counter() - t_start) * 1000)

        return RAGResponse(
            answer=final_answer,
            rewritten_query=rewritten,
            rejected=llm_rejected,
            reject_stage=final_reject_stage,
            citations=final_citations,
            diagnostics=diag,
        )

    async def answer_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        scope: ScopeFilter | None = None,
        retrieval_mode: str = "hybrid",
        use_rerank: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE event dicts: status -> meta -> delta* -> done."""
        t_start = time.perf_counter()
        yield {"event": "status", "data": {"stage": "rewriting"}}
        verdict, rewritten, rewrite_ms = await self._guarded_rewrite(question, history)

        if not verdict.allowed:
            diag: dict[str, Any] = {
                "guard": verdict.as_diag(),
                "rewrite_ms": rewrite_ms,
                "llm_ms": 0,
                "total_ms": int((time.perf_counter() - t_start) * 1000),
            }
            for ev in build_rejected_sse_events(
                answer=OUT_OF_SCOPE_MSG,
                rewritten_query=question,
                reject_stage="input_guard",
                diagnostics=diag,
            ):
                yield ev
            return

        yield {"event": "status", "data": {"stage": "retrieving", "rewritten_query": rewritten}}
        selected, diag = await self.retrieve_and_rerank(
            query=rewritten,
            scope=scope,
            retrieval_mode=retrieval_mode,
            use_rerank=use_rerank,
        )
        diag["rewrite_ms"] = rewrite_ms
        diag["guard"] = verdict.as_diag()
        threshold = self.settings.models.rerank.reject_threshold

        reject_stage = self._gate_rejection(selected, diag, use_rerank, threshold)
        if reject_stage:
            diag["llm_ms"] = 0
            diag["total_ms"] = int((time.perf_counter() - t_start) * 1000)
            for ev in build_rejected_sse_events(
                answer=STANDARD_REJECT_MSG,
                rewritten_query=rewritten,
                reject_stage=reject_stage,
                diagnostics=diag,
            ):
                yield ev
            return

        scope_docs = await self._fetch_scope_docs_safe(scope)
        soft_alerts = self._build_soft_alerts(question, rewritten, selected, scope_docs)
        diag["soft_alerts"] = [a.to_dict() for a in soft_alerts]
        citations, user_prompt = self._build_citations_and_prompt(question, selected, soft_alerts=soft_alerts)

        yield {
            "event": "status",
            "data": {"stage": "verifying", "soft_alerts_count": len(soft_alerts)},
        }

        t_llm = time.perf_counter()
        splitter = EvidenceStreamSplitter()
        stream_usage: dict[str, int] = {}
        meta_emitted = False

        def _preliminary_meta_payload() -> dict[str, Any]:
            return build_preliminary_stream_meta(
                evidence_obj=splitter.evidence_obj,
                rewritten=rewritten,
                citations=citations,
                diag=diag,
            )

        async for piece in self.gateway.chat_stream(
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            role="llm_chat",
            temperature=0.1,
            max_tokens=2400,
            scene="qa_stream",
            usage_out=stream_usage,
        ):
            for body_piece in splitter.feed(piece):
                if not meta_emitted:
                    meta_emitted = True
                    yield {"event": "meta", "data": _preliminary_meta_payload()}
                yield {"event": "delta", "data": {"text": body_piece}}

        for tail_piece in splitter.finish():
            if not meta_emitted:
                meta_emitted = True
                yield {"event": "meta", "data": _preliminary_meta_payload()}
            yield {"event": "delta", "data": {"text": tail_piece}}

        if not meta_emitted:
            meta_emitted = True
            yield {"event": "meta", "data": _preliminary_meta_payload()}

        final_answer, llm_rejected, final_reject_stage, final_citations, extra_diag = self._finalize_generation(
            splitter.full_body,
            selected,
            citations,
            soft_alerts,
            preparsed_evidence=splitter.evidence_obj,
            preparsed_error=splitter.parse_error,
            already_stripped=True,
        )
        diag.update(extra_diag)
        diag["llm_ms"] = int((time.perf_counter() - t_llm) * 1000)
        diag["prompt_tokens"] = stream_usage.get("prompt_tokens", 0)
        diag["completion_tokens"] = stream_usage.get("completion_tokens", 0)
        diag["total_ms"] = int((time.perf_counter() - t_start) * 1000)

        yield {
            "event": "done",
            "data": {
                "answer": final_answer,
                "rewritten_query": rewritten,
                "rejected": llm_rejected,
                "reject_stage": final_reject_stage,
                "citations": final_citations,
                "diagnostics": diag,
            },
        }
