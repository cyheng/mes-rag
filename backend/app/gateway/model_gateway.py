from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from openai import APIStatusError, AsyncOpenAI, BadRequestError

from app.core.config import AppSettings, ModelEndpointConfig, get_settings
from app.core.db import db_connection, run_db


class QuotaExceededError(RuntimeError):
    """Raised when an API provider reports exhausted quota/credit (HTTP 402 or hard 429 limit)."""


# Rough unit cost estimates in CNY per 1M tokens (for observability dashboard FR-E3)
_EST_COST_CNY_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-v4.1-flash": (0.36, 3.48),
    "deepseek-v4.1-flash:1017": (0.145, 1.45),
    "glm-5.3-flash": (0.29, 0.57),
    "qwen/qwen4-35b-a3b": (0.435, 2.61),
    "qwen/qwen4-max": (10.33, 30.99),
    "qwen/qwen3-vl-235b-a22b-instruct": (1.52, 13.78),
    "kimi-k3": (1.39, 115.28),
    "baai/bge-m3": (0.072, 0.0),
    "cohere/rerank-v3.5": (1.5, 0.0),
}


@dataclass
class ChatResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    model: str
    prompt_tokens: int
    latency_ms: int


@dataclass
class RerankItem:
    index: int
    score: float
    document: str | None = None


@dataclass
class RerankResult:
    items: list[RerankItem]
    model: str
    latency_ms: int


def _is_quota_error(exc: Exception) -> bool:
    if isinstance(exc, (APIStatusError, httpx.HTTPStatusError)):
        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        if status == 402:
            return True
        msg = str(exc).lower()
        if status == 429 and any(k in msg for k in ("insufficient", "credit", "quota", "balance", "billing", "exceeded")):
            return True
    return False


class ModelGateway:
    """Unified OpenAI-compatible + /v1/rerank gateway with quota guard, streaming, and usage logging."""

    def __init__(self, settings: AppSettings | None = None, log_usage: bool = True) -> None:
        self.settings = settings or get_settings()
        self.log_usage = log_usage
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._openai_clients: dict[str, AsyncOpenAI] = {}
        self._http_client = httpx.AsyncClient(timeout=90.0)
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    async def reload(self, settings: AppSettings) -> None:
        """Hot-reload model endpoints and concurrency limits on a shared singleton instance."""
        self.settings = settings
        old_clients = list(self._openai_clients.values())
        self._openai_clients.clear()
        self._semaphores.clear()
        for client in old_clients:
            try:
                await client.close()
            except Exception:
                pass

    def _get_role_cfg(self, role: str) -> ModelEndpointConfig:
        cfg = getattr(self.settings.models, role, None)
        if cfg is None:
            raise ValueError(f"Unknown or unconfigured model role: {role}")
        return cfg

    def _get_semaphore(self, role: str, max_concurrency: int) -> asyncio.Semaphore:
        if role not in self._semaphores:
            self._semaphores[role] = asyncio.Semaphore(max_concurrency)
        return self._semaphores[role]

    def _get_openai_client(self, role: str) -> tuple[AsyncOpenAI, ModelEndpointConfig]:
        cfg = self._get_role_cfg(role)
        if role not in self._openai_clients:
            self._openai_clients[role] = AsyncOpenAI(
                api_key=cfg.api_key,
                base_url=cfg.base_url,
                timeout=float(cfg.timeout_sec),
                max_retries=2,
            )
        return self._openai_clients[role], cfg

    def _write_usage_sync(
        self,
        dsn: str,
        scene: str,
        role: str,
        provider: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        cost: float,
        trace_id: str | None = None,
    ) -> None:
        try:
            with db_connection(dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO llm_usage_logs (
                            trace_id, scene, model_role, provider, model_name,
                            prompt_tokens, completion_tokens, latency_ms, estimated_cost_cny
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (
                            trace_id,
                            scene,
                            role,
                            provider,
                            model_name,
                            prompt_tokens,
                            completion_tokens,
                            latency_ms,
                            round(cost, 6),
                        ),
                    )
        except Exception:
            pass  # Observability write must never break core business flow

    def _record_usage(
        self,
        scene: str,
        role: str,
        cfg: ModelEndpointConfig,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        trace_id: str | None = None,
    ) -> None:
        if not self.log_usage:
            return
        in_rate, out_rate = _EST_COST_CNY_PER_1M.get(cfg.model, (1.0, 2.0))
        cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
        dsn = self.settings.psycopg_dsn
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._write_usage_sync(
                dsn, scene, role, cfg.provider, cfg.model,
                prompt_tokens, completion_tokens, latency_ms, cost, trace_id,
            )
            return

        task = loop.create_task(
            run_db(
                self._write_usage_sync,
                dsn,
                scene,
                role,
                cfg.provider,
                cfg.model,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                cost,
                trace_id,
            )
        )
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        role: str = "llm_chat",
        temperature: float = 0.2,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        scene: str = "chat",
    ) -> ChatResult:
        client, cfg = self._get_openai_client(role)
        sem = self._get_semaphore(role, cfg.max_concurrency)

        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort

        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                if _is_quota_error(exc):
                    raise QuotaExceededError(f"Quota/credit exhausted on {role} ({cfg.model}): {exc}") from exc
                raise
            latency_ms = int((time.perf_counter() - t0) * 1000)

        content = resp.choices[0].message.content or ""
        usage = resp.usage
        p_tok = usage.prompt_tokens if usage else 0
        c_tok = usage.completion_tokens if usage else 0
        self._record_usage(scene, role, cfg, p_tok, c_tok, latency_ms)

        return ChatResult(
            content=content,
            model=cfg.model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=latency_ms,
        )

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        role: str = "llm_chat",
        temperature: float = 0.1,
        max_tokens: int | None = 2048,
        scene: str = "qa_stream",
        usage_out: dict[str, int] | None = None,
    ) -> AsyncIterator[str]:
        client, cfg = self._get_openai_client(role)
        sem = self._get_semaphore(role, cfg.max_concurrency)

        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if cfg.reasoning_effort:
            kwargs["reasoning_effort"] = cfg.reasoning_effort

        async with sem:
            t0 = time.perf_counter()
            char_count = 0
            prompt_tokens = 0
            completion_tokens = 0
            got_usage = False
            try:
                try:
                    stream = await client.chat.completions.create(**kwargs)
                except (BadRequestError, APIStatusError) as exc:
                    status = getattr(exc, "status_code", None)
                    if status in (400, 422) and "stream_options" in kwargs:
                        fallback_kwargs = {k: v for k, v in kwargs.items() if k != "stream_options"}
                        stream = await client.chat.completions.create(**fallback_kwargs)
                    else:
                        raise
                async for chunk in stream:
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        p_tok = getattr(usage, "prompt_tokens", None)
                        c_tok = getattr(usage, "completion_tokens", None)
                        if p_tok is not None or c_tok is not None:
                            prompt_tokens = int(p_tok or 0)
                            completion_tokens = int(c_tok or 0)
                            got_usage = True
                    if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                        piece = chunk.choices[0].delta.content
                        char_count += len(piece)
                        yield piece
            except Exception as exc:
                if _is_quota_error(exc):
                    raise QuotaExceededError(f"Quota/credit exhausted on {role} ({cfg.model}): {exc}") from exc
                raise
            finally:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                if not got_usage:
                    prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
                    prompt_tokens = max(1, prompt_chars // 2) if prompt_chars else 0
                    completion_tokens = max(1, char_count // 2) if char_count else 0
                if usage_out is not None:
                    usage_out["prompt_tokens"] = prompt_tokens
                    usage_out["completion_tokens"] = completion_tokens
                    usage_out["estimated"] = 0 if got_usage else 1
                self._record_usage(scene, role, cfg, prompt_tokens, completion_tokens, latency_ms)

    async def embed(
        self,
        texts: list[str],
        role: str = "embedding",
        scene: str = "embedding",
        on_batch_done: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> EmbedResult:
        """Embed texts in concurrent batches. `on_batch_done(done_texts, total_texts)` is awaited after each batch."""
        if not texts:
            cfg = self._get_role_cfg(role)
            return EmbedResult(vectors=[], model=cfg.model, prompt_tokens=0, latency_ms=0)

        client, cfg = self._get_openai_client(role)
        sem = self._get_semaphore(role, cfg.max_concurrency)

        all_vectors: list[list[float]] = []
        total_tokens = 0
        t0 = time.perf_counter()
        done_texts = 0

        async def _notify_batch(n: int) -> None:
            nonlocal done_texts
            done_texts += n
            if on_batch_done is None:
                return
            try:
                await on_batch_done(done_texts, len(texts))
            except Exception:
                pass

        async def _embed_batch(batch: list[str]) -> tuple[list[list[float]], int]:
            async with sem:
                for attempt in range(3):
                    try:
                        resp = await client.embeddings.create(model=cfg.model, input=batch)
                        sorted_data = sorted(resp.data, key=lambda d: d.index)
                        vecs = [d.embedding for d in sorted_data]
                        toks = resp.usage.prompt_tokens if resp.usage else 0
                        break
                    except Exception as exc:
                        if _is_quota_error(exc):
                            raise QuotaExceededError(f"Quota/credit exhausted on embedding ({cfg.model}): {exc}") from exc
                        if attempt == 2:
                            raise
                        await asyncio.sleep(1.5 * (attempt + 1))
                else:
                    return [], 0
            await _notify_batch(len(batch))
            return vecs, toks

        batches = [texts[i : i + cfg.batch_size] for i in range(0, len(texts), cfg.batch_size)]
        results = await asyncio.gather(*[_embed_batch(b) for b in batches])
        for vecs, toks in results:
            all_vectors.extend(vecs)
            total_tokens += toks

        latency_ms = int((time.perf_counter() - t0) * 1000)
        self._record_usage(scene, role, cfg, total_tokens, 0, latency_ms)
        return EmbedResult(
            vectors=all_vectors,
            model=cfg.model,
            prompt_tokens=total_tokens,
            latency_ms=latency_ms,
        )

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        role: str = "rerank",
        scene: str = "rerank",
    ) -> RerankResult:
        cfg = self._get_role_cfg(role)
        if not documents:
            return RerankResult(items=[], model=cfg.model, latency_ms=0)

        sem = self._get_semaphore(role, cfg.max_concurrency)
        payload = {
            "model": cfg.model,
            "query": query,
            "documents": documents,
            "top_n": top_n or cfg.top_k,
        }
        headers = {
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        }

        async with sem:
            t0 = time.perf_counter()
            data: dict[str, Any] = {}
            for attempt in range(3):
                try:
                    resp = await self._http_client.post(
                        cfg.base_url,
                        json=payload,
                        headers=headers,
                        timeout=float(cfg.timeout_sec),
                    )
                    if resp.status_code == 402:
                        raise QuotaExceededError(f"Quota exhausted on rerank: {resp.text[:200]}")
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except QuotaExceededError:
                    raise
                except Exception as exc:
                    if _is_quota_error(exc):
                        raise QuotaExceededError(f"Quota exhausted on rerank: {exc}") from exc
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.5 * (attempt + 1))
            latency_ms = int((time.perf_counter() - t0) * 1000)

        raw_results = data.get("results", [])
        items: list[RerankItem] = []
        for r in raw_results:
            idx = int(r["index"])
            score = float(r.get("relevance_score", r.get("score", 0.0)))
            doc_obj = r.get("document")
            doc_text = doc_obj.get("text") if isinstance(doc_obj, dict) else (documents[idx] if idx < len(documents) else None)
            items.append(RerankItem(index=idx, score=score, document=doc_text))

        items.sort(key=lambda x: x.score, reverse=True)
        self._record_usage(scene, role, cfg, len(documents) * 100, 0, latency_ms)
        return RerankResult(items=items, model=cfg.model, latency_ms=latency_ms)

    async def close(self) -> None:
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self._bg_tasks.clear()
        await self._http_client.aclose()
        for client in self._openai_clients.values():
            await client.close()
        self._openai_clients.clear()
