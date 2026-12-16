"""End-to-end smoke test for ModelGateway (Ollama Cloud + OpenRouter)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings
from app.llm_gateway.model_gateway import ModelGateway


async def main() -> None:
    settings = get_settings()
    gw = ModelGateway(settings)
    print(f"Deployment mode : {settings.deployment_mode}")
    print(f"Database URL    : {settings.database_url.split('@')[-1]}")
    print(f"Redis URL       : {settings.redis_url}")
    print("-" * 60)

    try:
        # 1. LLM Chat (Ollama Cloud)
        res_chat = await gw.chat(
            messages=[{"role": "user", "content": "用一句话解释什么是 MES 系统？"}],
            role="llm_chat",
            max_tokens=100,
        )
        print(f"[PASS] llm_chat ({res_chat.model}) | {res_chat.latency_ms}ms | tokens={res_chat.prompt_tokens}+{res_chat.completion_tokens}")
        print(f"       reply: {res_chat.content.strip()[:100]}")

        # 2. LLM Fast (Ollama Cloud)
        res_fast = await gw.chat(
            messages=[{"role": "user", "content": "只返回 JSON：{\"ok\": true}"}],
            role="llm_fast",
            max_tokens=50,
        )
        print(f"[PASS] llm_fast ({res_fast.model}) | {res_fast.latency_ms}ms | reply={res_fast.content.strip()[:80]}")

        # 3. Embedding (OpenRouter baai/bge-m3)
        res_emb = await gw.embed(
            texts=[
                "纯化水机采用西门子 S7-300 系列 PLC，IP 地址 192.168.0.1",
                "钢管厂直缝焊管管径 φ406-1422mm，钢级可达 X80",
            ],
            role="embedding",
        )
        dim = len(res_emb.vectors[0]) if res_emb.vectors else 0
        expected_dim = settings.models.embedding.dimensions
        print(f"[PASS] embedding ({res_emb.model}) | {res_emb.latency_ms}ms | count={len(res_emb.vectors)} | dim={dim} (expected={expected_dim})")
        if expected_dim and dim != expected_dim:
            print(f"[WARN] Embedding dimension mismatch: got {dim}, config says {expected_dim}!")

        # 4. Rerank (OpenRouter cohere/rerank-v3.5)
        res_rr = await gw.rerank(
            query="纯化水机 PLC 型号和 IP 是多少？",
            documents=[
                "钢管厂直缝焊管管径 φ406-1422mm，钢级可达 X80",
                "纯化水机设备信息表：CPU 厂家 Siemens，CPU 型号 S7-300 系列，IP 分配地址 192.168.0.1",
                "Kubernetes HPA 自动扩缩容配置步骤",
            ],
            top_n=3,
        )
        print(f"[PASS] rerank ({res_rr.model}) | {res_rr.latency_ms}ms")
        for item in res_rr.items:
            print(f"       idx={item.index} score={item.score:.4f} | {(item.document or '')[:45]}")

    finally:
        await gw.close()


if __name__ == "__main__":
    asyncio.run(main())
