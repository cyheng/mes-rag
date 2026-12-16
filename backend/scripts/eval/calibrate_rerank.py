"""Calibrate Rerank reject_threshold using Golden Dataset positive vs negative top1 score distributions."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import PROJECT_ROOT, get_settings
from app.llm_gateway.model_gateway import ModelGateway
from app.rag.engine import RAGEngine

GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "golden_stage1a_private.json"


async def main() -> None:
    settings = get_settings()
    gateway = ModelGateway(settings)
    engine = RAGEngine(settings, gateway)
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    pos_scores: list[tuple[str, float, str]] = []
    neg_scores: list[tuple[str, float, str]] = []

    try:
        for item in data["items"]:
            selected, diag = await engine.retrieve_and_rerank(
                query=item["question"],
                retrieval_mode="hybrid",
                use_rerank=True,
                recall_k=20,
                final_k=5,
            )
            top1 = float(diag.get("top1_score") or 0.0)
            top_doc = f"{selected[0].doc_name[:14]} {selected[0].locator_label}" if selected else "NONE"
            if item["should_reject"]:
                neg_scores.append((item["id"], top1, f"{item.get('reject_type')} -> {top_doc}"))
            else:
                pos_scores.append((item["id"], top1, top_doc))
    finally:
        await gateway.close()

    pos_scores.sort(key=lambda x: x[1])
    neg_scores.sort(key=lambda x: x[1], reverse=True)

    print(f"\n=== Rerank Model: {settings.models.rerank.model} ===")
    print("\n[Positive Questions - In-Scope (sorted low -> high)]")
    for qid, sc, info in pos_scores:
        print(f"  {qid}: {sc:.4f}  | top1={info}")

    print("\n[Negative Questions - Out-of-Scope (sorted high -> low)]")
    for qid, sc, info in neg_scores:
        print(f"  {qid}: {sc:.4f}  | {info}")

    pos_min = pos_scores[0][1] if pos_scores else 0.0
    neg_max = neg_scores[0][1] if neg_scores else 0.0
    neg_easy = [sc for qid, sc, info in neg_scores if "easy_" in info]
    easy_max = max(neg_easy) if neg_easy else 0.0

    print("\n=== Calibration Summary ===")
    print(f"  In-scope min top1_score      : {pos_min:.4f}")
    print(f"  Out-of-scope max top1_score  : {neg_max:.4f}")
    print(f"  Easy-negative max top1_score : {easy_max:.4f}")
    if pos_min > neg_max:
        rec = round((pos_min + neg_max) / 2, 3)
        print(f"  Clean gap [{neg_max:.4f}, {pos_min:.4f}] -> Recommended reject_threshold: {rec}")
    else:
        # Prefer zero false-rejection of in-scope questions; let Tier-2 LLM handle hard-negative overlap
        rec = round(max(easy_max + 0.05, min(pos_min * 0.85, pos_min - 0.03)), 3)
        print(f"  Overlap with hard negatives -> Safe Tier-1 reject_threshold (protect recall): {rec}")
        print("  (Hard negatives above Tier-1 threshold will be caught by Tier-2 LLM evidence self-check)")


if __name__ == "__main__":
    asyncio.run(main())
