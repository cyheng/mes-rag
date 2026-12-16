"""One-click Ablation Evaluation CLI (FR-F2): Recall@5, MRR, Rejection Accuracy, P95 Latency, & Lightweight Chinese Judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import PROJECT_ROOT, get_settings
from app.llm_gateway.model_gateway import ModelGateway
from app.rag.engine import RAGEngine
from app.rag.models import RetrievedChunk

GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "golden_stage1a_private.json"
REPORT_PATH = PROJECT_ROOT / "data" / "eval" / "ablation_report_stage1a.md"

JUDGE_PROMPT = """你是一位严谨的工业技术 RAG 评测裁判。请根据给定的“参考检索上下文”、“标准关键得分点”和“模型回答”，做两项客观评判：
1. key_facts_hit：逐条核对“标准关键得分点”，模型回答准确覆盖了几条（意思等价、数值与型号准确即算命中）。
2. faithful：模型回答中所有陈述是否完全忠实于“参考检索上下文”，没有凭空编造上下文未提及的型号、数值或步骤（true/false）。

请仅返回严格 JSON，不要输出其他内容：
{"key_facts_hit": 整数, "faithful": true或false, "reason": "30字以内简要说明"}"""


def _source_hit_rank(selected: list[RetrievedChunk], sources: list[dict[str, Any]]) -> int | None:
    """Return 1-based rank of first retrieved chunk hitting any ground-truth source (by chunk_id or doc+locator)."""
    if not sources:
        return None
    gt_chunk_ids: set[int] = set()
    gt_doc_locs: set[tuple[str, str]] = set()
    gt_docs: set[str] = set()
    for s in sources:
        gt_docs.add(s["doc_name"])
        for cid in s.get("matched_chunk_ids", []):
            gt_chunk_ids.add(int(cid))
        for loc in s.get("matched_locators", []):
            gt_doc_locs.add((s["doc_name"], loc))
        if s.get("locator"):
            gt_doc_locs.add((s["doc_name"], s["locator"]))

    for rank, ch in enumerate(selected[:5], start=1):
        if gt_chunk_ids and ch.chunk_id in gt_chunk_ids:
            return rank
        if gt_doc_locs and (ch.doc_name, ch.locator_label) in gt_doc_locs:
            return rank
        if not gt_chunk_ids and not gt_doc_locs and ch.doc_name in gt_docs:
            return rank
    return None


def _parse_judge_json(text: str, total_facts: int) -> tuple[int, bool, str]:
    m = re.search(r"\{.*\}", text.strip(), re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            hit = max(0, min(total_facts, int(obj.get("key_facts_hit", 0))))
            faithful = bool(obj.get("faithful", True))
            reason = str(obj.get("reason", ""))[:80]
            return hit, faithful, reason
        except Exception:
            pass
    return 0, False, f"parse_err: {text[:50]}"


@dataclass
class ExpConfig:
    name: str
    retrieval_mode: str
    use_rerank: bool
    exclude_visual: bool = False
    run_generation: bool = True


async def run_experiment(
    engine: RAGEngine,
    gateway: ModelGateway,
    items: list[dict[str, Any]],
    exp: ExpConfig,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    print(f"\n================ Experiment: {exp.name} ================")
    recalls: list[float] = []
    mrrs: list[float] = []
    reject_checks: list[bool] = []
    fact_hits_total = 0
    fact_expected_total = 0
    faithful_flags: list[bool] = []
    latencies_ms: list[int] = []
    details: list[dict[str, Any]] = []

    for item in items:
        qid = item["id"]
        q = item["question"]
        should_reject = bool(item["should_reject"])
        t0 = time.perf_counter()

        if exp.run_generation:
            resp = await engine.answer(
                question=q,
                retrieval_mode=exp.retrieval_mode,
                use_rerank=exp.use_rerank,
                exclude_visual=exp.exclude_visual,
                reject_threshold_override=threshold_override,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            latencies_ms.append(elapsed_ms)

            # Reconstruct retrieved chunks summary for Recall@5 / MRR
            sel_meta = resp.diagnostics.get("selected", [])
            fake_chunks = [
                RetrievedChunk(
                    chunk_id=x["chunk_id"],
                    doc_id="",
                    doc_name=x["doc_name"],
                    category="",
                    chunk_type=x["chunk_type"],
                    content="",
                    section_path="",
                    locator_label=x["locator_label"],
                    page_numbers=[],
                    primary_page_no=None,
                    group_id=None,
                    image_rel_path=None,
                )
                for x in sel_meta
            ]

            if should_reject:
                ok = resp.rejected
                reject_checks.append(ok)
                status_tag = "PASS" if ok else "FAIL"
                print(f"  [{status_tag}] {qid} (reject) | stage={resp.reject_stage} | top1={resp.diagnostics.get('top1_score')} | {elapsed_ms}ms")
                details.append({"id": qid, "type": "reject", "pass": ok, "stage": resp.reject_stage, "top1": resp.diagnostics.get("top1_score")})
            else:
                rank = _source_hit_rank(fake_chunks, item.get("sources", []))
                hit5 = 1.0 if rank is not None else 0.0
                rr = (1.0 / rank) if rank is not None else 0.0
                recalls.append(hit5)
                mrrs.append(rr)

                # Lightweight Chinese LLM Judge (Scheme B)
                facts = item.get("expected_key_facts", [])
                fact_expected_total += len(facts)
                if resp.rejected:
                    kf_hit, faithful, reason = 0, True, f"false_reject({resp.reject_stage})"
                else:
                    ctx_preview = "\n\n".join(
                        f"[{c['doc_name']} {c['locator_label']}]\n{c['snippet'][:1800]}"
                        for c in resp.citations
                    )
                    judge_input = (
                        f"问题：{q}\n\n"
                        f"标准关键得分点（共 {len(facts)} 条）：\n"
                        + "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
                        + f"\n\n参考检索上下文：\n{ctx_preview}\n\n"
                        f"模型回答：\n{resp.answer}"
                    )
                    kf_hit, faithful, reason = 0, False, "empty_judge"
                    for _ in range(2):
                        j_res = await gateway.chat(
                            messages=[
                                {"role": "system", "content": JUDGE_PROMPT},
                                {"role": "user", "content": judge_input},
                            ],
                            role="llm_fast",
                            temperature=0.0,
                            max_tokens=512,
                        )
                        if j_res.content.strip():
                            kf_hit, faithful, reason = _parse_judge_json(j_res.content, len(facts))
                            if not reason.startswith("parse_err"):
                                break

                fact_hits_total += kf_hit
                faithful_flags.append(faithful)
                print(
                    f"  [Q]    {qid} | R@5={int(hit5)} MRR={rr:.2f} | facts={kf_hit}/{len(facts)} | faithful={faithful} | {elapsed_ms}ms | {reason}"
                )
                details.append(
                    {
                        "id": qid,
                        "type": item["category"],
                        "rank": rank,
                        "facts_hit": kf_hit,
                        "facts_total": len(facts),
                        "faithful": faithful,
                        "reason": reason,
                        "latency_ms": elapsed_ms,
                    }
                )
        else:
            # Retrieval-only fast ablation (for vector vs hybrid vs hybrid+rerank comparison)
            selected, diag = await engine.retrieve_and_rerank(
                query=q,
                retrieval_mode=exp.retrieval_mode,
                use_rerank=exp.use_rerank,
                exclude_visual=exp.exclude_visual,
                final_k=5,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            latencies_ms.append(elapsed_ms)
            if not should_reject:
                rank = _source_hit_rank(selected, item.get("sources", []))
                recalls.append(1.0 if rank is not None else 0.0)
                mrrs.append((1.0 / rank) if rank is not None else 0.0)

    p95 = int(statistics.quantiles(latencies_ms, n=20)[18]) if len(latencies_ms) >= 5 else (max(latencies_ms) if latencies_ms else 0)
    summary = {
        "name": exp.name,
        "recall_at_5": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
        "key_fact_coverage": round(fact_hits_total / fact_expected_total, 4) if fact_expected_total else None,
        "faithfulness": round(sum(1 for f in faithful_flags if f) / len(faithful_flags), 4) if faithful_flags else None,
        "reject_accuracy": round(sum(1 for r in reject_checks if r) / len(reject_checks), 4) if reject_checks else None,
        "p95_ms": p95,
        "avg_ms": int(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0,
        "details": details,
    }
    return summary


def write_markdown_report(summaries: list[dict[str, Any]], dataset_name: str, total_items: int) -> None:
    lines = [
        f"# MES-RAG 阶段 1A 消融评测报告",
        "",
        f"- **评测集**：`{dataset_name}`（共 {total_items} 题）",
        f"- **裁判模式**：方案 B（检索硬指标精确计算 + 轻量级中文 LLM Judge 要点与忠实度核验）",
        "",
        "## 1. 消融对比总表",
        "",
        "| 实验配置 | Recall@5 | MRR | 要点覆盖率 (Key-Facts) | 忠实度 (Faithfulness) | 拒答准确率 | 平均耗时 | P95 延迟 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        kf = f"{s['key_fact_coverage']*100:.1f}%" if s["key_fact_coverage"] is not None else "-"
        fa = f"{s['faithfulness']*100:.1f}%" if s["faithfulness"] is not None else "-"
        rj = f"{s['reject_accuracy']*100:.1f}%" if s["reject_accuracy"] is not None else "-"
        lines.append(
            f"| **{s['name']}** | {s['recall_at_5']*100:.1f}% | {s['mrr']:.3f} | {kf} | {fa} | {rj} | {s['avg_ms']} ms | {s['p95_ms']} ms |"
        )

    # Full experiment per-question breakdown (last experiment with generation)
    gen_exps = [s for s in summaries if s["details"]]
    if gen_exps:
        full = gen_exps[-1]
        lines += [
            "",
            f"## 2. 完整链路逐题明细（{full['name']}）",
            "",
            "| 题号 | 题型 | 命中排名 | 要点得分 / 拒答判定 | 忠实度 | 延迟 | 裁判简评 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
        for d in full["details"]:
            if d["type"] == "reject":
                lines.append(
                    f"| {d['id']} | out_of_scope_reject | - | {'✅ 正确拒答' if d['pass'] else '❌ 漏拒答'} ({d['stage']}) | - | - | top1={d['top1']} |"
                )
            else:
                rk = f"#{d['rank']}" if d["rank"] else "MISS"
                lines.append(
                    f"| {d['id']} | {d['type']} | {rk} | {d['facts_hit']}/{d['facts_total']} | {'✅' if d['faithful'] else '❌'} | {d['latency_ms']} ms | {d['reason']} |"
                )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[OK] Markdown report written to: {REPORT_PATH}")


async def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 1A Ablation Evaluation")
    ap.add_argument("--threshold", type=float, default=None, help="Override rerank reject_threshold")
    args = ap.parse_args()

    settings = get_settings()
    gateway = ModelGateway(settings)
    engine = RAGEngine(settings, gateway)
    dataset = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    items = dataset["items"]

    experiments = [
        ExpConfig(name="1. 纯向量检索 (Vector Only)", retrieval_mode="vector", use_rerank=False, run_generation=False),
        ExpConfig(name="2. 纯关键词检索 (BM25 jieba+code)", retrieval_mode="bm25", use_rerank=False, run_generation=False),
        ExpConfig(name="3. 混合检索 (BM25 + Vector RRF)", retrieval_mode="hybrid", use_rerank=False, run_generation=False),
        ExpConfig(name="4. 混合检索 + Rerank (完整端到端)", retrieval_mode="hybrid", use_rerank=True, run_generation=True),
    ]

    summaries = []
    try:
        for exp in experiments:
            res = await run_experiment(engine, gateway, items, exp, threshold_override=args.threshold)
            summaries.append(res)
    finally:
        await gateway.close()

    write_markdown_report(summaries, dataset["dataset_name"], len(items))


if __name__ == "__main__":
    asyncio.run(main())
