"""Side-by-side benchmark for VLM Triage and HD Extraction models on real MES diagrams.

Usage (from backend/):
    uv run python scripts/bench/bench_vlm_models.py
    uv run python scripts/bench/bench_vlm_models.py --skip-triage
    uv run python scripts/bench/bench_vlm_models.py --include-kimi
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import PROJECT_ROOT, get_settings
from app.ingestion.vlm_pipeline import HD_EXTRACT_PROMPT, TRIAGE_PROMPT, _encode_image_data_url, _parse_triage_json

USD_TO_CNY = 7.25

# OpenRouter / Ollama Cloud reference pricing (USD per 1M tokens)
MODEL_PRICING_USD: dict[str, tuple[float, float]] = {
    "qwen/qwen4-35b-a3b": (0.06, 0.36),
    "qwen/qwen3-vl-235b-a22b-instruct": (0.21, 1.90),
    "qwen/qwen4-max": (1.425, 4.275),
    "qwen/qwen3-vl-30b-a3b-instruct": (0.15, 0.60),
    "glm-5.3-flash": (0.04, 0.078),             # reference equivalent on OpenRouter
    "deepseek-v4.1-flash:1017": (0.02, 0.20),   # reference equivalent on OpenRouter
    "kimi-k3": (0.192, 15.90),                  # reference equivalent on OpenRouter
}

DOC_SAMPLE_A = "docs/22a4dd97-bf19-4a19-a2b2-1f4fe2d06d33/pages"


@dataclass
class TriageSample:
    name: str
    thumb_rel: str
    expected_keep: bool
    note: str


@dataclass
class HdSample:
    name: str
    image_rel: str
    must_hit: list[str]
    hard_checks: list[str]


TRIAGE_SAMPLES: list[TriageSample] = [
    TriageSample("P11_固体制剂流程图", f"{DOC_SAMPLE_A}/p0011_thumb.jpg", True, "7泳道工艺流程图（应保留）"),
    TriageSample("P16_SCADA网络拓扑", f"{DOC_SAMPLE_A}/p0016_thumb.jpg", True, "环网交换机与设备拓扑（应保留）"),
    TriageSample("P108_MES系统集成图", f"{DOC_SAMPLE_A}/p0108_thumb.jpg", True, "ERP/WMS/LIMS/MES中间表架构（应保留）"),
    TriageSample("P19_WinCC组态画面", f"{DOC_SAMPLE_A}/p0019_thumb.jpg", True, "SCADA监控软件界面截图（应保留）"),
    TriageSample("P12_规整工艺分析表", f"{DOC_SAMPLE_A}/p0012_thumb.jpg", False, "普通Word规整文字表格（应跳过）"),
    TriageSample("P131_实施团队成员照", f"{DOC_SAMPLE_A}/p0131_thumb.jpg", False, "人员简历与人像照片页（应跳过）"),
]

HD_SAMPLES: list[HdSample] = [
    HdSample(
        name="P11_固体制剂工艺流程图（7泳道+双向箭头+分支）",
        image_rel=f"{DOC_SAMPLE_A}/p0011.png",
        must_hit=["生产建模", "粘合剂配制", "区分剂型", "是否包衣", "素片包衣", "胶囊填充", "颗粒分装", "成品入库"],
        hard_checks=["赋码", "制粒站收料", "包衣液配制"],
    ),
    HdSample(
        name="P16_SCADA网络拓扑图（硬件型号+左右环网归属）",
        image_rel=f"{DOC_SAMPLE_A}/p0016.png",
        must_hit=["EKI-7554MI", "EKI-7526I", "10ms", "纯化水机", "沸腾干燥床", "干法制粒机", "压片机", "数粒装瓶线"],
        hard_checks=["X-Ring", "IBC料桶清洗机", "预处理及称配系统"],
    ),
    HdSample(
        name="P108_MES系统集成总图（竖排+180°倒置回传字）",
        image_rel=f"{DOC_SAMPLE_A}/p0108.png",
        must_hit=["Informatic", "ERP中间表", "WMS中间表", "LIMS中间表", "MES中间表", "发料单", "原辅包检验结果"],
        hard_checks=["工单投料量", "工单产出", "退料单", "中间体请验单"],
    ),
    HdSample(
        name="P19_WinCC组态画面（超小字号工业数值监控）",
        image_rel=f"{DOC_SAMPLE_A}/p0019.png",
        must_hit=["纯水制备", "RO反渗透", "EDI去离子", "软化器", "换热器"],
        hard_checks=["5.6", "5.0", "5.1", "29.7", "344.4"],
    ),
]


@dataclass
class ModelSpec:
    label: str
    provider: str  # "openrouter" | "ollama_cloud"
    model: str
    reasoning_effort: str | None = None


def _make_client(provider: str) -> AsyncOpenAI:
    if provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing OPENROUTER_API_KEY in .env")
        return AsyncOpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", timeout=60.0, max_retries=0)
    if provider == "ollama_cloud":
        key = os.getenv("OLLAMA_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing OLLAMA_API_KEY in .env")
        return AsyncOpenAI(api_key=key, base_url="https://ollama.com/v1", timeout=60.0, max_retries=0)
    raise ValueError(f"Unsupported provider: {provider}")


def _calc_cost_usd(model: str, p_tok: int, c_tok: int) -> float:
    in_r, out_r = MODEL_PRICING_USD.get(model, (0.0, 0.0))
    return (p_tok / 1_000_000.0) * in_r + (c_tok / 1_000_000.0) * out_r


def _norm(text: str) -> str:
    return "".join(text.lower().split()).replace("—", "-").replace("－", "-")


def _score_hits(text: str, targets: list[str]) -> tuple[int, list[str]]:
    nt = _norm(text)
    missed = [t for t in targets if _norm(t) not in nt]
    return len(targets) - len(missed), missed


async def _call_vlm(
    client: AsyncOpenAI,
    spec: ModelSpec,
    prompt: str,
    image_path: Path,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    data_url = _encode_image_data_url(image_path)
    kwargs: dict[str, Any] = {
        "model": spec.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if spec.reasoning_effort:
        kwargs["reasoning_effort"] = spec.reasoning_effort

    t0 = time.perf_counter()
    try:
        resp = await client.chat.completions.create(**kwargs)
        ms = int((time.perf_counter() - t0) * 1000)
        msg = resp.choices[0].message
        content = (msg.content or "").strip()
        p_tok = resp.usage.prompt_tokens if resp.usage else 0
        c_tok = resp.usage.completion_tokens if resp.usage else 0
        return {
            "ok": True,
            "content": content,
            "latency_ms": ms,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cost_usd": _calc_cost_usd(spec.model, p_tok, c_tok),
        }
    except Exception as e:
        ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": False,
            "error": str(e),
            "content": "",
            "latency_ms": ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
        }


async def run_triage_bench(storage_root: Path, specs: list[ModelSpec]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("STAGE 1: 图示初筛视觉模型 (vlm_triage) 实测对比 — 6 张缩略图 (4 保留 + 2 跳过)")
    print("=" * 78)
    clients = {p: _make_client(p) for p in {s.provider for s in specs}}
    summary: dict[str, Any] = {}

    try:
        sem = asyncio.Semaphore(4)
        for spec in specs:
            client = clients[spec.provider]

            async def _one_triage(sample: TriageSample) -> dict[str, Any]:
                async with sem:
                    img = storage_root / sample.thumb_rel
                    res = await _call_vlm(client, spec, TRIAGE_PROMPT, img, temperature=0.0, max_tokens=180)
                    if res["ok"]:
                        keep, cat, reason = _parse_triage_json(res["content"])
                        return {
                            "sample": sample.name,
                            "expected": sample.expected_keep,
                            "pred_keep": keep,
                            "correct": keep == sample.expected_keep,
                            "cat": cat,
                            "reason": reason,
                            "latency_ms": res["latency_ms"],
                            "p_tok": res["prompt_tokens"],
                            "c_tok": res["completion_tokens"],
                            "cost_usd": res["cost_usd"],
                        }
                    return {
                        "sample": sample.name,
                        "expected": sample.expected_keep,
                        "error": res["error"][:140],
                        "correct": False,
                        "latency_ms": res["latency_ms"],
                        "p_tok": 0,
                        "c_tok": 0,
                        "cost_usd": 0.0,
                    }

            rows = await asyncio.gather(*[_one_triage(s) for s in TRIAGE_SAMPLES])
            correct = sum(1 for r in rows if r["correct"])
            total_ms = sum(r["latency_ms"] for r in rows)
            total_p = sum(r.get("p_tok", 0) for r in rows)
            total_c = sum(r.get("c_tok", 0) for r in rows)
            total_usd = sum(r.get("cost_usd", 0.0) for r in rows)

            avg_ms = total_ms / max(1, len(TRIAGE_SAMPLES))
            cost_500_cny = (total_usd / max(1, len(TRIAGE_SAMPLES))) * 500 * USD_TO_CNY
            summary[spec.label] = {
                "model": spec.model,
                "provider": spec.provider,
                "accuracy": f"{correct}/{len(TRIAGE_SAMPLES)}",
                "avg_ms": int(avg_ms),
                "total_tokens": (total_p, total_c),
                "total_usd": total_usd,
                "est_500_pages_cny": round(cost_500_cny, 3),
                "rows": rows,
            }
            print(
                f"[{spec.label:<26}] 准确率={correct}/{len(TRIAGE_SAMPLES)} | "
                f"均耗时={int(avg_ms)}ms | tokens={total_p}+{total_c} | "
                f"500页预估≈¥{cost_500_cny:.2f}",
                flush=True,
            )
            for r in rows:
                if "error" in r:
                    print(f"    ERR  {r['sample']}: {r['error']}", flush=True)
                else:
                    mark = "OK  " if r["correct"] else "MISS"
                    print(
                        f"    {mark} {r['sample']:<18} exp={str(r['expected']):<5} pred={str(r['pred_keep']):<5} "
                        f"({r['cat']}: {r['reason'][:22]}) [{r['latency_ms']}ms]",
                        flush=True,
                    )
    finally:
        for c in clients.values():
            await c.close()
    return summary


async def run_hd_bench(storage_root: Path, specs: list[ModelSpec]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("STAGE 2: 图示高清精读模型 (vlm_hd) 实测对比 — 4 张高难真实工业图")
    print("=" * 78)
    clients = {p: _make_client(p) for p in {s.provider for s in specs}}
    summary: dict[str, Any] = {}

    try:
        sem = asyncio.Semaphore(4)
        for spec in specs:
            client = clients[spec.provider]
            print(f"\n>>> Testing HD model: {spec.label} ({spec.model}, reasoning={spec.reasoning_effort})", flush=True)

            async def _one_hd(sample: HdSample) -> dict[str, Any]:
                async with sem:
                    img = storage_root / sample.image_rel
                    res = await _call_vlm(client, spec, HD_EXTRACT_PROMPT, img, temperature=0.1, max_tokens=2000)
                    if res["ok"]:
                        m_hit, m_miss = _score_hits(res["content"], sample.must_hit)
                        h_hit, h_miss = _score_hits(res["content"], sample.hard_checks)
                        return {
                            "sample": sample.name,
                            "must_hit": m_hit,
                            "must_total": len(sample.must_hit),
                            "must_missed": m_miss,
                            "hard_hit": h_hit,
                            "hard_total": len(sample.hard_checks),
                            "hard_missed": h_miss,
                            "latency_ms": res["latency_ms"],
                            "p_tok": res["prompt_tokens"],
                            "c_tok": res["completion_tokens"],
                            "cost_usd": res["cost_usd"],
                            "chars": len(res["content"]),
                            "content": res["content"],
                        }
                    return {
                        "sample": sample.name,
                        "error": res["error"],
                        "latency_ms": res["latency_ms"],
                        "must_hit": 0,
                        "must_total": len(sample.must_hit),
                        "hard_hit": 0,
                        "hard_total": len(sample.hard_checks),
                        "p_tok": 0,
                        "c_tok": 0,
                        "cost_usd": 0.0,
                    }

            rows = await asyncio.gather(*[_one_hd(s) for s in HD_SAMPLES])
            must_hit_sum = sum(r["must_hit"] for r in rows)
            must_total_sum = sum(r["must_total"] for r in rows)
            hard_hit_sum = sum(r["hard_hit"] for r in rows)
            hard_total_sum = sum(r["hard_total"] for r in rows)
            total_ms = sum(r["latency_ms"] for r in rows)
            total_p = sum(r["p_tok"] for r in rows)
            total_c = sum(r["c_tok"] for r in rows)
            total_usd = sum(r["cost_usd"] for r in rows)

            for r in rows:
                if "error" in r:
                    print(f"  - {r['sample'][:26]:<26} | ERROR: {r['error'][:140]}", flush=True)
                else:
                    print(
                        f"  - {r['sample'][:26]:<26} | 核心={r['must_hit']}/{r['must_total']} "
                        f"| 难点={r['hard_hit']}/{r['hard_total']} | {r['latency_ms']}ms | "
                        f"tok={r['p_tok']}+{r['c_tok']} | chars={r['chars']}",
                        flush=True,
                    )
                    if r["must_missed"] or r["hard_missed"]:
                        print(f"      漏检: 核心={r['must_missed']} 难点={r['hard_missed']}", flush=True)

            avg_ms = total_ms / max(1, len(HD_SAMPLES))
            cost_500_cny = (total_usd / max(1, len(HD_SAMPLES))) * 500 * USD_TO_CNY
            summary[spec.label] = {
                "model": spec.model,
                "provider": spec.provider,
                "reasoning_effort": spec.reasoning_effort,
                "must_score": f"{must_hit_sum}/{must_total_sum}",
                "hard_score": f"{hard_hit_sum}/{hard_total_sum}",
                "total_score": f"{must_hit_sum + hard_hit_sum}/{must_total_sum + hard_total_sum}",
                "avg_ms": int(avg_ms),
                "total_tokens": (total_p, total_c),
                "total_usd": round(total_usd, 5),
                "est_500_pages_cny": round(cost_500_cny, 2),
                "rows": rows,
            }
            print(
                f"  [汇总 {spec.label}] 核心={must_hit_sum}/{must_total_sum} | "
                f"难点={hard_hit_sum}/{hard_total_sum} | 均耗时={int(avg_ms)}ms | "
                f"4图花费=${total_usd:.4f} (¥{total_usd * USD_TO_CNY:.3f}) | 500页精读≈¥{cost_500_cny:.2f}",
                flush=True,
            )
    finally:
        for c in clients.values():
            await c.close()
    return summary


def write_markdown_report(out_path: Path, triage_res: dict[str, Any], hd_res: dict[str, Any]) -> None:
    lines: list[str] = [
        "# VLM 视觉模型选型实测报告（初筛 + 高清精读）",
        "",
        "测试素材均来自本地真实工业语料 `方案A-固体制剂MES方案（174页）.pdf` 的缓存页面渲染图，采用系统线上真实 Prompt（`TRIAGE_PROMPT` 与 `HD_EXTRACT_PROMPT`）。",
        "",
    ]

    if triage_res:
        lines += [
            "## 1. 图示初筛模型 (`vlm_triage`) 对比（6 张缩略图：4 保留 + 2 跳过）",
            "",
            "| 模型 | 渠道 | 分类准确率 | 平均耗时 | 6 图总 Token (入+出) | 500 页初筛预估费用 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for label, d in triage_res.items():
            p, c = d["total_tokens"]
            lines.append(
                f"| `{d['model']}` ({label}) | {d['provider']} | **{d['accuracy']}** | {d['avg_ms']} ms | {p}+{c} | ¥{d['est_500_pages_cny']:.2f} |"
            )
        lines.append("")

    if hd_res:
        lines += [
            "## 2. 图示高清精读模型 (`vlm_hd`) 对比（4 张高难工业图）",
            "",
            "| 模型 | reasoning | 核心关键点 | 高难细节（倒置字/小数值/型号） | 总命中 | 平均耗时 | 4 图实测费用 | 500 页精读预估 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, d in hd_res.items():
            lines.append(
                f"| `{d['model']}` | {d['reasoning_effort'] or 'default'} | {d['must_score']} | **{d['hard_score']}** | **{d['total_score']}** | {d['avg_ms']} ms | ${d['total_usd']:.4f} (¥{d['total_usd']*USD_TO_CNY:.3f}) | ¥{d['est_500_pages_cny']:.2f} |"
            )
        lines += ["", "## 3. 逐图漏检明细与提取摘录", ""]
        for idx, sample in enumerate(HD_SAMPLES):
            lines.append(f"### {idx+1}. {sample.name}")
            lines.append("")
            for label, d in hd_res.items():
                r = d["rows"][idx]
                if "error" in r:
                    lines.append(f"- **{label}** (`{d['model']}`): ERROR `{r['error'][:200]}`")
                    continue
                lines.append(
                    f"- **{label}** (`{d['model']}`): 核心 `{r['must_hit']}/{r['must_total']}` (漏: {r['must_missed']}) | "
                    f"难点 `{r['hard_hit']}/{r['hard_total']}` (漏: {r['hard_missed']}) | "
                    f"{r['latency_ms']}ms | {r['chars']}字 | tok={r['p_tok']}+{r['c_tok']}"
                )
            lines.append("")
            for label, d in hd_res.items():
                r = d["rows"][idx]
                if "content" in r and r["content"]:
                    lines.append(f"<details><summary>展开查看 {label} 完整输出（{r['chars']} 字）</summary>\n")
                    lines.append(r["content"])
                    lines.append("\n</details>\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[DONE] 完整对比报告已写入: {out_path}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VLM triage and HD extraction models.")
    parser.add_argument("--skip-triage", action="store_true", help="Skip stage-1 triage benchmark")
    parser.add_argument("--skip-hd", action="store_true", help="Skip stage-2 HD extraction benchmark")
    parser.add_argument("--only-ollama-flash", action="store_true", help="Only run Ollama Cloud glm-5.3-flash & deepseek-v4.1-flash:1017 and merge into existing report")
    parser.add_argument("--include-kimi", action="store_true", help="Also benchmark current kimi-k3 on Ollama Cloud")
    args = parser.parse_args()

    settings = get_settings()
    storage_root = settings.storage_root

    if args.only_ollama_flash:
        triage_specs = [
            ModelSpec("DeepSeek-V4.1-Flash:1017", "ollama_cloud", "deepseek-v4.1-flash:1017", "none"),
        ]
        hd_specs = [
            ModelSpec("GLM-5.3-Flash (Ollama)", "ollama_cloud", "glm-5.3-flash", "none"),
            ModelSpec("DeepSeek-V4.1-Flash:1017 (none)", "ollama_cloud", "deepseek-v4.1-flash:1017", "none"),
            ModelSpec("DeepSeek-V4.1-Flash:1017 (low)", "ollama_cloud", "deepseek-v4.1-flash:1017", "low"),
        ]
    else:
        triage_specs = [
            ModelSpec("GLM-5.3-Flash (现网)", "ollama_cloud", "glm-5.3-flash", "none"),
            ModelSpec("DeepSeek-V4.1-Flash:1017", "ollama_cloud", "deepseek-v4.1-flash:1017", "none"),
            ModelSpec("Qwen4-35B-A3B", "openrouter", "qwen/qwen4-35b-a3b", "none"),
            ModelSpec("Qwen3-VL-30B-A3B", "openrouter", "qwen/qwen3-vl-30b-a3b-instruct", None),
        ]

        hd_specs = [
            ModelSpec("GLM-5.3-Flash (Ollama)", "ollama_cloud", "glm-5.3-flash", "none"),
            ModelSpec("DeepSeek-V4.1-Flash:1017 (none)", "ollama_cloud", "deepseek-v4.1-flash:1017", "none"),
            ModelSpec("DeepSeek-V4.1-Flash:1017 (low)", "ollama_cloud", "deepseek-v4.1-flash:1017", "low"),
            ModelSpec("Qwen4-35B-A3B", "openrouter", "qwen/qwen4-35b-a3b", "none"),
            ModelSpec("Qwen3-VL-235B-Instruct", "openrouter", "qwen/qwen3-vl-235b-a22b-instruct", None),
            ModelSpec("Qwen4-Max (low)", "openrouter", "qwen/qwen4-max", "low"),
        ]
        if args.include_kimi:
            hd_specs.append(ModelSpec("Kimi-K3 (现网)", "ollama_cloud", "kimi-k3", "low"))

    triage_res = {} if args.skip_triage else await run_triage_bench(storage_root, triage_specs)
    hd_res = {} if args.skip_hd else await run_hd_bench(storage_root, hd_specs)

    out_json = PROJECT_ROOT / "data" / "eval" / "vlm_benchmark_raw.json"
    if args.only_ollama_flash and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        prev_t = prev.get("triage", {})
        prev_h = prev.get("hd", {})
        prev_t.update(triage_res)
        prev_h.update(hd_res)
        triage_res, hd_res = prev_t, prev_h

    out_md = PROJECT_ROOT / "data" / "eval" / "vlm_benchmark_report.md"
    write_markdown_report(out_md, triage_res, hd_res)

    out_json.write_text(
        json.dumps({"triage": triage_res, "hd": hd_res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    asyncio.run(main())
