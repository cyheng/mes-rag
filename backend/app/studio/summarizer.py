"""Hierarchical skeleton-based document preview & summary generator (FR-B3)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

import psycopg

from app.core.config import AppSettings, get_settings
from app.core.db import db_connection, run_db
from app.gateway.model_gateway import ModelGateway

SUMMARY_PROMPT = """你是智能制造领域的资深架构师。请基于下面提供的“文档骨架（目录标题树 + 开头概述 + 各章节首段采样）”，生成一份结构清晰、一眼易读的文档速览卡片（不要写成一整段密集文字）。
请仅返回严格 JSON，格式如下：
{
  "one_liner": "一句话点明本文档的所属行业、核心系统与定位（严格控制在38字以内）",
  "highlights": [
    {"label": "适用场景", "text": "35~55字，说明面向的行业、痛点或建设目标"},
    {"label": "核心架构", "text": "35~55字，说明涉及的系统模块、软硬件集成或技术方案"},
    {"label": "关键流程", "text": "35~55字，说明核心业务主线（如排产、报工、质量追溯、设备联动等）"},
    {"label": "方案亮点", "text": "35~55字，说明可量化价值、特色机制或实施方法论"}
  ],
  "summary": "100字以内精简总述",
  "terms": ["关键模块或专业术语1", "术语2", "术语3", "术语4", "术语5"],
  "suggested_questions": [
    "基于本文档最有价值的推荐提问1？",
    "推荐提问2？",
    "推荐提问3？",
    "推荐提问4？"
  ],
  "suggested_flow_topics": [
    "本文档最适合画业务流程图的具体流程主题1（6~16字）",
    "流程主题2",
    "流程主题3"
  ]
}"""


def build_document_skeleton(conn: psycopg.Connection, doc_id: str, max_chars: int = 4500) -> tuple[str, str]:
    """Assemble TOC + first 3 chunks + first snippet per distinct top-level section (avoids full-text overflow)."""
    with conn.cursor() as cur:
        cur.execute("SELECT file_name, category, page_count FROM documents WHERE id = %s;", (doc_id,))
        row = cur.fetchone()
        if not row:
            raise ValueError(f"Document not found: {doc_id}")
        file_name, category, page_count = row

        cur.execute(
            """
            SELECT chunk_index, section_path, locator_label, chunk_type, content
            FROM chunks
            WHERE doc_id = %s
            ORDER BY chunk_index ASC;
            """,
            (doc_id,),
        )
        rows = cur.fetchall()

    toc: list[str] = []
    seen_sections: set[str] = set()
    first_chunks: list[str] = []
    section_samples: list[str] = []
    seen_top_sections: set[str] = set()

    for idx, sec_path, loc, ctype, content in rows:
        if sec_path and sec_path not in seen_sections:
            seen_sections.add(sec_path)
            toc.append(f"- {sec_path} ({loc})")

        if idx < 3:
            first_chunks.append(f"[{loc}] {content[:450]}")

        top_sec = sec_path.split(" > ")[0] if sec_path else ""
        if top_sec and top_sec not in seen_top_sections and ctype in ("text", "table"):
            seen_top_sections.add(top_sec)
            section_samples.append(f"## {top_sec} ({loc})\n{content[:260]}")

    parts = [
        f"文档名称：{file_name} | 业务分类：{category} | 总页数：{page_count}",
        "\n【目录标题树（TOC）】\n" + "\n".join(toc[:45]),
        "\n【文档开头概述】\n" + "\n\n".join(first_chunks),
        "\n【各主要章节首段采样】\n" + "\n\n".join(section_samples[:15]),
    ]
    skeleton = "\n".join(parts)[:max_chars]
    return file_name, skeleton


def _parse_preview_json(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    candidate = m.group(0)
    for attempt_str in (
        candidate,
        re.sub(r",\s*([}\]])", r"\1", candidate),
    ):
        try:
            obj = json.loads(attempt_str)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


async def generate_document_preview(
    doc_id: str,
    settings: AppSettings | None = None,
    gateway: ModelGateway | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    own_gw = gateway is None
    gateway = gateway or ModelGateway(settings)

    try:
        def _load_skeleton() -> tuple[str, str]:
            with db_connection(settings.psycopg_dsn) as conn:
                return build_document_skeleton(conn, doc_id)

        file_name, skeleton = await run_db(_load_skeleton)

        parsed: dict[str, Any] | None = None
        last_raw = ""
        last_model = ""
        for attempt in range(2):
            extra_hint = "" if attempt == 0 else "\n注意：必须严格输出合法 JSON，字符串内部引号请转义，不要添加注释或多余文本。"
            res = await gateway.chat(
                messages=[
                    {"role": "system", "content": SUMMARY_PROMPT + extra_hint},
                    {"role": "user", "content": skeleton},
                ],
                role="llm_fast",
                temperature=0.2 if attempt == 0 else 0.05,
                max_tokens=900,
                scene="doc_summary",
            )
            last_raw = res.content.strip()
            last_model = res.model
            parsed = _parse_preview_json(last_raw)
            if parsed is not None:
                break

        if parsed is None:
            # Graceful fallback so single malformed JSON never crashes ingestion/pre-gen
            sum_match = re.search(r'"summary"\s*:\s*"([^"]+)"', last_raw)
            parsed = {
                "summary": (sum_match.group(1) if sum_match else last_raw)[:350],
                "terms": [],
                "suggested_questions": [],
            }

        raw_highlights = parsed.get("highlights")
        highlights: list[dict[str, str]] = []
        if isinstance(raw_highlights, list):
            for h in raw_highlights[:5]:
                if isinstance(h, dict) and str(h.get("text", "")).strip():
                    highlights.append({
                        "label": str(h.get("label", "要点")).strip()[:10],
                        "text": str(h.get("text", "")).strip(),
                    })
                elif isinstance(h, str) and h.strip():
                    highlights.append({"label": "要点", "text": h.strip()})

        raw_flow_topics = [
            str(t).strip().strip("《》\"' ")
            for t in (parsed.get("suggested_flow_topics") or [])
            if str(t).strip()
        ][:4]

        preview = {
            "one_liner": str(parsed.get("one_liner", "")).strip(),
            "highlights": highlights,
            "summary": str(parsed.get("summary", "")).strip(),
            "terms": [str(t) for t in parsed.get("terms", []) if str(t).strip()][:8],
            "suggested_questions": [str(q) for q in parsed.get("suggested_questions", []) if str(q).strip()][:5],
            "suggested_flow_topics": raw_flow_topics,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": last_model,
        }

        def _save_preview() -> dict[str, Any]:
            with db_connection(settings.psycopg_dsn, autocommit=True) as conn:
                with conn.cursor() as cur:
                    # Preserve previously cached doc-level flowcharts when refreshing summary
                    cur.execute("SELECT preview_json FROM documents WHERE id = %s;", (doc_id,))
                    row = cur.fetchone()
                    existing = row[0] if (row and isinstance(row[0], dict)) else {}
                    if isinstance(existing.get("flowcharts"), list):
                        preview["flowcharts"] = existing["flowcharts"]
                    cur.execute(
                        "UPDATE documents SET preview_json = %s::jsonb, updated_at = now() WHERE id = %s;",
                        (json.dumps(preview, ensure_ascii=False), doc_id),
                    )
            return preview

        return await run_db(_save_preview)
    finally:
        if own_gw:
            await gateway.close()
