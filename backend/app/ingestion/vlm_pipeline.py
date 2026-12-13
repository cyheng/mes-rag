"""Two-stage generalized VLM visual triage and HD structured extraction pipeline (FR-A6)."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from app.gateway.model_gateway import ModelGateway
from app.ingestion.models import PageInfo

TRIAGE_PROMPT = """你是一个工业制造技术文档的图示筛选专家。请判断这张文档页面截图是否包含**核心业务图示**（值得收入“图示导航”并由视觉模型深入解读）。
严格规则：
- 保留（keep=true）：
  1. 业务/工艺流程图（flowchart）
  2. 系统架构图/功能蓝图/模块关系图（architecture）
  3. 网络拓扑图/硬件连接图/车间平面布局图（topology）
  4. 软件核心操作界面/SCADA监控看板截图（ui_screenshot）
  5. 纯扫描无文字层的技术正文或参数页（scan_text）
- 必须跳过（keep=false）：
  1. 文档审核/批准签署表、版本历史、修订记录、目录、封面、过渡页、致谢页；
  2. 不含图示的纯文字段落、普通规整的 Word 文字表格（如术语表、功能清单表、权限说明表、设备清单表，这些已由文本引擎提取，不需要进图示导航）；
  3. 公司宣传照、人员团队照、纯设备外观实拍图、装饰性插图、空白页。

请仅返回严格 JSON，不要包含其他说明：
{"keep": true或false, "category": "flowchart|architecture|topology|ui_screenshot|scan_text|skip_admin_or_table", "reason": "12字以内的中文图示名称，如“物料接收工艺流程图”"}"""

HD_EXTRACT_PROMPT = """你是智能制造（MES/SCADA/ERP/WMS/PLM）领域的资深架构师。请仔细阅读这张高清文档页面截图，准确提取页面中的核心技术信息：
1. 忽略页眉、页脚、公司Logo、背景水印和装饰图案；
2. 若是架构图/流程图/网络拓扑图：按上下游顺序清晰写出所有节点名称、箭头流向、判断分支条件、系统间接口协议与传输数据；
3. 若是表格或扫描文字页：完整还原表头与所有数值、编号、规格参数，严禁丢掉小数点或改写英文型号；
4. 若是软件界面截图：列出界面标题、核心菜单及关键输入/展示字段名；
5. 直接输出结构化中文 Markdown，不加寒暄。"""


def _encode_image_data_url(path: Path) -> str:
    ext = path.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _parse_triage_json(text: str) -> tuple[bool, str, str]:
    cleaned = text.strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            keep = bool(obj.get("keep", False))
            cat = str(obj.get("category", "unknown"))[:64]
            reason = str(obj.get("reason", ""))[:120]
            return keep, cat, reason
        except Exception:
            pass
    keep_guess = '"keep": true' in cleaned.lower() or "true" in cleaned.lower()
    return keep_guess, "fallback", cleaned[:100]


async def run_two_stage_vlm(
    gateway: ModelGateway,
    pages: dict[int, PageInfo],
    storage_root: Path,
    budget_limit: int = 15,
    on_progress: Callable[[str, int, int], Awaitable[None]] | None = None,
) -> int:
    """Run Stage-1 thumbnail triage and Stage-2 HD extraction on candidate pages with budget cap.

    `on_progress(phase, done, total)` is awaited with phase "triage" / "extract" as pages complete.
    """

    async def _notify(phase: str, done: int, total: int) -> None:
        if on_progress is None:
            return
        try:
            await on_progress(phase, done, total)
        except Exception:
            pass

    candidates = [
        p for _, p in sorted(pages.items())
        if p.is_vlm_candidate and p.thumb_rel_path and p.image_rel_path and not p.vlm_parsed
    ]
    if not candidates or budget_limit <= 0:
        return 0

    triage_done = 0
    triage_total = len(candidates)
    await _notify("triage", 0, triage_total)

    # Stage 1: concurrent low-cost thumbnail triage
    async def _triage_one(pinfo: PageInfo) -> None:
        nonlocal triage_done
        try:
            await _triage_one_inner(pinfo)
        finally:
            triage_done += 1
            await _notify("triage", triage_done, triage_total)

    async def _triage_one_inner(pinfo: PageInfo) -> None:
        if pinfo.vlm_triage_keep is not None:
            return
        thumb_path = storage_root / pinfo.thumb_rel_path
        if not thumb_path.exists():
            pinfo.vlm_triage_keep = False
            pinfo.vlm_triage_reason = "missing_thumb"
            return
        data_url = _encode_image_data_url(thumb_path)
        try:
            res = await gateway.chat(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": TRIAGE_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                role="vlm_triage",
                temperature=0.0,
                max_tokens=150,
            )
            keep, cat, reason = _parse_triage_json(res.content)
            pinfo.vlm_triage_keep = keep
            pinfo.vlm_triage_reason = f"{cat}: {reason}"[:128]
        except Exception as e:
            pinfo.vlm_triage_keep = False
            pinfo.vlm_triage_reason = f"triage_err: {str(e)[:80]}"

    await asyncio.gather(*[_triage_one(p) for p in candidates])

    # Prioritize genuine business diagrams (flowchart -> architecture -> topology -> scan_text -> ui_screenshot)
    def _triage_priority(p: PageInfo) -> tuple[int, int]:
        cat = (p.vlm_triage_reason or "").split(":")[0].strip().lower()
        cat_rank = {
            "flowchart": 0,
            "architecture": 1,
            "topology": 2,
            "scan_text": 3,
            "ui_screenshot": 4,
            "ui_or_table": 5,
        }.get(cat, 6)
        return (cat_rank, p.page_no)

    approved = [p for p in candidates if p.vlm_triage_keep]
    approved.sort(key=_triage_priority)
    selected = approved[:budget_limit]

    extract_done = 0
    extract_total = len(selected)
    await _notify("extract", 0, extract_total)

    # Stage 2: concurrent HD structured extraction
    async def _extract_one(pinfo: PageInfo) -> None:
        nonlocal extract_done
        try:
            await _extract_one_inner(pinfo)
        finally:
            extract_done += 1
            await _notify("extract", extract_done, extract_total)

    async def _extract_one_inner(pinfo: PageInfo) -> None:
        hd_path = storage_root / pinfo.image_rel_path
        if not hd_path.exists():
            return
        data_url = _encode_image_data_url(hd_path)
        try:
            res = await gateway.chat(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": HD_EXTRACT_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                role="vlm_hd",
                temperature=0.1,
                max_tokens=1600,
            )
            txt = res.content.strip()
            if txt:
                pinfo.visual_text = txt
                pinfo.vlm_parsed = True
        except Exception as e:
            pinfo.vlm_triage_reason = f"hd_err: {str(e)[:100]}"

    await asyncio.gather(*[_extract_one(p) for p in selected])
    return sum(1 for p in selected if p.vlm_parsed)


async def backfill_document_vlm(
    doc_id: str,
    file_path: Path,
    settings: "AppSettings",
    gateway: ModelGateway | None = None,
    budget_limit: int = 10,
    reset: bool = False,
) -> dict[str, int]:
    """Lightweight cloud-only VLM backfill for an existing ready document (ZERO TableFormer / ZERO GPU)."""
    import time
    from app.core.db import db_connection, run_db
    from app.ingestion.docling_parser import LocalDoclingParser
    from app.ingestion.postprocess import extract_code_tokens
    from app.ingestion.renderer import PageRenderer

    own_gw = gateway is None
    gw = gateway or ModelGateway(settings)
    ext = file_path.suffix.lower()
    if ext not in (".pdf", ".pptx"):
        return {"rendered": 0, "vlm_parsed": 0, "total_vlm_pages": 0, "render_ms": 0, "vlm_ms": 0}

    try:
        def _load_existing_pages() -> tuple[str, list[tuple]]:
            if reset:
                with db_connection(settings.psycopg_dsn) as conn_r:
                    with conn_r.cursor() as cur_r:
                        cur_r.execute("DELETE FROM chunks WHERE doc_id = %s AND chunk_type = 'visual';", (doc_id,))
                        cur_r.execute(
                            """
                            UPDATE document_pages
                            SET is_vlm_candidate = FALSE,
                                vlm_triage_keep = NULL,
                                vlm_triage_reason = NULL,
                                vlm_parsed = FALSE,
                                thumb_rel_path = NULL,
                                image_rel_path = NULL
                            WHERE doc_id = %s;
                            """,
                            (doc_id,),
                        )
                        cur_r.execute("UPDATE documents SET vlm_pages_used = 0 WHERE id = %s;", (doc_id,))
                    conn_r.commit()
            with db_connection(settings.psycopg_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT category FROM documents WHERE id = %s;", (doc_id,))
                    drow = cur.fetchone()
                    cat_val = drow[0] if drow else "MES"
                    cur.execute(
                        """
                        SELECT page_no, page_title, group_id, page_type, raw_char_count,
                               is_vlm_candidate, vlm_triage_keep, vlm_triage_reason,
                               vlm_parsed, thumb_rel_path, image_rel_path
                        FROM document_pages
                        WHERE doc_id = %s
                        ORDER BY page_no ASC;
                        """,
                        (doc_id,),
                    )
                    return cat_val, cur.fetchall()

        category, db_pages = await run_db(_load_existing_pages)

        pages: dict[int, PageInfo] = {}
        for r in db_pages:
            pages[r[0]] = PageInfo(
                page_no=r[0],
                page_title=r[1] or "",
                group_id=r[2],
                page_type=r[3] or "text",
                raw_char_count=r[4] or 0,
                is_vlm_candidate=bool(r[5]),
                vlm_triage_keep=r[6],
                vlm_triage_reason=r[7],
                vlm_parsed=bool(r[8]),
                thumb_rel_path=r[9],
                image_rel_path=r[10],
            )

        # If no candidate pages were flagged yet, detect figures cleanly via Docling PictureItem (PDF) or python-pptx (PPTX)
        max_valid_page = 0
        if not any(p.is_vlm_candidate for p in pages.values()):
            if ext == ".pdf":
                profiled = await asyncio.to_thread(
                    LocalDoclingParser.detect_pdf_picture_pages,
                    file_path,
                    settings.parser.docling_page_chunk_size,
                    settings.parser.docling_num_threads,
                )
            else:
                _, profiled, _ = await asyncio.to_thread(LocalDoclingParser._profile_pptx, file_path, True, True)
            max_valid_page = max(profiled.keys(), default=0)
            for pno, pi in profiled.items():
                if pno in pages:
                    pages[pno].page_type = pi.page_type
                    pages[pno].is_vlm_candidate = pi.is_vlm_candidate
                    pages[pno].raw_char_count = pi.raw_char_count
                    if (reset or not pages[pno].page_title) and pi.page_title:
                        pages[pno].page_title = pi.page_title
                else:
                    pages[pno] = pi
            if reset and max_valid_page > 0:
                for stale_pno in [k for k in list(pages.keys()) if k > max_valid_page]:
                    pages.pop(stale_pno, None)

        # Render candidate pages that lack cached images (reusing preview.pdf for PPTX!)
        t_ren = time.perf_counter()
        max_render = max(budget_limit * 6, 60)
        to_render = [
            p.page_no
            for _, p in sorted(pages.items())
            if p.is_vlm_candidate and not (p.thumb_rel_path and p.image_rel_path)
        ][:max_render]
        rendered_count = 0
        if to_render:
            renderer = PageRenderer(settings.parser.libreoffice_bin)
            out_dir = settings.storage_root / "docs" / doc_id / "pages"
            cached_pdf = settings.storage_root / "docs" / doc_id / "preview.pdf"
            rendered_map = await asyncio.to_thread(
                renderer.render_document_pages,
                file_path,
                to_render,
                out_dir,
                160,
                cached_pdf if cached_pdf.is_file() else None,
            )
            rendered_count = len(rendered_map)
            for pno, (hd_path, thumb_path) in rendered_map.items():
                pages[pno].image_rel_path = str(hd_path.relative_to(settings.storage_root)).replace("\\", "/")
                pages[pno].thumb_rel_path = str(thumb_path.relative_to(settings.storage_root)).replace("\\", "/")
        render_ms = int((time.perf_counter() - t_ren) * 1000)

        # Two-stage cloud VLM triage + HD extraction
        t_vlm = time.perf_counter()
        already_parsed = {pno for pno, p in pages.items() if p.vlm_parsed}
        newly_parsed = await run_two_stage_vlm(
            gateway=gw,
            pages=pages,
            storage_root=settings.storage_root,
            budget_limit=budget_limit,
        )
        vlm_ms = int((time.perf_counter() - t_vlm) * 1000)

        # Embed & append newly parsed visual chunks
        new_visual_pages = [
            p for pno, p in sorted(pages.items()) if p.vlm_parsed and p.visual_text and pno not in already_parsed
        ]
        if new_visual_pages:
            is_pptx = ext == ".pptx"
            texts = [f"[{p.page_title or f'图示页 {p.page_no}'}]\n{p.visual_text}" for p in new_visual_pages]
            emb_res = await gw.embed([t[:4500] for t in texts], role="embedding", scene="vlm_backfill_embed")

            def _insert_visual_chunks() -> None:
                with db_connection(settings.psycopg_dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute("SELECT COALESCE(MAX(chunk_index), 0) FROM chunks WHERE doc_id = %s;", (doc_id,))
                        next_idx = cur.fetchone()[0] + 1
                        for p, content, vec in zip(new_visual_pages, texts, emb_res.vectors):
                            locator = f"Slide {p.page_no}" if is_pptx else f"P{p.page_no}"
                            section = p.page_title or f"图示页 {p.page_no}"
                            vec_lit = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                            cur.execute(
                                """
                                INSERT INTO chunks (
                                    doc_id, chunk_index, chunk_type, content, code_tokens,
                                    section_path, locator_type, locator_label, page_numbers,
                                    primary_page_no, group_id, image_rel_path, category, metadata, embedding
                                )
                                VALUES (%s, %s, 'visual', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, '{"vlm_backfill": true}'::jsonb, %s::vector);
                                """,
                                (
                                    doc_id,
                                    next_idx,
                                    content,
                                    extract_code_tokens(content),
                                    section,
                                    "slide" if is_pptx else "page",
                                    locator,
                                    [p.page_no],
                                    p.page_no,
                                    p.group_id,
                                    p.image_rel_path,
                                    category,
                                    vec_lit,
                                ),
                            )
                            next_idx += 1
                    conn.commit()

            await run_db(_insert_visual_chunks)

        # Persist updated document_pages + vlm_pages_used + real vlm_ms/render_ms metrics
        total_vlm_pages = sum(1 for p in pages.values() if p.vlm_parsed)

        def _persist_pages_and_metrics() -> None:
            with db_connection(settings.psycopg_dsn) as conn:
                with conn.cursor() as cur:
                    for p in pages.values():
                        cur.execute(
                            """
                            INSERT INTO document_pages (
                                doc_id, page_no, page_title, group_id, page_type, raw_char_count,
                                is_vlm_candidate, vlm_triage_keep, vlm_triage_reason, vlm_parsed,
                                thumb_rel_path, image_rel_path
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (doc_id, page_no) DO UPDATE SET
                                page_title = CASE WHEN EXCLUDED.page_title <> '' THEN EXCLUDED.page_title ELSE document_pages.page_title END,
                                page_type = EXCLUDED.page_type,
                                is_vlm_candidate = EXCLUDED.is_vlm_candidate,
                                vlm_triage_keep = COALESCE(EXCLUDED.vlm_triage_keep, document_pages.vlm_triage_keep),
                                vlm_triage_reason = COALESCE(EXCLUDED.vlm_triage_reason, document_pages.vlm_triage_reason),
                                vlm_parsed = (document_pages.vlm_parsed OR EXCLUDED.vlm_parsed),
                                thumb_rel_path = COALESCE(EXCLUDED.thumb_rel_path, document_pages.thumb_rel_path),
                                image_rel_path = COALESCE(EXCLUDED.image_rel_path, document_pages.image_rel_path);
                            """,
                            (
                                doc_id,
                                p.page_no,
                                p.page_title,
                                p.group_id,
                                p.page_type,
                                p.raw_char_count,
                                p.is_vlm_candidate,
                                p.vlm_triage_keep,
                                p.vlm_triage_reason,
                                p.vlm_parsed,
                                p.thumb_rel_path,
                                p.image_rel_path,
                            ),
                        )
                    if reset and max_valid_page > 0:
                        cur.execute(
                            "DELETE FROM document_pages WHERE doc_id = %s AND page_no > %s;",
                            (doc_id, max_valid_page),
                        )
                    cur.execute(
                        """
                        UPDATE documents
                        SET vlm_pages_used = %s,
                            vlm_enabled = TRUE,
                            page_count = CASE WHEN %s > 0 THEN %s ELSE page_count END,
                            ingest_metrics_json = COALESCE(ingest_metrics_json, '{}'::jsonb) || %s::jsonb,
                            updated_at = now()
                        WHERE id = %s;
                        """,
                        (
                            total_vlm_pages,
                            max_valid_page if (reset and ext == ".pptx") else 0,
                            max_valid_page if (reset and ext == ".pptx") else 0,
                            json.dumps({"vlm_ms": vlm_ms, "render_ms": render_ms}),
                            doc_id,
                        ),
                    )
                conn.commit()

        await run_db(_persist_pages_and_metrics)

        return {
            "rendered": rendered_count,
            "vlm_parsed": newly_parsed,
            "total_vlm_pages": total_vlm_pages,
            "render_ms": render_ms,
            "vlm_ms": vlm_ms,
        }
    finally:
        if own_gw:
            await gw.close()
