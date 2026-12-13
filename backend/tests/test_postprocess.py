"""Unit tests for the 5 industrial document post-processing rules and chunking logic."""

from __future__ import annotations

from app.ingestion.models import PageInfo, ParsedDocument, ParsedElement
from app.ingestion.postprocess import (
    apply_postprocessing_and_chunk,
    clean_chinese_text,
    extract_code_tokens,
    infer_heading_level,
    is_toc_noise,
    merge_cross_page_tables,
    rows_to_markdown,
)


def test_clean_chinese_text_removes_cjk_spaces_only() -> None:
    raw = "固 体 制 剂 MES 系 统 采 用 Siemens S7-300 PLC 与 OPC UA 通信\n\n  第 二 行 文 字  "
    cleaned = clean_chinese_text(raw)
    assert cleaned == "固体制剂 MES 系统采用 Siemens S7-300 PLC 与 OPC UA 通信\n第二行文字"


def test_is_toc_noise_detects_dotted_leaders_and_keeps_normal_text() -> None:
    toc = (
        "1.1 项目背景 ........................ 5\n"
        "1.2 系统架构 ........................ 12\n"
        "2.1 接口清单 ........................ 28\n"
    )
    assert is_toc_noise(toc) is True
    assert is_toc_noise("") is True
    assert is_toc_noise("纯化水机 PLC 型号为 S7-300，通过工业以太网接入 SCADA。") is False


def test_infer_heading_level_from_numbering() -> None:
    assert infer_heading_level("1 总体架构") == 1
    assert infer_heading_level("4.6 质量追溯与防错") == 2
    assert infer_heading_level("4.6.3.1 称重配料接口") == 4
    assert infer_heading_level("一、项目背景") == 1
    assert infer_heading_level("普通正文段落", default_level=None) is None


def test_extract_code_tokens_preserves_industrial_identifiers() -> None:
    sample = (
        "PLC 型号 S7-300，IP 192.168.0.10，物料编码 01.61.04.0084548080，"
        "接口 IF_MES_003，扫码枪 PBA430-BB30，防护等级 IP54，管径 φ406-1422mm，尺寸 762x12.7mm。"
    )
    tokens = set(extract_code_tokens(sample).split())
    for expected in (
        "s7-300",
        "192.168.0.10",
        "01.61.04.0084548080",
        "if_mes_003",
        "pba430-bb30",
        "ip54",
        "φ406-1422mm",
        "762x12.7mm",
        "plc",
    ):
        assert expected in tokens, f"Missing industrial token: {expected}"


def test_merge_cross_page_tables_combines_consecutive_pages_and_keeps_continuation_row() -> None:
    t1 = ParsedElement(
        kind="table",
        text="",
        page_no=10,
        table_headers=["序号", "房间名称", "防爆要求"],
        table_rows=[["1", "称量室", "防爆"], ["2", "总混室", "防爆"]],
    )
    # Continuation table where Docling treated first data row ("3") as table header
    t2 = ParsedElement(
        kind="table",
        text="",
        page_no=11,
        table_headers=["3", "压片室", "普通"],
        table_rows=[["4", "包衣室", "防爆"]],
    )
    merged = merge_cross_page_tables([t1, t2])
    assert len(merged) == 1
    assert merged[0].metadata["page_numbers"] == [10, 11]
    assert len(merged[0].table_rows or []) == 4
    assert merged[0].table_rows[2] == ["3", "压片室", "普通"]


def test_merge_cross_page_tables_stops_at_heading() -> None:
    t1 = ParsedElement(kind="table", text="", page_no=10, table_headers=["A", "B"], table_rows=[["1", "2"]])
    hd = ParsedElement(kind="heading", text="2.2 新章节", page_no=11, heading_level=2)
    t2 = ParsedElement(kind="table", text="", page_no=11, table_headers=["A", "B"], table_rows=[["3", "4"]])
    merged = merge_cross_page_tables([t1, hd, t2])
    assert len(merged) == 3


def test_apply_postprocessing_chunks_large_table_with_repeated_headers_and_replaces_scan_page() -> None:
    rows = [[str(i), f"设备-{i}", f"S7-{100 + i}"] for i in range(1, 31)]
    parsed = ParsedDocument(
        file_name="demo.pdf",
        file_ext=".pdf",
        page_count=2,
        elements=[
            ParsedElement(kind="heading", text="1.1 硬件清单", page_no=1, heading_level=2),
            ParsedElement(kind="table", text="", page_no=1, table_headers=["序号", "名称", "型号"], table_rows=rows),
            ParsedElement(kind="text", text="零散乱码片段", page_no=2),
        ],
        pages={
            1: PageInfo(page_no=1, page_title="硬件清单"),
            2: PageInfo(
                page_no=2,
                page_title="系统拓扑图",
                page_type="scan_image",
                vlm_parsed=True,
                visual_text="MES 与 ERP 通过中间表同步工单，PLC 通过 OPC UA 上报状态。",
            ),
        },
    )
    chunks = apply_postprocessing_and_chunk(parsed, max_table_rows_per_chunk=20)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    visual_chunks = [c for c in chunks if c.chunk_type == "visual"]
    text_chunks = [c for c in chunks if c.chunk_type == "text"]

    # 30 rows split into 20 + 10, both keeping markdown headers
    assert len(table_chunks) == 2
    assert "| 序号 | 名称 | 型号 |" in table_chunks[0].content
    assert "| 序号 | 名称 | 型号 |" in table_chunks[1].content
    assert table_chunks[0].locator_label == "P1"

    # Page 2 scan text replaced by VLM visual chunk
    assert len(visual_chunks) == 1
    assert "OPC UA" in visual_chunks[0].content
    assert all("零散乱码片段" not in c.content for c in text_chunks)


def test_rows_to_markdown_escapes_pipes_and_newlines() -> None:
    md = rows_to_markdown(["字段|名", "说明"], [["A|B", "第一行\n第二行"]])
    assert r"字段\|名" in md
    assert r"A\|B" in md
    assert "第一行 第二行" in md
