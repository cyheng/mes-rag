"""Unit tests for the enhanced Mermaid compiler: island pruning & node provenance mapping."""

from __future__ import annotations

from app.rag.models import RetrievedChunk
from app.studio.mermaid import FlowEdge, FlowGraphSpec, FlowNode, compile_graph_to_mermaid


def _fake_chunk(chunk_id: int, doc_name: str, locator: str, page: int | None, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="11111111-1111-1111-1111-111111111111",
        doc_name=doc_name,
        category="MES",
        chunk_type="text",
        content=content,
        section_path="3. 生产执行流程",
        locator_label=locator,
        page_numbers=[page] if page else [],
        primary_page_no=page,
        group_id=None,
        image_rel_path=None,
    )


def test_compile_graph_prunes_disconnected_islands_and_maps_node_provenance() -> None:
    chunks = [
        _fake_chunk(101, "固体制剂MES方案.pdf", "P14", 14, "ERP下发生产工单并同步物料BOM至MES系统"),
        _fake_chunk(102, "固体制剂MES方案.pdf", "P28", 28, "称量配料工位扫码校验物料批次与复核防错"),
        _fake_chunk(103, "固体制剂MES方案.pdf", "P45", 45, "制粒压片包衣完成后执行完工报工与成品入库"),
    ]
    spec = FlowGraphSpec(
        title="固体制剂生产执行流程",
        direction="TD",
        nodes=[
            FlowNode(id="a", label="ERP工单下发", shape="stadium", source_chunk_idx=1, note="同步BOM"),
            FlowNode(id="b", label="称量配料校验", shape="diamond", source_chunk_idx=2, note="扫码防错"),
            FlowNode(id="c", label="完工报工入库", shape="stadium", source_chunk_idx=None, note="成品入库"),
            # Disconnected island that should be pruned
            FlowNode(id="x", label="项目启动", shape="rect", source_chunk_idx=1),
            FlowNode(id="y", label="培训上线", shape="rect", source_chunk_idx=1),
        ],
        edges=[
            FlowEdge(from_id="a", to_id="b", label="领料"),
            FlowEdge(from_id="b", to_id="c", label="合格"),
            FlowEdge(from_id="x", to_id="y", label="实施"),
        ],
    )

    code, node_meta = compile_graph_to_mermaid(spec, chunks=chunks, direction_override="LR")
    assert code.startswith("flowchart LR")
    # Only the 3-node main component should remain
    assert len(node_meta) == 3
    assert "项目启动" not in code
    assert "培训上线" not in code

    assert node_meta["N1"]["chunk_id"] == 101
    assert node_meta["N1"]["page_no"] == 14
    assert node_meta["N1"]["locator_label"] == "P14"

    assert node_meta["N2"]["chunk_id"] == 102
    assert node_meta["N2"]["page_no"] == 28

    # Node c omitted source_chunk_idx -> lexical fallback should match chunk 103 ("完工报工" / "成品入库")
    assert node_meta["N3"]["chunk_id"] == 103
    assert node_meta["N3"]["page_no"] == 45
