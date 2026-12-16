"""One-click public demo seeder (NFR-03): seeds 2 sanitized sample MES specs so external GitHub users can run E2E."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import get_settings
from app.llm_gateway.model_gateway import ModelGateway
from app.ingestion.pipeline import IngestionPipeline
from app.studio.summarizer import generate_document_preview

DEMO_DOCS = [
    (
        "demo_mes_erp_integration.md",
        "MES",
        """# 离散制造 MES 与 ERP 系统集成规范（公开脱敏示例）

## 1. 集成架构与协议
本方案采用中间表 + 定时同步中间件的间接集成模式，避免直接耦合 ERP 核心数据库。
- 基础主数据（部门、员工、工艺路线、工序、物料 BOM）每 5 分钟增量同步一次。
- 动态业务单据（生产工单、领料单、生产报工单、产品入库单）实时或每分钟轮询同步。

## 2. 核心接口对照表
| 接口编号 | 接口名称 | 方向 | 关键字段 | 异常重试策略 |
| --- | --- | --- | --- | --- |
| IF_ERP_001 | 生产工单下发 | ERP -> MES | MO_CODE, ITEM_CODE, PLAN_QTY, ROUTE_CODE | 失败重试 3 次，超限进异常看板 |
| IF_MES_002 | 工序完工报工 | MES -> ERP | MO_CODE, OP_SEQ, GOOD_QTY, SCRAP_QTY, WORK_HOURS | 幂等单号防重复过账 |
| IF_MES_003 | 成品入库回传 | MES -> ERP | INV_NO, MO_CODE, LOT_NO, QTY, STATUS=UNAPPROVED | 生成未审核入库单待 QA 放行 |

## 3. 常见接口异常码
- `ERR_INT_101`：工单引用的工艺路线 `ROUTE_CODE` 在 MES 中不存在，需先触发主数据全量同步。
- `ERR_INT_204`：报工累计数量超过工单计划量容差（默认 +5%），系统拦截并通知车间调度复核。
""",
    ),
    (
        "demo_scada_oee_spec.md",
        "SCADA",
        """# 车间 SCADA 数据采集与设备 OEE 监控规范（公开脱敏示例）

## 1. 设备联网与协议
现场 PLC（如西门子 S7-1500 / S7-300 系列）通过工业以太网环网接入车间网管交换机，SCADA 经由 OPC UA 或 Ethernet/IP 协议采集设备运行状态、报警码与工艺参数。
- 历史工艺数据与报警记录要求本地与备份目录双存，保留期限不少于 3 年。
- 报警优先级分为 1～16 级，1 级最高。

## 2. OEE 与设备停机升级规则
设备综合效率计算公式：`OEE = 时间开动率 × 性能开动率 × 产品合格率`。
设备异常停机后，系统按停机时长自动逐层推送升级预警：
1. 停机满 0.5 小时：推送至产线设备责任担当；
2. 停机满 1 小时：升级至主担当；
3. 停机满 2 小时：升级至车间主任；
4. 停机满 4 小时：升级至制造部经理。
""",
    ),
]


async def main() -> None:
    settings = get_settings()
    gw = ModelGateway(settings)
    pipeline = IngestionPipeline(settings=settings, gateway=gw, use_batch_db_insert=True)
    try:
        with tempfile.TemporaryDirectory(prefix="mesrag_demo_") as td:
            for fname, cat, body in DEMO_DOCS:
                fp = Path(td) / fname
                fp.write_text(body, encoding="utf-8")
                res = await pipeline.ingest_file(fp, category=cat, vlm_enabled=False, force=True)
                print(f"[DEMO] {fname} -> status={res.status} chunks={res.chunk_count}")
                if res.status == "ready" and res.doc_id:
                    await generate_document_preview(res.doc_id, settings=settings, gateway=gw)
    finally:
        await gw.close()


if __name__ == "__main__":
    asyncio.run(main())
