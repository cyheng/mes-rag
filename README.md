<div align="center">

# MES-RAG

**面向制造业技术文档的私有化知识库与溯源问答工作台**

Vue 3 / FastAPI / ParadeDB (`pgvector` + `pg_search`) / Redis & ARQ / Docling / PyMuPDF / vLLM & Infinity / Feishu SDK

<br />

[功能展示](#功能展示) / [架构设计](#架构设计) / [评测方法与结果](#评测方法与结果) / [快速启动](#快速启动)

</div>

---

## 项目介绍

给制造业技术文档做的知识库问答工具，用来查方案书、设备规格书和现场规范（支持 PDF、PPTX、DOCX、Markdown）。

- 提问后直接给答案和页码，点开就能在原 PDF 上标黄定位
- 支持整目录上传、切换历史版本，选中几份文档可以生成术语表、接口表和自测题
- 接入飞书私聊后，在现场打字或拍报错屏幕都能查资料，手机上看标黄原页、上下翻页
- 可以连云端模型，也能部署在公司内网独立运行

<!-- Web 端完整演示录屏（已脱敏） -->

https://github.com/user-attachments/assets/fb39ab36-dab2-439b-9bfb-6118b184bcb2

<p align="center">
  <img src="doc/assets/capabilities.svg" alt="MES-RAG 核心功能" width="100%" />
</p>

---

## 功能展示

> 演示截图来自真实制造业技术文档，厂家名、客户名和 Logo 已打码。

### 文档问答与原文标黄

- 点答案里的页码或底部来源，右侧直接打开原 PDF 并标黄对应段落，下方核对引用原话与页码
- 资料缺少对应型号或依据时，直接列出缺失项，并把相近资料归入黄色「近似参考」供人工对照

<p align="center">
  <img src="doc/assets/01-qa-citation-highlight.png" alt="文档问答与原文标黄" width="96%" />
</p>

<p align="center">
  <img src="doc/assets/02-hard-negative-guard.png" alt="资料缺失提示与近似参考对照" width="96%" />
</p>

<br />

### 资料库与笔记工作台

- 支持整文件夹拖入上传、切换历史版本，以及按目录勾选问答范围
- 选好文档后可按模板生成术语表、跨系统接口表和自测题，结果可直接点回原页

<p align="center">
  <img src="doc/assets/04-library.png" alt="多格式资料库与版本管理" width="96%" />
  <br />
  <sub>目录树、版本管理与范围勾选</sub>
</p>

<p align="center">
  <img src="doc/assets/05-studio-interface-table.png" alt="跨系统接口对照表" width="96%" />
  <br />
  <sub>按选中文档提取的跨系统接口表</sub>
</p>

<br />

### 飞书私聊机器人

- 内网直接接入飞书私聊，支持发文字、拍设备报错屏或铭牌，也能图文一起发
- 拍图提问先识别图里的型号和报错信息再查资料，画面反光或拍糊时会提示核对或重拍
- 回答用 `①` 到 `⑤` 标出处，卡片下方附 Top-1 标黄原页图和其余来源入口
- 点「翻看前后页」会弹出独立翻页卡，支持上一页、下一页和回到标黄页；点赞、点踩和聊天记录同步到 Web 端

<table>
  <tr>
    <td width="33%" valign="top">
      <img src="doc/assets/07-feishu-vlm-alarm.png" alt="飞书拍报错图识图与型号核对" width="100%" />
      <p align="center"><sub>发报错弹窗图识图提取与型号核对</sub></p>
    </td>
    <td width="33%" valign="top">
      <img src="doc/assets/08-feishu-citations-feedback.png" alt="飞书正文角标、竖排来源与反馈栏" width="100%" />
      <p align="center"><sub>正文编号角标、竖排来源按钮与反馈</sub></p>
    </td>
    <td width="33%" valign="top">
      <img src="doc/assets/09-feishu-page-browser.png" alt="飞书独立原页翻页卡片" width="100%" />
      <p align="center"><sub>标黄原页与独立翻页浏览卡</sub></p>
    </td>
  </tr>
</table>

<!-- 手机端完整演示录屏（已脱敏） -->

https://github.com/user-attachments/assets/e619eb1d-cbc3-40d1-8b49-3c16ac78ce1a

<br />

### 耗时与错例监控

- 统计文档解析耗时、问答延迟和模型费用，失败任务可直接点重试，问答页点踩的错例也会汇总在这里

<p align="center">
  <img src="doc/assets/06-overview-monitor.png" alt="耗时与错例监控" width="96%" />
</p>

---

## 架构设计

### 系统整体架构

ParadeDB 在单个 PostgreSQL 实例里同时存业务表、中文全文索引和向量索引；重 CPU 的文档解析与视觉模型识图拆到两个独立队列里异步运行，在线问答保持低延迟。

<p align="center">
  <img src="doc/assets/architecture.svg" alt="MES-RAG 系统整体架构" width="100%" />
</p>

### 核心检索与核对流程

提问先过安全与范围检查，再依次做改写、检索、重排、缺口检查和原话核对，按命中结果直接输出带页码的依据或缺失提醒。

<p align="center">
  <img src="doc/assets/rag-pipeline.svg" alt="MES-RAG 核心检索与核对流程" width="100%" />
</p>

---

## 评测方法与结果

检索和解析效果在 87 份真实制造业文档上实测（共 1.20 GB，57 份 PPTX、12 份 DOCX、18 份 PDF，切分为 4,382 条片段，覆盖 MES、WMS、QMS、SCADA、APS、PLM、EAM、ERP 等 10 个目录）。

评测集共 28 题，覆盖日常常见查询与边界场景：
- 查具体设备型号、故障码和接口参数（6 题）
- 查跨页长表里的字段和数值（7 题）
- 查流程图节点和工艺规则（4 题）
- 跨多份方案做对比（4 题）
- 资料缺口拒答题（7 题）：2 题域外提问，5 题替换为相近型号、缺少报价或跨行业协议，测试系统是否如实提示缺口

评测分两步跑：
1. 先跑 `backend/scripts/eval/calibrate_rerank.py`，对比 21 道可答题和 7 道拒答题的 Rerank Top-1 分数，标定各模型的拒答线（Cohere 设为 `0.35`，`bge-reranker-v2-m3` 设为 `0.065`）；高分近似题交给后面的型号与原话核对环节处理。
2. 再跑 `backend/scripts/eval/eval_ablation.py`，在全库搜索下依次对比纯向量、纯全文、混合检索、混合加 Rerank 四组效果。检索层按标注的片段 ID 和页码算 `Recall@5` 与 `MRR`；生成层检查要点覆盖率、忠实度、拒答准确率和 P95 耗时。

<p align="center">
  <img src="doc/assets/benchmark-charts.png" alt="关键实测对比" width="100%" />
</p>

- **检索提升**：混合检索加 Rerank 将 `Recall@5` 从纯向量的 `57.1%` 提到 `90.5%`，`MRR` 从 `0.488` 提到 `0.807`
- **回答质量**：完整链路要点覆盖率 `85.5%`，忠实度 `100%`，7 道拒答题全部拦住
- **单卡性能**：单张 RTX 4090 48 GB 上同时跑 `vLLM`（`Qwen4-35B-A3B-FP8`）和 `Infinity`（`bge-m3` 与 `bge-reranker-v2-m3`），5 并发 4K 输入平均首字延迟 `712 ms`、单路 `72.7 tok/s`，全库 4,382 条切片在 ParadeDB 中占 `84 MB`

---

## 快速启动

### Docker Compose

```bash
cp .env.example .env
# 在 .env 中填写云端 API Key；若连接内网私有化服务可留空

docker compose --profile app up -d --build
# 如需同时启用飞书机器人，先在 .env 中设置 FEISHU_ENABLED=true 及 App 凭证，再执行：
# docker compose --profile app --profile feishu up -d --build
# 启动后访问 http://127.0.0.1:8000
```

### 本地开发

```bash
# 1. 启动 ParadeDB 和 Redis
docker compose up -d

# 2. 初始化后端依赖并建表
cd backend
uv sync
uv run python scripts/setup/init_db.py
# 可选：导入 2 份内置脱敏示例文档快速体验
uv run python scripts/setup/seed_public_demo.py

# 3. 构建前端并启动后端（自动托管 frontend/dist）
cd ../frontend && npm install && npm run build
cd ../backend && uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 4. 可选：另开终端启动飞书私聊机器人（需先在 .env 中设置 FEISHU_ENABLED=true 及 App 凭证）
cd backend && uv run python -u -m app.workers.feishu_worker
```

### 测试与评测

```bash
cd backend
uv run pytest -v                              # 运行单元测试
uv run python scripts/eval/calibrate_rerank.py     # 标定当前重排模型的拒答阈值
uv run python scripts/eval/eval_ablation.py        # 运行四组检索消融与生成评测
```
