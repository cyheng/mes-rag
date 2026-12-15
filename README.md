<div align="center">

# MES-RAG

**面向制造业技术文档的私有化知识库与溯源问答工作台**

Vue 3 / FastAPI / ParadeDB (`pgvector` + `pg_search`) / Redis & ARQ / Docling / PyMuPDF / vLLM & Infinity

<br />

[功能展示](#功能展示) / [架构设计](#架构设计) / [功能概览](#功能概览) / [评测方法与结果](#评测方法与结果) / [快速启动](#快速启动)

</div>

---

## 项目介绍

MES-RAG 是一个面向制造业技术方案、设备规格书和现场规范（PDF、PPTX、DOCX、Markdown）的知识库问答工作台，重点解决工业编码搜不准、跨页长表和流程图解析丢信息、遇到近似资料容易张冠李戴的问题。所有检索基于单个 ParadeDB 实例完成，支持云端 API，也能一键切到单卡内网私有部署。

<!-- 演示视频：在 GitHub 网页编辑本 README 时，将本地已录制的 doc/assets/MES-RAG-demo.mp4 拖入此处，GitHub 会自动生成内联可播放链接替换下面这行 -->
> 演示视频文件已保存在 [doc/assets/MES-RAG-demo.mp4](doc/assets/MES-RAG-demo.mp4)（35 秒无厂家名连续录屏，包含提问流式作答、点击页码高亮 PDF 原页以及近似故障码拒答核对），在 GitHub 网页编辑器中拖入即可内联播放。

<p align="center">
  <img src="doc/assets/capabilities.svg" alt="MES-RAG 核心能力概览" width="100%" />
</p>

---

## 功能展示

> 截图来自本地 86 份制造业文档库，厂家名、客户名和 Logo 已打码。

### 溯源问答与原文高亮

点回答里的页码或底部来源，右侧会直接打开原 PDF 并标黄对应位置；下方核验区会检查模型引用的原话是不是真的出自该页。

<p align="center">
  <img src="doc/assets/01-qa-citation-highlight.png" alt="溯源问答与原文高亮" width="96%" />
</p>

<br />

### 近似型号拒答

库里只有相近型号、没有问到的那个型号时，不会把旧型号参数硬套过来。回答里先说明缺了什么，底部来源改成黄色「近似参考」，并把型号差异标红。

<p align="center">
  <img src="doc/assets/02-hard-negative-guard.png" alt="近似型号拒答" width="96%" />
</p>

<br />

### 版本差异提醒

文档库里只有旧版方案、提问却问新版改动时，直接提示缺少目标版本并标出差异，避免把旧版内容当成新版回答。

<p align="center">
  <img src="doc/assets/03-version-mismatch-guard.png" alt="版本差异提醒" width="96%" />
</p>

<br />

### 资料库与笔记工作台

支持整文件夹拖进去上传、切换历史版本和按目录勾选问答范围；选好文档后可以直接生成术语表、跨系统接口表或自测题。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="doc/assets/04-library.png" alt="多格式资料库" width="100%" />
      <p align="center"><sub>目录树、版本管理与范围勾选</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="doc/assets/05-studio-interface-table.png" alt="跨系统接口对照表" width="100%" />
      <p align="center"><sub>按模板提取的跨系统接口表</sub></p>
    </td>
  </tr>
</table>

<br />

### 耗时与错例监控

记录解析和检索耗时、模型费用，失败任务可以直接点重试，问答页点踩的错例也会汇总在这里。

<p align="center">
  <img src="doc/assets/06-overview-monitor.png" alt="耗时与错例监控" width="96%" />
</p>

---

## 架构设计

### 系统整体架构

ParadeDB 在单个 PostgreSQL 实例里同时存业务表、中文全文索引和向量索引；重 CPU 的文档解析与视觉模型识图拆到两个独立队列里异步跑，不阻塞在线问答。

<p align="center">
  <img src="doc/assets/architecture.svg" alt="MES-RAG 系统整体架构" width="100%" />
</p>

### 核心检索与核对流程

提问先过安全与范围检查，再依次做改写、检索、重排、缺口检查和原话核对。查不到就尽早拒答，查得到就带页码和原句输出。

<p align="center">
  <img src="doc/assets/rag-pipeline.svg" alt="MES-RAG 核心检索与核对流程" width="100%" />
</p>

---

## 功能概览

### 文档解析与管理
- 支持 PDF、PPTX、DOCX 和 Markdown 整目录上传，自动转 PDF 供在线预览和页码高亮
- 长 PDF 按每 20 页分段在 CPU 上解析并释放内存，避免百页表格把显存和内存撑爆
- 自动合并跨页表格、补全表头、去掉目录点线；扫描页和流程图先筛掉封面和装饰页，再交给视觉模型读图
- 同名文档重新上传后在后台建好索引再切换，不影响正在查资料的人，历史版本可随时回退

### 检索与防编造
- 在单个 ParadeDB 里同时做中文全文检索、型号编码匹配和向量检索
- 全库搜索时先按文件名加权定位相关文档，再合并结果，跨文档对比题会自动拆成多条子查询并行查
- 重排分数低于阈值直接回复查不到，不调生成模型
- 回答前先核对文档版本、期数、商务类型和设备型号有没有对上；回答后用代码逐条核对引用的原话和页码
- 找不到直接依据时说明具体缺了什么，把相近文档放进黄色「近似参考」，不硬凑答案

### 笔记工作台与监控
- 可按选中的文档生成术语表、跨系统接口表、流程图和章节自测题，结果可点回原页核对
- 监控页展示解析耗时、问答延迟、Token 费用和失败重试，并收集点踩错例
- 对话、审核、读图、向量化和重排 5 个模型分别配置，支持 OpenRouter / Ollama Cloud，也能切到内网 vLLM、Infinity 或 Ollama

---

## 评测方法与结果

检索和解析效果都在 87 份真实制造业文档上实测（共 1.20 GB，57 份 PPTX、12 份 DOCX、18 份 PDF，切分为 4,382 条片段，覆盖 MES、WMS、QMS、SCADA、APS、PLM、EAM、ERP 等 10 个目录）。

评测集共 28 题，按日常容易出错的场景设计：
- 查具体设备型号、故障码和接口参数（6 题）
- 查跨页长表里的字段和数值（7 题）
- 查流程图节点和工艺规则（4 题）
- 跨多份方案做对比（4 题）
- 库里没有答案的拒答题（7 题）：2 题完全无关，5 题故意换成相近型号、缺商务报价、错行业、错协议或错误前提，用来测模型会不会硬编

评测分两步跑：
1. 先跑 `backend/scripts/calibrate_rerank.py`，对比 21 道可答题和 7 道拒答题的 Rerank Top-1 分数，定出各模型的拒答线（Cohere 设为 `0.35`，`bge-reranker-v2-m3` 设为 `0.065`）。少数高分近似题不靠拉高阈值硬拦，留给后面的型号与原话核对处理。
2. 再跑 `backend/scripts/eval_ablation.py`，在 87 份文档全库搜索下依次对比纯向量、纯全文、混合检索、混合加 Rerank 四组效果。检索层按标注的片段 ID 和页码算 `Recall@5` 与 `MRR`；生成层检查要点覆盖率、有没有编造原文里不存在的型号或数字、拒答准确率和 P95 耗时。

<p align="center">
  <img src="doc/assets/benchmark-charts.png" alt="关键实测对比" width="100%" />
</p>

87 份文档盲搜下，混合检索加 Rerank 把 `Recall@5` 从纯向量的 `57.1%` 提到 `90.5%`，`MRR` 从 `0.488` 提到 `0.807`；完整链路要点覆盖率 `85.5%`，忠实度 `100%`，7 道拒答题全部拦住。单张 RTX 4090 48 GB 上同时跑 `vLLM`（`Qwen4-35B-A3B-FP8`）和 `Infinity`（`bge-m3` 与 `bge-reranker-v2-m3`），5 并发 4K 输入平均首字延迟 `712 ms`、单路 `72.7 tok/s`，全库 4,382 条切片在 ParadeDB 中占 `84 MB`。

---

## 快速启动

### Docker Compose

```bash
cp .env.example .env
# 在 .env 中填写云端 API Key；若连接内网私有化服务可留空

docker compose --profile app up -d --build
# 启动后访问 http://127.0.0.1:8000
```

### 本地开发

```bash
# 1. 启动 ParadeDB 和 Redis
docker compose up -d

# 2. 初始化后端依赖并建表
cd backend
uv sync
uv run python scripts/init_db.py
# 可选：导入 2 份内置脱敏示例文档快速体验
uv run python scripts/seed_public_demo.py

# 3. 构建前端并启动后端（自动托管 frontend/dist）
cd ../frontend && npm install && npm run build
cd ../backend && uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 测试与评测

```bash
cd backend
uv run pytest -v                              # 运行单元测试
uv run python scripts/calibrate_rerank.py     # 标定当前重排模型的拒答阈值
uv run python scripts/eval_ablation.py        # 运行四组检索消融与生成评测
```
