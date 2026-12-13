# MES-RAG

一个面向制造业技术文档（MES、SCADA、ERP、WMS、PLM、QMS、SECS-GEM 等）的私有化知识库和问答项目，用来处理一两百页的 PDF/PPTX/DOCX 方案书、跨页硬件表、矢量流程图和扫描页。

技术栈：Vue 3 + TypeScript、FastAPI、ParadeDB（PostgreSQL 16 + `pgvector` + `pg_search`）、Redis + ARQ、Docling、PyMuPDF、LibreOffice。

## 架构

```mermaid
flowchart TB
    UI["Vue 3 前端\n资料库 / 流式问答 / 原文高亮 / Studio / 监控"] --> API["FastAPI\nConnectionPool + 单例 ModelGateway + SSE"]

    subgraph Queue["Redis + ARQ 双队列"]
        PQ["parse_queue (max_jobs=1)\nDocling CPU 分段解析 + LibreOffice 渲染"]
        AQ["ai_queue (max_jobs=8)\n两段式 VLM / 摘要"]
    end

    subgraph RAG["检索与问答"]
        RW["多轮改写 / 跨文档子查询拆解"]
        RET["ParadeDB 混合检索\npdb.jieba + code_tokens + pgvector HNSW\n+ IDF 文件名路由 + RRF"]
        RR["Rerank 阈值拦截 + LLM 证据自检"]
    end

    subgraph Infer["模型接口（OpenAI 兼容 + /v1/rerank）"]
        CLOUD["云端 API\nOllama Cloud / OpenRouter"]
        PRIV["内网 GPU\nvLLM / Infinity / Ollama"]
    end

    API --> PQ
    API --> AQ
    API --> RW --> RET --> RR
    RET <--> DB[("ParadeDB (PostgreSQL 16)\n文档版本 / 切片 / 向量 / BM25 / 反馈")]
    PQ --> DB
    AQ --> DB
    API <--> Infer
    PQ <--> Infer
    AQ <--> Infer
```

## 实测数据

测试语料为 1.20 GB、87 份制造业文档（57 份 PPTX、12 份 DOCX、18 份 PDF，共 4,382 条切片），评测集为 28 道题（含跨文档对比题和 7 道库外拒答题）。

| 测试项 | 改之前 | 改之后 | 做法 |
| :--- | :--- | :--- | :--- |
| 3 份样本检索 | 纯向量 Recall@5 81.0%，MRR 0.569 | 混合检索 + Rerank Recall@5 95.2%，MRR 0.786，忠实度和拒答率 100% | `pdb.jieba` + `code_tokens` 精确索引 + RRF + 精排阈值标定 |
| 87 份全库盲搜 | Recall@5 跌到 76.2%，跨文档对比题误拒答或漏厂商 | MRR 回到 0.742，Q019/Q020/Q021 全部命中目标文档 | IDF 文件名路由 + 跨文档子查询拆解与分路精排 |
| 147 页 PDF 解析 | Docling 走 8 GB 显卡报 CUDA OOM，吃满 31.8 GB 内存卡死 | 峰值内存稳在 1.73 GB、显存 0 MB，文本和表格 SHA-256 与 GPU 版完全一致 | 每 20 页 `page_range` 分段 + 4 线程 CPU + 段间 GC + 原子替换 |
| 39 页纯扫描 PDF | 本地 RapidOCR 耗时 339.25 s，流程图丢失、表格小数点错漏 | 两段式 VLM 耗时 62.73 s（快 5.4×），流程图与数值正常还原 | 缩略图筛页 + 高清整页提取 |
| 入库写数据库 | 跨机逐条插入单文件 4.52 s | `psycopg3` 批插降到 1.65 s（快 2.74×），4,382 切片全库占 84 MB | `executemany` 批插 |
| 单卡 48G 全开源私有化 | 仅依赖云端商业 API，未测内网精度与吞吐 | 28 题 RAG MRR 0.807、忠实度和拒答率 100%，VLM 精读 39/43，5 并发 4K 输入 TTFT 712 ms、单路 72.7 tok/s | RTX 4090 48G 同卡部署 vLLM（`Qwen4-35B-A3B-FP8`）+ Infinity（`bge-m3` / `bge-reranker-v2-m3`，标定阈值 0.065） |

## 工程记录与取舍

### 1. 用 ParadeDB 单库做混合检索，单独索引工业编码

工厂内网环境多维护一套 Milvus 和 Elasticsearch 成本偏高，文档删除和版本更新还要处理跨库双写同步。ParadeDB 在一套 PostgreSQL 16 里自带 `pgvector` 和 `pg_search`，业务表、向量索引和 BM25 索引都在同一个事务里更新。87 份文档、4,382 条切片全库占 84 MB，混合检索耗时 187~291 ms。

普通中文分词会把 `S7-300`、`01.61.04.0084548080`、`IF_MES_003`、`φ406-1422mm` 这类代号切碎。切块时用正则把型号、IP、物料码、接口编号抽到单独的 `code_tokens` 列，建 `pdb.whitespace` 索引，和正文 `pdb.jieba` 全文索引一起召回，再跟向量结果做 RRF 融合。

解析后处理在 [postprocess.py](backend/app/ingestion/postprocess.py) 里，主要处理 5 类常见问题：清理 PDF 抽出的多余中文空格、过滤带连续点线的目录页、按章节编号还原被拍平的标题层级、合并跨页拆断的表格并给超过 24 行的大表按行补表头、把 PPT 形状拼出来的碎片页整页渲染交给 VLM。

### 2. 长 PDF OOM 排障与纯 CPU 解析

跑 147 页、含 65 张表的 PDF 时，Docling 默认把模型加载到 8 GB 显卡上，触发 CUDA 内存不足后没有中止，反而在 CPU 侧不停重试申请页面缓存，把 31.8 GB 内存吃光导致机器卡死。旧代码又是在解析前先删旧记录，重跑失败把原来的切片也丢了。完整排查记录在 [doc/postmortem_docling_oom.md](doc/postmortem_docling_oom.md)。

后来把 PDF 改成超过 20 页按 `page_range` 每 20 页一段解析，限制 4 线程、`batch_size=2`、`queue_max_size=4`，每段结束手动 `gc.collect()`，重入库改成新切片全部准备好之后再单事务替换。拿 3 份文档在独立进程里对比了 CPU 和 GPU 解析结果，文本和表格输出的 SHA-256 完全一致，CPU 模式内存稳在 1.73 GB、显存为 0。之后整个系统就定成应用机纯 CPU 解析，GPU 只留给模型推理节点。

### 3. 全库扩容后的召回修复与错例收集

语料从 3 份扩到 87 份后，同一个厂商往往有十几份相似方案，正文里又不常写项目全称，全库盲搜时目标文档容易被挤出 Top-24。

分两步处理：第一步在 [retriever.py](backend/app/rag/retriever.py) 里按全库文件名词频算 IDF，把 `MES`、`方案` 和高频厂商名降权，让具体项目词权重更高，命中后补一轮定向召回；第二步在 [engine.py](backend/app/rag/engine.py) 里针对跨文档对比问法加了子查询拆解，拆成 2~3 条单实体查询并发召回，并且每条子查询各自独立做 Rerank 再按文档轮询合并。

防编造分两层：先用 [calibrate_rerank.py](backend/scripts/calibrate_rerank.py) 标定当前精排模型的分数下限，低于阈值直接拒答不调 LLM；过了阈值再由 Prompt 做证据检查。问答页可以点赞、点踩并选 5 类原因，后台自动把当次的改写查询、子查询和召回切片一起入库，支持导成 [eval_ablation.py](backend/scripts/eval_ablation.py) 同格式的评测集 JSON。

### 4. 并发改动、文档版本与内网切换

后端把原来接口里同步短连接改成了线程安全的 `psycopg_pool.ConnectionPool` 加 `asyncio.to_thread`，不阻塞事件循环，Windows 和 Linux 都能跑。`ModelGateway` 从按请求新建改成 FastAPI `lifespan` 管理的全局单例，各模型角色的 `asyncio.Semaphore` 限流才真正生效；改设置后调用 `reload()` 重建客户端。流式问答传 `stream_options={"include_usage": True}` 拿服务端真实 Token 数，遇到不支持的上游报错时自动降级重试。ARQ 拆出 `parse_queue`（`max_jobs=1` 串行解析）和 `ai_queue`（`max_jobs=8` 跑 VLM、摘要），带 Redis 心跳检查，本地开发没起 Worker 时会自动回退到进程内执行。

文档按归一化后的 `doc_key` 管逻辑版本。传新版时先以非激活状态跑完解析和向量化，失败不影响旧版；成功后在一个事务里把旧版软归档、新版置活。检索默认只查激活版本，界面上可以直接回滚历史版本。

所有模型调用走 OpenAI 兼容协议与 Rerank HTTP 接口（兼容 `/v1/rerank` 及 Infinity 默认 `/rerank`）。从云端 API 切到内网 vLLM、Infinity 或 Ollama 时，改页面设置或 [config/models.yaml](config/models.yaml) 里的 `base_url` 即可，离线选型见 [doc/private_deployment_guide.md](doc/private_deployment_guide.md)，单卡实操与 6 项验收见 [doc/autodl_vllm_runbook.md](doc/autodl_vllm_runbook.md)。

## 主要功能

- 资料库与伴读阅读器：支持拖拽整个文件夹上传并保留目录层级、SHA-256 去重、逻辑版本历史与回滚；PDF/Office 原文分栏阅读，伴读栏集成文档摘要、业务图示页定位、单文档交互式业务流程图（自动推荐流程主题、按文档缓存、点击流程图节点联动左侧原文跳页高亮）与单文档问答。
- 问答与溯源：流式输出回答，点击行内引用角标或来源卡片在右侧直接跳到对应页并高亮原文，可展开查看问题改写、子查询拆解、各阶段耗时和 Token 统计。
- 学习工作台：按模板流式生成术语表、接口表和章节笔记（附带可点击溯源角标），集中管理对话收藏与从阅读器保存的交互式流程图笔记；章节自测题生成与原文定位。
- 监控与反馈：入库分阶段耗时、实时上传与解析进度、失败任务单条与批量重试、模型调用 P95 延迟与费用、问答点踩原因统计及评测集导出。

## 启动方式

### Docker Compose

多阶段镜像（兼容 `linux/amd64` 与 Apple Silicon `linux/arm64`，支持 `--build-arg PIP_INDEX_URL=...` 加速构建）打包 Vue 3 前端、纯 CPU Python 3.12、Linux LibreOffice 以及思源/文泉驿中文字体：

```bash
cp .env.example .env
# 填入云端或内网模型 API Key（内网免鉴权可留空）

docker compose --profile app up -d --build
curl http://127.0.0.1:8000/health
```

纯离线内网使用时，把预先下载的 Docling 缓存目录挂载到 `hf_cache`，并在 `.env` 里加 `HF_HUB_OFFLINE=1`。

### 本地开发

```bash
# 启动 ParadeDB 和 Redis
docker compose up -d

# 安装后端依赖并建表
cd backend
uv sync
uv run python scripts/init_db.py
uv run python scripts/smoke_test_models.py

# 如果本地没有文档，可以先导入内置的示例数据
uv run python scripts/seed_public_demo.py

# 构建前端
cd ../frontend
npm install && npm run build

# 启动后端（自动托管 frontend/dist，打开 http://127.0.0.1:8000）
cd ../backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 需要独立后台队列时另开终端启动两个 Worker
uv run arq app.workers.parse_worker.WorkerSettings
uv run arq app.workers.ai_worker.WorkerSettings
```

## 测试与评测

```bash
cd backend

# 离线单元测试（后处理、检索均衡、子查询拆解、拒答、流式 Token 捕获、路径安全）
uv run pytest -v

# 标定 Rerank 拒答阈值
uv run python scripts/calibrate_rerank.py

# 跑 4 组检索消融实验并输出报告
uv run python scripts/eval_ablation.py

# 目录全量入库压测（带 HTTP 402/429 额度中断保护）
uv run python scripts/bench_full_ingest.py <文档目录> --batch-db
```

## 相关文档

- [需求规格说明书 v1.4](doc/v1_4.md)
- [系统架构与表结构设计](doc/architecture_v1.md)
- [文档解析器选型实测](doc/code_artifact.md)
- [1.20 GB 全量语料压测与优化报告](doc/benchmark_full_corpus.md)
- [多模态视觉模型（VLM）选型实测](doc/benchmark_vlm_models.md)
- [长 PDF OOM 事故复盘与 CPU/GPU 对照实验](doc/postmortem_docling_oom.md)
- [私有化部署与硬件选型指南](doc/private_deployment_guide.md)
- [AutoDL 私有化部署与验收记录（vLLM + Infinity）](doc/autodl_vllm_runbook.md)
