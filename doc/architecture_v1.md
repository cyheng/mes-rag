# 系统架构与数据库设计（v1.0）

> 对应需求文档 [v1_4.md](v1_4.md) 和解析器实测记录 [code_artifact.md](code_artifact.md)，作为阶段 1A、1B、2 的设计与建库依据。

## 1. 系统架构与部署模式

### 1.1 逻辑架构

```mermaid
flowchart TB
    subgraph Client["前端"]
        UI1["阶段1：轻量调试前端"]
        UI2["阶段2：Vue 3 三栏前端"]
    end

    subgraph API["应用服务（FastAPI）"]
        RouterDoc["文档与空间 API"]
        RouterRAG["混合检索与问答 API（SSE）"]
        RouterStudio["学习产物 API（笔记/流程图/自测）"]
        RouterTask["任务进度推送（SSE）"]
        EvalCLI["评测与消融脚本"]
    end

    subgraph Queue["异步队列（Redis + ARQ）"]
        Redis[("Redis\n队列 + SSE Pub/Sub")]
        ParseWorker["解析 Worker（parse_queue）\n单进程 max_jobs=1\n常驻 DocumentConverter 单例"]
        AIWorker["I/O Worker（ai_queue）\nasyncio.Semaphore 限流\nVLM / Embedding / 摘要"]
    end

    subgraph Adapters["抽象接口层"]
        ParserIf["DocumentParser 接口\n• LocalDoclingParser\n• CloudApiParser（预留）"]
        ModelGw["ModelGateway\n• OpenAI 兼容协议（LLM/VLM/Embed）\n• HTTP /v1/rerank\n• 限流 + 重试 + 用量记录"]
    end

    subgraph Models["模型后端（改配置切换）"]
        CloudAPI["云端 API\n（Ollama Cloud / OpenRouter 等）"]
        PrivateAPI["内网 GPU\n（vLLM / SGLang / Xinference / Ollama）"]
    end

    subgraph Storage["数据库与本地文件"]
        ParadeDB[("ParadeDB (PostgreSQL 16)\n• 业务表\n• pgvector (HNSW 向量)\n• pg_search (BM25 全文)")]
        FileStore[("本地文件 storage/\n• 页面 PNG & 缩略图\n• 原文与预览 PDF 缓存")]
    end

    UI1 & UI2 -->|REST + SSE| API
    RouterDoc & RouterStudio --> Redis
    Redis --> ParseWorker & AIWorker
    Redis -->|进度事件| RouterTask

    ParseWorker --> ParserIf
    ParserIf --> FileStore
    ParseWorker --> ParadeDB

    AIWorker & RouterRAG & RouterStudio & EvalCLI --> ModelGw
    ModelGw -.->|base_url| CloudAPI
    ModelGw -.->|base_url| PrivateAPI

    RouterDoc & RouterRAG & RouterStudio & AIWorker & EvalCLI --> ParadeDB
    AIWorker & RouterStudio --> FileStore
```

### 1.2 云端模式与私有化模式对照

| 模块 | 云端模式（开发 / 低成本演示） | 私有化模式（内网交付） | 切换方式 |
| :--- | :--- | :--- | :--- |
| LLM / VLM / Embedding | 公网 OpenAI 兼容 API | 内网 GPU 节点上的 vLLM / Xinference / Ollama | 改 `config/models.yaml` 中的 `base_url` 和 `api_key` |
| Rerank 与拒答阈值 | 公网 `/v1/rerank` + 标定阈值 | 内网 Infinity / TEI（`/rerank` 或 `/v1/rerank`）+ `calibrate_rerank.py` 重新标定阈值（`bge-reranker-v2-m3` 实测 `0.065`） | 改配置项 |
| 文档解析（`DocumentParser`） | 本地 `LocalDoclingParser`（CPU 分段）或预留云端解析接口 | 内网 CPU 节点运行 `LocalDoclingParser`（`Docling + PyMuPDF + LibreOffice`），离线运行 | 改 `parser.provider` |
| 数据库与缓存 | Docker Compose（ParadeDB + Redis） | 内网 Docker Compose（ParadeDB + Redis） | 镜像与配置一致 |

## 2. 主要技术链路

### 2.1 文档解析与入库（模块 A）

```mermaid
flowchart LR
    A["目录扫描 / 上传\nSHA-256 去重"] --> B{"格式路由"}
    B -->|DOCX| C1["Docling iterate_items()\n保留章节树 §section_path"]
    B -->|PPTX| C2["Docling + python-pptx 补备注\n识别同标题组与形状碎片页"]
    B -->|PDF| C3["按页字符数分流\n>=30字: Docling(do_ocr=False)\n<30字含图: 纯图页"]

    C1 & C2 & C3 --> D["5 条后处理\n• 中文空格清理 & 目录点线过滤\n• 编号正则重建标题层级\n• 跨页表合并与补表头\n• 模板页眉与 Logo 去重"]

    D --> E{"是否有视觉候选页?\n(纯图/高密矢量/大图/形状碎片)"}
    E -->|是| F["整页渲染 PNG\nPDF: PyMuPDF\nPPTX: LibreOffice 单进程整本转临时PDF + PyMuPDF"]
    F --> G["两段式 VLM（ai_queue 并发）\n1. 缩略图二分类（过滤实物照/装饰图）\n2. 高清图结构化提取（忽略页眉Logo）"]
    G --> H["图文切片规则\n• 纯图/形状碎片页 -> 替代模式\n• 图文混排页 -> text + visual 并存"]
    E -->|否| H

    H --> I["批量 Embedding + 抽 code_tokens\n单事务写入 ParadeDB"]
    I --> J["触发 FR-B3 分层摘要\nTOC + 前3页 + 各章首段(3~5k字)"]
```

实现细节约束：

1. `parse_queue` 固定 `max_jobs=1` 单进程运行，Worker 启动时初始化一次 `DocumentConverter` 单例；每份文档解析完后执行 `gc.collect()` 并清理临时渲染文件。
2. 转换 `.pptx` 时每个文件只调用一次 `soffice --headless -env:UserInstallation=file:///tmp/lo_profile_{pid} --convert-to pdf`，缓存临时 PDF 给 PyMuPDF 批量截 PNG。Linux 镜像预装 `fonts-noto-cjk` 与文泉驿字体。
3. 单文件解析报错（如 CRC-32 损坏或加密）捕获后只标记该文件 `documents.status = 'failed'` 并记录 `error_message`；页面级 VLM 状态记在 `document_pages` 里，限流中断后重试会跳过已完成页。
4. 本地资产按 `storage/docs/{doc_id}/` 组织。删除文档时先在一个 PostgreSQL 事务内 `DELETE FROM documents WHERE id = $1`（靠外键 `ON DELETE CASCADE` 清理页面、切片和索引），提交成功后再异步删除本地目录，并保留孤儿目录清理机制。

### 2.2 混合检索、两级拒答与溯源（模块 C）

1. 多轮改写（FR-C2）：会话有历史轮次时，调用轻量 LLM 把带指代词的追问改写成完整独立问题 `rewritten_query`；首轮直接跳过。
2. 双路召回（在单库 ParadeDB 内执行）：
   - 按勾选范围（全库、空间、分类或指定 `doc_ids`）拼 `doc_id` 过滤条件。
   - BM25（`pg_search`）同时查两列：`content` 用中文分词器（`jieba`），匹配中文业务词；`code_tokens` 用空格分词器（`whitespace`），存入库时正则抽出的设备型号、IP、物料码、接口号（如 `S7-300`、`01.61.04.0084548080`、`PBA430-BB30`、`BOM000089`），避免工业代号被拆碎。
   - 向量检索（`pgvector`）走 HNSW 余弦距离取 Top-20。
   - 两路结果按 RRF（$k=60$）融合去重，取候选送精排。
3. 精排（`/v1/rerank`）：返回重排后的 Top-K（默认 Top-6）及 `rerank_score`。
4. 两级拒答（FR-C4）：
   - 第一关：`top1_score < config.rerank.reject_threshold` 直接返回标准拒答文案，不调 LLM。
   - 第二关：进入生成时由 System Prompt 约束仅按给定上下文作答并标 `[文档名 定位]`；上下文缺少直接依据（如不存在的故障码或报价）时明确回复未找到依据。
5. 同组截图关联（FR-A5 + FR-C3）：命中切片自带 `image_rel_path` 时直接返回；未直接带图但同 `group_id`（同标题连续页）里有截图页时，附带 `related_images` 一起返回。

### 2.3 Studio 学习产物（模块 D）

- 长文档防超窗：
  - 入库摘要（FR-B3）：从 `chunks` 按 `section_path` 重建目录树，拼前 3 页正文和各一级章节前 200 字，截断在约 4,500 字内送 LLM 输出 JSON（`summary`、`tags`、`suggested_questions`）。
  - 模板笔记（FR-D1）：按模板主题在勾选范围内做混合检索（取 Top-14 切片并按预算截断），控制在 1.6 万字以内流式生成并保存引用元数据。
- Mermaid 三层防错（FR-D2）：
  1. 先由轻量 LLM 判定素材是否适合画流程图（返回 `{"drawable": bool, "reason": str}`），纯概念或参数表直接提示不适合画图。
  2. 生成时让 LLM 输出符合 Pydantic Schema 的节点与边 JSON，再由 Python 编译器生成统一节点 ID（`N1, N2...`）并转义特殊字符，拼出合法的 `flowchart TD`。
  3. 校验失败最多带错误信息重试 2 次，超过上限降级为 Markdown 步骤列表。

## 3. 数据库表结构（ParadeDB DDL）

使用 PostgreSQL 16 + ParadeDB 官方镜像（`paradedb/paradedb:latest`），自带 `pgvector` 和 `pg_search`。向量维度示例为 `vector(1024)`（匹配 `BAAI/bge-m3`）。

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

-- 1. 资料空间（Notebook）
CREATE TABLE notebooks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            VARCHAR(128) NOT NULL,
    description     TEXT DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. 文档主表
CREATE TABLE documents (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sha256              CHAR(64) NOT NULL UNIQUE,
    file_name           VARCHAR(255) NOT NULL,
    rel_path            TEXT NOT NULL,
    category            VARCHAR(128) NOT NULL DEFAULT '未分类',
    file_ext            VARCHAR(16) NOT NULL,
    file_size_bytes     BIGINT NOT NULL DEFAULT 0,
    page_count          INT NOT NULL DEFAULT 0,
    status              VARCHAR(32) NOT NULL DEFAULT 'queued',
    error_message       TEXT,
    vlm_enabled         BOOLEAN NOT NULL DEFAULT TRUE,
    vlm_budget_limit    INT NOT NULL DEFAULT 40,
    vlm_pages_used      INT NOT NULL DEFAULT 0,
    parser_provider     VARCHAR(64) NOT NULL DEFAULT 'local_docling',
    preview_json        JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_documents_category ON documents (category);
CREATE INDEX idx_documents_status ON documents (status);

CREATE TABLE notebook_documents (
    notebook_id     UUID NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
    doc_id          UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    added_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (notebook_id, doc_id)
);

-- 3. 文档页面与原图资产表
CREATE TABLE document_pages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id              UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no             INT NOT NULL,
    page_title          VARCHAR(255) DEFAULT '',
    group_id            VARCHAR(128),
    page_type           VARCHAR(32) NOT NULL DEFAULT 'text',
    raw_char_count      INT NOT NULL DEFAULT 0,
    is_vlm_candidate    BOOLEAN NOT NULL DEFAULT FALSE,
    vlm_triage_keep     BOOLEAN,
    vlm_triage_reason   VARCHAR(128),
    vlm_parsed          BOOLEAN NOT NULL DEFAULT FALSE,
    thumb_rel_path      TEXT,
    image_rel_path      TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, page_no)
);

CREATE INDEX idx_doc_pages_doc_group ON document_pages (doc_id, group_id);

-- 4. 检索切片表（pgvector + pg_search）
CREATE TABLE chunks (
    id                  BIGSERIAL PRIMARY KEY,
    doc_id              UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index         INT NOT NULL,
    chunk_type          VARCHAR(16) NOT NULL DEFAULT 'text',
    content             TEXT NOT NULL,
    code_tokens         TEXT NOT NULL DEFAULT '',
    section_path        TEXT NOT NULL DEFAULT '',
    locator_type        VARCHAR(16) NOT NULL DEFAULT 'page',
    locator_label       VARCHAR(128) NOT NULL DEFAULT '',
    page_numbers        INT[] NOT NULL DEFAULT '{}',
    primary_page_no     INT,
    group_id            VARCHAR(128),
    image_rel_path      TEXT,
    category            VARCHAR(128) NOT NULL DEFAULT '未分类',
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding           VECTOR(1024),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_chunks_doc_id ON chunks (doc_id);
CREATE INDEX idx_chunks_category ON chunks (category);
CREATE INDEX idx_chunks_group_id ON chunks (doc_id, group_id);

CREATE INDEX idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ParadeDB 0.27+ 使用 CREATE INDEX ... USING bm25 语法（详见 backend/migrations/001_init_schema.sql）
CREATE INDEX idx_chunks_bm25 ON chunks
    USING bm25 (
        id,
        (content::pdb.jieba),
        (code_tokens::pdb.whitespace),
        doc_id,
        category,
        chunk_type
    )
    WITH (key_field = 'id');

-- 5. 对话与消息
CREATE TABLE conversations (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    notebook_id         UUID REFERENCES notebooks(id) ON DELETE SET NULL,
    title               VARCHAR(255) NOT NULL DEFAULT '新对话',
    scope_filter        JSONB NOT NULL DEFAULT '{"mode":"all"}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE messages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id     UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role                VARCHAR(16) NOT NULL,
    content             TEXT NOT NULL,
    rewritten_query     TEXT,
    rejected            BOOLEAN NOT NULL DEFAULT FALSE,
    reject_stage        VARCHAR(32),
    citations_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    diagnostics_json    JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_messages_conv ON messages (conversation_id, created_at);

-- 6. 笔记 / Mermaid / 自测题
CREATE TABLE notes (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    notebook_id         UUID REFERENCES notebooks(id) ON DELETE SET NULL,
    title               VARCHAR(255) NOT NULL,
    note_type           VARCHAR(32) NOT NULL,
    content_md          TEXT NOT NULL DEFAULT '',
    structured_json     JSONB,
    mermaid_code        TEXT,
    source_doc_ids      UUID[] NOT NULL DEFAULT '{}',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 7. 异步任务进度
CREATE TABLE async_jobs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    arq_job_id          VARCHAR(128),
    queue_name          VARCHAR(32) NOT NULL,
    job_type            VARCHAR(32) NOT NULL,
    target_id           UUID,
    status              VARCHAR(32) NOT NULL DEFAULT 'queued',
    stage               VARCHAR(64) DEFAULT '',
    progress_pct        INT NOT NULL DEFAULT 0,
    detail_json         JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_async_jobs_target ON async_jobs (target_id, created_at DESC);

-- 8. 模型调用日志
CREATE TABLE llm_usage_logs (
    id                  BIGSERIAL PRIMARY KEY,
    trace_id            VARCHAR(64),
    scene               VARCHAR(64) NOT NULL,
    model_role          VARCHAR(32) NOT NULL,
    provider            VARCHAR(64) NOT NULL,
    model_name          VARCHAR(128) NOT NULL,
    prompt_tokens       INT NOT NULL DEFAULT 0,
    completion_tokens   INT NOT NULL DEFAULT 0,
    latency_ms          INT NOT NULL DEFAULT 0,
    estimated_cost_cny  NUMERIC(10, 6) NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_usage_logs_created ON llm_usage_logs (created_at DESC);
```

后续增量迁移见 [002_settings_and_metrics.sql](../backend/migrations/002_settings_and_metrics.sql)（入库耗时统计与系统设置）与 [003_version_and_feedback.sql](../backend/migrations/003_version_and_feedback.sql)（文档逻辑版本与问答反馈表）。

## 4. 模型配置格式（`config/models.yaml`）

```yaml
deployment_mode: cloud

parser:
  provider: local_docling
  docling_device: cpu
  docling_num_threads: 4
  docling_batch_size: 2
  docling_page_chunk_size: 20
  docling_do_ocr: false
  docling_do_table_structure: true
  libreoffice_bin: auto
  max_online_upload_pages: 0

models:
  llm_chat:
    provider: ollama_cloud
    base_url: https://ollama.com/v1
    api_key_env: OLLAMA_API_KEY
    model: glm-5.3-flash
    timeout_sec: 120
    max_concurrency: 5

  llm_fast:
    provider: ollama_cloud
    base_url: https://ollama.com/v1
    api_key_env: OLLAMA_API_KEY
    model: glm-5.3-flash
    timeout_sec: 45
    max_concurrency: 8

  vlm_triage:
    provider: ollama_cloud
    base_url: https://ollama.com/v1
    api_key_env: OLLAMA_API_KEY
    model: glm-5.3-flash
    timeout_sec: 45
    max_concurrency: 6

  vlm_hd:
    provider: openrouter
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    model: qwen/qwen4-35b-a3b
    timeout_sec: 120
    max_concurrency: 3

  embedding:
    provider: openrouter
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    model: baai/bge-m3
    dimensions: 1024
    batch_size: 64
    max_concurrency: 6

  rerank:
    provider: openrouter
    base_url: https://openrouter.ai/api/v1/rerank
    api_key_env: OPENROUTER_API_KEY
    model: cohere/rerank-v3.5
    top_k: 6
    reject_threshold: 0.35
    timeout_sec: 30
    max_concurrency: 5
```

## 5. 目录结构

```text
MES-RAG/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
├── config/
│   └── models.yaml
├── doc/
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── main.py
│   │   ├── core/          # config.py, db.py, storage.py
│   │   ├── gateway/       # model_gateway.py
│   │   ├── ingestion/     # docling_parser, renderer, postprocess, highlighter, vlm_pipeline, pipeline
│   │   ├── rag/           # retriever.py, engine.py, models.py
│   │   ├── studio/        # summarizer, notes, mermaid, quiz
│   │   └── workers/       # parse_worker.py, ai_worker.py, progress.py
│   ├── migrations/        # 001 ~ 003 SQL
│   ├── scripts/           # init_db, ingest_cli, calibrate_rerank, eval_ablation, bench_full_ingest 等
│   └── tests/             # pytest 单元测试
└── frontend/              # Vue 3 + TypeScript 前端
```

## 6. 主要接口列表

| 阶段 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| 1A | `POST /api/documents/ingest-local` | 扫描本地目录或单文件入库 |
| 1A | `GET /api/documents` / `GET /api/documents/{id}` | 文档列表、状态与摘要预览 |
| 1A | `POST /api/chat/stream`（SSE） | 混合检索、精排、拒答与流式回答 |
| 1A | `GET /assets/{rel_path}` | 输出页面 PNG 或预览 PDF（带路径穿越校验） |
| 1B | `GET /api/tasks` & `GET /api/tasks/{job_id}/events`（SSE） | 实时任务列表与解析、VLM、摘要阶段进度推送 |
| 1B | `POST /api/tasks/{job_id}/retry` & `POST /api/tasks/retry-failed` | 监控页单条失败任务重试与一键批量重试 |
| 1B | `POST /api/documents/{id}/retry` / `DELETE /api/documents/{id}` | 单文件重试与级联删除 |
| 1B | `POST /api/notebooks` & `POST /api/notes` | 空间与笔记接口 |
| 1B | `POST /api/studio/mermaid` | Mermaid 业务流程图生成 |
| 2 | `POST /api/documents/{id}/pages/{page_no}/vlm` | 手动单页 VLM 补读 |
| 2 | `POST /api/documents/{id}/versions` & `POST /api/documents/{id}/rollback` | 逻辑版本历史与回滚 |
| 2 | `POST /api/messages/{id}/feedback` & `GET /api/feedback/export` | 问答反馈记录与评测集导出 |
| 2 | `POST /api/studio/quiz` | 章节自测题生成 |

## 7. 阶段 1A 实施顺序记录

1. 拉起 ParadeDB + Redis 并执行 `001_init_schema.sql`，确认 ParadeDB 中文分词器（`pdb.jieba`）和 `pgvector` HNSW 语法。
2. 实现 `ModelGateway` 读取 `models.yaml`，用冒烟脚本测通 LLM、VLM、Embedding、Rerank 四个接口。
3. 将 `iterate_items()`、5 条后处理、`code_tokens` 抽取和 VLM 两段式分流整理为 `ingestion/` 模块，导入厂商A、厂商B、厂商C 3 份样本入库。
4. 实现 `retriever.py` 和 `engine.py`，运行 `backfill_locators.py` 回填页码、`calibrate_rerank.py` 确定 `reject_threshold`，执行 `eval_ablation.py` 得到首轮 28 题评测基线。
5. 搭建调试前端（勾选范围、流式提问、点角标看原图和表格、展开检索诊断），验收阶段 1A。
