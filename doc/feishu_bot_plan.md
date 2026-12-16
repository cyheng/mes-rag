# MES-RAG 飞书溯源机器人实现方案（v1.0）

> **文档用途**：供后续执行模型按步骤落地实现 `doc/feishu_bot_requirements.md`（FR-FS-01 ~ FR-FS-20）。
> **依据代码基线**：`F:\code\ai\MES-RAG`（ParadeDB + FastAPI + Vue 3 + ARQ + PyMuPDF）。

---

## 0. 硬性约束（不可违反）

1. **`FEISHU_ENABLED=false` 时零影响**：
   - 默认值必须为 `false`。未开启时，`GET /health` 和 `GET /api/observability/stats` 直接返回 `disabled` 状态，**不连接 Redis，也不导入或启动 `lark.ws.Client`**。
   - 现有 Web 功能、Docker `--profile app` 启停以及全部既有 `pytest` 单测必须全部通过、无回归。
2. **不读改 `.env` 里的真实凭证**：
   - 整个过程**不要读取、不要编辑、不要打印**仓库根目录 `.env` 的内容；环境变量示例只更新 `.env.example`。
   - 所有日志、异常信息和 `AppSettings.__repr__` 中都不能输出 `FEISHU_APP_SECRET`、`tenant_access_token` 以及图片原始 base64 内容。
3. **不写 git 历史**：
   - **不要执行 `git commit`、`git push`** 或任何改写 git 历史的命令。
4. **技术栈限制**：
   - **不要引入 LangChain、LangGraph** 等重型编排框架，只引入飞书官方 SDK `lark-oapi`。
   - 不在飞书侧建模拟 ERP/MES 业务表，问答和反馈直接写入现有 `conversations`、`messages`、`message_feedback` 表。

---

## 1. 现有代码接口核实清单

对照 `doc/feishu_bot_requirements.md` 逐项核实了当前代码库的真实实现与签名：

### 1.1 `RAGEngine.answer_stream`（`backend/app/rag/engine.py:610-759`）

- **真实签名**：
  ```python
  async def answer_stream(
      self,
      question: str,
      history: list[dict[str, str]] | None = None,
      scope: ScopeFilter | None = None,
      retrieval_mode: str = "hybrid",
      use_rerank: bool = True,
  ) -> AsyncIterator[dict[str, Any]]:
  ```
- **真实事件序列**：`status` -> `meta` -> `delta*` -> `done`（注意存在 `meta` 事件）。
  - `{"event": "status", "data": {"stage": "rewriting"}}`
  - `{"event": "status", "data": {"stage": "retrieving", "rewritten_query": str}}`
  - `{"event": "status", "data": {"stage": "verifying", "soft_alerts_count": int}}`
  - `{"event": "meta", "data": {"rewritten_query": str, "citations": list[dict], "diagnostics": dict}}`
  - `{"event": "delta", "data": {"text": str}}`
  - `{"event": "done", "data": {...}}`：顶层仅有 6 个字段：
    - `answer: str`
    - `rewritten_query: str`
    - `rejected: bool`
    - `reject_stage: str | None`（可能值：`None`、`"input_guard"`、`"empty_retrieval"`、`"rerank_disabled"`、`"rerank_threshold"`、`"llm_scope_check"`、`"llm_self_check"`）
    - `citations: list[dict[str, Any]]`
    - `diagnostics: dict[str, Any]`
- **`diagnostics` 内部字段（`engine.py:474-478, 624-674, 743-747`）**：
  - `soft_alerts`: `list[dict]`（仅进入 LLM 生成阶段才存在，字段为 `code / dimension / level("warn"|"info") / requested / found_alternatives / message`）
  - `citation_mode`: `"direct" | "approximate_reference" | "none"`（仅进入 LLM 生成阶段才存在；前置拦截拒答时没有这个键）
  - `grounding`: `dict`（来自 `GroundingReport.to_dict()`，仅进入 LLM 生成阶段才存在，包含 `has_evidence_block`, `model_verdict`, `items`, `verified_quotes`, `unverified_quotes`, `entity_mismatches`, `inline_citations_total`, `inline_citations_matched`, `unmatched_inline_citations`, `has_risk`, `summary_warnings`）
  - `total_ms`: `int`（所有路径均存在）
- **单条 `citation` 结构（`engine.py:385-399`）**：
  ```python
  {
      "ref_no": int,            # 1-based
      "chunk_id": int,          # chunks.id (BIGINT)
      "doc_id": str,            # documents.id (UUID str)
      "doc_name": str,          # 文件名，如 "方案A.pdf"
      "locator_label": str,     # 如 "P42" / "Slide 7" / "§4.3"
      "section_path": str,
      "chunk_type": str,        # "text" | "table" | "visual"
      "snippet": str,           # chunk 正文
      "image_url": str | None,
      "related_images": list[dict],
      "rerank_score": float | None,
  }
  ```
  > 注意：`citation` 中**不含** `page_numbers` 和 `primary_page_no`，精准定位标黄时需查 `chunks` 表补齐（与 `main.py:1074-1089` 一致）。

### 1.2 `ModelGateway` 的 `vlm_hd` 调用方式（`backend/app/gateway/model_gateway.py:202-248`）

- 无独立 `vlm()` 方法，通过 `gateway.chat(..., role="vlm_hd")` 传入 OpenAI 多模态 `messages`：
  ```python
  res = await gateway.chat(
      messages=[{
          "role": "user",
          "content": [
              {"type": "text", "text": prompt},
              {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
          ],
      }],
      role="vlm_hd",
      temperature=0.1,
      max_tokens=800,
      scene="feishu_vlm_query",
  )
  ```
- `config/models.yaml` 中 `vlm_hd` 默认 `timeout_sec: 60`（且 `AsyncOpenAI(..., max_retries=2)`），需求第 6 节要求识图默认 30 秒超时，因此调用方必须额外用 `asyncio.wait_for(..., timeout=30.0)` 兜底。

### 1.3 `locate_and_highlight_pdf` 与预览 PDF 解析（`backend/app/ingestion/highlighter.py:353-454`, `backend/app/main.py:1006-1089`）

- **真实签名**：
  ```python
  def locate_and_highlight_pdf(
      pdf_path: Path,
      content: str,
      page_start: int | None = None,
      page_end: int | None = None,
      query: str = "",
      answer: str = "",
      render_bytes: bool = False,
  ) -> dict[str, Any]:
  ```
- **真实返回**：`{"matched_page": int, "hit_count": int, "has_diagram_box": bool, "pdf_bytes": bytes | None}`。
- **关键事实**：
  1. `render_bytes=True` 返回的是**整份 PDF 二进制（`pdf_bytes`）**，不是 PNG 图片。
  2. 预览 PDF 解析函数 `_resolve_doc_source_file`、`_ensure_preview_pdf`、`_load_chunk_for_highlight` 目前是 `backend/app/main.py` 中的私有函数且直接抛出 `HTTPException`，`feishu_worker` 不能直接耦合 FastAPI。

### 1.4 数据库表结构与迁移编号（`backend/migrations/`）

- 现有迁移文件：`001_init_schema.sql`、`002_settings_and_metrics.sql`、`003_version_and_feedback.sql`。**下一个编号确认为 `004_feishu_channel.sql`**。
- 执行机制（`backend/scripts/init_db.py`）：按文件名排序依次执行全部 `*.sql` 文件（`autocommit=True`），因此所有迁移 SQL **必须幂等**（`IF NOT EXISTS`）。
- 现有 `conversations` 列：`id, notebook_id, title, scope_filter, created_at, updated_at`。
- 现有 `messages` 列：`id, conversation_id, role, content, rewritten_query, rejected, reject_stage, citations_json, diagnostics_json, created_at`。
- 现有 `message_feedback` 列：`id, message_id, conversation_id, rating, reason_tag, comment, question, rewritten_query, answer_snapshot, citations_json, diagnostics_json, created_at, updated_at`；存在部分唯一索引 `idx_message_feedback_msg_unique ON message_feedback (message_id) WHERE message_id IS NOT NULL`。

### 1.5 现有 Worker 进程与 Docker 组织（`backend/app/workers/`, `docker-compose.yml`, `Dockerfile`）

- `parse_worker.py` 和 `ai_worker.py` 均为 **ARQ 队列 Worker**（启动命令 `arq app.workers.parse_worker.WorkerSettings` / `arq app.workers.ai_worker.WorkerSettings`），使用 `init_db_pool`、`ModelGateway`、Redis 心跳键 `arq:health-check:{queue_name}`。
- `docker-compose.yml` 使用 `profiles: ["app"]` 管理 `db-init`、`backend`、`parse-worker`、`ai-worker`。
- `Dockerfile:50-71` **没有**从 `pyproject.toml` 安装依赖，而是硬编码了 `pip install ...` 列表。

### 1.6 前端反馈枚举、历史对话页与监控页（`frontend/src/`）

- `ChatView.vue:49-55` 错例原因枚举完全匹配需求 FR-FS-18：
  - `not_retrieved`（`未搜到原文`）、`hallucination`（`存在幻觉`）、`wrong_citation`（`引用错位`）、`false_reject`（`误拒答`）、`incomplete`（`回答不全`）。
- 历史对话数据来源：`GET /api/conversations` -> `App.vue:loadConversations()` -> `ChatView.vue` 左侧列表（目前仅返回 `id, title, scope_filter, updated_at`，无 `source` 字段）。
- 前端路由现状：`App.vue` 未使用 `vue-router`，通过 `activePage = ref<NavPage>('library')` 切换标签页，**目前未解析 URL 查询参数（如 `?conversation_id=...`）**。
- 监控页数据来源：`App.vue:loadOverview()` 并行调用 `GET /api/observability/stats`、`GET /api/tasks`、`GET /api/feedback?limit=50`，**未调用 `/health`**。

### 1.7 配置加载与 Redis 使用（`backend/app/core/config.py`, `backend/app/workers/progress.py`）

- `config.py:13` 在模块导入时执行 `load_dotenv(PROJECT_ROOT / ".env")`，`get_settings()` 使用 `@lru_cache(maxsize=1)` 返回 `AppSettings`（Pydantic `BaseModel`）。
- Redis 依赖 `redis>=5.2.0`，业务代码统一使用 `import redis.asyncio as aioredis` 配合 `settings.redis_url`。

---

## 2. 需求与现有代码的分歧、缺失及风险清单

以下差异**未私自修改需求文档**，按影响面列清，并给出本方案采用的工程修正策略（如需调整行为，可在执行前确认）：

| 编号 | 关联需求 | 现状代码 / 平台实际行为 | 风险 / 分歧点 | 本方案修正建议 |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | FR-FS-09, FR-FS-10 | `done["data"]` 顶层没有 `soft_alerts`、`citation_mode`、`grounding`、`total_ms`，全部嵌套在 `done["data"]["diagnostics"]` 中；且 Tier-1 拒答（`input_guard`/`rerank_threshold` 等）时 `diagnostics` 不含前三者。另外 `soft_alerts` 为非阻断提醒，**正常命中（`citation_mode == "direct"`）也可能携带 `level="info"` 或 `level="warn"` 的 `soft_alerts`**。 | 若把任意非空 `soft_alerts` 都判为黄头并禁止自动贴 Top-1 图，会导致正常命中的答案误降级为近似参考卡片。 | 严格按 `diagnostics` 读取字段：<br>- **蓝头（自动贴 Top-1 图）**：`not rejected` 且 `citation_mode == "direct"`；若此时存在 `level == "warn"` 的 `soft_alerts` 或 `grounding.has_risk`，在蓝头卡片正文顶部增加“核对提示”区块（与 Web 端 `ChatView.vue` 一致），不降级为黄头。<br>- **黄头（不自动贴图，给近似来源按钮）**：`citation_mode == "approximate_reference"`（即 `rejected=True` 且 `reject_stage=="llm_self_check"` 且有近似引用）。<br>- **灰头**：其余拒答（`input_guard`、`llm_scope_check`、`empty_retrieval`、`rerank_disabled`、`rerank_threshold` 或 `citation_mode=="none"`）。 |
| **D2** | FR-FS-12, FR-FS-13 | `locate_and_highlight_pdf(..., render_bytes=True)` 返回的是**整份 PDF 的 `pdf_bytes`** 而非单页 PNG；且 `_resolve_doc_source_file` / `_ensure_preview_pdf` 写在 `main.py` 中并抛 `HTTPException`。 | 直接在 worker 中调用会耦合 FastAPI，且无法直接拿到 PNG 上传飞书；大 PDF 高 DPI 渲染的 PNG 还可能超过飞书图片上传 10 MB 限制。 | 1. 抽离 FastAPI 无关的共享模块 `backend/app/ingestion/preview.py`（提供 `resolve_doc_source_file`、`ensure_preview_pdf`、`load_chunk_for_highlight`），`main.py` 与 `feishu` 共同复用。<br>2. 在 `app/feishu/highlight_image.py` 中调用 `locate_and_highlight_pdf(..., render_bytes=True)` 后，用 `pymupdf.open(stream=pdf_bytes, filetype="pdf")` 仅对 `matched_page - 1` 页调用 `get_pixmap(matrix=..., alpha=False, annots=True)` 输出 PNG（DPI=150）；若字节数 > 8.5 MB 自动降 DPI（120 -> 96）或转高质量 JPEG，确保满足飞书 10 MB 上传限制。 |
| **D3** | FR-FS-08, FR-FS-13, FR-FS-18, 7.3 | 需求 7.3 列了 `cardkit:card:read` / `cardkit:card:write`，但 FR-FS-08 要求 250~400ms 节流刷新，FR-FS-09/12/18 要求流式结束后改标题色、回填 Top-1 图、原地展开 5 个错例按钮，且 FR-FS-13 要求**重启后旧卡片回调不依赖内存状态**。 | CardKit 流式实体（`cardkit/v1/cards`）需要持久化 `card_id` 和严格递增的整数 `sequence`，改头部颜色和加按钮还需额外状态机；重启后若丢了 `card_id`/`sequence` 就会更新失败，而且 CardKit 卡片不能用 `im.v1.message.patch` 更新。 | **v1.0 统一用 `im.v1.message.create` + `im.v1.message.patch`（Card JSON 2.0，`config.update_multi = true`）**：<br>- 350ms 节流对应 <= 2.8 QPS，低于 `im.v1.message.patch` 单消息 5 QPS 限流。<br>- 每次直接替换整张卡片 JSON，自由切换蓝/黄/灰头、回填 Top-1 图、原地展开反馈栏，不用维护 `card_id` 和 `sequence`，重启后旧卡片照样能用。<br>- 需求 7.3 的 `cardkit:card:*` 权限留作预留（开了无副作用，不开也不影响）。<br>- **平台限制**：飞书 `im.v1.message.patch` 单卡 JSON <= 30 KB（UTF-8）且消息超过 14 天不能再 patch（旧卡 patch 失败时，降级发文字提示并保证反馈先落库）。 |
| **D4** | FR-FS-01, FR-FS-04, FR-FS-13, FR-FS-18 | `lark-oapi` 的 `lark.ws.Client` 在模块级维护自己的 `asyncio` 事件循环，并在回调中同步调用 handler；飞书要求 `im.message.receive_v1` 与 `card.action.trigger` **3 秒内返回**，否则事件重推或卡片客户端报 `200340` 超时。 | 1. 若在同一个事件循环中混用 `lark.ws.Client` 与 `ModelGateway`/`aioredis`，会触发 `RuntimeError: This event loop is already running` 或跨 loop 绑定错误。<br>2. 在卡片回调内同步做 PDF 渲染、VLM/RAG 或慢 DB 查询必然超过 3 秒。 | 采用**双线程双事件循环隔离架构**：<br>- 主线程运行 `lark.ws.Client.start()`。<br>- 后台常驻守护线程运行独立的 `worker_loop`（`asyncio.new_event_loop()`），承载 `ModelGateway`、`RAGEngine`、`aioredis` 与所有飞书 REST API 调用（同步 SDK 调用通过 `asyncio.to_thread` 包装）。<br>- 所有事件/卡片回调在主线程仅做参数提取 + `asyncio.run_coroutine_threadsafe(..., worker_loop)`，**<50ms 内立即返回**（卡片回调直接返回 `P2CardActionTriggerResponse(toast=...)`，再由后台异步 `im.v1.message.patch` 更新卡片或发图片消息）。 |
| **D5** | FR-FS-04 | 飞书事件 `im.chat.access_event.bot_p2p_chat_entered_v1` 并非“仅首次打开触发一次”，而是**用户每次打开/切回私聊窗口都会触发**（客户端版本 >= v7.18）。 | 若不做去重判断，用户每次切进聊天框都会被欢迎卡片刷屏。 | 收到 `bot_p2p_chat_entered_v1` 时：<br>1. 先查 Redis 键 `feishu:welcome:{open_id}`（`SET NX EX 86400`）做防抖；<br>2. 再查 `conversations` 表是否存在该 `external_user_id` 的历史飞书会话——**仅首次无历史会话时自动推送欢迎引导卡**；老用户随时可通过发送 `帮助`/`help`/`/help` 主动唤起引导卡。 |
| **D6** | FR-FS-12, FR-FS-18 | 服务重启后点击旧卡片的 `准确` / `有问题` / 错例标签按钮需要原地更新卡片，但现有 `messages` 表只存了 `content / citations_json / diagnostics_json`，**未单独存 Top-1 `image_key` 与识图提取文本**。 | 重启后若仅从 `messages` 重建卡片，会丢失原先嵌入卡片的 Top-1 标黄图与顶部“识图提取”提示块。 | 无需改表结构：在飞书问答落库及 Top-1 图上传完成后，将轻量元数据写入现有 JSONB 列 `messages.diagnostics_json["feishu"]`（结构：`{"vlm_query": str|None, "top1_image_key": str|None, "top1_label": str|None, "top1_md_excerpt": str|None, "source_buttons": [...]}`）。回调原地更新卡片时直接从 `messages` + `message_feedback` 重建，100% 无状态、不丢图。 |
| **D7** | FR-FS-01, FR-FS-02 | 现有 `parse_worker` / `ai_worker` 是 ARQ 队列进程（`arq ...WorkerSettings`），而 `feishu_worker` 是常驻 WebSocket 长连接客户端，**不能做成 ARQ worker**；且 `docker-compose.yml` 现有服务为 `profiles: ["app"]` + `restart: unless-stopped`。 | 若把 `feishu-worker` 放进 `profiles: ["app"]` 并设 `restart: unless-stopped`，在 `FEISHU_ENABLED=false` 时进程退出会导致 Docker 无限重启循环。 | `feishu_worker` 作为独立 Python 入口 `python -m app.workers.feishu_worker`（生命周期管理风格与 `parse_worker`/`ai_worker` 一致：共享 `init_db_pool`、`ModelGateway`）。在 `docker-compose.yml` 中放入独立 `profiles: ["feishu"]` 且使用 `restart: on-failure`（启用方式：`docker compose --profile app --profile feishu up -d`）；当 `FEISHU_ENABLED=false` 或缺凭证时打印提示后以 exit code `0` 正常退出。 |
| **D8** | FR-FS-20 | `lark.ws.Client` 未暴露公开的 `on_connected` / `on_disconnected` 生命周期钩子；且 `OverviewView.vue` 只请求 `/api/observability/stats`、`/api/tasks`、`/api/feedback`，不请求 `/health`。 | 仅靠监听回调无法准确区分 `connected` / `reconnecting` / `error`；若只加在 `/health`，监控页不改动就读不到。 | 1. 在 `feishu_worker` 中启动 10 秒心跳协程，通过检查 `lark.ws.Client` 连接状态（封装轻量探测函数，检测 `_conn` 非空且未关闭，并在断线重连异常时标记 `reconnecting`/`error`）定期写入 Redis `feishu:worker:status`（TTL 35 秒）。<br>2. 在 `GET /health` 和 `GET /api/observability/stats` **同时**返回 `feishu` 状态对象；当 `FEISHU_ENABLED=false` 时直接短路返回 `disabled`（不连 Redis）；当 `FEISHU_ENABLED=true` 但 Redis 心跳不存在/过期时返回 `error`（说明 worker 未启动或心跳超时）。 |
| **D9** | FR-FS-16, FR-FS-17, FR-FS-19 | `frontend/src/App.vue` 无 `vue-router`，也未读取 URL 参数 `?conversation_id=...`；`GET /api/conversations` 未返回 `source`；`GET /api/feedback` 与 `export-eval` 不支持 `source` 筛选及字段返回。 | 配置 `PUBLIC_WEB_BASE_URL` 后点击飞书卡片跳转 Web 端会停留在“资料库”首页而非目标对话；监控页和历史列表无法区分来源。 | 1. 后端扩展 `GET /api/conversations` 返回 `source`；扩展 `GET /api/feedback` 返回 `source` 并支持可选查询参数 `source=web\|feishu`（含按来源汇总）；扩展 `GET /api/feedback/export-eval` 支持可选 `source` 参数并在 `badcase_meta` 中附带 `source`（保持原无参调用 100% 兼容）。<br>2. 前端 `App.vue` 在 `onMounted` 解析 `window.location.search` 中的 `conversation_id`，自动切到 `chat` 页并加载对应对话；`ChatView.vue` 左侧列表为 `source === 'feishu'` 增加“飞书”徽标；`OverviewView.vue` 增加飞书连接状态卡 + 反馈来源列与来源筛选 + `sceneLabel` 补齐 `feishu_vlm_query`。 |
| **D10** | FR-FS-01, 依赖管理 | `Dockerfile:51-71` 硬编码了 `pip install` 列表，并未执行 `pip install .` 读取 `pyproject.toml`。 | 只改 `backend/pyproject.toml` 会导致 Docker 镜像缺少 `lark-oapi`。 | 同时在 `backend/pyproject.toml` 和 `Dockerfile` 中添加 `"lark-oapi>=1.4.0"`（并视需要更新 `uv.lock`）。 |
| **D11** | FR-FS-06, FR-FS-09 | 1. 飞书 `post` 富文本消息 JSON 在事件回调中常见为 `{"title": "", "content": [[...]]}`，也可能带语言外层 `{"zh_cn": {"title": "", "content": [[...]]}}`，且可能不含图片（纯富文本）。<br>2. FR-FS-09 灰头卡片对反馈按钮表述有“不展示或仅保留基础反馈”两种分支。 | 只解析单一 `post` 结构会导致图文混排解析失败；灰头分支不明确易导致实现不一致。 | 1. `post` 解析同时兼容扁平结构和多语言包裹结构（优先 `zh_cn`，回退首个含 `content` 的 dict）；无图时自动走纯文字提问；多图时取首张图并拼接全部文字说明，卡片顶部注明“已提取首张图片内容”。<br>2. 灰头反馈规则定死：`reject_stage in ("input_guard", "llm_scope_check")`（越界拦截）**不展示**来源与反馈按钮（仅留 `[新对话]`）；其余低分/空召回拒答（`empty_retrieval`/`rerank_threshold`/`rerank_disabled`/`none`）**保留** `[准确]`/`[有问题]`（便于一线反馈 `false_reject` 误拒答或 `not_retrieved` 未搜到原文）+ `[新对话]` + 可选 `[在 Web 端查看]`。 |

---

## 3. 新增与修改文件清单

### 3.1 新增文件

| 文件路径 | 职责说明 |
| :--- | :--- |
| `backend/migrations/004_feishu_channel.sql` | 幂等数据库迁移：`conversations` 新增 `source / external_user_id / external_chat_id` 与活跃会话索引；`message_feedback` 新增 `source` 与来源筛选索引。 |
| `backend/app/ingestion/preview.py` | 从 `main.py` 抽离的 FastAPI 无关预览解析模块：`resolve_doc_source_file`、`ensure_preview_pdf`、`load_chunk_for_highlight`（供 `main.py` 和 `feishu` 共享，抛出标准 Python 异常）。 |
| `backend/app/feishu/__init__.py` | 包初始化与公共导出（不引入 `lark_oapi` 顶层强依赖，保证 `FEISHU_ENABLED=false` 时零加载）。 |
| `backend/app/feishu/status.py` | 飞书连接状态 Redis 读写模块（`feishu:worker:status`，TTL 35s），供 `feishu_worker` 写心跳、`main.py` `/health` 与 `/api/observability/stats` 读状态；未启用时零 Redis 访问。 |
| `backend/app/feishu/parser.py` | 飞书消息解析与命令路由：解析 `text`、`image`、`post`（双结构兼容）、不支持类型识别；识别 `帮助/help//help`、`/new/新对话`；提取与去重有效引用（复用 `grounding._RE_INLINE_CITE` 逻辑）。 |
| `backend/app/feishu/store.py` | 飞书数据库和 Redis 读写层：活跃私聊会话查询/超时新建/手动重置、问答记录落库与 `diagnostics_json["feishu"]` 回写、无状态查库取消息和引用、写 `message_feedback(source='feishu')`、Redis 事件去重/并发锁（Lua 安全释放）/欢迎防抖/标黄图 `image_key` 缓存。 |
| `backend/app/feishu/vlm_query.py` | 工业现场图片识别模块：校验 <=10MB、Pillow 规范化图片（兼容 JPEG/PNG/WEBP/BMP，超大图缩放 <=2048px）、调用 `ModelGateway.chat(role="vlm_hd", scene="feishu_vlm_query")`（30s 超时保护）、解析结构化提取结果（设备型号/故障码/报错文本/有效判定）并拼接用户附带文字。 |
| `backend/app/feishu/highlight_image.py` | 标黄原页图生成模块：结合 `app/ingestion/preview.py` + `locate_and_highlight_pdf(..., render_bytes=True)` + PyMuPDF `annots=True` 渲染单页 PNG（DPI=150，超过 8.5MB 自动降 DPI/转 JPEG），以及 `.md` 文档原文摘录降级。 |
| `backend/app/feishu/cards.py` | 飞书 Card JSON 2.0 卡片拼装模块（`schema: "2.0"`, `config.update_multi = true`）：欢迎引导卡（含 3 个去敏示例问题按钮）、阶段占位卡、流式更新卡、蓝/黄/灰三色结果卡、Top-1 标黄图嵌入、其余来源按钮（无状态载荷）、原地展开 5 错例原因卡、已反馈状态卡、超长回答安全截断（正文 <=6000 字符且整卡 JSON UTF-8 <=26 KB）。 |
| `backend/app/feishu/client.py` | 飞书 OpenAPI 客户端封装（Protocol 接口 + `LarkApiClient` 实现，全部通过 `asyncio.to_thread` 异步化）：发卡片、patch 卡片、发图片消息、发文本消息、上传图片（`im.v1.image.create`）、下载用户消息图片（`im.v1.message_resource.get`，15s 超时 + 10MB 限制）。单测中直接替换该 Protocol 为 Fake/Mock。 |
| `backend/app/feishu/service.py` | 飞书消息与回调主流程服务（`FeishuBotService`）：私聊与白名单校验、事件去重、同用户并发锁、文字/图片/图文流式问答主流程（350ms 节流刷卡 + 终态落库 + 异步 Top-1 标黄图回填）、卡片按钮回调路由（示例问题 / 按需出图 / 新对话 / 点赞 / 展开错例 / 提交错例原因）。 |
| `backend/app/workers/feishu_worker.py` | 独立进程入口（`python -m app.workers.feishu_worker`）：双事件循环架构（主线程 `lark.ws.Client`，后台线程 `worker_loop`）、事件注册（`im.message.receive_v1`、`im.chat.access_event.bot_p2p_chat_entered_v1`、`card.action.trigger`）、心跳上报、优雅停机（SIGINT/SIGTERM）。 |
| `backend/tests/test_feishu_cards_and_parser.py` | 单元测试：消息解析（`text`/`image`/`post`/不支持类型/命令）、三态卡片 JSON 2.0 构建、超长截断保护、无状态回调载荷、原话核验摘要文案。 |
| `backend/tests/test_feishu_service.py` | 单元测试（全 Mock 飞书 API & Redis & DB）：白名单与群聊拦截、幂等去重、并发锁与冲突提示、文字流式节流与三态分流、VLM 识图成功/模糊拒答/超时容错、Top-1 标黄图嵌入与缓存命中、`.md` 降级、重启后无状态卡片回调（来源出图/点赞/展开点踩/提交原因/新对话）。 |
| `backend/tests/test_feishu_highlight_and_api.py` | 单元测试：真实临时 PDF 经 `highlight_image` 渲染含高亮的 PNG 字节（不依赖真实飞书凭证）、`.md` 降级、`/health` & `/api/observability/stats` 飞书状态（含 `FEISHU_ENABLED=false` 零 Redis 断言）、`/api/conversations` & `/api/feedback` 来源字段与筛选兼容。 |

### 3.2 修改文件

| 文件路径 | 修改内容 |
| :--- | :--- |
| `backend/pyproject.toml` | `dependencies` 增加 `"lark-oapi>=1.4.0"`。 |
| `Dockerfile` | `pip install` 列表增加 `"lark-oapi>=1.4.0"`。 |
| `docker-compose.yml` | 新增 `feishu-worker` 服务（`profiles: ["feishu"]`，`restart: on-failure`，`command: ["python", "-m", "app.workers.feishu_worker"]`，挂载 `./storage:/app/storage` 和 `./config/models.yaml:/app/config/models.yaml`）。 |
| `.env.example` | 新增 6 个飞书相关配置项注释与默认值（**不修改 `.env`**）。 |
| `backend/app/core/config.py` | `AppSettings` 新增 6 个飞书配置字段及 `get_settings()` 解析逻辑（`feishu_app_secret` 设 `repr=False`）。 |
| `backend/app/main.py` | 1. `_resolve_doc_source_file` / `_ensure_preview_pdf` / `_load_chunk_for_highlight` 改为委托 `app.ingestion.preview`（异常转换为原 `HTTPException` 保持 100% 兼容）。<br>2. `/health` 与 `/api/observability/stats` 增加 `feishu` 状态对象（调用 `app.feishu.status.get_feishu_worker_status`）。<br>3. `GET /api/conversations` 返回 `source` 字段。<br>4. `GET /api/feedback` 增加可选 `source` 查询参数并在每条 item 返回 `source`（`summary` 可附带 `by_source`）；`GET /api/feedback/export-eval` 增加可选 `source` 参数并在 `badcase_meta` 增加 `source`。 |
| `frontend/src/api.ts` | 扩展 `ConversationItem`（含 `source?: 'web' | 'feishu'`）、`FeedbackListResponse`（item 含 `source`）、`api.listFeedback(limit, source?)`、以及飞书状态类型 `FeishuWorkerStatus`。 |
| `frontend/src/App.vue` | 1. `onMounted` 解析 URL 查询参数 `?conversation_id=...` 自动切至 `chat` 页并打开对应会话。<br>2. `loadOverview` 支持传入/响应反馈来源筛选并向 `OverviewView` 传递 `feishuStatus`。 |
| `frontend/src/components/ChatView.vue` | 左侧近期会话列表中，对 `c.source === 'feishu'` 渲染小型 `飞书` 来源标签。 |
| `frontend/src/components/OverviewView.vue` | 1. 顶部增加飞书机器人状态展示（未启用/已连接/重连中/异常）。<br>2. 问答反馈面板增加来源筛选（全部 / Web / 飞书）、表格增加“来源”列标签（`飞书` / `Web`）、导出链接随筛选条件透传 `?source=`。<br>3. `sceneLabel()` 增加 `feishu_vlm_query: '飞书识图提取'`。 |

---

## 4. 数据库迁移 SQL（`backend/migrations/004_feishu_channel.sql`）

```sql
-- 004: Feishu P2P channel metadata on conversations & source tracking on message_feedback
-- Strictly idempotent so scripts/init_db.py can re-run safely.

-- 1. Conversations: channel source and Feishu user/chat identifiers
ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS source VARCHAR(16) NOT NULL DEFAULT 'web',
    ADD COLUMN IF NOT EXISTS external_user_id VARCHAR(128),
    ADD COLUMN IF NOT EXISTS external_chat_id VARCHAR(128);

CREATE INDEX IF NOT EXISTS idx_conversations_source_ext_user_updated
    ON conversations (source, external_user_id, updated_at DESC);

-- 2. Message feedback: channel source (web | feishu)
ALTER TABLE message_feedback
    ADD COLUMN IF NOT EXISTS source VARCHAR(16) NOT NULL DEFAULT 'web';

CREATE INDEX IF NOT EXISTS idx_message_feedback_source_rating_created
    ON message_feedback (source, rating, created_at DESC);
```

---

## 5. 配置项与依赖引入

### 5.1 `AppSettings` 新增字段（`backend/app/core/config.py`）

```python
feishu_enabled: bool = False
feishu_app_id: str = ""
feishu_app_secret: str = Field(default="", repr=False)
feishu_allowed_open_ids: list[str] = Field(default_factory=list)
feishu_session_timeout_min: int = 30
public_web_base_url: str = ""
```

解析规则（在 `get_settings()` 内）：
- `FEISHU_ENABLED`：`os.getenv("FEISHU_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")`
- `FEISHU_APP_ID`：`os.getenv("FEISHU_APP_ID", "").strip()`
- `FEISHU_APP_SECRET`：`os.getenv("FEISHU_APP_SECRET", "").strip()`
- `FEISHU_ALLOWED_OPEN_IDS`：逗号分隔去空白列表，空字符串解析为 `[]`（表示不限制企业内私聊用户）
- `FEISHU_SESSION_TIMEOUT_MIN`：`max(1, int(os.getenv("FEISHU_SESSION_TIMEOUT_MIN", "30")))`
- `PUBLIC_WEB_BASE_URL`：`os.getenv("PUBLIC_WEB_BASE_URL", "").strip().rstrip("/")`（仅允许 `http://` 或 `https://` 开头，非法值置空防止飞书卡片 URL 校验失败）

### 5.2 `.env.example` 新增片段

```dotenv
# Feishu (Lark) P2P Bot via WebSocket Long Connection (optional; disabled by default)
FEISHU_ENABLED=false
FEISHU_APP_ID=
FEISHU_APP_SECRET=
# Comma-separated Feishu open_ids allowed during pilot testing; leave empty to allow all P2P users
FEISHU_ALLOWED_OPEN_IDS=
# Idle session timeout in minutes before auto-starting a new conversation
FEISHU_SESSION_TIMEOUT_MIN=30
# Optional public/LAN Web workbench base URL (e.g. http://192.168.2.6:8000); shows jump button on cards when set
PUBLIC_WEB_BASE_URL=
```

### 5.3 `lark-oapi` 依赖引入

- **`backend/pyproject.toml`**：在 `dependencies` 列表末尾增加 `"lark-oapi>=1.4.0",`。
- **`Dockerfile`**：在 `RUN pip install ...` 列表末尾增加 `"lark-oapi>=1.4.0"`。
- **本地安装**：在 `backend/` 目录下运行 `uv sync`（或 `pip install "lark-oapi>=1.4.0"`）。

---

## 6. 核心模块关键签名与设计细节

### 6.1 共享预览模块（`backend/app/ingestion/preview.py`）

```python
class DocumentNotFoundError(FileNotFoundError): ...
class SourceFileMissingError(FileNotFoundError): ...
class UnsupportedPreviewFormatError(ValueError): ...

def resolve_doc_source_file(doc_id: str, settings: AppSettings | None = None) -> tuple[Path, str, str, str]: ...
async def aresolve_doc_source_file(doc_id: str, settings: AppSettings | None = None) -> tuple[Path, str, str, str]: ...
async def ensure_preview_pdf(doc_id: str, settings: AppSettings | None = None) -> tuple[Path, str]: ...
def load_chunk_for_highlight(doc_id: str, chunk_id: int, settings: AppSettings | None = None) -> tuple[str, int | None, int | None]: ...
```
- `ensure_preview_pdf` 内部保留模块级 `asyncio.Lock()`（防止同进程并发调 LibreOffice 冲突）；`main.py` 捕获上述异常并映射回原 404 / 400 / 500 `HTTPException`。

### 6.2 Redis 键规范与状态读写（`backend/app/feishu/status.py` & `store.py`）

| Redis Key | Value 格式 | TTL | 用途 |
| :--- | :--- | :--- | :--- |
| `feishu:evt:{event_id}` | `"1"` | 600s | 消息事件幂等去重（`SET NX EX 600`） |
| `feishu:lock:{open_id}` | `{uuid_token}` | 90s | 同用户并发问答锁；释放时用 Lua `if get == token then del end` |
| `feishu:welcome:{open_id}` | `"1"` | 86400s | `bot_p2p_chat_entered_v1` 欢迎卡防抖 |
| `feishu:img:{doc_id}:{chunk_id}:{query_hash}` | `{image_key}` | 86400s | 已上传飞书的标黄原页图缓存（`query_hash = sha1(f"{query[:120]}|{answer[:200]}")[:12]`） |
| `feishu:worker:status` | JSON `{"status","updated_at","pid","detail"}` | 35s | `feishu_worker` 10s 周期心跳 |

`status.py` 关键签名：
```python
FeishuStatusValue = Literal["disabled", "connected", "reconnecting", "error"]

async def write_feishu_worker_status(
    redis_client: aioredis.Redis,
    status: FeishuStatusValue,
    detail: str = "",
    ttl_sec: int = 35,
) -> None: ...

async def get_feishu_worker_status(settings: AppSettings | None = None) -> dict[str, Any]:
    """Return {enabled, status, updated_at, detail}. Zero Redis I/O when feishu_enabled=False."""
```

### 6.3 飞书消息解析与引用去重（`backend/app/feishu/parser.py`）

```python
@dataclass(frozen=True)
class ParsedFeishuMessage:
    kind: Literal["text", "image", "post_image", "command_help", "command_new", "unsupported"]
    text: str = ""
    image_keys: list[str] = field(default_factory=list)
    raw_msg_type: str = ""

def parse_feishu_message(msg_type: str, content_json: str) -> ParsedFeishuMessage: ...
def select_feishu_citations(
    answer_text: str,
    citations: list[dict[str, Any]],
    *,
    approximate: bool = False,
    max_total: int = 5,
) -> list[dict[str, Any]]:
    """
    1. 正常命中：优先按 answer_text 中实际出现的 [DocName Pxx/Slide x/§sec] 顺序筛选（与前端 getReferencedCitations 一致），
       若正文未匹配到角标则回退 citations 前序。
    2. 近似参考：保留前 3 条（与 engine.py 一致）。
    3. 按 (doc_id, normalized_locator) 去重，返回最多 max_total 条（正常命中 Top-1 自动嵌图 + 最多 4 个其余来源按钮；
       近似参考全部作为按钮，最多 4 条）。
    """
```
- 命令判定（去除首尾空白、转小写）：
  - `command_help`：`{"帮助", "help", "/help"}`
  - `command_new`：`{"/new", "新对话", "开启新对话"}`
- `post` 解析：支持 `{"title": ..., "content": [[...]]}` 与 `{"zh_cn": {"title": ..., "content": [[...]]}}`（及任意首个含 `content` 的语言键）；提取所有 `tag == "text"` / `tag == "a"` 的文字与 `tag == "img"` 的 `image_key`；若有 `image_key` 返回 `post_image`，无图则按 `text`/命令逻辑处理。

### 6.4 VLM 现场识图模块（`backend/app/feishu/vlm_query.py`）

```python
MAX_USER_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
VLM_EXTRACT_TIMEOUT_SEC = 30.0

@dataclass(frozen=True)
class VlmQueryResult:
    ok: bool
    extracted_summary: str       # 展示在卡片顶部的简短“识图提取”摘要
    search_question: str         # 送入 RAGEngine.answer_stream 的完整中文检索问题
    reason: str = ""             # 失败原因（如 blurry_or_irrelevant / timeout / image_too_large）

def normalize_image_to_data_url(image_bytes: bytes, max_side: int = 2048) -> str: ...

async def extract_question_from_image(
    gateway: ModelGateway,
    image_bytes: bytes,
    user_text: str = "",
    timeout_sec: float = VLM_EXTRACT_TIMEOUT_SEC,
) -> VlmQueryResult: ...
```
- 提示词要求 VLM 仅返回严格 JSON：
  `{"readable": true|false, "device_model": "...", "fault_code": "...", "error_text": "...", "params_or_symptom": "...", "suggested_question": "..."}`
- 若 `readable == false` 或提取字段全空（且无有效 `user_text`），返回 `VlmQueryResult(ok=False, reason="blurry_or_irrelevant", ...)`，直接更新卡片提示：“未能从图片中识别出明确的设备型号或报错信息，请重拍清晰画面或补充文字提问”，不调用 `RAGEngine`。
- 若用户同时附带了文字说明（图文混排），将识图要素与 `user_text` 拼装为 `search_question`。

### 6.5 标黄原页图渲染模块（`backend/app/feishu/highlight_image.py`）

```python
MAX_FEISHU_UPLOAD_BYTES = 8_500_000  # 低于飞书 10MB 硬上限，留出安全余量

@dataclass(frozen=True)
class HighlightRenderResult:
    mode: Literal["image", "markdown_excerpt", "failed"]
    image_bytes: bytes | None = None
    image_ext: str = "png"          # "png" 或超限时降级 "jpg"
    matched_page: int | None = None
    hit_count: int = 0
    has_diagram_box: bool = False
    excerpt_text: str = ""          # .md 文档或渲染失败时的原文摘录
    error: str = ""

async def render_citation_highlight_image(
    citation: dict[str, Any],
    query: str,
    answer: str,
    settings: AppSettings | None = None,
    dpi: int = 150,
) -> HighlightRenderResult: ...
```
- 流程：
  1. 若 `doc_name.lower().endswith(".md")`：直接返回 `mode="markdown_excerpt"`，截取 `snippet`（最多 600 字）作引用块展示。
  2. 调用 `ensure_preview_pdf(doc_id, settings)`；失败则降级 `mode="failed"` + 保留 `excerpt_text`（绝不抛异常阻断回答）。
  3. 查 `load_chunk_for_highlight(doc_id, chunk_id, settings)` 拿到 `(content, p_start, p_end)`，为空时回退 `citation["snippet"]` 和从 `locator_label` 解析页码。
  4. 在线程中执行 `locate_and_highlight_pdf(pdf_path, text, p_start, p_end, query, answer, render_bytes=True)`。
  5. 用 `fitz.open(stream=res["pdf_bytes"], filetype="pdf")` 打开，取 `page = doc[res["matched_page"] - 1]`，调用 `page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False, annots=True).tobytes("png")`。
  6. 若字节数 > `MAX_FEISHU_UPLOAD_BYTES`，依次尝试 `dpi=120` -> `dpi=96` -> Pillow 转 JPEG（quality=85）。

### 6.6 Card JSON 2.0 构建器（`backend/app/feishu/cards.py`）

统一输出 `{"schema": "2.0", "config": {"wide_screen_mode": true, "update_multi": true}, "header": {...}, "body": {"elements": [...]}}`。

- **按钮回调载荷规范（无状态，JSON 键值对）**：
  - 示例问题：`{"action": "sample_q", "idx": 0}`（服务端查固定常量列表 `SAMPLE_QUESTIONS[idx]`，防篡改且不含真实客户名）
  - 按需查看来源标黄图：`{"action": "view_source", "msg_id": "<uuid>", "cite_idx": 1}`
  - 开启新对话：`{"action": "new_conv"}`
  - 点赞准确：`{"action": "fb_up", "msg_id": "<uuid>"}`
  - 点踩展开原因：`{"action": "fb_down_expand", "msg_id": "<uuid>"}`
  - 提交错例原因：`{"action": "fb_down_submit", "msg_id": "<uuid>", "reason": "not_retrieved|hallucination|wrong_citation|false_reject|incomplete"}`
- **去敏示例问题（FR-FS-04，不含真实厂家名或客户名）**：
  1. `"资料里这套系统分哪几个模块，主流程怎么跑？"`
  2. `"资料里提到了哪些硬件型号、规格参数或配置清单？"`
  3. `"文档里有哪些防错校验规则和常见报警排查步骤？"`
- **原话核验与耗时信息行（FR-FS-10）**：
  ```python
  def format_footer_metrics(diagnostics: dict[str, Any]) -> str:
      total_sec = (int(diagnostics.get("total_ms") or 0)) / 1000.0
      grounding = diagnostics.get("grounding")
      if isinstance(grounding, dict) and grounding.get("has_evidence_block"):
          items = grounding.get("items") or []
          total_q = len(items)
          verified_q = int(grounding.get("verified_quotes") or 0)
          if total_q > 0:
              mismatches = int(grounding.get("entity_mismatches") or 0)
              suffix = f"（实体差异 {mismatches} 处）" if mismatches > 0 else ""
              return f"原话核验 {verified_q}/{total_q} 通过{suffix} | 耗时 {total_sec:.1f}s"
      return f"耗时 {total_sec:.1f}s"
  ```
- **超长回答保护（FR-FS-11）**：
  - 先对正文执行字符上限截断（默认 `MAX_CARD_BODY_CHARS = 6000`）；
  - 序列化整卡 JSON 后检查 `len(json_str.encode("utf-8"))`：若超过 `26_000` 字节（低于飞书 30 KB 限制留余量），按二分/步进裁短正文并追加：
    `\n\n---\n> 回答内容较长，完整内容请前往 Web 端历史对话查看。`
- **卡片构建函数签名**：
  ```python
  def build_welcome_card() -> dict[str, Any]: ...
  def build_status_card(stage_text: str, vlm_summary: str | None = None) -> dict[str, Any]: ...
  def build_streaming_card(body_md: str, vlm_summary: str | None = None) -> dict[str, Any]: ...
  def build_error_card(title: str, message: str) -> dict[str, Any]: ...
  def build_final_answer_card(
      *,
      message_id: str | None,
      conversation_id: str | None,
      answer_md: str,
      rejected: bool,
      reject_stage: str | None,
      diagnostics: dict[str, Any],
      vlm_summary: str | None = None,
      top1_image_key: str | None = None,
      top1_label: str | None = None,
      top1_md_excerpt: str | None = None,
      source_buttons: list[dict[str, Any]] | None = None,  # [{"cite_idx": int, "label": str}]
      public_web_base_url: str = "",
      feedback_state: Literal["idle", "expand_reasons", "submitted_up", "submitted_down"] = "idle",
      feedback_reason_label: str = "",
  ) -> dict[str, Any]: ...
  ```

### 6.7 飞书 API 抽象层（`backend/app/feishu/client.py`）

```python
class FeishuApiClient(Protocol):
    async def send_card(self, chat_id: str, card: dict[str, Any]) -> str: ...          # returns message_id
    async def patch_card(self, message_id: str, card: dict[str, Any]) -> bool: ...
    async def send_text(self, chat_id: str, text: str) -> str: ...
    async def send_image(self, chat_id: str, image_key: str) -> str: ...
    async def upload_image(self, image_bytes: bytes, file_name: str = "highlight.png") -> str: ...  # returns image_key
    async def download_message_image(self, message_id: str, image_key: str, *, max_bytes: int = 10_485_760, timeout_sec: float = 15.0) -> bytes: ...
```
- `LarkApiClient` 基于 `lark_oapi.Client.builder().app_id(...).app_secret(...).build()`，内部封装：
  - `im.v1.message.create`（`receive_id_type="chat_id"`，`msg_type="interactive" | "text" | "image"`）
  - `im.v1.message.patch`（更新卡片 JSON，遇到限流或 14 天过期记录 warning 返回 `False`，不抛异常炸掉主流程）
  - `im.v1.image.create`（`image_type="message"`，`io.BytesIO(image_bytes)`）
  - `im.v1.message_resource.get`（`type="image"`，读取流式响应并严格校验累计字节数 <= `max_bytes`、`timeout=timeout_sec`）

### 6.8 消息与回调主流程服务（`backend/app/feishu/service.py`）

```python
class FeishuBotService:
    def __init__(
        self,
        settings: AppSettings,
        api_client: FeishuApiClient,
        store: FeishuStore,
        engine: RAGEngine,
        gateway: ModelGateway,
        *,
        throttle_ms: int = 350,
        render_highlight_fn: Callable[..., Awaitable[HighlightRenderResult]] = render_citation_highlight_image,
    ) -> None: ...

    async def handle_message_event(self, event: IncomingFeishuMessage) -> None: ...
    async def handle_p2p_chat_entered(self, open_id: str, chat_id: str) -> None: ...
    async def handle_card_action(self, action: IncomingCardAction) -> None: ...
```
- **流式节流与容错逻辑**：
  - 维护 `last_patch_ts` 与 `pending_text`，收到 `status` 立即刷新阶段文案；收到 `delta` 后仅当 `now - last_patch_ts >= throttle_ms / 1000.0` 时执行 `patch_card`。
  - 任意中间帧 `patch_card` 失败仅记录 warning 日志并跳过，绝不中断 `answer_stream` 消费。
  - 收到 `done` 后：
    1. 决定三态（蓝/黄/灰）与去重后的引用列表（Top-1 + 其余最多 4 条）。
    2. 先落库 `messages`（含初步 `diagnostics_json["feishu"]`），立刻 `patch_card` 发出最终正文 + 按钮 + 核验/耗时（此时用户已看到完整回答）。
    3. 若为**蓝头正常命中**且 Top-1 存在：
       - 若 Top-1 是 `.md`：已在第 2 步直接将 `top1_md_excerpt` 嵌入卡片，无需二次 patch。
       - 若 Top-1 是 PDF/PPTX/DOCX：先查 Redis 图片缓存 `feishu:img:{doc_id}:{chunk_id}:{query_hash}`；未命中则调用 `render_highlight_fn` 并 `upload_image` 写回 Redis（TTL 24h）；拿到 `image_key` 后回写 `messages.diagnostics_json["feishu"]["top1_image_key"]`，再 `patch_card` 将标黄图嵌入当前卡片。渲染失败时自动降级展示原文摘录，不影响已送达的正文。
    4. `finally` 中通过 Lua 脚本安全释放 `feishu:lock:{open_id}`。
- **卡片交互路由（`handle_card_action`）**：
  - `sample_q`：读取 `SAMPLE_QUESTIONS[idx]`，复用同用户并发锁与流式问答主链路（以 `chat_id` 和 `open_id` 发起真实问答）。
  - `new_conv`：为该 `open_id` 立即新建 `source='feishu'` 会话并发送确认文本消息“已开启新对话，请直接输入新问题。”
  - `view_source`：根据 `msg_id` 和 `cite_idx` 查 `messages` 表取对应 citation、用户原问题和回答；若是 `.md` 则发送带标题的原文摘录文本消息；否则查 Redis 缓存或现渲标黄图 -> 上传飞书 -> 先发简短页码说明文本（如 `📄 方案A.pdf P45（已标黄定位）`）再发图片消息（或发送含页码标题的轻量图片卡）。
  - `fb_up`：写入 `message_feedback(rating=1, source='feishu')`，重建终态卡（`feedback_state="submitted_up"`）并 `patch_card`。
  - `fb_down_expand`：查库重建终态卡（`feedback_state="expand_reasons"`，底部原地展开 5 个错例原因按钮）并 `patch_card`。
  - `fb_down_submit`：校验 `reason` 属于 5 枚举之一，写入 `message_feedback(rating=-1, reason_tag=reason, source='feishu')`，重建终态卡（`feedback_state="submitted_down"`，底部提示“已记录到错例监控”）并 `patch_card`。

---

## 7. `feishu_worker` 启动方式（本地与 Docker）

### 7.1 进程内部结构（`backend/app/workers/feishu_worker.py`）

1. 加载 `settings = get_settings()`。
2. 检查启动前置条件：
   - 若 `not settings.feishu_enabled`：打印 `[INFO] FEISHU_ENABLED is false, skipping feishu_worker startup.`，直接 `sys.exit(0)`。
   - 若缺少 `feishu_app_id` 或 `feishu_app_secret`：打印 `[WARN] FEISHU_ENABLED=true but credentials missing, skipping startup.`，尝试向 Redis 写入 `status="error"` 后 `sys.exit(0)`（不打印任何密钥值）。
3. 在后台守护线程启动 `worker_loop`：初始化 `init_db_pool`、`aioredis.from_url`、`ModelGateway`、`RAGEngine`、`LarkApiClient`、`FeishuStore`、`FeishuBotService`，并启动 10s 心跳任务。
4. 在主线程构造 `lark.EventDispatcherHandler.builder("", "")`：
   - `.register_p2_im_message_receive_v1(...)`
   - `.register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(...)`
   - `.register_p2_card_action_trigger(...)`
5. 启动 `lark.ws.Client(settings.feishu_app_id, settings.feishu_app_secret, event_handler=..., log_level=lark.LogLevel.INFO).start()`。
6. 捕获 `KeyboardInterrupt` / `SIGTERM`，向 `worker_loop` 调度清理（关闭心跳、关闭 `ModelGateway`、关闭 Redis、`aclose_db_pool`）。

### 7.2 本地启动命令

```powershell
# PowerShell（工作目录：F:\code\ai\MES-RAG\backend）
# 前提：ParadeDB 与 Redis 已运行，且已完成 python scripts/init_db.py 迁移
uv run python -m app.workers.feishu_worker
# 或在已激活虚拟环境内：
python -m app.workers.feishu_worker
```

### 7.3 Docker Compose 配置（`docker-compose.yml` 新增片段）

```yaml
  feishu-worker:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: mes-rag-feishu-worker
    profiles: ["feishu"]
    restart: on-failure
    env_file:
      - .env
    environment:
      DATABASE_URL: postgresql+psycopg://${POSTGRES_USER:-mesrag}:${POSTGRES_PASSWORD:-mesrag_dev_pass}@paradedb:5432/${POSTGRES_DB:-mesrag}
      REDIS_URL: redis://redis:6379/0
      FEISHU_ENABLED: ${FEISHU_ENABLED:-false}
    volumes:
      - ./storage:/app/storage
      - ./config/models.yaml:/app/config/models.yaml
    depends_on:
      paradedb:
        condition: service_healthy
      redis:
        condition: service_healthy
      db-init:
        condition: service_completed_successfully
    extra_hosts:
      - "host.docker.internal:host-gateway"
    command: ["python", "-m", "app.workers.feishu_worker"]
```

- 仅启动原系统（默认零影响）：`docker compose --profile app up -d`
- 同时启用飞书机器人：`docker compose --profile app --profile feishu up -d --build`

---

## 8. 分步实现顺序（每步可独立验证）

执行模型必须严格按以下 8 个步骤顺序推进，每步完成后跑完该步验证命令再进入下一步：

### Step 1：数据库迁移、配置项与依赖声明
- **涉及文件**：`backend/migrations/004_feishu_channel.sql`、`backend/app/core/config.py`、`.env.example`、`backend/pyproject.toml`、`Dockerfile`。
- **内容**：新增迁移 SQL；在 `AppSettings` 与 `get_settings()` 增加 6 个飞书配置项；更新 `.env.example`、`pyproject.toml`、`Dockerfile`。
- **独立验证**：
  ```powershell
  cd F:\code\ai\MES-RAG\backend
  uv run pytest tests/test_api_routes.py tests/test_gateway_and_renderer.py
  ```
  验证 `get_settings().feishu_enabled is False` 且 `repr(get_settings())` 不含 `feishu_app_secret`。

### Step 2：抽离共享预览解析 + 实现标黄图渲染与状态模块
- **涉及文件**：`backend/app/ingestion/preview.py`、`backend/app/feishu/__init__.py`、`backend/app/feishu/status.py`、`backend/app/feishu/highlight_image.py`、`backend/app/main.py`（预览辅助函数委托给 `preview.py`）。
- **内容**：抽离无 FastAPI 依赖的预览解析函数；实现 `render_citation_highlight_image`（支持 PDF/PPTX/DOCX 标黄转 PNG + 8.5MB 降级 + `.md` 文本摘录降级）；实现 `status.py`（未启用短路零 Redis 访问）。
- **独立验证**：编写并运行 `tests/test_feishu_highlight_and_api.py` 中的渲染与状态用例 + 原有 `tests/test_api_routes.py`。

### Step 3：消息解析、引用筛选与 Card JSON 2.0 构建器
- **涉及文件**：`backend/app/feishu/parser.py`、`backend/app/feishu/cards.py`。
- **内容**：实现 `text`/`image`/`post`（双结构）/命令/不支持类型解析；实现引用筛选与按页去重；实现全部 Card JSON 2.0 模板（欢迎卡、占位卡、流式卡、蓝/黄/灰终态卡、原话核验摘要、原地展开 5 错例按钮、超长回答安全截断 <=6000 字符 & <=26KB）。
- **独立验证**：编写并运行 `tests/test_feishu_cards_and_parser.py`（纯内存零外部依赖）。

### Step 4：VLM 识图提取与数据库/Redis 读写层
- **涉及文件**：`backend/app/feishu/vlm_query.py`、`backend/app/feishu/store.py`。
- **内容**：实现图片 Pillow 规范化 + `ModelGateway.chat(role="vlm_hd", scene="feishu_vlm_query")` 30 秒超时与结构化提取；实现 `FeishuStore`（活跃会话获取/30 分钟超时新建/手动新建、QA 落库及 `diagnostics_json["feishu"]` 回写、按 `message_id` 无状态读取消息与反馈、写入 `message_feedback(source='feishu')`、Redis 去重/Lua 锁/欢迎防抖/标黄图缓存）。
- **独立验证**：在 `tests/test_feishu_service.py` 中补充 `vlm_query` 与 `store` 单元测试并运行。

### Step 5：飞书 OpenAPI 封装与主流程服务
- **涉及文件**：`backend/app/feishu/client.py`、`backend/app/feishu/service.py`。
- **内容**：实现 `FeishuApiClient` Protocol 及 `LarkApiClient`；实现 `FeishuBotService` 完整事件与回调链路（私聊/白名单校验、去重、并发锁、350ms 节流刷卡、蓝/黄/灰分流、异步 Top-1 标黄图回填、无状态回调处理 6 种 `action`）。
- **独立验证**：运行完整 `tests/test_feishu_service.py`（全 Mock 飞书 API/Redis/DB/RAG/VLM）。

### Step 6：独立进程 `feishu_worker` 与 Docker Compose 集成
- **涉及文件**：`backend/app/workers/feishu_worker.py`、`docker-compose.yml`。
- **内容**：实现双事件循环 `feishu_worker`（主线程 `lark.ws.Client`，后台线程 `worker_loop`，回调 <50ms 返回 + `run_coroutine_threadsafe`，10s 心跳，未启用时 exit 0）；更新 `docker-compose.yml` 增加 `profiles: ["feishu"]` 的 `feishu-worker`。
- **独立验证**：
  - 在 `FEISHU_ENABLED=false` 环境下执行 `uv run python -m app.workers.feishu_worker`，验证 exit code 为 `0` 且无异常栈。
  - 在测试中验证事件分发器的回调包装器在 Mock `FeishuBotService` 下能立刻返回 `P2CardActionTriggerResponse` 不阻塞。

### Step 7：后端 Web API 扩展（来源区分与飞书状态）
- **涉及文件**：`backend/app/main.py`。
- **内容**：
  - `GET /health`、`GET /api/observability/stats` 增加 `feishu` 状态块；
  - `GET /api/conversations` 返回 `source`；
  - `GET /api/feedback` 支持 `source` 筛选、返回每条 `source` 与 `summary.by_source`；
  - `GET /api/feedback/export-eval` 支持可选 `source` 参数并在 `badcase_meta` 写入 `source`。
- **独立验证**：运行 `tests/test_feishu_highlight_and_api.py` 与 `tests/test_api_routes.py`。

### Step 8：前端联动改造与全量回归测试
- **涉及文件**：`frontend/src/api.ts`、`frontend/src/App.vue`、`frontend/src/components/ChatView.vue`、`frontend/src/components/OverviewView.vue`。
- **内容**：
  - `App.vue` 支持 `/?conversation_id=<uuid>` 深链直达对话；
  - `ChatView.vue` 会话列表显示 `飞书` 标签；
  - `OverviewView.vue` 显示飞书连接状态（未启用/已连接/重连中/异常）、反馈来源列与 `全部 / Web / 飞书` 筛选、导出链接透传 `source`、`sceneLabel` 补齐 `feishu_vlm_query`。
- **独立验证**：
  ```powershell
  # 1. 前端类型检查与构建
  cd F:\code\ai\MES-RAG\frontend
  npm run build
  # 2. 后端全量 pytest（FEISHU_ENABLED=false，零真实凭证）
  cd F:\code\ai\MES-RAG\backend
  uv run pytest
  ```

---

## 9. 单元测试清单（全部 Mock 飞书 API，零真实凭证依赖）

所有新增测试文件必须能在**无飞书凭证、无外网、无运行中的 Redis/ParadeDB** 条件下通过 `pytest`：

### 9.1 `backend/tests/test_feishu_cards_and_parser.py`
1. `test_parse_text_and_commands`：普通文字去空白、`帮助`/`help`/`/help` 识别为 `command_help`、`/new`/`新对话` 识别为 `command_new`。
2. `test_parse_image_and_post_dual_formats`：纯 `image` 消息、`post` 扁平格式（含图+文字）、`post` `zh_cn` 包裹格式、`post` 纯文字无图降级为 `text`、`file`/`audio`/`sticker` 识别为 `unsupported`。
3. `test_select_feishu_citations_dedupe_and_order`：按正文引用顺序优先选取 Top-1、同文档同页去重、最多返回 5 条（1+4）；近似参考模式最多返回 3 条。
4. `test_card_three_states_blue_yellow_grey`：
   - 蓝头（`direct`）：含 Top-1 图片元素、其余来源按钮、原话核验 `3/3 通过 | 耗时 2.8s`、完整反馈栏与 Web 跳转按钮；
   - 蓝头伴随 `soft_alerts(warn)`：保留蓝头与 Top-1 图，顶部展示核对提醒；
   - 黄头（`approximate_reference`）：黄色头部、顶部缺失项提示、**无**自动嵌入图片元素、有近似参考按钮；
   - 灰头越界拦截（`input_guard`/`llm_scope_check`）：灰色头部、**无**来源按钮、**无**反馈按钮；
   - 灰头低分拒答（`rerank_threshold`）：灰色头部、无来源按钮、保留 `准确`/`有问题` 反馈按钮、底部仅显示 `耗时 x.xs`。
5. `test_card_feedback_expand_and_submitted_states`：验证展开态精确包含 5 个与 `ChatView.vue` 对齐的 reason 枚举值（`not_retrieved`, `hallucination`, `wrong_citation`, `false_reject`, `incomplete`），已提交态禁用重复点击并显示“已记录到错例监控”。
6. `test_card_web_jump_button_visibility`：配置 `PUBLIC_WEB_BASE_URL` 时显示跳转 `/?conversation_id=...` 按钮，未配置或非法协议时自动隐藏。
7. `test_card_long_answer_truncation_guard`：构造 15,000 字中文长回答，验证正文截断 <=6000 字符、整卡 JSON UTF-8 字节数 <=26,000 且末尾附带 Web 端查看提示。
8. `test_welcome_card_no_real_vendor_names`：校验欢迎卡含 3 个示例问题按钮，且回调载荷为 `{"action": "sample_q", "idx": ...}`。

### 9.2 `backend/tests/test_feishu_service.py`
1. `test_group_chat_ignored_and_whitelist_denied`：群聊（`chat_type="group"`）不调用 `RAGEngine`；配置 `FEISHU_ALLOWED_OPEN_IDS` 时非白名单用户收到权限提示且不触发检索，白名单用户放行。
2. `test_event_dedup_drops_duplicate`：同一 `event_id` 投递两次，仅产生 1 次占位卡与 1 次检索。
3. `test_per_user_concurrency_lock_blocks_parallel_and_releases`：同一 `open_id` 上一条流式问答未结束时发第二条，立即收到“上一条问题还在处理中，请稍候”，首条结束后锁正常释放，后续消息恢复处理。
4. `test_text_streaming_throttle_and_top1_highlight_cache`：Mock `answer_stream` 连续产出 20 个 `delta`，验证中间 `patch_card` 被节流（远少于 20 次），结束后蓝头卡自动嵌入 Top-1 `image_key` 并写入 Redis 缓存；二次点击同一来源按钮命中缓存不重复渲染上传。
5. `test_markdown_citation_degrades_without_pdf_render`：Top-1 为 `.md` 文档时不调用 PDF 渲染，卡片中以引用块展示原文；点击其余 `.md` 按钮回复原文摘录。
6. `test_vlm_image_question_success_blurry_and_timeout`：
   - 正常报错截图 -> 占位卡“正在识别图片内容...” -> Mock `vlm_hd` 提取型号/故障码 -> 送入 `RAGEngine` -> 终态卡顶部展示“识图提取”块；
   - 模糊无关图片 -> 更新卡片提示重拍/补充文字，不调用 `RAGEngine`；
   - VLM 超时（`asyncio.TimeoutError`）-> 更新占位卡提示超时，不卡死在识图态，且释放并发锁。
7. `test_session_timeout_and_new_command`：同一用户 30 分钟内追问复用原 `conversation_id` 并带历史；超过 30 分钟自动开新会话；发 `/new` 或点击 `新对话` 按钮立即切新会话。
8. `test_stateless_callbacks_after_restart`：创建全新的 `FeishuBotService` 实例（模拟进程重启、零内存状态），分别触发 `view_source`、`fb_up`、`fb_down_expand`、`fb_down_submit`，验证均从 DB 恢复完整上下文（不丢 Top-1 图与识图摘要）并写入 `message_feedback(source='feishu')`。
9. `test_p2p_chat_entered_debounce_and_existing_user_skip`：首次进入发欢迎卡，重复进入或已有历史会话时不重复刷屏。
10. `test_unsupported_message_type_reply`：收到 `file`/`audio` 消息回复前往 Web 端上传提示。

### 9.3 `backend/tests/test_feishu_highlight_and_api.py`
1. `test_render_citation_highlight_image_real_temp_pdf`：用 `pymupdf` 动态生成临时 2 页含中文/编码文本的 PDF，调用 `render_citation_highlight_image`，断言返回 `mode == "image"`、有效 PNG 头（`\x89PNG`）、`matched_page == 2`、`hit_count > 0`。
2. `test_render_citation_highlight_image_missing_pdf_graceful_fallback`：文件缺失时返回 `mode == "failed"` 且保留 `excerpt_text`，不抛未捕获异常。
3. `test_feishu_disabled_zero_redis_and_health_status`：`FEISHU_ENABLED=false` 时调用 `GET /health` 与 `get_feishu_worker_status`，Mock `aioredis.from_url` 断言**从未被调用**，且返回 `status == "disabled"`。
4. `test_feishu_enabled_status_mapping`：Mock Redis 返回 `connected` / `reconnecting` / `None`（过期），验证状态分别映射为 `connected` / `reconnecting` / `error`。
5. `test_feedback_and_conversations_source_filter_compat`：验证 `GET /api/feedback`、`GET /api/feedback/export-eval`、`GET /api/conversations` 的路由参数与返回结构兼容 `source` 字段及筛选。

---

## 10. 验收对照表（对应需求文档第 8 节 7 条）

| 序号 | 需求验收项 | 自动化验证（不依赖真实飞书凭证） | 联调/人工端到端验证（配置测试应用凭证后） |
| :--- | :--- | :--- | :--- |
| **1** | **关闭时零影响**：`FEISHU_ENABLED=false` 时 Web 与 `pytest` 全正常，监控页显示“未启用” | `FEISHU_ENABLED=false uv run pytest` 全绿；`test_feishu_disabled_zero_redis_and_health_status` 断言零 Redis 调用；`python -m app.workers.feishu_worker` exit code 0；`npm run build` 通过 | 打开 Web 端监控概览页，确认飞书连接状态卡显示“未启用”，资料库/问答/笔记/设置功能正常 |
| **2** | **私聊文字流式问答**：1 秒内占位卡、阶段切换、流式刷正文、蓝/黄/灰三态、核验与耗时 | `test_card_three_states_blue_yellow_grey`、`test_text_streaming_throttle_and_top1_highlight_cache` | 飞书私聊分别提问：命中问题（蓝头+核验+耗时）、近似故障码/期数（黄头+顶部缺失提示）、闲聊/越界与无依据问题（灰头） |
| **3** | **标黄原页图（方式 B）与降级**：蓝头自动贴 Top-1 标黄图，其余按钮按需出图且命中缓存；`.md` 降级；黄头不自动贴图 | `test_render_citation_highlight_image_real_temp_pdf`、`test_text_streaming_throttle_and_top1_highlight_cache`、`test_markdown_citation_degrades_without_pdf_render` | 命中 PDF/PPTX/DOCX 确认卡片直接展示带黄标的 Top-1 原页；点击其余来源按钮发图，二次点击日志确认命中 Redis 缓存；命中 `.md` 展示原文摘录无报错 |
| **4** | **截图/拍照 VLM 提问**：占位识图 -> 提取信息检索回答；模糊图友好提示 | `test_vlm_image_question_success_blurry_and_timeout` | 私聊发送含故障码/型号的清晰截图，验证顶部显示“识图提取”并返回带标黄图答案；发送模糊纯色/无关照片，验证提示重拍且不编造答案 |
| **5** | **会话与 Web 端打通**：追问继承上下文、`/new`/按钮/30 分钟重置、Web 历史带 `飞书` 标签、链接直达 | `test_session_timeout_and_new_command`、`test_card_web_jump_button_visibility`、`test_feedback_and_conversations_source_filter_compat` | 飞书连续追问后发 `/new` 或点 `新对话` 确认上下文重置；打开 Web 问答页左侧确认带 `飞书` 标签且可点角标右侧高亮预览；点击卡片 `在 Web 端查看` 直达该对话 |
| **6** | **反馈收集与来源区分**：点击 `准确`/`有问题`+5 标签落库 `source='feishu'`；监控页筛选与导出；重启后旧卡按钮生效 | `test_card_feedback_expand_and_submitted_states`、`test_stateless_callbacks_after_restart`、`test_feedback_and_conversations_source_filter_compat` | 卡片点 `有问题` -> 选标签 -> 提示“已记录到错例监控”；重启 `feishu_worker` 后点击旧卡来源按钮与反馈按钮确认仍有效；Web 监控页按 `飞书`/`Web` 筛选并导出 JSON |
| **7** | **并发、去重与权限**：连发并发提示、重复事件去重、群聊忽略、白名单拦截、监控页状态准确 | `test_group_chat_ignored_and_whitelist_denied`、`test_event_dedup_drops_duplicate`、`test_per_user_concurrency_lock_blocks_parallel_and_releases`、`test_feishu_enabled_status_mapping` | 连续快发两条问题验证第二条提示请稍候；将机器人拉入测试群发消息确认不触发检索；配置 `FEISHU_ALLOWED_OPEN_IDS` 验证非白名单拦截；启停 `feishu_worker` 观察监控页状态在“已连接”与“异常”间切换 |
