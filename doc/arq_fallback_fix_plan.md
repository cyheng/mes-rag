# ARQ 异步队列降级机制审计核对与修复方案

- 适用范围：MES-RAG 后端异步任务分发（`parse_queue` / `ai_queue`）、容器编排与可观测性
- 编写目标：核对审计结论并输出可直接落地的工程修复清单（供实施阶段直接按文件执行，本阶段不改代码）
- 架构约束：所有后端改动严格遵循 [AGENTS.md](../AGENTS.md) 三层边界（SQL 只写进 `app/repositories/`，领域异常在 `app/api/` 映射为 HTTP 状态码，响应使用 `app/schemas/` Pydantic DTO，日志统一 `app.core.logging.get_logger(__name__)`）

---

## 一、审计结论逐条核对

先纠正一处代码重构后的文件位置差异：后端完成分层重构后，`_upload_parse_lock`、`_shared_parser`、`process_uploaded_batch` 仍在 `backend/app/api/deps.py`，但 **`is_arq_worker_alive` 与 `try_enqueue_arq_job` 已迁至 `backend/app/workers/progress.py`**，不再位于 `deps.py`。

### 1. 逐条核对总表

| 审计项 | 核对结论 | 代码证据（当前仓库路径与行号） | 补充说明 / 细节修正 |
| :--- | :---: | :--- | :--- |
| **1. 故障隔离失效** | **属实** | - `backend/app/workers/parse_worker.py:76-81`：`WorkerSettings` 配置 `queue_name="parse_queue"`、`max_jobs=1`、`health_check_interval=15`、`health_check_key="arq:health-check:parse_queue"`。<br>- `backend/app/workers/progress.py:26-40`：`is_arq_worker_alive` 查 Redis 心跳键（1.5s 超时），键过期或 Redis 异常均返回 `False`。<br>- `backend/app/workers/progress.py:58-65`：`auto` 模式下 `not alive` 直接返回 `None`。<br>- `backend/app/api/documents.py:236-239`、`backend/app/api/document_viewer.py:288-297`、`backend/app/api/tasks.py:165-174`：返回 `None` 后把 `process_uploaded_batch` 塞进 FastAPI `BackgroundTasks`。<br>- `backend/app/api/deps.py:113-125`：在 Web 进程内懒加载常驻 `_shared_parser = LocalDoclingParser(...)`。 | 细节补充：当前默认配置 `docling_device="cpu"`、`docling_do_ocr=False`（`backend/app/core/config.py:18-23`），主要风险是 **HTTP 进程吃掉 1.7–3.4 GB 常驻内存且不释放 + 4 线程 CPU 抢占**，拖垮问答与预览；若用户改为 `cuda` 或开 OCR，则会同时打满显存。另外 ARQ 心跳 TTL 实测只有 `health_check_interval + 1 = 16s`，`parse_worker` OOM 重启加载 Docling 的窗口极易触发该降级。 |
| **2. 多进程 Web 部署下进程内锁防不住并发 OOM** | **属实** | - `backend/app/api/deps.py:30-31`：`_upload_parse_lock = asyncio.Lock()`，`_shared_parser = None`。<br>- `backend/app/api/deps.py:112-125`：`async with _upload_parse_lock` 仅限单个 Python 事件循环 / 单进程互斥。 | 现状补充：`Dockerfile:89` 目前默认单进程 `uvicorn app.main:app` 启动，单 worker 下锁有效；但只要生产开启 `--workers N` / Gunicorn 多 worker / 多副本，每个 Web 进程都会各自初始化一套 `LocalDoclingParser` 并发解析，跨进程完全拦不住。 |
| **3. 掩盖 Worker 掉线、丢任务** | **属实（且更严重）** | - `backend/app/workers/progress.py:33-34, 61-65`：心跳失败或 Redis 异常直接 `return False` / `return None`，**连一行 `logger.warning` 都没有**（也违反 `AGENTS.md` 禁止无日志吞异常的约定）。<br>- `backend/app/api/documents.py:241-248`、`backend/app/api/document_viewer.py:248-254, 298-304`、`backend/app/api/tasks.py:95-100, 176-181`：降级后仍返回 HTTP **200**，仅 JSON 字段 `dispatch_mode="in_process_fallback"`。<br>- `frontend/src/App.vue:214-215, 249, 432-433`：前端完全忽略 `dispatch_mode`，重试时甚至直接弹窗“已重新加入解析队列”。<br>- `backend/app/main.py:82-96` 与 `backend/app/api/observability.py:19-83`：`/health` 和监控接口只返回静态配置 `arq_dispatch_mode` 和飞书状态，**完全不暴露 ARQ Worker 存活状态**。 | 任务丢失放大效应：`BackgroundTasks` 存在 FastAPI 内存中，服务重启即全丢；而数据库中 `async_jobs` 记录会永久停留在 `queued` 或 `running`，偏偏重试接口 `backend/app/api/tasks.py:65` 限制 `status != "failed"` 拒绝重试，导致卡死任务连界面重试都点不了。 |
| **4. 批量循环半截分裂** | **属实（且还有同类接口）** | - `backend/app/api/documents.py:213-241`：在 `for fp, cat, rel_str, job_id in saved_items:` 循环内**逐文件**调用 `try_enqueue_arq_job`。<br>- `backend/app/workers/progress.py:62, 66`：每次调用都会重新建一次心跳 Redis 连接 + 一次 ARQ pool 连接（10 个文件建拆 20 次连接）。若第 4 个文件时心跳过期或超时，前 3 个进 Redis，后 7 个进 `fallback_items` 塞给 HTTP 进程。<br>- `backend/app/api/documents.py:241`：分裂发生时整个响应笼统返回 `in_process_fallback`，掩盖前 3 个已入队。 | 额外发现：`backend/app/api/tasks.py:194-218` 的批量重试接口 `retry_all_failed_tasks_api` 逐条调用 `_retry_single_task_impl`，存在**一模一样的半截分裂问题**，且降级时会塞入 N 个独立的单文件 `BackgroundTasks`。 |
| **5. 配置与共用范围核对** | **属实** | - `backend/app/core/config.py:69, 137-139`：已有 `ARQ_DISPATCH_MODE`（`auto \| always \| disabled`），代码默认 `auto`。<br>- `docker-compose.yml:66`：`backend` 容器明明与 `parse-worker`（L84-110）、`ai-worker`（L112-136）同在 `app` profile，却仍写着 `ARQ_DISPATCH_MODE: ${ARQ_DISPATCH_MODE:-auto}`。<br>- `.env.example:15-16`：注释默认 `# ARQ_DISPATCH_MODE=auto`，未提示生产切 `always`。<br>- `backend/app/api/document_viewer.py:215-304`（`trigger_doc_vlm_reingest`）与 `backend/app/api/tasks.py:55-181`（`_retry_single_task_impl`）确实共用 `try_enqueue_arq_job` + 静默降级逻辑。 | 见下方“核对中顺带发现的 4 个关联隐患”。 |

### 2. 核对中顺带发现的 4 个关联隐患（本方案一并修掉）

1. **配置拼写错误会静默打开降级**（`backend/app/core/config.py:137-139`）：环境变量写成 `ARQ_DISPATCH_MODE=alway`（少个 `s`）时，代码静默回退成 `"auto"`，没有任何报错或日志。生产上极其危险。
2. **`always` 模式下 Redis 挂了会留下大量孤儿 `queued` 任务且直接 500**：
   - `documents.py:193-208`、`document_viewer.py:228-234, 257-272` 先写库生成 `async_jobs(status='queued')`，再调 `try_enqueue_arq_job`。Redis 挂掉时抛出未捕获的底层异常变 HTTP 500，而数据库里已留下一堆永远不会被消费的 `queued` 僵尸任务（上传文件也残留在 `storage/uploads/`）。
   - `tasks.py:81, 148` 更糟：重试前先把 `failed` 改回 `queued`，Redis 失败后任务从“可重试的 `failed`”变成“永远卡死的 `queued`”。
   - 另外 ARQ `RedisSettings.from_dsn()` 默认 `conn_retries=5, conn_retry_delay=1`，Redis 挂掉时 API 请求会白白卡住 5–6 秒才报错。
3. **`POST /api/documents/ingest-local` 绕过了统一分发层**（`backend/app/api/documents.py:251-324`）：直接裸调 `create_pool` + `enqueue_job`，既没做超时/异常转 HTTP 503，也没处理中途失败的孤儿任务，也没提示 Worker 是否在线。
4. **Docker 中 `parse-worker` / `ai-worker` 的容器健康检查是坏的**：`Dockerfile:86-87` 写死了 `HEALTHCHECK CMD curl -fsS http://127.0.0.1:8000/health`，而 `docker-compose.yml` 里 `parse-worker`（L84）和 `ai-worker`（L112）没有覆盖 `healthcheck`。这两个 Worker 不监听 8000 端口，导致容器在 `docker ps` 中长期显示 `unhealthy`。

---

## 二、方案设计与核心工程决策

一句话目标：**生产/容器环境彻底禁止 Web 进程替 Worker 干重活（任务只进 Redis，Redis 挂了立刻 503 报错暴露，Worker 暂时重启时任务留在队列排队并明确告警）；本地单终端开发继续零折腾，但降级必须打日志、带告警、整批一致、绝不静默。**

### 决策 1：各环境 `ARQ_DISPATCH_MODE` 默认值与校验策略

| 部署方式 | 默认值 | 理由 |
| :--- | :---: | :--- |
| **`Dockerfile` ENV & `docker-compose.yml`（生产 / 容器）** | **`always`** | 容器化部署明确配有独立的 `redis`、`parse-worker`、`ai-worker`（或 K8s 独立 Deployment）。无论用户用 `docker compose --profile app up` 还是单独部署镜像，默认必须走 `always`，彻底切断 Web 进程内跑 Docling 的路径。 |
| **本地直接运行源码（`config.py` 默认值）** | **`auto`** | `README.md:173-189` 的本地开发流程是 `docker compose up -d`（只起 ParadeDB + Redis，不起 worker）+ 单终端 `uv run uvicorn app.main:app --reload`。保留 `config.py` 默认 `auto`，开发者不需要为了改一行问答代码额外开两个 worker 终端；想完全跳过 Redis 心跳检查可在 `.env` 设 `ARQ_DISPATCH_MODE=disabled`。 |
| **非法环境变量值（如 `alway`）** | **启动即报错（`ValueError`）** | 废除“非法值静默回退 `auto`”。只要设置了 `ARQ_DISPATCH_MODE` 且不在 `("auto", "always", "disabled")` 内，启动阶段直接 fail-fast 抛异常，杜绝配置拼错导致生产偷开降级。 |
| **启动日志提示** | **必打日志** | `app/main.py` `lifespan` 启动时记录当前 `arq_dispatch_mode`；若为 `auto`，明确输出 `logger.warning` 提醒“仅限本地开发，生产请设 `ARQ_DISPATCH_MODE=always`”。 |

### 决策 2：三种模式在不同故障下的精确行为（告别静默 200）

| 模式 | Redis 正常 + Worker 在线 | Redis 正常 + Worker 离线 / 重启中 | Redis 不可达 / 入队失败 |
| :--- | :--- | :--- | :--- |
| **`always`**（生产默认） | 整批入队 Redis，返回 **HTTP 200**，`dispatch_mode="arq_parse_queue"`（或 `"arq_ai_queue"`），`degraded=False`，`warning=None`。 | **仍然整批入队 Redis！绝不降级进 Web 进程！**（队列的核心价值就是解耦，Worker OOM 重启 20 秒恢复后自动消费积压任务，不丢上传。）<br>但**不能静默**：<br>1. 后端打 `logger.warning`；<br>2. 响应体返回 `degraded=False` + 非空中文 `warning`（如“任务已进入 Redis 队列，但当前未检测到 parse_queue Worker 心跳，将在 Worker 恢复后自动处理”）；<br>3. 响应头带 `X-Dispatch-Mode: arq_parse_queue` 和 `X-Dispatch-Warning: worker_offline_queued`（**注意响应头只放纯 ASCII 码值，中文放 JSON body，避免 Starlette latin-1 编码报错**）。 | **直接暴露故障，绝不降级、绝不返回 200！**<br>1. 后端打 `logger.error`（含异常栈）；<br>2. 抛出领域异常 `QueueUnavailableError`，API 层统一映射为 **HTTP 503 Service Unavailable**（附清晰中文 `detail`）；<br>3. **清理/回滚任务状态**：若整批 0 条入队，删除刚插入的 `async_jobs` 记录（上传接口顺便清理 `batch_dir`）；若重试接口失败，将任务恢复为 `status='failed'`；若中途部分入队失败，把未入队的任务标记 `status='failed', stage='enqueue_failed'`，绝不留 `queued` 僵尸任务。 |
| **`auto`**（本地开发默认） | 同上，整批入队 Redis（**心跳只查 1 次，复用同一个 Redis 连接池**）。 | **整批统一降级**到进程内执行，但**彻底取消静默**：<br>1. 后端必打 `logger.warning`（含队列名、原因、文件数、PID）；<br>2. 响应体返回 `dispatch_mode="in_process_fallback"`、`degraded=True`、非空中文 `warning`；<br>3. 响应头带 `X-Dispatch-Mode: in_process_fallback`、`X-Dispatch-Degraded: true`、`X-Dispatch-Warning: in_process_fallback`；<br>4. `async_jobs.detail_json` 写入 `dispatch_mode` 与 `degraded: true` 便于事后溯源；<br>5. 前端 Toast 显式提示已降级，不再假装“已加入解析队列”。 | 若查心跳或建立连接阶段就失败（0 条入队）：记 `logger.warning`（**含异常详情，不再静默吞错**），整批降级到进程内执行并返回 `degraded=True` + `warning`。<br>若已成功入队一部分后 Redis 中途断开：**禁止把后半批悄悄塞进 Web 进程造成分裂**，将未入队任务标 `failed` 并抛 `QueueUnavailableError` 返回 HTTP 503。 |
| **`disabled`**（本地纯单进程调试） | 不连 Redis，整批直接进程内执行，`dispatch_mode="in_process_disabled"`，`degraded=False`，`warning=None`，打 `logger.info`。 | 同左。 | 同左。 |

> **防线兜底（Defense-in-Depth）**：在 `backend/app/api/deps.py` 的 `process_uploaded_batch` 和 `run_lightweight_vlm_backfill` 入口处加一层硬校验——只要 `settings.arq_dispatch_mode == "always"`，直接打 `logger.error` 并抛 `RuntimeError("In-process fallback is forbidden when ARQ_DISPATCH_MODE=always")`。防止以后任何人新写接口不小心在生产调用了进程内解析。

### 决策 3：批量上传与批量重试的一致性（抽象统一分发器）

新增独立模块 `backend/app/workers/dispatcher.py`（约 200 行，职责单一，不把 `progress.py` 撑胖），统一承接全部 4 个入口的入队与 Worker 探测：

1. **整批一次决策**：引入 `BatchJobSpec` + `dispatch_arq_jobs(queue_name, jobs, settings)`，一批 10 个文件（或 50 个失败任务按队列分组后）**只做一次分发决策、只开一次 ARQ Redis 连接池**（10 文件从原来的 20 次建拆连接降为 1 次！）。
2. **心跳顺带检测，零额外连接**：在 `always` 模式下，打开 ARQ Redis pool 后，直接复用同一个 `redis_pool.exists(...)` 检查一次心跳即可判断 Worker 是否在线，不额外创建 `aioredis` 客户端。
3. **API 快速失败超时**：新增 `get_arq_dispatch_redis_settings(settings)`，在 `RedisSettings.from_dsn()` 基础上设 `conn_timeout=2, conn_retries=1, conn_retry_delay=0`，保证 Redis 挂掉时 HTTP 接口 2 秒内返回 503，而不是傻等 6 秒。Worker 进程自身仍用 `get_arq_redis_settings()` 保留默认重试。
4. **覆盖全部 4 个调用点**：
   - `POST /api/documents/upload`（`documents.py`）：整批一次 `dispatch_arq_jobs("parse_queue", ...)`。
   - `POST /api/documents/ingest-local`（`documents.py`）：走 `dispatch_arq_jobs("parse_queue", ..., force_always=True)`，同样获得快速 503、孤儿任务防护和 Worker 离线告警（本地目录批量导入永远不应进 Web 进程）。
   - `POST /api/documents/{doc_id}/run-vlm`（`document_viewer.py`）：`ai_queue` 和 `parse_queue` 两条分支统一走 `dispatch_arq_job(...)`。
   - `POST /api/tasks/{job_id}/retry` 与 `POST /api/tasks/retry-failed`（`tasks.py`）：单条走 `dispatch_arq_job(...)`；批量重试先校验并按 `parse_queue` / `ai_queue` 分组，每个队列只调一次 `dispatch_arq_jobs(...)`（降级时同一队列的失败任务合并成一次 `process_uploaded_batch`）。
5. **向后兼容旧函数**：`progress.py` 保留 `is_arq_worker_alive` 和 `try_enqueue_arq_job` 作为薄封装（并在异常时补齐 `logger.warning`），避免任何离线脚本或外部引用报错。

### 决策 4：健康检查与可观测性（暴露 Worker 存活 + 队列积压）

参考仓库已有的飞书状态方案（`backend/app/feishu/status.py` + `/health` + `/api/observability/stats` + `OverviewView.vue`）：

1. **`get_arq_workers_status(settings)`**（放在 `backend/app/workers/dispatcher.py`）：
   - 当 `arq_dispatch_mode == "disabled"` 时，**零 Redis I/O**，直接返回 `overall="disabled"`, `redis_ok=None`，两个队列均为 `status="disabled"`。
   - 否则打开 1 个短超时（`socket_connect_timeout=1.0, socket_timeout=1.0`）Redis 客户端，用 **1 次 Redis pipeline** 同时查询：
     - `GET arq:health-check:parse_queue` + `GET parse_queue:health-check` + `ZCARD parse_queue`
     - `GET arq:health-check:ai_queue` + `GET ai_queue:health-check` + `ZCARD ai_queue`
   - 返回结构（对应 Pydantic DTO `ArqWorkersStatusDTO`）：
     ```json
     {
       "dispatch_mode": "always",
       "overall": "healthy",        // healthy | degraded | disabled
       "redis_ok": true,
       "parse_queue": {
         "queue_name": "parse_queue",
         "status": "alive",         // alive | offline | redis_error | disabled
         "alive": true,
         "queued_jobs": 0,
         "detail": "Dec-17 10:20:30 j_complete=5 j_failed=0 j_retried=0 j_ongoing=0 queued=0"
       },
       "ai_queue": {
         "queue_name": "ai_queue",
         "status": "alive",
         "alive": true,
         "queued_jobs": 0,
         "detail": "..."
       }
     }
     ```
   - `overall` 判定规则：`disabled` -> `"disabled"`；`redis_ok=True` 且两个队列均 `alive=True` -> `"healthy"`；其余（Redis 异常或任意队列离线）-> `"degraded"`。
2. **`GET /health` 关键设计原则（不引发级联重启）**：
   - `/health` **保持返回 HTTP 200 且顶层 `status="ok"`**，新增 `workers: ArqWorkersStatusDTO` 字段（且用 `asyncio.gather` 并发查询 `get_feishu_worker_status` 和 `get_arq_workers_status`，总最坏超时 ≤ 1s，不超 `Dockerfile` 5s 限制）。
   - **为什么 Worker 挂了 `/health` 不返回 503？** 因为 `Dockerfile:86` 把 `/health` 用作 `backend` 容器的 liveness 探针。如果 `parse-worker` OOM 重启时让 `backend` 的 `/health` 变 503，Docker/K8s 会把还能正常问答的 `backend` 也杀掉重启，反而制造级联故障！外部监控告警只需监控 `workers.overall != "healthy"` 或 `workers.parse_queue.alive == false` 即可。
3. **`GET /api/observability/stats` + 前端监控页**：
   - 在 `ObservabilityStatsResponse` 中新增 `workers: ArqWorkersStatusDTO`，前端 `OverviewView.vue` 在飞书状态卡片旁增加「异步解析队列状态（ARQ）」卡片，直观显示当前模式、`parse_queue` / `ai_queue` 在线/离线状态和排队数。
4. **修复 Docker Worker 容器自身健康检查**：
   - **注意踩坑点**：不要用 `arq --check app.workers.parse_worker.WorkerSettings`！因为导入 `parse_worker` 会触发 `docling_parser.py` 顶层导入 `docling` + `torch`，每 20 秒起一个进程导一次 PyTorch 极耗内存和 CPU。
   - 改为极轻量的 `redis` 单行探活脚本（只导入 `redis`，耗时 ~30ms、内存 ~15 MB），并且给 `parse-worker` 设置 `start_period: 60s`（兼容冷启动加载 Docling 模型时间）。

---

## 三、具体改动清单（文件级，可直接执行）

按依赖方向从底向上实施：**基础设施配置 -> 数据层 Repository -> 分发与状态层 -> Schema DTO -> API 路由与入口 -> 容器与文档 -> 前端提示与监控 -> 单元测试**。

### 1. 配置与基础设施层

- **`backend/app/core/config.py`**
  - 修改 `get_settings()` 第 137–139 行：
    - 当 `ARQ_DISPATCH_MODE` 未设置或为空时，保持默认 `"auto"`（保障本地源码单终端开发）。
    - 当设置了非空值且不在 `("auto", "always", "disabled")` 时，**不再静默回退 `"auto"`**，改为抛出 `ValueError(f"Invalid ARQ_DISPATCH_MODE={arq_mode!r}; expected one of: auto, always, disabled")`。

### 2. 数据层（Repository，唯一允许写 SQL 的地方）

- **`backend/app/repositories/task_repository.py`**
  - 新增 4 个批量/回滚辅助函数（均使用 `db_connection(dsn, autocommit=True)`，不依赖 `fastapi`）：
    1. `set_arq_job_ids_batch(dsn: str, pairs: list[tuple[str, str]]) -> None`：在单事务内批量更新 `UPDATE async_jobs SET arq_job_id = %s, updated_at = now() WHERE id = %s`（减少 N 次 DB 往返）。
    2. `delete_jobs(dsn: str, job_ids: list[str]) -> None`：若 `job_ids` 非空，执行 `DELETE FROM async_jobs WHERE id = ANY(%s::uuid[])`（用于 0 条入队时清理刚创建的孤儿记录）。
    3. `mark_jobs_failed(dsn: str, job_ids: list[str], error_message: str, stage: str = "enqueue_failed") -> None`：将指定任务标记为 `status = 'failed', stage = %s, progress_pct = 0, error_message = %s, updated_at = now()`（用于中途入队失败或重试入队失败回滚）。
    4. `update_jobs_dispatch_meta(dsn: str, job_ids: list[str], dispatch_mode: str, degraded: bool) -> None`：批量合并 `detail_json = COALESCE(detail_json, '{}'::jsonb) || %s::jsonb`，记录 `{"dispatch_mode": ..., "degraded": ...}` 便于任务列表排障。

### 3. Worker 分发与健康探测层

- **新增 `backend/app/workers/dispatcher.py`**（约 200–240 行，严格不导入 `fastapi`）
  - 定义常量与类型：
    - `KNOWN_QUEUES = ("parse_queue", "ai_queue")`
    - `class QueueUnavailableError(RuntimeError)`：携带 `queue_name: str`、`enqueued_job_ids: list[str]`、`failed_job_ids: list[str]` 属性，供 API 层精准清理/回滚并映射为 HTTP 503。
    - `@dataclass(frozen=True) class BatchJobSpec`：`job_id: str`, `func_name: str`, `args: tuple[Any, ...]`。
    - `@dataclass(frozen=True) class DispatchResult`：`dispatch_mode: str`, `enqueued_map: dict[str, str]`, `degraded: bool = False`, `warning: str | None = None`, `warning_code: str | None = None`（纯 ASCII 供响应头使用，如 `"worker_offline_queued"` / `"in_process_fallback"`）, `worker_alive: bool | None = None`；提供只读属性 `use_in_process -> bool`（`not self.enqueued_map and self.dispatch_mode.startswith("in_process_")`）。
  - 实现函数：
    1. `get_arq_dispatch_redis_settings(settings: AppSettings | None = None) -> RedisSettings`：基于 `RedisSettings.from_dsn(s.redis_url)`，显式设 `conn_timeout=2, conn_retries=1, conn_retry_delay=0`。
    2. `check_arq_worker_alive(queue_name: str, settings: AppSettings | None = None) -> tuple[bool, str]`：检查 `worker_health_key(queue_name)` 与旧键 `f"{queue_name}:health-check"`；捕获异常时**必须调用 `logger.warning(...)`**，返回 `(False, f"redis unavailable: {exc}")`。
    3. `dispatch_arq_jobs(queue_name: str, jobs: list[BatchJobSpec], *, settings: AppSettings | None = None, force_always: bool = False) -> DispatchResult`：
       - 若 `not jobs` 直接返回空结果。
       - 确定有效模式 `mode = "always" if force_always else s.arq_dispatch_mode`。
       - `mode == "disabled"`：打 `logger.info`，返回 `dispatch_mode="in_process_disabled", degraded=False`，不连 Redis。
       - `mode == "auto"`：
         - **整批只查一次** `alive, reason = await check_arq_worker_alive(queue_name, s)`。
         - `not alive` -> 打 `logger.warning`，批量写入 `update_jobs_dispatch_meta(..., "in_process_fallback", True)`，返回 `dispatch_mode="in_process_fallback", degraded=True, warning=..., warning_code="in_process_fallback", worker_alive=False`。
         - `alive` -> 尝试开 1 个 `create_pool(get_arq_dispatch_redis_settings(s))`；若 `create_pool` 阶段就失败（0 条入队）-> 打 `logger.warning`，整批降级返回 `in_process_fallback`；若建连成功则循环入队全部 `jobs`，全部成功后批量调用 `set_arq_job_ids_batch` 并返回 `dispatch_mode=f"arq_{queue_name}", degraded=False, worker_alive=True`；若循环中途入队抛错 -> 打 `logger.error` 并抛 `QueueUnavailableError`（绝不半截降级分裂）。
       - `mode == "always"`：
         - 开 1 个 `create_pool(get_arq_dispatch_redis_settings(s))`；建连失败打 `logger.error` 并抛 `QueueUnavailableError(..., enqueued_job_ids=[], failed_job_ids=[j.job_id for j in jobs])`。
         - 在**同一个 `redis_pool`** 上执行 `alive = bool(await redis_pool.exists(worker_health_key(queue_name), f"{queue_name}:health-check"))`（容错包一层 `try/except`，不因探测阻塞入队）。
         - 循环入队全部 `jobs`；中途异常时打 `logger.error` 并抛 `QueueUnavailableError`（准确附带已入队与未入队 `job_id` 列表）。
         - 全部入队后调 `set_arq_job_ids_batch`。
         - 若 `not alive`：打 `logger.warning`，返回 `dispatch_mode=f"arq_{queue_name}", degraded=False, warning=f"任务已进入 Redis {queue_name} 队列，但当前未检测到对应 Worker 心跳，将在 Worker 启动或恢复后自动处理", warning_code="worker_offline_queued", worker_alive=False`。
         - 若 `alive`：返回 `dispatch_mode=f"arq_{queue_name}", degraded=False, warning=None, warning_code=None, worker_alive=True`。
    4. `dispatch_arq_job(queue_name: str, func_name: str, *args: Any, job_id: str, settings: AppSettings | None = None, force_always: bool = False) -> DispatchResult`：单任务便捷封装，内部委托 `dispatch_arq_jobs`。
    5. `get_arq_workers_status(settings: AppSettings | None = None) -> dict[str, Any]`：按决策 4 实现单次 pipeline 探测 `parse_queue` 与 `ai_queue` 的心跳值与 `ZCARD` 排队数；`disabled` 零 Redis I/O；异常必记 `logger.warning`。
- **`backend/app/workers/progress.py`**
  - 将 `is_arq_worker_alive` 与 `try_enqueue_arq_job` 改为委托 `app.workers.dispatcher`（保留兼容签名，且确保 `is_arq_worker_alive` 异常不再无日志吞错）。
  - 保留 `worker_health_key`、`get_arq_redis_settings`、`create_job_record`、`acreate_job_record`、`emit_job_progress`、`JobProgressReporter` 不动。

### 4. Schema DTO 层（全部向后兼容）

- **`backend/app/schemas/common.py`**
  - 新增 `ArqQueueStatusDTO`（`queue_name: str`, `status: str`, `alive: bool`, `queued_jobs: int = 0`, `detail: str = ""`）。
  - 新增 `ArqWorkersStatusDTO`（`dispatch_mode: str`, `overall: str`, `redis_ok: bool | None = None`, `parse_queue: ArqQueueStatusDTO`, `ai_queue: ArqQueueStatusDTO`）。
  - `HealthResponse` 新增字段：`workers: ArqWorkersStatusDTO`。
- **`backend/app/schemas/observability.py`**
  - `ObservabilityStatsResponse` 新增字段：`workers: ArqWorkersStatusDTO`。
- **`backend/app/schemas/documents.py`**
  - `DocumentUploadResponse` 新增可选字段：`degraded: bool = False`、`warning: str | None = None`。
  - `RunVlmResponse` 新增可选字段：`degraded: bool = False`、`warning: str | None = None`。
  - `LocalIngestResponse` 新增可选字段：`dispatch_mode: str = "arq_parse_queue"`、`warning: str | None = None`。
- **`backend/app/schemas/tasks.py`**
  - `TaskRetryResponse` 新增可选字段：`degraded: bool = False`、`warning: str | None = None`。
  - `TaskRetryAllResponse` 新增可选字段：`dispatch_mode: str = "none"`、`degraded: bool = False`、`warning: str | None = None`。

### 5. API 适配层与入口（`app/api/` & `app/main.py`）

- **`backend/app/api/deps.py`**
  - 引入 `logger = get_logger(__name__)` 与 `os`。
  - 更新 `_upload_parse_lock` 注释，明确说明仅用于单进程本地开发兜底，多进程部署不可依赖它。
  - 在 `process_uploaded_batch` 和 `run_lightweight_vlm_backfill` 开头增加防线检查：
    - 若 `settings.arq_dispatch_mode == "always"`，记录 `logger.error(...)` 并直接 `raise RuntimeError("In-process fallback is forbidden when ARQ_DISPATCH_MODE=always")`。
    - 否则记录 `logger.warning("Running %d job(s) in-process (pid=%d, arq_dispatch_mode=%s)", ...)`。
  - 新增一个小工具函数 `apply_dispatch_headers(response: Response, result: DispatchResult) -> None`（写入 `X-Dispatch-Mode`、按需写入 `X-Dispatch-Degraded: true` 和纯 ASCII `X-Dispatch-Warning`），供 `documents.py` / `document_viewer.py` / `tasks.py` 共用，避免重复粘贴。
- **`backend/app/api/documents.py`**
  - `upload_documents`（L146–248）：
    - 函数签名增加 `response: Response`。
    - 删除逐文件 `try_enqueue_arq_job` 循环，构造 `specs: list[BatchJobSpec]` 后一次性调用 `await dispatch_arq_jobs("parse_queue", specs, settings=settings)`。
    - 捕获 `QueueUnavailableError as exc`：
      - 若 `len(exc.failed_job_ids) == len(saved_items)`（整批未入队）：`await run_db(task_repo.delete_jobs, settings.psycopg_dsn, exc.failed_job_ids)` 并清理 `batch_dir`（`shutil.rmtree(batch_dir, ignore_errors=True)`）。
      - 否则（中途部分失败）：`await run_db(task_repo.mark_jobs_failed, settings.psycopg_dsn, exc.failed_job_ids, str(exc))`。
      - 抛出 `HTTPException(status_code=503, detail=str(exc))`。
    - 若 `result.use_in_process`：将**整批** `saved_items` 交给一次 `background_tasks.add_task(process_uploaded_batch, saved_items, ...)`。
    - 调用 `apply_dispatch_headers(response, result)` 并返回带 `dispatch_mode` / `degraded` / `warning` 的 `DocumentUploadResponse`。
  - `enqueue_local_ingest`（L251–324）：
    - 函数签名增加 `response: Response`。
    - 移除直接导入的 `from arq import create_pool` 和裸 `enqueue_job` 循环，改为统一构造 `BatchJobSpec` 后调 `await dispatch_arq_jobs("parse_queue", specs, settings=settings, force_always=True)`。
    - 捕获 `QueueUnavailableError as exc` 按与 `upload_documents` 相同策略清理/标记 `async_jobs`（注意：**本地目录导入不能删除用户的原始源文件！只清 DB 记录**），抛出 `HTTPException(status_code=503, detail=str(exc))`。
    - 调用 `apply_dispatch_headers(response, result)` 并返回带 `dispatch_mode` / `warning` 的 `LocalIngestResponse`。
- **`backend/app/api/document_viewer.py`**
  - `trigger_doc_vlm_reingest`（L215–304）：
    - 函数签名增加 `response: Response`。
    - `cur_status == "ready"`（`ai_queue`）与非 `ready`（`parse_queue`）两条分支都改调 `await dispatch_arq_job(...)`。
    - 捕获 `QueueUnavailableError as exc`：删除刚创建的 `job_id` 记录（`task_repo.delete_jobs`），抛 `HTTPException(status_code=503, detail=str(exc))`。
    - `result.use_in_process` 时才 `background_tasks.add_task(...)`；调用 `apply_dispatch_headers(response, result)`；返回带 `degraded` / `warning` 的 `RunVlmResponse`。
- **`backend/app/api/tasks.py`**
  - 拆分准备工作与派发工作，彻底消除批量重试的分裂与僵尸状态：
    - 抽取 `_prepare_retry_job(row, ingest_cfg, settings)`（纯准备逻辑，不改库、不入队，校验源文件存在性并组装 `queue_name`, `new_detail`, `BatchJobSpec`, `fallback_payload`）。
    - 单条重试 `retry_task_api`（L184–191）：增加 `response: Response`。先 `_prepare_retry_job`，再 `reset_job_for_retry`，再 `dispatch_arq_job`。若抛 `QueueUnavailableError`，调用 `task_repo.mark_jobs_failed(settings.psycopg_dsn, [job_id], str(exc), stage="retry_enqueue_failed")` 将状态恢复为 `failed`（确保用户后续仍可重试），然后抛 `HTTPException(status_code=503, detail=str(exc))`。
    - 批量重试 `retry_all_failed_tasks_api`（L194–218）：增加 `response: Response`。
      - 先遍历 `failed_rows` 调 `_prepare_retry_job`，失败/缺源文件的放进 `skipped`，可重试的按 `parse_queue` 和 `ai_queue` 分成两组。
      - 对每个非空队列组：先批量 `reset_job_for_retry`，再**整组一次调用** `await dispatch_arq_jobs(queue_name, group_specs, settings=settings)`。
      - 若抛 `QueueUnavailableError`：将未入队的 `exc.failed_job_ids` 全部恢复为 `status='failed'`，抛 `HTTPException(status_code=503, detail=str(exc))`（绝不吞掉 503 返回假 200）。
      - 若 `result.use_in_process`：`parse_queue` 整组只注册一次 `background_tasks.add_task(process_uploaded_batch, parse_fallback_items, ...)`（注：不同旧任务可能 `vlm_enabled` / `budget` 不同，若参数不完全一致可按 `(eff_vlm, eff_render, eff_summary, eff_budget)` 分桶分别注册，或者在 `process_uploaded_batch` 支持逐项参数；按参数元组分桶最简单且零破坏签名！），`ai_queue` 逐项注册 `run_lightweight_vlm_backfill`。
      - 汇总 `dispatch_mode`、`degraded`、`warning`，写入响应头并返回 `TaskRetryAllResponse`。
- **`backend/app/main.py`**
  - `lifespan`（L34–46）：启动时记录 `logger.info("ARQ dispatch mode: %s", settings.arq_dispatch_mode)`；若 `settings.arq_dispatch_mode == "auto"`，追加 `logger.warning("ARQ_DISPATCH_MODE=auto is intended for local development only; set ARQ_DISPATCH_MODE=always in production/Docker.")`。
  - `health`（L82–96）：使用 `asyncio.gather(get_feishu_worker_status(settings), get_arq_workers_status(settings))` 并发查询，并在 `HealthResponse` 中填充 `workers=workers_status`。
- **`backend/app/api/observability.py`**
  - `observability_stats`（L19–83）：并发调用 `get_feishu_worker_status(settings)` 和 `get_arq_workers_status(settings)`，并在 `ObservabilityStatsResponse` 中填充 `workers`。

### 6. 容器编排、环境变量与部署文档

- **`Dockerfile`**
  - 第 15–20 行 `ENV` 区块新增 `ARQ_DISPATCH_MODE=always`。
- **`docker-compose.yml`**
  - 第 66 行（`backend.environment`）：将 `ARQ_DISPATCH_MODE: ${ARQ_DISPATCH_MODE:-auto}` 改为 **`ARQ_DISPATCH_MODE: ${ARQ_DISPATCH_MODE:-always}`**。
  - 第 84–110 行（`parse-worker`）：增加轻量 Redis 心跳 `healthcheck`（覆盖继承自 `Dockerfile` 的 `curl :8000/health`）：
    ```yaml
    healthcheck:
      test: ["CMD", "python", "-c", "import os, sys, redis; r=redis.from_url(os.environ['REDIS_URL'], socket_connect_timeout=2, socket_timeout=2); sys.exit(0 if r.exists('arq:health-check:parse_queue') else 1)"]
      interval: 20s
      timeout: 5s
      start_period: 60s
      retries: 3
    ```
  - 第 112–136 行（`ai-worker`）：同样增加轻量 Redis 心跳 `healthcheck`（键为 `arq:health-check:ai_queue`，`start_period: 20s`）。
- **`.env.example`**
  - 第 15–16 行注释改为清晰人话：
    ```env
    # ARQ async worker dispatch:
    # - always   : Production / Docker default. Always enqueue to Redis (fail with HTTP 503 if Redis is down; never run Docling in FastAPI).
    # - auto     : Local dev default (when running uvicorn directly). Uses ARQ if worker heartbeat exists, else warns and falls back in-process.
    # - disabled : Local single-process debugging only (skip Redis queue).
    # ARQ_DISPATCH_MODE=auto
    ```
- **`doc/private_deployment_guide.md`**
  - 第 6 节「上线前核对清单」补充一项：确认 `ARQ_DISPATCH_MODE=always`，访问 `/health` 确认 `workers.overall == "healthy"`（`parse_queue` 与 `ai_queue` 均在线）。

### 7. 前端适配（小幅改动，消除“假装已入队”误导）

- **`frontend/src/api.ts`**
  - 新增 `ArqQueueStatus` / `ArqWorkersStatus` 类型定义。
  - 给 `uploadFiles`、`runDocVlm`、`retryTask`、`retryFailedTasks` 的返回类型补上可选字段 `dispatch_mode?: string; degraded?: boolean; warning?: string | null`。
- **`frontend/src/App.vue`**
  - `handleUploadEntries`（L246–250）：若 `res.warning` 存在，Toast 展示 `已上传 ${res.accepted} 份文档（提示：${res.warning}）`。
  - `handleRetryTask`（L214–215）：若 `res.warning` 存在，展示 `已提交重试：${res.file_name}（${res.warning}）`；仅无降级告警时展示 `已重新加入解析队列：${res.file_name}`。
  - `handleRetryAllFailed`（L224–228）与 `handleRunDocVlm`（L432–433）：同上，透出 `res.warning`。
  - （HTTP 503 已被 `api.ts` 统一解析 `detail` 并走 `catch` 弹窗，无需额外改动。）
- **`frontend/src/components/OverviewView.vue`**
  - 在「飞书机器人连接状态」卡片下方新增「异步任务队列状态（ARQ）」卡片，读取 `obsData?.workers`，展示 `dispatch_mode`、`parse_queue`（在线/离线/Redis异常/已禁用 + 待处理数 `queued_jobs`）与 `ai_queue` 状态；当 `overall === 'degraded'` 或 `dispatch_mode === 'auto'` 时显示黄色/红色标签提醒。

---

## 四、测试计划

所有后端测试均不依赖真实运行的 Redis / PostgreSQL（使用 `monkeypatch` / `AsyncMock` / `app.dependency_overrides`），可在本地和 CI 直接跑通。

### 1. 新增测试文件：`backend/tests/test_arq_dispatch.py`

| 分组 | 测试用例 | 核心断言 |
| :--- | :--- | :--- |
| **配置校验** | `test_config_arq_dispatch_mode_validation` | `auto`/`always`/`disabled`（含大小写与空格）正常解析；未设置默认 `auto`；非法值如 `alway` 抛 `ValueError`（记得 `get_settings.cache_clear()` 清理缓存）。 |
| **分发器核心（`always`）** | `test_dispatch_always_worker_alive_single_pool` | 5 个任务只调用 `create_pool` **1 次**、批量写库 **1 次**，`dispatch_mode="arq_parse_queue"`，`degraded=False`，`warning=None`。 |
| | `test_dispatch_always_worker_offline_still_enqueues_with_warning` | Worker 心跳不存在时**仍全部入队 Redis**，产出 `WARNING` 日志，`degraded=False`，`worker_alive=False`，`warning` 非空，`warning_code="worker_offline_queued"`。 |
| | `test_dispatch_always_redis_down_raises_queue_unavailable` | `create_pool` 抛连接错误 -> 抛 `QueueUnavailableError`，`enqueued_job_ids=[]`、`failed_job_ids` 为全部任务，产出 `ERROR` 日志，绝不降级。 |
| | `test_dispatch_always_mid_batch_failure_tracks_partial_ids` | 第 1 个入队成功、第 2 个抛异常 -> `QueueUnavailableError` 准确区分 `enqueued_job_ids=[j1]` 与 `failed_job_ids=[j2, j3]`。 |
| **分发器核心（`auto` & `disabled`）** | `test_dispatch_auto_batch_single_decision_no_split` | 模拟心跳检查只允许成功 1 次（第 2 次会返回 `False`），批量传 5 个任务 -> 心跳只查 **1 次**，5 个任务**全部进 ARQ，零分裂**。 |
| | `test_dispatch_auto_worker_offline_falls_back_with_warning` | Worker 离线 -> 全部降级，`enqueued_map={}`，`dispatch_mode="in_process_fallback"`，`degraded=True`，`warning` 非空，产出 `WARNING` 日志。 |
| | `test_dispatch_auto_redis_error_logs_warning_and_falls_back` | 心跳检查抛 Redis 异常 -> 必须产出 `WARNING` 日志（不能静默吞错），整批降级返回 `degraded=True`。 |
| | `test_dispatch_disabled_zero_redis_io` | `disabled` 模式下 `create_pool` 与 `aioredis.from_url` 调用次数均为 0，`dispatch_mode="in_process_disabled"`，`degraded=False`。 |
| **Worker 状态探测** | `test_workers_status_disabled_healthy_degraded_and_redis_error` | 覆盖 4 种状态：`disabled` 零 Redis I/O；双心跳在线 -> `overall="healthy"` 且返回 `queued_jobs`；单队列离线 -> `overall="degraded"`；Redis 异常 -> `redis_ok=False`、`overall="degraded"` 且有 `WARNING` 日志。 |
| **API 端到端行为** | `test_upload_always_redis_down_returns_503_and_cleans_up` | `POST /api/documents/upload` 返回 **503**，调用了 `task_repo.delete_jobs` 清理新建记录，上传临时目录 `batch_dir` 被删除，`process_uploaded_batch` 未被调用。 |
| | `test_upload_always_worker_offline_returns_200_with_warning_header` | 返回 **200**，响应带 `warning` 字段与 `X-Dispatch-Warning: worker_offline_queued` 响应头，`process_uploaded_batch` 未被调用。 |
| | `test_upload_auto_fallback_sets_degraded_headers_and_single_bg_task` | 3 文件上传降级 -> 返回 200，`degraded=True`、`X-Dispatch-Degraded: true`，`process_uploaded_batch` 仅注册 **1 次**且包含全部 3 个文件。 |
| | `test_ingest_local_redis_down_returns_503` | `POST /api/documents/ingest-local` Redis 不可用返回 **503** 并清理 DB 记录（且不删原文件）。 |
| | `test_run_vlm_always_redis_down_returns_503_both_queues` | 覆盖 `ready`（`ai_queue`）与 `needs_vlm`（`parse_queue`）两条分支，Redis 挂掉均返回 **503** 且清理新建 `async_jobs`。 |
| | `test_retry_single_and_batch_always_redis_down_restores_failed` | 单条重试和批量重试在 `always` + Redis 挂掉时均返回 **503**，且通过 `task_repo.mark_jobs_failed` 把任务恢复为 `failed`（不卡死在 `queued`）。 |
| | `test_retry_batch_auto_single_decision_per_queue` | 批量重试多条 `parse_queue` 失败任务时，`dispatch_arq_jobs` 对 `parse_queue` 只调用 **1 次**，无半截分裂。 |
| **防线兜底** | `test_in_process_runner_refuses_when_always_mode` | 直接调用 `deps.process_uploaded_batch` / `run_lightweight_vlm_backfill` 时若 `arq_dispatch_mode == "always"`，直接抛 `RuntimeError`。 |

### 2. 更新现有测试：`backend/tests/test_api_routes.py`

- 在 `test_health_and_assets_traversal_guard` 中补充断言：`body["workers"]` 存在且包含 `dispatch_mode`、`overall`、`parse_queue`、`ai_queue`（为避免本地未开 Redis 导致超时波动，可断言 `overall in ("healthy", "degraded", "disabled")`）。

### 3. 验收命令

```bash
# 后端全量单测
cd backend
uv run pytest -v

# 前端类型检查与构建（若同步实施了第 7 节前端改动）
cd ../frontend
npm run build
```

---

## 五、风险评估与回滚方案

### 1. 潜在风险与缓解

| 风险 | 影响场景 | 缓解措施 |
| :--- | :--- | :--- |
| **旧环境 `.env` 存在拼错的 `ARQ_DISPATCH_MODE`** | 升级后启动即报 `ValueError`，服务起不来 | 属于预期的 fail-fast 保护，报错信息直接指明合法取值（`auto \| always \| disabled`），运维 10 秒即可修正。 |
| **只启动了 `backend` 容器却忘了起 `parse-worker` / `ai-worker`** | 生产升级到默认 `always` 后，上传会入队 Redis 但任务停在 `queued` 不动 | 1. 接口返回体 `warning` + 响应头 `X-Dispatch-Warning` + 后端 `WARNING` 日志会立刻提醒“未检测到 Worker 心跳”；<br>2. `/health` 和前端「运行监控」会明确标红显示 Worker 离线和积压数；<br>3. 启动 `parse-worker` / `ai-worker` 后，Redis 里排队的任务会自动继续消费，不丢数据。 |
| **Docker 开发用户习惯只跑单个 `backend` 容器（不带 worker）** | `docker-compose.yml` 改为默认 `always` 后，单跑 `backend` 容器不再进程内解析 | 可在 `.env` 中显式写 `ARQ_DISPATCH_MODE=auto` 覆盖 `${ARQ_DISPATCH_MODE:-always}`；但正常 `docker compose --profile app up` 本身就会同时拉起 `parse-worker` 和 `ai-worker`，无感知受影响。 |
| **HTTP 响应头中文编码错误** | Starlette 要求 HTTP header 值为 latin-1 | 方案已明确约定：`X-Dispatch-Warning` 仅放纯 ASCII 枚举值（如 `worker_offline_queued`、`in_process_fallback`），可读中文放在 JSON body 的 `warning` 字段中。 |
| **前端未同步重新构建** | 只升级后端代码不构建前端 `dist` | 后端所有新增 JSON 字段（`degraded`、`warning`、`workers`）均为向后兼容的新增字段，旧前端仍可正常上传和展示 503 错误提示；重建前端后获得降级 Toast 提示与 ARQ Worker 监控卡片。 |

### 2. 回滚方案

1. **配置级即时回滚（零代码改动）**：若在容器环境临时需要恢复旧的自动降级行为，只需在 `.env` 中设置 `ARQ_DISPATCH_MODE=auto` 并重启 `backend` 容器即可（无需改镜像或代码）。
2. **代码级干净回滚**：本方案**不涉及任何数据库 Schema Migration**（零 DDL 变更），`async_jobs` 表结构完全不变；如有需要可直接 `git revert` 对应提交，无数据迁移回退负担。
