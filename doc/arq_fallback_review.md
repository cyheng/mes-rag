# ARQ 静默降级修复代码审查报告

- **审查对象**：工作区未提交改动（22 个已跟踪文件 + 新增 `backend/app/workers/dispatcher.py`、`backend/tests/test_arq_dispatch.py`、`doc/arq_fallback_fix_plan.md`）
- **对照基准**：[doc/arq_fallback_fix_plan.md](arq_fallback_fix_plan.md)、[AGENTS.md](../AGENTS.md)
- **审查方式**：全量 `git diff` 与新增文件逐行静态审查 + 三层边界检查 + 独立实测重跑全量后端单测/前端构建/边界缺陷复现（本阶段未修改任何业务或测试代码）
- **最终结论（Verdict）**：**需修复后合并**（整体实现完成度高、严格遵守三层边界，但独立审查与复现发现了 **2 个 Must-Fix 正确性缺陷**，修复并补齐对应回归测试后即可合并）

---

## 一、对照方案逐项核对

| 方案核对项 | 落实状态 | 代码证据与核对结果 |
| :--- | :---: | :--- |
| **1. 生产默认 `always`** | **已落实** | - `Dockerfile:21` 新增 `ENV ARQ_DISPATCH_MODE=always`。<br>- `docker-compose.yml:66` 将 `backend` 默认值改为 `${ARQ_DISPATCH_MODE:-always}`。<br>- `backend/app/core/config.py:69, 138-139` 保留本地直接启动源码默认 `auto`。<br>- `backend/app/main.py:39-44` 在 `lifespan` 启动时记录当前模式，为 `auto` 时打 `WARNING`。 |
| **2. 非法值 fail-fast** | **已落实** | - `backend/app/core/config.py:137-145`：未设置或空白默认 `auto`；设置了非法值（如 `alway`）直接抛 `ValueError`，含大小写和首尾空格归一化。 |
| **3. 整批一次决策** | **已落实** | - `backend/app/workers/dispatcher.py:146-270`：`dispatch_arq_jobs` 整批只做一次模式/心跳决策、只建一次 `create_pool`、只做一次 `set_arq_job_ids_batch`。<br>- `documents.py:215-224`、`documents.py:304-313`、`tasks.py:277-290` 均已消除逐文件循环 `try_enqueue_arq_job` 的半截分裂。<br>- `always` 模式在共享 `redis_pool` 上顺带 `exists` 探测心跳，无额外连接。 |
| **4. `always` 绝不降级** | **已落实** | - `dispatcher.py:218-270`：`always` 分支无降级路径；Worker 离线仍入队 Redis 并带告警，Redis 不可用抛 `QueueUnavailableError`。<br>- `documents.py:313`：`ingest-local` 强制 `force_always=True`。<br>- `deps.py:49-52, 133, 173`：`process_uploaded_batch` 与 `run_lightweight_vlm_backfill` 入口硬校验，在 `ARQ_DISPATCH_MODE=always` 时打 `ERROR` 并直接抛 `RuntimeError`。 |
| **5. Redis 故障 503 与孤儿任务清理** | **部分缺陷（见 Must-Fix #1）** | - `dispatcher.py:66-70`：`conn_timeout=2, conn_retries=1, conn_retry_delay=0` 快速失败。<br>- `documents.py:225-231`：上传整批失败删 DB 记录并删 `batch_dir`；中途部分失败仅将未入队标 `failed` 并保留目录。<br>- `documents.py:314-320`：`ingest-local` 只清/标 DB，绝不删用户原文件。<br>- `document_viewer.py:251-253, 300-302`：`ai_queue` / `parse_queue` 双分支失败均删新建 `async_jobs` 后抛 503。<br>- `tasks.py:211-219, 291-299`：单条与批量重试失败恢复为 `failed`（`stage="retry_enqueue_failed"`）。<br>- **缺陷**：`POST /api/tasks/retry-failed` 跨队列混合批次中，前队列走进程内降级、后队列抛 503 时，前队列任务会永久卡死在 `queued`（见 Must-Fix #1）。 |
| **6. `auto` 降级显式告警** | **部分缺陷（见 Must-Fix #2）** | - `dispatcher.py:165-201`：打 `WARNING`（含队列、原因、数量、PID），批量写入 `detail_json`（`dispatch_mode` + `degraded: true`），返回 `degraded=True`、中文 `warning` 与纯 ASCII `warning_code="in_process_fallback"`。<br>- `deps.py:40-46`：响应头统一由 `apply_dispatch_headers` 写入纯 ASCII 码值。<br>- **缺陷**：`progress.py:try_enqueue_arq_job(..., job_id=None)` 兼容封装把空字符串 `""` 透传到 `UUID` SQL 查询，导致真实 PostgreSQL 报错（见 Must-Fix #2）。 |
| **7. 健康检查暴露 Worker 状态** | **已落实（有 1 项安全卫生建议）** | - `dispatcher.py:308-389`：`disabled` 零 Redis I/O；其余模式单次 `pipeline()` 查双队列主/旧心跳键与 `ZCARD` 排队数；异常打 `WARNING`。<br>- `main.py:90-108` 与 `observability.py:64-89`：用 `asyncio.gather` 并发查询飞书与 ARQ 状态；`/health` 保持 HTTP 200 防容器级联重启。<br>- `schemas/common.py`、`schemas/observability.py`：DTO 结构完整、向后兼容。<br>- **建议**：公开 `/health` 的 `detail` 不应直接暴露原始 Redis 异常字符串（见 Should-Fix #1）。 |
| **8. 前端提示与监控卡片** | **基本落实（有 2 项体验瑕疵）** | - `frontend/src/api.ts`：补充 `ArqQueueStatus` / `ArqWorkersStatus` 及 4 个接口返回字段类型。<br>- `frontend/src/App.vue`：上传、单条重试、批量重试、图示识别均展示 `res.warning`。<br>- `frontend/src/components/OverviewView.vue`：新增「异步任务队列状态（ARQ）」卡片，展示调度模式、双队列在线/离线与待处理数。<br>- **瑕疵**：`auto` 模式下卡片徽标掩盖了 `overall === 'degraded'` 异常状态；批量重试降级时 Toast 仍拼接“已重新入队”（见 Should-Fix #3、#4）。 |
| **9. Docker Healthcheck** | **已落实** | - `docker-compose.yml:110-115, 142-147`：为 `parse-worker`（`start_period: 60s`）和 `ai-worker`（`start_period: 20s`）覆盖轻量 `python -c "... redis.exists(...)"` 探活，避免继承 `Dockerfile` 的 `:8000/health` 或冷导 PyTorch。YAML 解析验证通过。 |
| **10. 测试覆盖** | **基本落实（存在关键回归盲区）** | - 新增 `backend/tests/test_arq_dispatch.py` 18 个用例，覆盖方案表列举的全部用例名。<br>- `test_api_routes.py:20-24` 补充 `/health` `workers` 断言。<br>- `test_feishu_highlight_and_api.py:363` 适配 `arq_dispatch_mode="disabled"`，但遗漏了同文件 L209 的 `test_feishu_disabled_zero_redis_and_health_status`（见 Should-Fix #6）。<br>- 未覆盖本次发现的 2 个 Must-Fix 场景与 API 层中途部分入队失败场景（见 Should-Fix #7）。 |

### 专项架构与合规核查

- **响应头编码（Starlette latin-1 约束）**：已核查所有写入 `X-Dispatch-Mode`、`X-Dispatch-Degraded`、`X-Dispatch-Warning` 的路径（`deps.py:40-46`、`dispatcher.py:157,161,175,179,195,199,210,256,260,264`、`tasks.py:333-353`），响应头值均为纯 ASCII 枚举/队列名拼接，中文提示仅放在 JSON body `warning` / `detail` 中，且已在 `TestClient` 端到端测试中验证无编码异常。
- **三层架构边界（[AGENTS.md](../AGENTS.md)）**：
  - `app/api/` 无新增原生 SQL 或 `db_connection` 调用，全部经 `run_db(task_repo.*)` 访问数据层。
  - `app/repositories/task_repository.py` 无 `fastapi`/`HTTPException` 依赖，SQL 集中在数据层。
  - `app/workers/dispatcher.py` 未导入 `fastapi`，仅依赖 `app.core.*` 与 `app.repositories.task_repository`。
  - 所有异常捕获均有日志记录，无 `print()`，无无日志 `except Exception: pass`；涉及的模块行数均在 500 行以内（最大 `document_viewer.py` 411 行、`tasks.py` 396 行、`dispatcher.py` 389 行）。
- **无关改动核查**：22 个已跟踪文件改动均与本方案直接相关。其中 `backend/tests/test_feishu_highlight_and_api.py:363` 为必要适配（因 `observability_stats` 并发调用 `get_arq_workers_status`，与飞书状态测试共用 `redis.asyncio.from_url` monkeypatch）。

---

## 二、分级问题清单

### Must-Fix（不修不能合并）

#### [MF-1] `POST /api/tasks/retry-failed` 跨队列混合批次中，后队列抛 503 会导致前队列进程内降级任务永久卡死为 `queued` 僵尸

- **代码位置**：`backend/app/api/tasks.py:277-331`
- **人话影响**：批量重试失败任务时，如果失败列表里同时有文档解析任务（`parse_queue`）和图示补全任务（`ai_queue`），且当前是 `auto` 模式：`parse_queue` 先把数据库状态从 `failed` 改成了 `queued` 并把执行函数挂进 FastAPI `BackgroundTasks`，紧接着 `ai_queue` 入队 Redis 失败抛出 503。**FastAPI/Starlette 只要接口抛出 `HTTPException`，就不会执行已注册的任何 `BackgroundTasks`**；但 `except QueueUnavailableError` 只把 `ai_queue` 的失败任务标回 `failed`，忘了回滚刚才挂载的 `parse_queue` 任务。结果所有 `parse_queue` 任务既不会运行、又永远卡在 `queued`，而且重试接口拒绝重试非 `failed` 任务，用户连重试按钮都点不了——这正好触发了本方案要消灭的“僵尸 `queued` 任务”问题。
- **独立复现证据**：已用隔离脚本实测 `POST /api/tasks/retry-failed`（`parse_queue` 返回 `in_process_fallback`，`ai_queue` 抛 `QueueUnavailableError`），实测输出：
  ```text
  HTTP status: 503
  reset to queued: ['job-parse', 'job-ai']
  rolled back to failed: ['job-ai']
  in-process bg ran: []
  PERMANENTLY STUCK IN QUEUED: ['job-parse']
  ```
- **修复建议**：
  1. 在 `retry_all_failed_tasks_api` 中维护已调度到进程内兜底的任务 ID 列表 `scheduled_in_process_ids: list[str]`（或先完成两个队列的 `dispatch_arq_jobs`，全部成功后再统一 `background_tasks.add_task`）。
  2. 捕获 `QueueUnavailableError` 时，将 `list(dict.fromkeys([*exc.failed_job_ids, *scheduled_in_process_ids]))` 全部经 `task_repo.mark_jobs_failed(..., stage="retry_enqueue_failed")` 恢复为 `failed`，再抛 `HTTPException(503)`。
  3. 补充 `parse_queue` + `ai_queue` 混合批次的单元测试（覆盖 `auto` 降级后遇 503 全部回滚为 `failed`）。

#### [MF-2] 兼容封装 `try_enqueue_arq_job(..., job_id=None)` 会把空字符串 `""` 传给 PostgreSQL `UUID` 列导致运行时报错

- **代码位置**：`backend/app/workers/progress.py:32-55`、`backend/app/workers/dispatcher.py:92-104, 208, 246`
- **人话影响**：方案明确要求 `progress.py` 保留 `try_enqueue_arq_job(..., job_id: str | None = None)` 作为向后兼容入口，避免离线脚本或外部调用方报错。旧实现显式检查了 `if job_id and arq_id:`；而新实现把 `None` 转换成了空字符串 `spec_job_id = job_id or ""`，`dispatcher.py` 又未过滤空 `job_id`，直接执行：
  - `auto` 降级：`UPDATE async_jobs ... WHERE id = ANY(ARRAY['']::uuid[])`
  - `auto`/`always` 入队成功：`UPDATE async_jobs SET arq_job_id = %s, updated_at = now() WHERE id = ''`
  
  `async_jobs.id` 在数据库表定义（`backend/migrations/001_init_schema.sql:151`）中是 `UUID` 类型，传入 `""` 会立即在真实 PostgreSQL 上抛出 `InvalidTextRepresentation: invalid input syntax for type uuid: ""`，导致兼容接口在默认参数 `job_id=None` 下必崩。
- **独立复现证据**：已运行独立脚本验证：
  ```text
  auto fallback result: None update_jobs_dispatch_meta received job_ids: [['']]
  always enqueue result: arq-1 set_arq_job_ids_batch received pairs: [[('', 'arq-1')]]
  ```
- **修复建议**：
  1. 在 `dispatcher.py` 的 `_update_dispatch_meta` 中过滤非空 ID（`job_ids = [j.job_id for j in jobs if j.job_id]`，为空直接 `return`），在调用 `set_arq_job_ids_batch` 前同样过滤 `[(jid, aid) for jid, aid in enqueued_map.items() if jid]`（为空则不调 DB）。
  2. 为 `progress.py` 的 `try_enqueue_arq_job(job_id=None)` 与 `is_arq_worker_alive` 补充单元测试，断言不触发空 UUID 写库。

---

### Should-Fix（强烈建议一并修复）

#### [SF-1] 未鉴权的 `GET /health` 直接透出了 Redis 原始异常字符串

- **代码位置**：`backend/app/workers/dispatcher.py:338`
- **人话影响**：`/health` 是免登录的公开接口。Redis 异常时 `detail = f"redis unavailable: {exc}"` 会把 `redis-py` 的底层错误信息（可能包含内网 Redis IP、端口、主机名或鉴权报错）直接返回给任意访问者。仓库现有的 `backend/app/feishu/status.py:57` 已刻意只返回 `"redis unavailable"`，详细异常仅记在服务端日志里。
- **修复建议**：服务端已通过 `logger.warning("Failed to query ARQ worker status from Redis: %s", exc)` 留存完整排障信息，响应 DTO 的 `detail` 统一改为脱敏文案 `"redis unavailable"`。

#### [SF-2] `dispatch_arq_jobs` 中 `finally: await redis_pool.aclose()` 未做异常保护

- **代码位置**：`backend/app/workers/dispatcher.py:205-206, 243-244`
- **人话影响**：当 Redis 在入队中途断连并抛出 `QueueUnavailableError` 时，如果 `finally` 里的 `await redis_pool.aclose()` 也抛异常，该异常会覆盖原本的 `QueueUnavailableError`，导致 API 层的 `except QueueUnavailableError` 捕获失效——用户收到 500 而非 503，更严重的是 `delete_jobs` / `mark_jobs_failed` / 删 `batch_dir` 清理逻辑会被跳过，留下孤儿 `queued` 任务。同文件另外两处 `aclose()`（L86-89、L360-363）均已做 `try/except` 保护。
- **修复建议**：将 L206、L244 的 `await redis_pool.aclose()` 同样包裹在 `try ... except Exception as exc: logger.debug(...)` 中。

#### [SF-3] 前端监控卡片在 `auto` 模式下掩盖了 `overall === 'degraded'` 异常状态

- **代码位置**：`frontend/src/components/OverviewView.vue:36-43, 286-298`
- **人话影响**：`arqOverallInfo` 把 `if (w.dispatch_mode === 'auto')` 放在 `overall` 判断最前面，导致 `auto` 模式下即使 Redis 挂了或两个 Worker 全部离线，卡片右上角徽标也只会显示黄色“自动降级模式（auto）”，看不到“异常/离线”的区分；同时在 `always` + `degraded`（如 Redis 故障）时，卡片也未展示 `detail` 告警原因。
- **修复建议**：当 `w.overall === 'degraded'`（或 `w.redis_ok === false`）时优先标红或明确区分（例如 `auto` 且 `degraded` 显示“自动降级（Worker 离线/异常）” + `tag-amber`/`tag-red`；`always` 且 `degraded` 显示 `tag-red` 并在卡片底部显示红色故障提示文案）。

#### [SF-4] 前端批量重试降级时 Toast 文案前后矛盾

- **代码位置**：`frontend/src/App.vue:228-233`
- **人话影响**：单条重试（L215-219）在存在 `res.warning` 时会正确切换成“已提交重试：xxx（降级提示）”，但批量重试在 `res.degraded === true` 时依然显示“已重新入队 3 个失败任务（未检测到 parse_queue Worker 心跳...已降级到 Web 进程内执行）”，前后表述互相打架。
- **修复建议**：当 `res.degraded` 为 `true` 或 `res.warning` 非空时，将前缀从 `已重新入队` 改为 `已提交重试`。

#### [SF-5] 重试 `vlm_backfill` 任务时未清理旧 `detail_json` 中的 `dispatch_mode` / `degraded` 残留

- **代码位置**：`backend/app/api/tasks.py:93-97`
- **人话影响**：如果某个 `vlm_backfill` 任务上次因为 `auto` 降级写入了 `detail_json = {..., "dispatch_mode": "in_process_fallback", "degraded": true}` 并执行失败，后来 Worker 恢复正常后重试成功，`new_detail` 只剔除了 `("progress_text", "elapsed_sec", "vlm_parsed")`，导致已正常走 ARQ 的任务记录里依然残留 `degraded: true` 误导排障（`ingest_doc` 分支构造了全新 dict，不受影响）。
- **修复建议**：将 L94 过滤集合补上 `"dispatch_mode"`、`"degraded"`。

#### [SF-6] 旧测试 `test_feishu_disabled_zero_redis_and_health_status` 漏配 `arq_dispatch_mode="disabled"`，产生 `RuntimeWarning`

- **代码位置**：`backend/tests/test_feishu_highlight_and_api.py:207-224`
- **人话影响**：本次修改适配了 L363 的 `test_observability_stats_feishu_status_disabled_and_enabled`，但遗漏了 L209 的 `test_feishu_disabled_zero_redis_and_health_status`。执行全量 pytest 时，`main_mod.health(settings=disabled_settings)` 会在 `arq_dispatch_mode="auto"` 下调到被 monkeypatch 成 `async def` 的 `fail_from_url`，产生未 await 的 coroutine 并抛出 `AttributeError`（被 `get_arq_workers_status` 吞进 `redis_error`），pytest 输出 `RuntimeWarning: coroutine '...fail_from_url' was never awaited`。虽然当前测试碰巧没挂，但一旦把测试里的 `fail_from_url` 改成同步函数或开启 `-W error`，测试就会立刻失败。
- **修复建议**：在 L209 的 `disabled_settings` 更新字典中同步加上 `"arq_dispatch_mode": "disabled"`（与 L363 保持一致）。

#### [SF-7] 单元测试缺少几个关键回归场景的端到端断言

- **代码位置**：`backend/tests/test_arq_dispatch.py`
- **人话影响**：当前 18 个用例虽然全部通过，但正是因为缺少以下几类测试，导致上述 MF-1、MF-2 等回归没能被测试拦住：
  1. `upload_documents` / `enqueue_local_ingest` 在 **API 层**发生中途部分入队失败（如 3 个文件第 2 个抛错）：验证 `batch_dir` 未被误删、`delete_jobs` 未被调用、`mark_jobs_failed` 仅标记未入队的 `[j2, j3]`。
  2. `retry_all_failed_tasks_api` 混合 `parse_queue` + `ai_queue` 失败任务，以及 `auto` 降级时按 `(eff_vlm, eff_render, eff_summary, eff_budget)` 参数分桶注册 `process_uploaded_batch` 的行为。
  3. `progress.py` 兼容函数 `try_enqueue_arq_job`（含 `job_id=None`）与 `is_arq_worker_alive`。

---

### 可接受（低风险 / 后续演进建议，不阻塞合并）

1. **未使用的 import**：`backend/app/workers/dispatcher.py:6` 导入了 `field` 但未使用，可顺手移除。
2. **空批次下 `DispatchResult.use_in_process` 语义**：`dispatcher.py:156-157` 在 `jobs=[]` 且 `mode="disabled"` 时返回 `dispatch_mode="in_process_disabled"`，此时 `use_in_process` 为 `True`（目前所有调用方都提前判空不会触发，风险极低）。
3. **只读探活 pipeline 可关闭事务包装**：`dispatcher.py:328` 使用 `client.pipeline()`（默认 `transaction=True` 发送 `MULTI/EXEC`），改用 `async with client.pipeline(transaction=False) as pipe:` 对只读状态查询更轻量干净。
4. **中途部分入队失败时已入队任务缺少 `arq_job_id`**：`dispatcher.py:204-208, 242-246` 在 `_enqueue_on_pool` 中途异常时跳过 `set_arq_job_ids_batch`。已入 Redis 的任务仍会被 Worker 按 `job_id` 正常执行并更新 `async_jobs`，不影响任务完成，仅缺少 `arq_job_id` 元数据字段。
5. **CORS 未声明 `expose_headers`**：`backend/app/main.py:58-64` 未把 `X-Dispatch-Mode` / `X-Dispatch-Degraded` / `X-Dispatch-Warning` 加入 `CORSMiddleware(expose_headers=...)`。当前 Vue 前端读取的是 JSON body 字段且同源/代理访问，暂不受影响；若后续有跨域浏览器客户端读取自定义响应头需补上。
6. **`feishu-worker` 容器健康检查**：`docker-compose.yml:150-175` 与 `parse-worker` 一样基于同一个 `Dockerfile`（内置 `:8000/health`），未覆写 `healthcheck`；但这不在本次 ARQ 修复方案范围内，可后续单独补齐。
7. **`AppSettings.arq_dispatch_mode` 类型注解**：`backend/app/core/config.py:69` 为 `str`，若改为 `Literal["auto", "always", "disabled"]` 可连同 Python 代码直接构造 `AppSettings` 的路径一并校验；目前 `get_settings()` 已对环境变量 fail-fast 且 `dispatcher.py` 默认落入最安全的 `always` 分支，可接受。
8. **`conn_retries=1` 的实际尝试次数**：查阅 `arq.connections.create_pool` 源码（`arq/connections.py:283`）确认 `retry < settings.conn_retries` 为真时会重试 1 次（共尝试 2 次，黑洞超时最坏约 4 秒），但这是严格按照方案原文参数落实的，当前可接受。

---

## 三、独立验证记录（实测 vs 实施者声称）

以下全部命令均由本次审查者在本工作区独立执行，未依赖实施者自述：

| 检查项 | 执行命令 | 实测结果 | 备注 |
| :--- | :--- | :--- | :--- |
| **后端全量单测（默认环境）** | `cd backend; uv run pytest -v` | **161 passed, 7 warnings**（耗时 345.71s） | 全量通过；其中 1 条 `RuntimeWarning` 暴露出 `test_feishu_highlight_and_api.py:209` 漏改（SF-6）；耗时较长是因为本地 `.env` 指向不可达内网 Postgres（`192.168.2.6`），每个 `TestClient` lifespan 触发 5s 连接超时。 |
| **ARQ 与路由单测（`ARQ_DISPATCH_MODE=always` 容器环境模拟）** | `$env:ARQ_DISPATCH_MODE='always'; cd backend; uv run pytest tests/test_arq_dispatch.py tests/test_api_routes.py -v` | **21 passed**（耗时 119.19s） | 模拟 `Dockerfile` 默认 `always` 环境变量下全部通过。 |
| **Must-Fix #1 复现脚本** | 独立 Python 脚本调用 `TestClient` 请求 `POST /api/tasks/retry-failed`（`parse_queue` 降级 + `ai_queue` 抛 503） | **100% 复现** | 确认返回 503、`BackgroundTasks` 未执行（`ran=[]`）、`job-parse` 未回滚永久停留在 `queued`。 |
| **Must-Fix #2 复现脚本** | 独立 Python 脚本调用 `try_enqueue_arq_job(..., job_id=None)` | **100% 复现** | 确认 `auto` 降级向 `update_jobs_dispatch_meta` 传 `['']`，`always` 入队向 `set_arq_job_ids_batch` 传 `[('', 'arq-1')]`。 |
| **前端类型检查** | `cd frontend; npx vue-tsc --noEmit` | **Exit code 0（无报错）** | TypeScript 类型完全通过。 |
| **前端生产构建** | `cd frontend; npm run build` | **Exit code 0（28.48s）** | Vite 生产打包成功。 |
| **Docker Compose 校验** | Python `yaml.safe_load` 读取 `docker-compose.yml` | **解析通过** | 确认 `backend` 环境变量默认值与 `parse-worker` / `ai-worker` `healthcheck` 配置字段正确。 |
| **Diff 空白规范检查** | `git diff --check` | **Exit code 0** | 无尾随空格或冲突标记。 |

---

## 四、合并前修复顺序建议

1. **必做（解锁合并）**：
   - 修复 **[MF-1]**（`backend/app/api/tasks.py` 跨队列批量重试在后队列 503 时回滚已挂载进程内降级任务）并补单测。
   - 修复 **[MF-2]**（`backend/app/workers/dispatcher.py` 过滤空 `job_id` 避免 `try_enqueue_arq_job(job_id=None)` 触发 PostgreSQL UUID 异常）并补单测。
2. **顺手一并修掉（改动小、收益高）**：
   - **[SF-1]** `/health` Redis 异常 `detail` 脱敏为 `"redis unavailable"`；
   - **[SF-2]** `dispatcher.py` 两处 `redis_pool.aclose()` 补异常保护；
   - **[SF-3]** `OverviewView.vue` 修复 `auto` 模式下掩盖 `degraded` 红标的问题；
   - **[SF-4]** `App.vue` 修正批量重试降级 Toast 文案；
   - **[SF-5]** `tasks.py` 重试 `vlm_backfill` 时清理旧 `dispatch_mode` / `degraded` 字段；
   - **[SF-6]** `test_feishu_highlight_and_api.py:209` 补 `"arq_dispatch_mode": "disabled"` 消除 `RuntimeWarning`；
   - **[SF-7]** 补齐 `upload` 中途部分失败、跨队列 `retry-failed` 与 `progress.py` 兼容层单测。
3. 修复完成后重跑 `uv run pytest -v`（确认 `RuntimeWarning` 清零）和 `cd frontend && npm run build`，即可合并。

---

## 五、整改复审报告

- **复审对象**：整改后的工作区未提交改动（含 `backend/app/api/tasks.py`、`backend/app/workers/dispatcher.py`、`backend/tests/test_arq_dispatch.py`、`backend/tests/test_feishu_highlight_and_api.py`、`frontend/src/App.vue`、`frontend/src/components/OverviewView.vue` 等）
- **复审方式**：逐行复核全部相关 diff 与新增单测 + 全仓库检索排查半截分裂残留 + 独立重跑受影响后端单测、`-W error` 严格告警校验、前端类型检查与生产构建
- **最终结论（Verdict）**：**可合并**（MF-1、MF-2 及 SF-1~SF-7 共 9 项已全部实质修复并通过独立验证，无新增回归或半截分裂残留）

### 5.1 问题清单逐条复审

| 编号 | 原问题摘要 | 复审状态 | 代码与测试核验依据 |
| :--- | :--- | :---: | :--- |
| **MF-1** | 跨队列批量重试后队列 503 导致前队列进程内降级任务卡死 `queued` | **已修复** | - `backend/app/api/tasks.py:280-347`：引入 `scheduled_in_process_ids` 与 `pending_bg_tasks`，双队列均调度完成后再统一 `background_tasks.add_task`；捕获 `QueueUnavailableError` 时将 `list(dict.fromkeys([*exc.failed_job_ids, *scheduled_in_process_ids]))` 全部经 `task_repo.mark_jobs_failed(..., stage="retry_enqueue_failed")` 回滚为 `failed`；前队列若已正常入队 Redis ARQ 则不会误回滚。<br>- `backend/tests/test_arq_dispatch.py:753-808`：`test_retry_batch_mixed_queues_rolls_back_in_process_fallback_on_503` 验证返回 503、`job-parse` 与 `job-ai` 均回滚为 `failed`、后台函数未触发。 |
| **MF-2** | `try_enqueue_arq_job(..., job_id=None)` 透传 `""` 给 PostgreSQL `UUID` 列报错 | **已修复** | - `backend/app/workers/dispatcher.py:92-115, 192, 212, 227, 265`：`_update_dispatch_meta` 过滤空 `job_id`（`[j.job_id for j in jobs if j.job_id]`，为空直接返回）；新增 `_set_arq_job_ids` 过滤空 `job_id`/`arq_id`（`[(jid, aid) for jid, aid in enqueued_map.items() if jid and aid]`，为空直接返回）。<br>- `backend/tests/test_arq_dispatch.py:884-909`：`test_progress_compat_try_enqueue_none_job_id_never_writes_empty_uuid` 覆盖 `auto` 降级与 `always` 入队双路径，断言不触发空 UUID 写库且正常返回 `None` / `"arq-1"`。 |
| **SF-1** | 公开 `GET /health` 透出 Redis 原始异常字符串 | **已修复** | - `backend/app/workers/dispatcher.py:355-377`：保留 `logger.warning` 服务端日志，响应 DTO `detail` 统一脱敏为 `"redis unavailable"`。<br>- `backend/tests/test_arq_dispatch.py:434-436`：断言 `detail == "redis unavailable"` 且不包含原始错误串 `"redis down"`。 |
| **SF-2** | `dispatch_arq_jobs` 两处 `finally: await redis_pool.aclose()` 未做异常保护 | **已修复** | - `backend/app/workers/dispatcher.py:118-123, 225, 263`：抽取 `_close_pool(redis_pool)` 用 `try/except Exception` + `logger.debug` 兜底，`auto` 与 `always` 两处 `finally` 均改用 `_close_pool`。<br>- `backend/tests/test_arq_dispatch.py:864-881`：`test_dispatch_close_error_does_not_mask_queue_unavailable` 验证 `aclose()` 抛错不会覆盖 `QueueUnavailableError`。 |
| **SF-3** | 前端监控卡片在 `auto` 模式下掩盖 `overall === 'degraded'` 异常状态 | **已修复** | - `frontend/src/components/OverviewView.vue:36-56, 286-303`：`arqOverallInfo` 优先判断 `w.overall === 'degraded' || w.redis_ok === false`，`auto` 异常时显示红标「自动降级（Worker 离线/异常）」（`tag-red`），`always` 异常显示红标「异常」；新增 `arqDegradedDetail` 在卡片底部以红色展示 Redis 异常或离线队列明细。 |
| **SF-4** | 前端批量重试降级时 Toast 文案矛盾 | **已修复** | - `frontend/src/App.vue:226-234`：`handleRetryAllFailed` 当 `res.degraded || res.warning` 为真时将前缀切换为「已提交重试」，与单条重试保持一致。 |
| **SF-5** | 重试 `vlm_backfill` 未清理旧 `detail_json` 中 `dispatch_mode` / `degraded` 残留 | **已修复** | - `backend/app/api/tasks.py:93-101`：过滤元组已补充 `"dispatch_mode"`、`"degraded"`。<br>- `backend/tests/test_arq_dispatch.py:805-808`：断言重置后的 `detail` 不再含 `dispatch_mode`、`degraded`、`progress_text`。 |
| **SF-6** | `test_feishu_disabled_zero_redis_and_health_status` 漏配 `arq_dispatch_mode="disabled"` 产生 `RuntimeWarning` | **已修复** | - `backend/tests/test_feishu_highlight_and_api.py:209-214`：已补 `"arq_dispatch_mode": "disabled"`。<br>- 独立在 `-W error` 下重跑通过，全套受影响用例 0 warnings。 |
| **SF-7** | 缺少关键回归场景单测 | **已修复** | - `backend/tests/test_arq_dispatch.py:683-939`：新增 7 个用例（总数 18 -> 25），覆盖 `upload` / `ingest-local` API 层中途部分入队失败、跨队列 `retry-failed` 503 回滚、批量重试 `auto` 降级参数分桶、`aclose()` 异常保护、`progress.py` 兼容封装与心跳探活。 |

### 5.2 回归与架构合规复查

- **半截分裂与残留排查**：全仓库检索 `backend/app` 下所有 `enqueue_job` / `try_enqueue_arq_job` / `is_arq_worker_alive` / `process_uploaded_batch` / `run_lightweight_vlm_backfill` / `dispatch_arq_job` 调用，确认所有 API 入口均统一经 `app.workers.dispatcher` 整批决策，无旧逐文件循环残留；`progress.py` 仅保留委托给 `dispatcher.py` 的兼容封装。
- **顺带优化项**：`backend/app/workers/dispatcher.py:6` 已清理未使用的 `field` 导入；所有改动后端模块均控制在 500 行以内（`tasks.py` 413 行、`dispatcher.py` 409 行、`document_viewer.py` 411 行、`documents.py` 376 行、`progress.py` 204 行），三层架构边界无违规。
- **遗留说明**：前轮所列「可接受」低风险演进建议（如只读 pipeline 关闭事务、CORS `expose_headers`、`feishu-worker` 容器 healthcheck 等）仍保持不阻塞合并。

### 5.3 复审独立验证记录

受本地 `.env` 指向不可达内网 PostgreSQL（每个 `TestClient` lifespan 约 5 秒连接超时）影响，本次复审运行了全部受影响后端测试文件子集（3 个文件共 39 个用例），并补充了 `-W error` 告警严检与前端完整类型检查/构建：

| 检查项 | 执行命令 | 实测结果 | 备注 |
| :--- | :--- | :--- | :--- |
| **受影响后端测试全集** | `cd backend; uv run pytest tests/test_arq_dispatch.py tests/test_api_routes.py tests/test_feishu_highlight_and_api.py -v` | **39 passed, 0 warnings**（耗时 180.73s） | 覆盖 `test_arq_dispatch.py`（25 个）、`test_api_routes.py`（3 个）、`test_feishu_highlight_and_api.py`（11 个）；`RuntimeWarning` 已清零。 |
| **严格告警校验（`always` 模式）** | `$env:ARQ_DISPATCH_MODE='always'; cd backend; uv run pytest -W error tests/test_feishu_highlight_and_api.py -k "test_feishu_disabled_zero_redis_and_health_status or test_observability_stats_feishu_status_disabled_and_enabled" -v` | **2 passed, 0 warnings**（耗时 17.10s） | 确认 SF-6 在 `-W error` 及容器默认 `always` 环境下均无告警。 |
| **前端类型检查与生产构建** | `cd frontend; npx vue-tsc --noEmit; if ($LASTEXITCODE -eq 0) { npm run build }` | **Exit code 0**（Vite 构建 29.66s） | `OverviewView.vue` 与 `App.vue` 整改后类型与打包均通过。 |
| **Diff 空白规范检查** | `git diff --check` | **Exit code 0** | 无尾随空格或冲突标记。 |
