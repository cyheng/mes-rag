# MES-RAG 飞书溯源机器人代码审核报告

> **审核范围**：工作区未提交变更（12 个已跟踪文件修改 + 15 个新增后端/迁移/测试文件），对照 [feishu_bot_requirements.md](file:///F:/code/ai/MES-RAG/doc/feishu_bot_requirements.md)（FR-FS-01 ~ FR-FS-20）与 [feishu_bot_plan.md](file:///F:/code/ai/MES-RAG/doc/feishu_bot_plan.md)（含分歧 D1 ~ D11）。
> **审核方式**：只读静态审查 + 跨模块接口与并发编辑一致性核查 + 实际运行后端全量测试、Worker 禁用启动验证、前端 TypeScript 校验与生产构建（未修改任何既有代码，未执行 commit/push）。

---

## 1. 总体结论

**结论：需修复后合并**

整体架构已经搭齐：数据库幂等迁移、预览模块抽离、Card JSON 2.0 模板、双循环 Worker 框架、关闭态（`FEISHU_ENABLED=false`）零影响隔离、Web API 来源筛选和 Vue 监控/会话联动都按方案做了，全量后端 97 个单测和前端构建也都通过，**没有触碰硬性边界**（没改 `.env`、没在日志里泄露密钥或图片、没引入 LangChain/LangGraph、示例问题不含真实客户或厂家名）。

但核查中发现 **5 项必须修复的问题**（Worker 停机僵死与异常退出码、服务层与卡片层三色判定不一致、回调误用数据库 UUID 且缺少 14 天 patch 失败降级提示、`vlm_query` 和流式节流存在测试盲区），修完并补齐测试后再合入主干。

---

## 2. 必须修清单（Must-Fix，共 5 条）

### M1. `feishu_worker.py` 信号处理吞掉 `SIGINT`/`SIGTERM`，导致主线程永不退出（僵尸进程）

- **证据**：
  - [feishu_worker.py:325-336](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L325-L336)
  - [feishu_worker.py:389-404](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L389-L404)
  - 对照 `lark-oapi 1.9.0` 实际源码 `lark_oapi/ws/client.py:71-73`（`ws_client.start()` 最终阻塞在 `loop.run_until_complete(_select())`，内部为无限 `while True: await asyncio.sleep(3600)`）。
- **影响**：本地按 `Ctrl+C`（`SIGINT`）或容器 `docker stop`（`SIGTERM`）时，自定义信号处理器仅调用 `_stop_worker(state)` 停掉后台守护线程（DB/Redis/Gateway/心跳全部关闭），却吞掉了默认 `KeyboardInterrupt` 且未中止主线程的 `ws_client.start()`。进程会陷入半死僵尸态：主线程持续接收飞书消息并丢弃（`Feishu worker loop/service not ready; event dropped`），直到被 `SIGKILL` 强制杀死。
- **修复建议**：
  - 在 `_request_stop()` 中同时停止主线程 WebSocket 循环（如通过 `lark.ws.client.loop.call_soon_threadsafe(...)` 关闭连接并停止主循环，或在信号处理器中触发 `KeyboardInterrupt`/`SystemExit` 以跳出 `ws_client.start()` 并执行 `finally` 中的 `_stop_worker(state)` 与 `worker_thread.join()`）。

### M2. `feishu_worker.py` 发生 WebSocket 致命异常时返回 exit code `0`，破坏 `restart: on-failure` 且丢失错误状态上报

- **证据**：
  - [feishu_worker.py:397-404](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L397-L404)
  - [docker-compose.yml:142](file:///F:/code/ai/MES-RAG/docker-compose.yml#L142)（`restart: on-failure`）
- **影响**：
  1. `ws_client.start()` 抛出未恢复异常（如 `ClientException` 鉴权/连接数超限或网络异常中断）后，`main()` 仍执行 `return 0`。Docker 会认定容器正常退出，**不会触发 `restart: on-failure` 自动重启**。
  2. `state["fatal_error"]` 赋值后紧接着调用 `_request_stop()` 取消 `_heartbeat_loop`，`"error"` 状态来不及写入 Redis，监控页最多需等待 35 秒 TTL 过期才感知异常。
- **修复建议**：
  - 引入 `exit_code = 0`，在 `except Exception` 分支置 `exit_code = 1`；在后台清理关闭 `redis_client` 前若存在 `state["fatal_error"]`，显式写一次 `write_feishu_worker_status(redis_client, "error", ...)`，最后 `return exit_code`（仅 `FEISHU_ENABLED=false`、缺凭证或收到停机信号时返回 `0`）。

### M3. `service.py` 与 `cards.py` 对“近似参考（黄头）”的备用判定不一致

- **证据**：
  - [service.py:344-349](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L344-L349)
  - [cards.py:305-312](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L305-L312)
- **影响**：当 `rejected=True`、`reject_stage="llm_self_check"`、`citation_mode=""` 且 `raw_citations` 非空时，`service.py` 会按近似参考构造来源按钮；但 `cards.py` 只认 `citation_mode == "approximate_reference"`，结果画成**灰头卡片**并把所有 `source_buttons` 丢掉，两边判断标准不统一。
- **修复建议**：把三色判定收口成一个共用函数（例如在 `cards.py` 提供 `resolve_card_mode(rejected, reject_stage, diagnostics, has_citations)` 供 `service.py` 和 `cards.py` 一起调用，或在 `service.py` 命中这一分支时同步补写 `diag["citation_mode"] = "approximate_reference"`）。

### M4. 反馈回调误用数据库 UUID 作为飞书消息 ID，且 `patch_card` 失败（含 14 天过期）无降级提示

- **证据**：
  - [service.py:685-689](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L685-L689)、[service.py:696-700](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L696-L700)、[service.py:716-720](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L716-L720)
  - 对照方案 D3（[feishu_bot_plan.md:153](file:///F:/code/ai/MES-RAG/doc/feishu_bot_plan.md#L153)）
- **影响**：
  1. `action.card_message_id or str(msg.get("id") or "")` 在 `card_message_id` 为空时会把 PostgreSQL 的 `messages.id`（UUID）传给飞书 `im.v1.message.patch`，必然导致 OpenAPI 参数报错。
  2. 当卡片超过飞书 14 天不可 patch 限制或限流导致 `_safe_patch` 返回 `False` 时，代码忽略了返回值：点赞/点踩虽已落库但用户无任何确认提示；点击“有问题”展开 5 错例按钮失败后用户陷入静默无响应。
- **修复建议**：
  - 移除 `or str(msg.get("id") or "")` 的错误回退。
  - 检查 `patched = await self._safe_patch(action.card_message_id, card, ...)`：若 `not patched`，在 `fb_up` / `fb_down_submit` 时通过 `chat_id`（优先 `action.chat_id`，回退 `store.get_conversation_chat_id`）降级发送文本确认（如“已记录到错例监控”）；在 `fb_down_expand` 时降级发送提示文本或新卡片。

### M5. 核心路径存在明显测试盲区：`vlm_query.py` 零覆盖、流式节流用常量时钟未测 `build_streaming_card`、`/api/observability/stats` 缺测试

- **证据**：
  - [test_feishu_service.py:625, 652, 667, 732](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L625-L732)：全部 monkeypatch 了 `service_mod.extract_question_from_image`，真实 [vlm_query.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py) **零行被测试执行**；且 `fake_timeout`（line 664-665）抛出 `asyncio.TimeoutError`，与真实 [vlm_query.py:147-149](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py#L147-L149) 捕获超时并返回 `VlmQueryResult(ok=False, reason="timeout")` 的契约相反。
  - [test_feishu_service.py:479](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L479) 与 [test_feishu_service.py:536-556](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L536-L556)：测试注入常量时钟 `clock=lambda: 100.0`，20 个 `delta` 计算出的 `now - last_patch_ts` 恒为 `0.0 < 0.35`，导致**流式刷新 0 次触发**、`cards.build_streaming_card` 从未执行，断言 `len(api.patches) < 20` 无法验证节流生效。
  - [test_feishu_highlight_and_api.py:154-172](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_highlight_and_api.py#L154-L172)：仅测了 `main_mod.health()`，未测 `main_mod.observability_stats()` 返回 `feishu` 状态与禁用态零 Redis 访问。
- **影响**：FR-FS-06（VLM 识图）、FR-FS-08（节流流式刷卡）、FR-FS-20（监控总览状态接口）均缺少对真实实现的回归保护。
- **修复建议**：
  1. 补充 `vlm_query` 直接单元测试（用 Pillow 生成测试图 + Mock `ModelGateway.chat`），验证 `role="vlm_hd"`、`scene="feishu_vlm_query"`、超 10MB 拦截、EXIF/RGBA 转换、`readable=false` 拒答、30s 超时返回 `reason="timeout"`（并在 `service` 测试中覆盖 `result.reason == "timeout"` 分支）及图文混排拼装。
  2. 将 `test_text_streaming_throttle_and_top1_highlight_cache` 的时钟改为递增步进（如每次推进 `0.1s`），断言流式中间帧实际触发多次 `build_streaming_card` 刷卡（`> 0` 且 `< 20`），且内容递增。
  3. 补充 `observability_stats()` 的 `feishu` 字段单测（覆盖 `disabled` 零 Redis 与 `connected`）。

---

## 3. 建议修清单（Should-Fix，共 9 条）

| 编号 | 问题与证据 | 影响与修复建议 |
| :--- | :--- | :--- |
| **S1** | **并发编辑残留的冗余与迁就代码**：[service.py:24, 32](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L24-L32) 重复 import `highlight_image`；[service.py:60-67](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L60-L67) `IncomingCardAction` 并存 `action_value` 与 `value` 别名；[service.py:257-259](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L257-L259) 对 `FeishuStore` 稳定签名做多余防御分支；[service.py:494](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L494) `_resolve_citation_image` 参数 `send_image` 未使用；[main.py:1035](file:///F:/code/ai/MES-RAG/backend/app/main.py#L1035) `_libreoffice_lock` 抽离后残留未用；[App.vue:574, 579](file:///F:/code/ai/MES-RAG/frontend/src/App.vue#L574-L579) 深链初始化重复调用两次 `loadConversations()`。 | 降低可维护性。建议顺手清理冗余导入、未用变量/参数与重复调用，统一 `IncomingCardAction.action_value`。 |
| **S2** | **需求范围外改动 `test_model_endpoint_api` 校验顺序**：[main.py:446-470](file:///F:/code/ai/MES-RAG/backend/app/main.py#L446-L470)（见第 4 节疑点 1 核查）。 | SSRF 防护未被放松，但属于飞书需求范围外的安全接口修改。建议评估是否回退该改动并改用测试层 DNS Mock，或在合并说明中显式留痕。 |
| **S3** | **Card JSON 2.0 长按钮/5 按钮单行横排的移动端适配风险**：[cards.py:168-177](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L168-L177) 将 3 个约 24 字示例问题按钮横排在同一 `column_set`（`flex_mode="none"`）；[cards.py:237-245](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L237-L245) 将 5 个错例原因按钮挤在同一行。 | 飞书手机端窄屏可能文字截断或按钮挤压。建议示例问题改为纵向逐个 `button` 元素排列，5 个错例按钮使用 `flex_mode="flow"` 或拆为两行。 |
| **S4** | **卡片交互回调缺少 `event_id` 幂等去重**：[service.py:538-560](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L538-L560) 未检查 `action.event_id`。 | 若网络抖动触发飞书重推卡片回调，`view_source` 可能发送两张重复图片，`new_conv` 可能新建两条空会话。建议在 `action.event_id` 非空时通过 `feishu:evt:card:{event_id}` 去重。 |
| **S5** | **同事务写入的 `user`/`assistant` 消息缺少排序 tiebreaker**：[store.py:183-194](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L183-L194) 与 [store.py:220-243](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L220-L243)。 | Postgres 同一事务中 `DEFAULT now()` 返回相同时间戳，`ORDER BY created_at DESC LIMIT 6` 在无次级键时存在单轮 `assistant` 与 `user` 倒序风险。建议 `get_history` 改为 `ORDER BY created_at DESC, CASE WHEN role = 'assistant' THEN 0 ELSE 1 END ASC`（或插入 `assistant` 时使用 `clock_timestamp()`）。 |
| **S6** | **`message_id is None` 时仍渲染来源按钮**：[cards.py:367-405](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L367-L405)。 | 若落库失败 `message_id=None`，反馈按钮已隐藏，但 `source_buttons` 仍生成带 `msg_id: None` 的无效按钮。建议增加 `and message_id` 判断。 |
| **S7** | **`docker-compose.yml` 单独启用 `--profile feishu` 依赖 `db-init`（仅属 `app` profile）**：[docker-compose.yml:40, 141, 157-158](file:///F:/code/ai/MES-RAG/docker-compose.yml#L40-L158)。 | 必须同时传 `--profile app --profile feishu` 才能启动，单传 `--profile feishu` 会报错。建议在文件注释标明组合启动命令，或将 `db-init` 的 `profiles` 设为 `["app", "feishu"]`。 |
| **S8** | **`vlm_query.py` 在 `readable=True` 且五项提取字段全空但有 `user_text` 时摘要不准确**：[vlm_query.py:163-204](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py#L163-L204)。 | 此时会展示误导性的“已提取图片关键信息”。建议仅在 `has_fields` 为真时视为识图命中，否则提示“图片未提取到有效信息，将按补充文字检索”或按模糊处理。 |
| **S9** | **补充 `LarkApiClient` 与 `FeishuStore` 剩余方法的单元测试**：[client.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/client.py)、[store.py:163-196, 258-337](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L163-L337)。 | 降低首次联调时 OpenAPI 响应解析（尤其是流式下载 10MB 截断）与 `jsonb_set` / `get_message_with_context` SQL 的回归风险。 |

---

## 4. 并发编辑一致性与专项疑点核查结果

### 4.1 并发编辑一致性核查

- **语法与结构完整性**：工作区 12 个修改文件 + 15 个新增文件均无冲突标记；全量 97 个后端测试和前端 `vue-tsc`/`vite build` 均通过；`lark-oapi>=1.4.0` 已同步写入 [backend/pyproject.toml:28](file:///F:/code/ai/MES-RAG/backend/pyproject.toml#L28) 与 [Dockerfile:72](file:///F:/code/ai/MES-RAG/Dockerfile#L72)。
- **模块间调用签名交叉核对**：
  - `feishu_worker.py` <-> `service.py`：事件提取字段（`IncomingFeishuMessage`、`IncomingCardAction`、`(open_id, chat_id)`）与 `FeishuBotService` 构造及三个 handler 签名匹配；实测 `lark-oapi 1.9.0` 的 `P2CardActionTriggerResponse`、`P2ImChatAccessEventBotP2pChatEnteredV1Data`、`P2CardActionTriggerData`、`GetMessageResourceResponse`、`CreateImageRequestBody`、`ws.Client._conn` 字段均与代码一致。
  - `service.py` <-> `cards.py` / `client.py` / `store.py` / `parser.py` / `vlm_query.py` / `highlight_image.py`：函数参数名与返回类型整体一致，但发现 **4 处并发编辑拼接/互迁痕迹**：
    1. `service.py:344-349` 与 `cards.py:305-312` 对近似参考兜底判定不一致（见 **M3**）；
    2. `service.py:685, 696, 716` 误把 `msg["id"]`（DB UUID）作为 `card_message_id` 回退（见 **M4**）；
    3. `service.py` 中并存 `IncomingCardAction.action_value`/`value`、重复 import、未用参数 `send_image` 及对 `store` 返回值的多余兼容分支（见 **S1**）；
    4. `test_feishu_service.py` 未覆盖真实 `vlm_query.py`（且超时 mock 契约相反）、用常量时钟导致流式 `delta` 节流与 `build_streaming_card` 未真正运行（见 **M5**）。

### 4.2 疑点 1 核实：`test_model_endpoint_api` 校验顺序与 SSRF

- **修改位置**：改在 [backend/app/main.py:446-470](file:///F:/code/ai/MES-RAG/backend/app/main.py#L446-L470) 的 FastAPI 路由函数 `test_model_endpoint_api`（`POST /api/settings/models/test`），不是测试文件，所以 `git status` 里看不到既有测试文件变动。
- **原因**：原逻辑先调用 `validate_model_base_url`（含真实 `socket.getaddrinfo` DNS 解析），再调用 `is_origin_allowed_for_stored_key`。在本地开启代理/Fake-IP DNS（将 `attacker.example` 解析为 `198.18.x.x` 保留地址）的环境下，既有测试 [test_security_guards.py:316-326](file:///F:/code/ai/MES-RAG/backend/tests/test_security_guards.py#L316-L326) 会先被内网 SSRF 规则拦截而导致期望文案不匹配。执行模型将 `validate_api_key_env_name` 与 `is_origin_allowed_for_stored_key` 移至 `validate_model_base_url` 之前。
- **安全性结论**：**SSRF 校验未被放松**。`validate_model_base_url(req.base_url, allow_private=settings.allow_private_model_urls)` 仍在构造 `AsyncOpenAI`/`httpx` 客户端前无条件执行，且该路由受 `Depends(require_admin)` 保护，未引入新的安全绕过。但该改动超出本次飞书任务范围，已列入 **S2** 建议团队确认去留。

### 4.3 疑点 2 核实：`backend/uv.lock` 大幅变动

- 通过脚本逐包对比 `HEAD:backend/uv.lock` 与工作区 [backend/uv.lock](file:///F:/code/ai/MES-RAG/backend/uv.lock)，**全量依赖中仅 4 个包变化，未误删任何既有依赖**：
  - 新增：`lark-oapi 1.9.0`
  - 新增：`pycryptodome 4.8.0`（`lark-oapi` 传递依赖）
  - 新增：`requests-toolbelt 1.0.0`（`lark-oapi` 传递依赖）
  - 降级：`websockets` `17.4` -> `15.0.1`
- **原因与“删多于增”解释**：实查 `lark-oapi 1.9.0` 元数据声明了硬约束 `websockets<16,>=11`，故 `uv` 将 `websockets` 解析至 `15.0.1`。`websockets 17.4` 在锁文件中包含 127 个 wheel 条目，而 `15.0.1` 仅包含 23 个 wheel 条目，净减少 104 行 wheel 元数据，导致 diff 呈现 218 行变动且删多于增。**属正常锁文件更新，无误删或异常降级风险。**

### 4.4 强制硬边界与分歧取舍（D1 ~ D11）核查

- **硬边界**：
  - `FEISHU_ENABLED=false` 零影响：**通过**（实测导入 `app.main` 与 `app.workers.feishu_worker` 不加载 `lark_oapi`；`get_feishu_worker_status` 短路零 Redis 调用；`python -m app.workers.feishu_worker` 正常 exit 0；全量 97 测试通过）。
  - 不读改 `.env` 真实凭证：**通过**（仅更新 `.env.example`）。
  - 日志不打印 secret/token/图片内容：**通过**（`feishu_app_secret` 设 `repr=False`，各模块仅记录异常类名或状态码，未输出密钥/token/base64）。
  - 不引入 LangChain/LangGraph：**通过**（检索零匹配）。
  - 示例问题无真实厂商/客户名：**通过**（[cards.py:13-17](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L13-L17) 为 3 条通用工业资料示例问题）。
- **分歧取舍核查（D1 ~ D11）**：
  - D2、D5、D6、D9、D10 与方案完全一致。
  - D1（三态判定）：主路径一致，但存在 `service.py` 与 `cards.py` 回退分支不一致（**M3**）。
  - D3（Card JSON 2.0 + `patch`）：主路径一致，但缺失 14 天 patch 失败的降级文本提示（**M4**）。
  - D4（双循环 + 快速返回）：回调包装满足 <50ms，但停机信号处理存在僵死问题（**M1**）。
  - D7（独立 `feishu` profile + `on-failure`）：配置一致，但异常退出返回 `0` 导致无法自动重启（**M2**）。
  - D8（10s 心跳 + `/health` & `/api/observability/stats`）：实现一致，缺 `observability_stats` 自动化测试（**M5**）。
  - D11（`post` 双结构 + 灰头反馈规则）：`post` 双结构完整实现；灰头越界卡不展示反馈与来源按钮，但保留了 `在 Web 端查看` 按钮（实现按 FR-FS-17 优先，与 D11 仅留“新对话”略有差异，不违背需求，可接受）。

---

## 5. 需求逐条覆盖表（FR-FS-01 ~ FR-FS-20）

| 编号 | 需求名称 | 覆盖状态 | 证据与说明 |
| :--- | :--- | :---: | :--- |
| FR-FS-01 | WebSocket 长连接与独立进程 | **部分** | [feishu_worker.py:360-404](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L360-L404)、[docker-compose.yml:136-161](file:///F:/code/ai/MES-RAG/docker-compose.yml#L136-L161) 已实现独立进程与双循环，但存在停机僵死（**M1**）与异常返回码 `0`（**M2**）。 |
| FR-FS-02 | 未配置时零影响 | **已实现** | [config.py:93,178](file:///F:/code/ai/MES-RAG/backend/app/core/config.py#L93)、[status.py:36-37](file:///F:/code/ai/MES-RAG/backend/app/feishu/status.py#L36-L37)、[feishu_worker.py:341-350](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L341-L350)、[feishu/__init__.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/__init__.py)；实测全量 97 测试通过、零 `lark_oapi`/Redis。 |
| FR-FS-03 | 仅限私聊与用户白名单 | **已实现** | [service.py:93-97,118-123,528-529,539-540](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L93-L123)，群聊忽略、白名单留空放行、配置后非名单返回权限提示。 |
| FR-FS-04 | 欢迎引导与示例提问 | **已实现** | [parser.py:10,36-37](file:///F:/code/ai/MES-RAG/backend/app/feishu/parser.py#L10)、[cards.py:13-17,159-179](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L159-L179)、[service.py:137-139,527-535,562-583](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L527-L583)（移动端按钮排版建议见 **S3**）。 |
| FR-FS-05 | 文字提问 | **已实现** | [parser.py:31-40,104-105](file:///F:/code/ai/MES-RAG/backend/app/feishu/parser.py#L31-L40)、[service.py:147-153,286](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L147-L153)。 |
| FR-FS-06 | 截图/拍照提问（复用 VLM） | **部分** | [vlm_query.py:44-205](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py#L44-L205)、[client.py:142-190](file:///F:/code/ai/MES-RAG/backend/app/feishu/client.py#L142-L190)、[service.py:159-241](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L159-L241)、[cards.py:127-133](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L127-L133) 代码完整，但 `vlm_query.py` 零测试覆盖且超时 mock 契约错位（**M5**）。 |
| FR-FS-07 | 不支持的消息类型兜底 | **已实现** | [parser.py:124](file:///F:/code/ai/MES-RAG/backend/app/feishu/parser.py#L124)、[service.py:38,134-136](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L134-L136)，文案与需求完全一致。 |
| FR-FS-08 | 阶段状态与流式刷新 | **部分** | [service.py:41-45,281-314](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L281-L314)、[cards.py:182-194](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L182-L194) 实现阶段切换与 350ms 节流，但测试固定常量时钟未实际验证流式刷新与 `build_streaming_card`（**M5**）。 |
| FR-FS-09 | 三态卡片样式 | **部分** | [cards.py:287-419](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L287-L419)、[service.py:339-384](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L339-L384) 蓝/黄/灰主路径完整，但 `service.py` 与 `cards.py` 对近似参考兜底判定不一致（**M3**）。 |
| FR-FS-10 | 原话核验与耗时信息 | **已实现** | [cards.py:136-147,407](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L136-L147)，支持核验通过率、实体差异数与纯耗时降级。 |
| FR-FS-11 | 超长回答保护 | **已实现** | [cards.py:9-11,95-124,188-194,419](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L95-L124)，6000 字符截断 + 整卡 JSON <= 26KB 二分裁短 + Web 端引导提示。 |
| FR-FS-12 | 正常命中自动贴 Top-1 标黄图 | **已实现** | [preview.py:69-91](file:///F:/code/ai/MES-RAG/backend/app/ingestion/preview.py#L69-L91)、[highlight_image.py:78-182](file:///F:/code/ai/MES-RAG/backend/app/feishu/highlight_image.py#L78-L182)、[service.py:432-479](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L432-L479)、[cards.py:348-365](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L348-L365)。 |
| FR-FS-13 | 其余来源按需出图与无状态回调 | **已实现** | [cards.py:367-404](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L367-L404)、[service.py:367-378,585-626](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L585-L626)、[store.py:280-322](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L280-L322)（`message_id is None` 边界见 **S6**）。 |
| FR-FS-14 | Markdown 降级与图片缓存 | **已实现** | [highlight_image.py:90-91](file:///F:/code/ai/MES-RAG/backend/app/feishu/highlight_image.py#L90-L91)、[service.py:382-383,485-486,501-524,608-611](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L501-L524)、[store.py:28-30,78-99](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L78-L99)（Redis TTL 24h）。 |
| FR-FS-15 | 私聊连续对话与超时重置 | **已实现** | [store.py:102-196](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L102-L196)、[parser.py:11,38-39](file:///F:/code/ai/MES-RAG/backend/app/feishu/parser.py#L11)、[service.py:140-143,252-259,548-552](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L140-L143)（同事务历史排序建议见 **S5**）。 |
| FR-FS-16 | Web 端历史对话查看 | **已实现** | [004_feishu_channel.sql:5-11](file:///F:/code/ai/MES-RAG/backend/migrations/004_feishu_channel.sql#L5-L11)、[main.py:1713-1740](file:///F:/code/ai/MES-RAG/backend/app/main.py#L1713-L1740)、[api.ts:623-629](file:///F:/code/ai/MES-RAG/frontend/src/api.ts#L623-L629)、[ChatView.vue:336,697-700](file:///F:/code/ai/MES-RAG/frontend/src/components/ChatView.vue#L336)。 |
| FR-FS-17 | 卡片跳转 Web 端 | **已实现** | [config.py:98,187-189](file:///F:/code/ai/MES-RAG/backend/app/core/config.py#L187-L189)、[cards.py:150-156,279-280,328](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L150-L156)、[App.vue:575-584](file:///F:/code/ai/MES-RAG/frontend/src/App.vue#L575-L584)。 |
| FR-FS-18 | 卡片点赞与点踩交互 | **部分** | [cards.py:20-28,224-284](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L224-L284)、[service.py:660-720](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L660-L720)、[store.py:339-392](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L339-L392) 5 枚举与落库完整，但存在误用 DB UUID 及 14 天 patch 失败无降级提示（**M4**）。 |
| FR-FS-19 | 监控页错例区分来源 | **已实现** | [004_feishu_channel.sql:14-18](file:///F:/code/ai/MES-RAG/backend/migrations/004_feishu_channel.sql#L14-L18)、[main.py:2056-2245](file:///F:/code/ai/MES-RAG/backend/app/main.py#L2056-L2245)、[api.ts:47-66,284-288](file:///F:/code/ai/MES-RAG/frontend/src/api.ts#L47-L66)、[App.vue:198-210](file:///F:/code/ai/MES-RAG/frontend/src/App.vue#L198-L210)、[OverviewView.vue:415-470](file:///F:/code/ai/MES-RAG/frontend/src/components/OverviewView.vue#L415-L470)。 |
| FR-FS-20 | 监控页显示飞书连接状态 | **部分** | [status.py:18-90](file:///F:/code/ai/MES-RAG/backend/app/feishu/status.py#L18-L90)、[feishu_worker.py:109-127,204-221](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L109-L127)、[main.py:544,3108](file:///F:/code/ai/MES-RAG/backend/app/main.py#L544)、[OverviewView.vue:233-245](file:///F:/code/ai/MES-RAG/frontend/src/components/OverviewView.vue#L233-L245) 已实现，但致命退出未即时写入 `error`（**M2**）且 `observability_stats` 缺单测（**M5**）。 |

---

## 6. 实际执行的验证命令与结果

| 序号 | 命令 | 结果 |
| :--- | :--- | :--- |
| 1 | `git status -uall --short` 与 `git diff --stat` | 通过：12 个已跟踪文件修改、15 个新增代码/迁移/测试文件 + 2 份需求/方案文档，无 `.env` 改动。 |
| 2 | Python 对比 `HEAD:backend/uv.lock` 与工作区 `backend/uv.lock` + 检查 `lark-oapi 1.9.0` 元数据 | 通过：仅新增 `lark-oapi==1.9.0`、`pycryptodome==4.8.0`、`requests-toolbelt==1.0.0`，并将 `websockets` 按 `lark-oapi` 约束（`websockets<16,>=11`）降级为 `15.0.1`。 |
| 3 | `Select-String` 扫描新增 Python 文件的硬边界关键词（`langchain\|langgraph\|feishu_app_secret\|tenant_access_token\|data:image\|dotenv\|\.env`） | 通过：零 LangChain/LangGraph、零 `.env` 读写、零密钥/token/base64 日志输出。 |
| 4 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\python.exe -m app.workers.feishu_worker` | 通过：输出 `[INFO] FEISHU_ENABLED is false, skipping feishu_worker startup.`，退出码 `0`，无异常栈。 |
| 5 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\pytest.exe -q` | 通过：**97 passed, 6 warnings in 197.30s**（无失败、无跳过）。 |
| 6 | `cd frontend; npx vue-tsc --noEmit` | 通过：退出码 `0`，零 TypeScript 类型错误。 |
| 7 | `cd frontend; npm run build` | 通过：退出码 `0`，`vite build` 耗时 `21.89s` 成功产出 `frontend/dist/`。 |


---

## 7. 复审轮次 1（M1 ~ M5 修复核查）

> **复审范围**：核查 M1 ~ M5 的代码与测试修复是否真正解决且未引入新问题；确认 S1 ~ S9 与既有跟踪文件（12 个）维持原样未动。

### 7.1 更新后的总体结论

**结论：可合并**

初审提出的 **5 项必须修问题（M1 ~ M5）已全部修好**，没引入新 bug，也没触碰硬性边界（`FEISHU_ENABLED=false` 零影响、没动 `.env`、日志脱敏、零 LangChain/LangGraph）；后端全量 110 个单测、前端 TypeScript 检查和生产构建都通过。第 3 节的建议修清单（S1 ~ S9）维持原样记录，不阻塞合并，后续迭代再按需清理。

### 7.2 M1 ~ M5 逐条复审判定

| 编号 | 判定 | 复审证据与核查要点 |
| :--- | :---: | :--- |
| **M1** | **已解决** | [feishu_worker.py:342-359](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L342-L359)、[feishu_worker.py:412-429](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L412-L429)：信号处理器先在 `try` 中调用 `stop_cb()`（线程安全设置后台 `stop_event`），再在 `finally` 中 `raise KeyboardInterrupt`（未用 `os._exit`）。结合 `lark_oapi/ws/client.py:16-31`（仅捕获 `Exception`）及本地实跑 `SIGINT`/`SIGTERM` 注入 `loop.run_until_complete(_select())` 验证，两种信号均能立即触发 `stop_cb` 并跳出无限循环，顺利执行 `finally` 中的 `worker_thread.join(timeout=10.0)` 后返回 `0`。配套单测 [test_feishu_service.py:1266-1283](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1266-L1283)、[test_feishu_service.py:1360-1363](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1360-L1363) 通过。 |
| **M2** | **已解决** | [feishu_worker.py:204-216](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L204-L216)、[feishu_worker.py:273-294](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L273-L294)、[feishu_worker.py:416-429](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L416-L429)：`main()` 在 `ws_client.start()` 非 `KeyboardInterrupt` 异常分支设置 `exit_code = 1` 并先写 `state["fatal_error"]` 再 `_request_stop()`，满足 Docker `restart: on-failure` 语义；`_worker_main` 的 `finally` 严格在 `heartbeat_task.cancel()` 之后、`redis_client.aclose()` 之前调用 `_write_fatal_error_status`，且主线程 `join` 等待其完成（已通过 `_worker_main` 实跑脚本确认 `set` 早于 `aclose`）。配套 3 个单测 [test_feishu_service.py:1286-1363](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1286-L1363) 通过。 |
| **M3** | **已解决** | [cards.py:34-50](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L34-L50)、[cards.py:324-330](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L324-L330)、[service.py:337-353](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L337-L353)：抽离唯一判定函数 `resolve_card_mode` 供 `service.py` 与 `cards.py` 共用；`service.py:337` 先对 `done_data["diagnostics"]` 做浅拷贝 `dict(...)`，不污染调用方入参，并在命中黄头且 `citation_mode` 缺省时回填 `"approximate_reference"`，与 Web 端及重启后 `_rebuild_card` 保持一致、无副作用。配套单测 [test_feishu_cards_and_parser.py:408-437](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_cards_and_parser.py#L408-L437)、[test_feishu_service.py:1181-1204](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1181-L1204) 通过。 |
| **M4** | **已解决** | [service.py:682-732](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L682-L732)：移除 DB UUID 回退，3 个反馈回调均只向 `_safe_patch` 传 `action.card_message_id`；`fb_up` / `fb_down_submit` 先落库再尝试 patch，patch 失败或 ID 为空时通过 `_resolve_action_chat_id`（优先 `action.chat_id`，异常安全回退 `store.get_conversation_chat_id`）发送明确降级确认文案；`fb_down_expand` 失败时也给出明确降级文本提示。配套单测 [test_feishu_service.py:1207-1264](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1207-L1264) 通过。 |
| **M5** | **已解决** | 1. 新增 [test_feishu_vlm_query.py](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_vlm_query.py)（5 个用例）直接测真实 `normalize_image_to_data_url`（真实 Pillow RGBA/EXIF 旋转/缩放并反向解码验证）与 `extract_question_from_image`（仅 mock 外部 `gateway.chat`，覆盖 `vlm_hd`/`feishu_vlm_query`、图文混排、超 10MB、坏图、`readable=false`、真实 `asyncio.wait_for` 超时、`vlm_error` 与 fenced JSON）；<br>2. [test_feishu_service.py:684-700](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L684-L700) 对齐真实超时返回契约 `VlmQueryResult(ok=False, reason="timeout")`；<br>3. [test_feishu_service.py:537-573](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L537-L573) 改用递增 `SteppingClock` 并 spy 真实 `build_streaming_card`，实测触发多帧流式刷卡且正文递增；<br>4. [test_feishu_highlight_and_api.py:308-344](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_highlight_and_api.py#L308-L344) 补齐 `observability_stats()` 的 `disabled`（零 Redis）与 `connected` 两态测试。 |

### 7.3 需求覆盖状态更新

随着 M1 ~ M5 修复完成，原第 5 节中标记为“部分”的 6 项需求（**FR-FS-01、FR-FS-06、FR-FS-08、FR-FS-09、FR-FS-18、FR-FS-20**）均已转为**已实现**，**FR-FS-01 ~ FR-FS-20 全部 20 项需求达成已实现**。

### 7.4 复审轮次 1 实际执行的验证命令与结果

| 序号 | 命令 | 结果 |
| :--- | :--- | :--- |
| 1 | `git status -uall --short` 与 `git diff --stat` | 通过：12 个已跟踪文件 diff 行数与初审完全一致（未动 S1~S9），新增 [test_feishu_vlm_query.py](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_vlm_query.py)。 |
| 2 | Python 实测 `_install_signal_handlers` 在 `loop.run_until_complete(_select())` 中响应 `SIGINT` 与 `SIGTERM` | 通过：两次均输出 `broke out of _select via KeyboardInterrupt, stopped= [True]`。 |
| 3 | Python 实测 `_worker_main` 在 `state["fatal_error"]` 设置后退出时的 Redis 调用时序 | 通过：`EVENT_ORDER: ['set', 'set', 'aclose']`，错误心跳在 `redis.aclose()` 之前写入。 |
| 4 | Python AST 校验全部 15 个新增/飞书相关 `.py` 文件 | 通过：`AST OK across 15 files, 0 duplicate top-level defs`。 |
| 5 | `Select-String` 复核 M1~M5 涉及文件的硬边界关键词 | 通过：无 `os._exit`、无 `.env` 读写、无密钥泄露、无 LangChain/LangGraph。 |
| 6 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\python.exe -m app.workers.feishu_worker` | 通过：输出跳过提示，退出码 `0`。 |
| 7 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\pytest.exe tests/test_feishu_vlm_query.py tests/test_feishu_cards_and_parser.py tests/test_feishu_highlight_and_api.py tests/test_feishu_service.py -v` | 通过：**47 passed, 6 warnings in 67.68s**。 |
| 8 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\pytest.exe -q` | 通过：**110 passed, 6 warnings in 205.47s**（全量无失败、无跳过）。 |
| 9 | `cd frontend; npx vue-tsc --noEmit` 与 `npm run build` | 通过：`vue-tsc` 退出码 `0`；`vite build` 耗时 `23.60s` 成功产出 `frontend/dist/`。 |


---

## 8. 复审轮次 2：S1 ~ S9 修复核查与「说人话」清理

> **本轮范围**：逐条复核 S1 ~ S9 的代码与测试改动，确认没有引入新问题或改动范围外逻辑；按已安装的中文去 AI 味规则（`readme-plain-zh`、`de-ai-writing`、`humanizer-zh`）清理飞书改动里的文档、用户可见文案和代码注释，最后全量复跑前后端验证。

### 8.1 最终结论

**结论：可合并**

S1 ~ S9 全部真实落盘并通过复核，未引入新缺陷，也没有触碰 `.env` 或任务范围外的业务逻辑。文案和文档的「说人话」清理已完成并同步更新对应测试断言，后端全量 **120 passed**、前端 `vue-tsc` 和 `vite build` 全部通过。

### 8.2 S1 ~ S9 逐条复审结果

| 编号 | 判定 | 代码与测试核实证据 |
| :--- | :---: | :--- |
| **S1** | **通过** | [service.py:25-29, 63-69, 254-259, 489-495, 602](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L25-L69) 合并了重复 import，去掉 `IncomingCardAction.value` 别名、多余的 `store` 兼容判断和未用参数 `send_image`；[preview.py:66, 84](file:///F:/code/ai/MES-RAG/backend/app/ingestion/preview.py#L66) 与 [main.py:49, 1192](file:///F:/code/ai/MES-RAG/backend/app/main.py#L49) 共用同一个 `libreoffice_lock` 单例（已用 Python 实跑 `m.preview_libreoffice_lock is p.libreoffice_lock` 且无残留 `_libreoffice_lock`，反而消除了原先双锁竞态）；[App.vue:662-672](file:///F:/code/ai/MES-RAG/frontend/src/App.vue#L662-L672) 去掉了深链加载时的重复 `loadConversations()`。 |
| **S2** | **通过** | [main.py:446-467](file:///F:/code/ai/MES-RAG/backend/app/main.py#L446-L467) 已完整恢复 `test_model_endpoint_api` 原始校验顺序（`git diff HEAD` 零改动），`validate_model_base_url` 仍在任何客户端构造与请求前无条件执行，SSRF 防护无松动。[test_security_guards.py:274-287](file:///F:/code/ai/MES-RAG/backend/tests/test_security_guards.py#L274-L287) 的 DNS mock 仅针对本用例内 `attacker.example` / `openrouter.ai` 两个域名返回公网 IP，字面量 IP（`169.254.169.254`、`127.0.0.1`）与其他域名全部走真实路径，且用例结束后自动还原，没有掩盖任何真实 SSRF 校验。 |
| **S3** | **通过** | [cards.py:189-192](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L189-L192) 将欢迎卡 3 个示例问题改为独立纵向 `button` 元素；[cards.py:90-98, 258](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L258) 将 5 个错例原因按钮改为 `column_set` `flex_mode="flow"` 自动换行，并由 [test_feishu_cards_and_parser.py:325-333, 423-430](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_cards_and_parser.py#L325-L333) 断言验证。 |
| **S4** | **通过** | [store.py:49-57](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L49-L57) 新增 `is_duplicate_card_event`，使用独立键 `feishu:evt:card:{event_id}`、TTL `EVT_TTL_SEC = 600`；`event_id` 为空或 Redis 不可用时返回 `False` 不误拦。[service.py:541-542](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L541-L542) 在白名单检查后、动作分发前执行去重，[test_feishu_service.py:942-944, 1279-1305](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1279-L1305) 覆盖了重复拦截与空 `event_id` 放行。 |
| **S5** | **通过** | [store.py:194-204](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L194-L204) 改为 `ORDER BY created_at DESC, CASE WHEN role = 'assistant' THEN 0 ELSE 1 END ASC LIMIT %s`，同时间戳一轮内 SQL 先取 `assistant` 再取 `user`，经 `reversed(rows)` 后严格恢复为 `[user, assistant]` 时间正序。配套单测 [test_feishu_service.py:1308-1334](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1308-L1334) 通过。 |
| **S6** | **通过** | [cards.py:378, 397](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L378) 在蓝头和黄头分支均增加了 `and message_id` 判断；`message_id=None` 时仍正确判定卡头颜色，同时隐藏全部 `view_source` 按钮，避免生成 `msg_id: None` 的失效按钮。配套单测 [test_feishu_cards_and_parser.py:351-368](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_cards_and_parser.py#L351-L368) 覆盖蓝/黄双态。 |
| **S7** | **通过** | [docker-compose.yml:35-43](file:///F:/code/ai/MES-RAG/docker-compose.yml#L35-L43) 补全了仅启动核心服务与同时启动飞书 worker 的命令注释，并把 `db-init` 归入 `profiles: ["app", "feishu"]`，单独执行 `--profile feishu` 也不会报找不到依赖服务。 |
| **S8** | **通过** | [vlm_query.py:178-184](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py#L178-L184) 在 `has_fields` 为假且仅靠 `user_text` 检索时不再展示误导性的“已提取图片关键信息”，改为明确说明图里没认出有效文字、直接按补充文字查资料。配套单测 [test_feishu_vlm_query.py:135-153](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_vlm_query.py#L135-L153) 通过。 |
| **S9** | **通过** | 新增 [test_feishu_client_and_store_extra.py](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_client_and_store_extra.py)（6 个用例）：直接调用真实 `LarkApiClient` 和 `lark_oapi` 请求构造器，实测流式下载按 64KB 分块并在跨过 10MB 时**立即中止读取**（`assert stream.remaining > 0`），并覆盖精确 10MB、`bytes`/`None`/非法流对象、`patch_card` 失败分支，以及 `FeishuStore.update_feishu_meta`（`jsonb_set` + `autocommit=True`）、`get_message_with_context`（`LEFT JOIN` + 11 字段映射 + 无反馈/缺失记录）和会话查询 SQL。断言均针对真实代码逻辑，不是空测 mock。 |

### 8.3 「说人话」清理清单

仅调整措辞，未改动任何逻辑、接口、字段名或配置项名；同步更新了受影响的测试字符串断言。

| 文件 | 典型问题类型 | 改前大意 -> 改后大意 |
| :--- | :--- | :--- |
| [cards.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py) | 示例问题三段式公文腔、欢迎语误导、卡片提示机器味 | “请梳理资料中的核心系统架构、主要模块与业务流程” -> “资料里这套系统分哪几个模块，主流程怎么跑？”；欢迎卡去掉不存在的“点击下方按钮开启新对话”；“请选择错例原因（点击后立即提交）：” -> “哪里不对？点一下直接提交：”；“无法基于资料回答” -> “资料里没找到相关依据” |
| [service.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py) | 错误与权限提示公文腔、模块注释堆术语 | “您暂无访问权限，请联系管理员开通测试白名单。” -> “你目前没有使用权限，请联系管理员把账号加进白名单。”；“处理问题时出现异常，请稍后重试。” -> “回答生成出错了，稍后再试。”；“已提取首张图片内容” -> “本次只识别了第一张图”；模块注释去掉 `business orchestrator` |
| [vlm_query.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py) | 中点 `·` 串联标签、空提取提示偏书面 | `" · ".join(summary_parts)` -> `" / ".join(summary_parts)`；“图片未提取到有效信息，将按补充文字检索” -> “图里没认出有效文字，直接按补充的问题查资料”（同步更新 [test_feishu_vlm_query.py:151](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_vlm_query.py#L151) 与 [test_feishu_service.py](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py) 中的测试样例） |
| [OverviewView.vue](file:///F:/code/ai/MES-RAG/frontend/src/components/OverviewView.vue) | 前端状态文案偏系统腔 | “飞书机器人长连接状态 / 长连接在线，可正常接收私聊消息与卡片回调。” -> “飞书机器人连接状态 / 在线，正在正常收发飞书私聊消息。”；“FEISHU_ENABLED=false，飞书机器人未启用。” -> “当前未开启（FEISHU_ENABLED=false）。” |
| [store.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py)、[client.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/client.py)、[highlight_image.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/highlight_image.py)、[preview.py](file:///F:/code/ai/MES-RAG/backend/app/ingestion/preview.py) | 英文模块 docstring 抽象术语 | `persistence & Redis coordination layer` / `OpenAPI client abstraction` / `with graceful degradation` 改为直白说明实际读写对象和降级动作 |
| [feishu_bot_requirements.md](file:///F:/code/ai/MES-RAG/doc/feishu_bot_requirements.md)、[feishu_bot_plan.md](file:///F:/code/ai/MES-RAG/doc/feishu_bot_plan.md)、[feishu_bot_review.md](file:///F:/code/ai/MES-RAG/doc/feishu_bot_review.md) | 文档黑话与套话（“零侵入”“原页溯源”“点踩回流”“热修改”“前置闸门”“编排器”“协调层”“口径撕裂”“完美契合”） | 统一改写成具体动作和直白工程表达（“关闭时零影响”“看标黄原页”“反馈收集”“在线修改”“前置拦截”“主流程服务”“数据库和 Redis 读写层”），并同步更新方案里的 3 条示例问题 |

### 8.4 复审轮次 2 独立验证命令与结果

| 序号 | 命令 | 结果 |
| :--- | :--- | :--- |
| 1 | `git diff -U3 HEAD -- backend/app/main.py` 核对 `test_model_endpoint_api` | 通过：`test_model_endpoint_api` 与 `HEAD` 完全一致（零改动）。 |
| 2 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\python.exe -c "import app.main as m, app.ingestion.preview as p; assert m.preview_libreoffice_lock is p.libreoffice_lock; assert not hasattr(m, '_libreoffice_lock')"` | 通过：输出 `OK: single shared libreoffice_lock verified`。 |
| 3 | Python AST 校验全部 16 个飞书及预览相关 `.py` 文件（清理后） | 通过：`AST OK across 16 files`。 |
| 4 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\python.exe -m app.workers.feishu_worker` | 通过：输出跳过提示，退出码 `0`。 |
| 5 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\pytest.exe -q` | 通过：**120 passed, 6 warnings in 212.68s (0:03:32)**（全量无失败、无跳过）。 |
| 6 | `cd frontend; npx vue-tsc --noEmit` 与 `npm run build` | 通过：`vue-tsc` 退出码 `0`；`vite build` 耗时 `21.74s` 成功产出 `frontend/dist/`。 |

---

## 9. 复审轮次 3：Muse 独立审计 8 项修复核查

> **审核范围**：核查执行模型对 Muse 独立审计提出的 8 项问题（编号 1、2、3、5、6、7、8、9）的实际修复代码与单测（编号 4 为待用户决策项，本轮未改），核验硬性边界，对本轮新增/改动文案与注释做说人话措辞清理，并独立复跑后端全量测试和前端类型检查与构建。

### 9.1 复审轮次 3 总体结论

**更新后结论：可合并（8 项修复全部通过，无新增必须修问题）**

Muse 审计提出的 8 项问题（1、2、3、5、6、7、8、9）均已落实到代码和有效测试中，且未破坏 `FEISHU_ENABLED=false` 零影响、Web 端既有渲染链路、`.env` 凭证隔离与日志脱敏等硬性边界。第 4 项（黄头触发条件与近似引用按钮条数）按要求保持原样，继续作为待用户拍板事项保留。

### 9.2 逐条核查结果（编号 1、2、3、5、6、7、8、9 + 保留项 4）

| 编号 | 议题 | 判定 | 核查证据与结论 |
| :--- | :--- | :--- | :--- |
| **1** | 卡片回调归属校验 | **通过** | [store.py:305-351](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L305-L351) `get_message_with_context` 已 `LEFT JOIN conversations` 带出 `external_user_id` 和 `external_chat_id`（并在 [test_feishu_client_and_store_extra.py:342-406](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_client_and_store_extra.py#L342-L406) 核验 SQL）。[service.py:641-652](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L641-L652) `_can_access_message` 要求 `action.open_id` 非空且等于归属用户，提供 `action.chat_id` 时必须等于原私聊 `owner_chat_id`，统一拦截 `_handle_view_source`（[service.py:666-668](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L666-L668)）和三类反馈回调（`_load_msg_or_none`，[service.py:706-720](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L706-L720)）。[test_feishu_service.py:1475-1555](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1475-L1555) 真实走通 `FakeStore` 返回的归属字段（未 mock 校验本身），覆盖了他人转发点击、群聊点击、空 `open_id`、越权反馈与本人私聊放行。**关于 `chat_id` 为空回退库中原私聊 ID 的评估**：只有在 `action.open_id == owner_open_id` 已校验通过后才回退，消息和图片只发往本人原私聊 `external_chat_id`，不会发到群聊或第三方会话，无跨用户/群聊泄漏风险。 |
| **2** | 并发锁续期与回答总超时 | **通过** | [store.py:26-29](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L26-L29) 与 [store.py:82-91](file:///F:/code/ai/MES-RAG/backend/app/feishu/store.py#L82-L91) 使用 Lua 脚本先比对 token 再 `EXPIRE 90`，错 token 返回 0 无法续期他人锁（[test_feishu_service.py:968-971](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L968-L971) 已测）。[service.py:51-52](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L51-L52)、[service.py:139-158](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L139-L158) 续期间隔 30s（锁 TTL 90s 的 1/3，允许最多连续 2 次失败），问答和 `sample_q` 均启动看门狗并在 `finally` 中先取消看门狗再释放锁；`renew_user_lock` 与 `_stop_lock_renewal` 均捕获异常，看门狗失败只打 warning 并退出，不会拖垮主流程。[service.py:330-368](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L330-L368) 用 `asyncio.timeout(180s)` 限制 `answer_stream` 总时长，超时后刷新错误卡片并走外层 `finally` 释锁（[test_feishu_service.py:1558-1598](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1558-L1598)）。 |
| **3** | 未迁移旧库零影响 | **通过**（带残余风险说明） | [main.py:75-89](file:///F:/code/ai/MES-RAG/backend/app/main.py#L75-L89) 新增 `_is_undefined_column` 与 `_rollback_quietly`，`list_conversations`（[main.py:1752-1777](file:///F:/code/ai/MES-RAG/backend/app/main.py#L1752-L1777)）、`list_feedback`（[main.py:2166-2242](file:///F:/code/ai/MES-RAG/backend/app/main.py#L2166-L2242)）、`export_feedback_eval_dataset`（[main.py:2283-2330](file:///F:/code/ai/MES-RAG/backend/app/main.py#L2283-L2330)）三处均在 `source` 列不存在时先回滚事务，再切到无 `source` 列查询并将返回值补为 `'web'`；旧库按 `source=feishu` 筛选时在 `WHERE` 拼入 `FALSE`，PostgreSQL 会返回空集。[test_zero_impact_old_db.py:1-146](file:///F:/code/ai/MES-RAG/backend/tests/test_zero_impact_old_db.py#L1-L146) 覆盖三处降级路径。残余风险与“先跑迁移”的对比见 9.3 节。 |
| **4** | 黄头触发规则与近似引用按钮条数 | **待用户决策（本轮未动）** | 按要求保持原实现不变：当前 `citation_mode == "approximate_reference"` 与 `llm_self_check` 缺省有引用走黄头，来源按钮最多 4 条（[cards.py:15,40-56](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L15-L56)）。是否严格按 FR-FS-09 调整为仅 `evidence_mismatch` 或收紧按钮条数，留待用户决定。 |
| **5** | 停机排空在途事件 | **通过**（带轻微残余风险说明） | [feishu_worker.py:37-38](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L37-L38)、[feishu_worker.py:146-205](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L146-L205) 用 `threading.Lock` 保护 `inflight` 集合的跨线程增删与快照；`_drain_inflight` 最多等 `15.0s`，超时打 warning 并取消剩余任务；`_worker_main` `finally` 按“停心跳 -> 排空在途事件 -> 写致命错误心跳 -> 关 Gateway -> 关 Redis -> 关 DB 连接池”顺序清理（[feishu_worker.py:322-345](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L322-L345)）；主线程 `WORKER_JOIN_TIMEOUT_SEC = 20.0s` 大于排空超时 `15.0s`。[test_feishu_service.py:1673-1691](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1673-L1691) 实测等待完成与超时取消两条路径。 |
| **6** | 外部调用超时、`renderer.py` 兼容与 `view_source` 防连点 | **通过** | [client.py:13-16,110-258](file:///F:/code/ai/MES-RAG/backend/app/feishu/client.py#L13-L258) 为 send(10s)/patch(10s)/upload(30s)/download(15s) 补齐超时，且 `_load_im_v1()` 在超时计时前加载；`service.py` 全部走安全包装，超时后降级为卡片提示或文本摘录不悬挂（[test_feishu_client_and_store_extra.py:194-232](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_client_and_store_extra.py#L194-L232)）。[renderer.py:18-20,77](file:///F:/code/ai/MES-RAG/backend/app/ingestion/renderer.py#L18-L77) 新增 `convert_timeout_sec: float = 300.0` 默认值不变，完全兼容 Web 端与既有文档入库路径。[preview.py:63,80-94](file:///F:/code/ai/MES-RAG/backend/app/ingestion/preview.py#L63-L94)（120s）与 [highlight_image.py:25-27,103-182](file:///F:/code/ai/MES-RAG/backend/app/feishu/highlight_image.py#L25-L182)（130s/30s/30s）超时均正常降级（[test_feishu_highlight_and_api.py:114-159](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_highlight_and_api.py#L114-L159)）。[service.py:72,672-704](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L672-L704) 按 `open_id:msg_id` 拦截连点并在 `finally` 释放（[test_feishu_service.py:1600-1640](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1600-L1640)）。 |
| **7** | 图片解压炸弹防护 | **通过** | [vlm_query.py:22-27,50-64,136-141](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py#L22-L141) 在 `Image.open` 仅读文件头阶段捕获 `Image.DecompressionBombError` 并校验 `width * height <= 40_000_000`（位于 `exif_transpose`/`convert` 完整像素解码之前），超限抛 `ImagePixelLimitError`，直接返回 `reason="image_too_large"` 不进 VLM；[service.py:232,270](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py#L232-L270) 给出清晰提示。[test_feishu_vlm_query.py:157-182](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_vlm_query.py#L157-L182) 构造 10000x10000 畸形 PNG 头实测通过且断言 `gateway.chat.assert_not_awaited()`。 |
| **8** | 卡片体积上限 | **通过** | [cards.py:12-17,74-93,229-252,288,336-338,389](file:///F:/code/ai/MES-RAG/backend/app/feishu/cards.py#L12-L93) 对 alerts 条数（4）与单条长度（240）、按钮标题（60）、来源按钮数（4）、Top1 标签（100）与摘录（600）全部设上限，非正文部分最坏约 10 KB，配合 `_fit_card` 二分裁正文确保整卡 UTF-8 字节数不超过 `26_000`。[test_feishu_cards_and_parser.py:419-456](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_cards_and_parser.py#L419-L456) 注入极端超长输入并按 `json.dumps(..., ensure_ascii=False).encode("utf-8")` 字节数验证 `<= MAX_CARD_JSON_BYTES`。 |
| **9** | 启动退出码、依赖锁版本与 VLM 兜底 | **通过** | 缺凭证退出码改为 `1`（[feishu_worker.py:417-423](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L417-L423)，[test_feishu_service.py:1643-1653](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1643-L1653)）；`ready` 等待 60s 超时后打印错误、停止线程并返回 `1`，不再继续启动 WS 静默丢事件（[feishu_worker.py:437-441](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L437-L441)，[test_feishu_service.py:1656-1670](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_service.py#L1656-L1670)）；[Dockerfile:72](file:///F:/code/ai/MES-RAG/Dockerfile#L72) 固定 `lark-oapi==1.9.0`，与 [uv.lock:1124-1125](file:///F:/code/ai/MES-RAG/backend/uv.lock#L1124-L1125) 一致；VLM 返回 `readable=false` 但用户写了补充文字时清空图片字段、直接按文字检索（[vlm_query.py:180-185](file:///F:/code/ai/MES-RAG/backend/app/feishu/vlm_query.py#L180-L185)，[test_feishu_vlm_query.py:136-155](file:///F:/code/ai/MES-RAG/backend/tests/test_feishu_vlm_query.py#L136-L155)）。 |

### 9.3 残余风险与说明（不阻塞合并，需知晓）

1. **旧库容错方案 vs “先跑迁移”（编号 3）**：
   - 当前容错方案只解决“代码先上线、`FEISHU_ENABLED=false` 且尚未执行 [004_feishu_channel.sql](file:///F:/code/ai/MES-RAG/backend/migrations/004_feishu_channel.sql)”时 Web 端不崩的问题；**一旦要开启 `FEISHU_ENABLED=true`，仍必须先跑迁移**（`FeishuStore` 会直接读写 `source`/`external_user_id`/`external_chat_id`）。
   - 在未迁移的旧库上，每次访问会话/反馈/导出接口都会先触发一次 PostgreSQL `42703 UndefinedColumn` 报错和 `ROLLBACK` 再重试，会带来一次额外数据库往返和 PG 错误日志噪音；同时 `list_feedback` 降级分支的 `by_source` 用的是筛选后计数（[main.py:2191](file:///F:/code/ai/MES-RAG/backend/app/main.py#L2191)），与迁移后全表聚合略有差异。
   - 测试层面，[test_zero_impact_old_db.py:139-141](file:///F:/code/ai/MES-RAG/backend/tests/test_zero_impact_old_db.py#L139-L141) 的 `_OldSchemaCursor` 没有解析 `AND FALSE`，所以测 `list_feedback(source="feishu")` 时实际只断言了 SQL 里含 `FALSE` 字符串（真实 PostgreSQL 执行 `WHERE ... AND FALSE` 会正确返回空集），且未测 `export_feedback_eval_dataset(source="feishu")` 的旧库分支。
2. **停机排空超时取消后的收尾竞态（编号 5）**：
   - [feishu_worker.py:194-205](file:///F:/code/ai/MES-RAG/backend/app/workers/feishu_worker.py#L194-L205) 在 15s 超时后对剩余任务调用 `cancel()` 就直接返回，紧接着 `_worker_main` 关闭 Redis 和 DB 连接池，未额外再留一小段（如 1s）等待被取消协程执行 `finally` 释放用户锁。由于 `release_user_lock` 会吞掉连接异常且锁本身有 90s TTL，不会卡死或报错，但强杀超时场景下用户锁可能需要等 TTL 过期。
3. **非消息类卡片按钮的群转发边界（编号 1）**：
   - `view_source` 和三类反馈按钮已做严格的归属用户与原私聊校验；`sample_q` 与 `new_conv` 按钮不关联具体 `msg_id`，只校验白名单与非空 `open_id`。当前机器人按私聊机器人配置，风险很低；若未来开启群聊能力，需一并核验 `chat_type`。
4. **硬性边界复核**：
   - `FEISHU_ENABLED=false` 时不导入 `lark_oapi`、不连 Redis，Worker 退出码 0，134 个后端单测全绿。
   - `git status` 确认 `.env` 未改动；静态扫描确认无 LangChain/LangGraph 依赖，日志未打印 `feishu_app_secret`、`tenant_access_token` 或图片字节。

### 9.4 本轮“说人话”措辞清理清单（仅改措辞，未改逻辑）

本轮新增代码的文案和注释整体已较干净，仅针对发现的 2 个文件中的生硬表达和重复用词做了微调：

| 文件 | 问题类型 | 改动示例（改前 -> 改后） |
| :--- | :--- | :--- |
| [service.py](file:///F:/code/ai/MES-RAG/backend/app/feishu/service.py) | 提示语略啰嗦、“尺寸过大”不如像素上限直观 | `“图片太大（超过 10 MB 或尺寸过大），请压缩或截图后再试。”` -> `“图片太大（超过 10 MB 或像素太高），请压缩或重新截图后再发。”`；`“这次回答等太久了，先超时停下了。可以把问题拆小一点再问一次。”` -> `“回答超时了，请把问题拆小一点再试。”` |
| [preview.py](file:///F:/code/ai/MES-RAG/backend/app/ingestion/preview.py) | docstring 含空泛修饰词 `high-fidelity`；超时异常拼进 Web 端 500 报错时出现“文档预览转换失败：文档预览转换超时”重复用词 | `Resolve or lazily convert/cache a high-fidelity PDF...` -> `Return the preview PDF path, converting and caching Office files on first access.`；`“文档预览转换超时”` -> `“转预览 PDF 超时，请稍后再试”` |

### 9.5 复审轮次 3 独立验证命令与结果

| 序号 | 命令 | 结果 |
| :--- | :--- | :--- |
| 1 | `Select-String` 检查 `uv.lock` 版本与 `langchain/langgraph/feishu_app_secret/tenant_access_token` | 通过：`uv.lock` 为 `lark-oapi 1.9.0`（与 `Dockerfile:72` 一致）；无 LangChain/LangGraph，无密钥/token 写入日志。 |
| 2 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\python.exe -m app.workers.feishu_worker` | 通过：输出 `[INFO] FEISHU_ENABLED is false, skipping feishu_worker startup.`，退出码 `0`。 |
| 3 | `$env:FEISHU_ENABLED='false'; cd backend; .\.venv\Scripts\pytest.exe -q`（措辞清理后全量执行） | 通过：**134 passed, 6 warnings in 197.57s (0:03:17)**（全量无失败、无跳过；6 条 warning 均来自 `lark-oapi` 内部 `pkg_resources`/`utcfromtimestamp`）。 |
| 4 | `cd frontend; npx vue-tsc --noEmit` 与 `npm run build` | 通过：`vue-tsc` 退出码 `0`；`vite build` 耗时 `21.21s`，退出码 `0`。 |

