# MES-RAG 工程规范与后端架构约定

本文件用于约束本仓库的架构分层和代码组织方式，所有参与开发的工程师与 AI Agent 都必须遵守。

## 1. 后端分层架构

`backend/app/` 采用“外层按技术分层、核心业务按功能域分包”的三层边界：

1. **入口适配层（Adapters）**
   - `app/api/`：Web HTTP 与 SSE 路由。只处理参数校验、权限与限流、依赖注入（`Depends`）、调用下层模块、映射 HTTP 异常和返回明确的 Pydantic 响应 DTO（`response_model`）。**禁止在 `api/` 中直接写 SQL 或调用 `db_connection`**。
   - `app/workers/`：独立后台进程入口（`parse_worker`、`ai_worker`、`feishu_worker`）与任务进度广播。
2. **业务服务层（Domain Services / Engines）**
   - `app/ingestion/`：离线文档解析、切块清洗、视觉补全、预览标黄与统一的入库编排（供 Web 兜底和 `parse_worker` 共用）。
   - `app/rag/`：输入安全拦截、混合检索与融合、原话核对与缺口判断、问答主流程编排。
   - `app/studio/`：文档摘要、模板笔记、Mermaid 流程图、自测题生成。
   - `app/feishu/`：飞书渠道协议解析、拍图提问、交互卡片与翻页。关闭 `FEISHU_ENABLED` 时不得在模块导入阶段加载 `lark_oapi`。
3. **数据与基础设施层（Data & Infrastructure）**
   - `app/schemas/`：所有 API 的请求与响应 Pydantic DTO，按业务域分文件。禁止在接口层返回无约束的裸 `dict[str, Any]`。
   - `app/repositories/`：**全后端唯一允许写原生 SQL 和操作业务表的地方**。禁止依赖 `fastapi` 或抛出 `HTTPException`，找不到记录或状态不合法时抛出领域异常（如 `RecordNotFoundError`、`InvalidStateError`）由入口层转换。
   - `app/llm_gateway/`：统一模型调用出口（对话、视觉、向量、精排），集中处理超时、重试、并发限流、Token 与费用记账。
   - `app/core/`：最底层基础设施，不依赖任何业务模块（配置 `config.py`、连接池 `db.py`、安全防护 `security.py`、本地存储 `storage.py`、统一日志 `logging.py`）。

### 依赖方向约束

`app/main.py` -> `app/api/` & `app/workers/` -> `app/ingestion/`, `app/rag/`, `app/studio/`, `app/feishu/` -> `app/repositories/`, `app/llm_gateway/`, `app/schemas/` -> `app/core/`

禁止反向依赖，禁止在路由层或业务服务层重复复制同一套流程编排逻辑。

## 2. 编码与运维约定

- **日志与异常处理**：业务代码统一使用 `app.core.logging.get_logger(__name__)`，禁止使用 `print()` 输出运行日志；降级捕获异常时必须记录 `logger.warning` 或 `logger.exception`，禁止无日志的 `except Exception: pass`。
- **依赖注入**：路由函数通过 FastAPI `Depends(get_settings)`、`Depends(get_gateway)` 获取运行时依赖，方便测试用 `app.dependency_overrides` 替换。
- **单文件体量**：单个 Python 模块尽量控制在 500 行以内，职责清晰拆分，避免出现上千行的“上帝类”。
- **数据库迁移**：所有 DDL 变更按序号追加到 `backend/migrations/NNN_*.sql`，通过 `backend/scripts/setup/init_db.py` 执行并由 `schema_migrations` 表记录版本与校验和。用法见 `doc/scripts_usage.md`。
- **离线脚本归类**：`backend/scripts/` 按用途归入 `setup/`（初始化与演示数据）、`ops/`（离线运维与批处理）、`eval/`（评测与阈值标定）、`bench/`（压测与冒烟检查），新增脚本需同步更新 `doc/scripts_usage.md`。
