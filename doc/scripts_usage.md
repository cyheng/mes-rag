# 后端命令行脚本与数据库迁移用法

所有脚本默认在 `backend/` 目录下用 `uv run python ...` 执行。

## 1. 初始化与数据库迁移（`scripts/setup/`）

### 数据库建表与增量迁移

```bash
# 执行所有尚未应用的 SQL 迁移（按文件名顺序，已执行的自动跳过）
uv run python scripts/setup/init_db.py

# 查看当前已应用与待执行的迁移状态
uv run python scripts/setup/init_db.py --status
```

**新增数据库迁移的步骤**：
1. 在 `backend/migrations/` 下按序号新建 SQL 文件，例如 `005_add_xxx.sql`。
2. 运行 `uv run python scripts/setup/init_db.py`，脚本会自动按序执行并写入 `schema_migrations` 版本表。

### 灌入公开演示数据

```bash
# 导入 2 份脱敏示例文档，用于本地快速验通问答与原文标黄
uv run python scripts/setup/seed_public_demo.py
```

---

## 2. 离线运维与批处理（`scripts/ops/`）

### 命令行批量入库本地文档

```bash
# 导入单个文件或整个目录
uv run python scripts/ops/ingest_cli.py /path/to/docs

# 常用参数
uv run python scripts/ops/ingest_cli.py /path/to/docs \
  --category MES \
  --vlm-budget 8 \
  --no-vlm \
  --force
```

### 预热 Office 文档的 PDF 预览缓存

```bash
# 提前把已入库的 PPTX 和 DOCX 转成 preview.pdf，减少首次打开预览等待
uv run python scripts/ops/prewarm_office_previews.py
```

### 刷新工业编号索引字段

```bash
# 调整设备型号/故障码提取规则后，重刷已有切片的 chunks.code_tokens
uv run python scripts/ops/refresh_code_tokens.py
```

---

## 3. 评测与阈值标定（`scripts/eval/`）

### 回填评测集页码与切片 ID

```bash
uv run python scripts/eval/backfill_locators.py
```

### 标定 Rerank 拒答阈值

```bash
uv run python scripts/eval/calibrate_rerank.py
```

### 运行检索消融与生成评测

```bash
# 使用配置文件中的默认拒答阈值
uv run python scripts/eval/eval_ablation.py

# 手动指定拒答阈值做对比
uv run python scripts/eval/eval_ablation.py --threshold 0.35
```

---

## 4. 压测与模型连通性检查（`scripts/bench/`）

### 模型接口连通性冒烟测试

```bash
# 验证对话、视觉、向量、精排模型接口是否可用
uv run python scripts/bench/smoke_test_models.py
```

### 全库语料入库压测

```bash
uv run python scripts/bench/bench_full_ingest.py /path/to/corpus --batch-db

# 开启视觉模型解析与强制重跑
uv run python scripts/bench/bench_full_ingest.py /path/to/corpus --vlm --vlm-budget 4 --force
```

### 视觉模型横向对比测试

```bash
uv run python scripts/bench/bench_vlm_models.py
uv run python scripts/bench/bench_vlm_models.py --skip-triage
uv run python scripts/bench/bench_vlm_models.py --skip-hd
uv run python scripts/bench/bench_vlm_models.py --include-kimi
```
