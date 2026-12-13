# 事故复盘：长 PDF 本地解析触发显存与内存耗尽导致宿主机卡死

- 发生时间：2026-12-08 14:11（UTC+8）
- 影响范围：本地开发机（Windows 11，31.8 GB RAM，RTX 3070 Ti Laptop 8 GB VRAM）整机假死需强制重启；`方案A-固体制剂MES方案（174页）.pdf` 原有切片在重跑失败后被清空
- 级别：P1（单任务拖垮宿主机，且非原子重跑导致已有索引丢失）

## 1. 经过

1. 当时准备给「厂商A」目录下 3 份文档补跑云端 VLM 流程图识别，但直接调了全量重入库入口 `IngestionPipeline.ingest_file(..., force=True)`。
2. 跑到第 1 份文档 `方案A-固体制剂MES方案（174页）.pdf`（实际 147 页，含大量矢量图和 65 张表格）时，Docling 把 770 层 RT-DETR v2 版面分析模型和 TableFormer 加载到了本地 8 GB 显卡上。
3. 因为没有限制 `layout_batch_size`、`table_batch_size` 和 `queue_max_size`，也没有对 147 页长文档做分段，GPU 先报了 `fatal : Memory allocation failure` 和 `torch.AcceleratorError: CUDA error: unknown error`。
4. Docling 内部管线没有快速失败退出，反而在后续页面（P89、P99、P101…）继续重试并在 CPU 侧反复申请页面 RGB 缓冲，连续抛出 `DefaultCPUAllocator: not enough memory` / `Unable to allocate 1.44 MiB`，最终吃满 31.8 GB 内存和页面文件，机器假死。
5. `pipeline.py` 在 `force=True` 分支里是在解析开始前就执行了 `DELETE FROM documents WHERE id = %s`，解析崩掉后原来的切片也跟着没了。

## 2. 原因定位

| 方面 | 具体原因 |
| :--- | :--- |
| 入口用错 | 只需要给已有文档补跑云端 VLM，却调了会重跑本地 Docling 全文解析的 `force=True` 入口。 |
| 无资源上限 | `LocalDoclingParser` 没设 `AcceleratorOptions`、没限 `batch_size`/`queue_max_size`，长 PDF 也没按 `page_range` 分段回收内存。 |
| 默认抢占桌面显卡 | 有 NVIDIA 显卡时 PyTorch 默认把 Docling 放 CUDA 上跑，显存爆掉容易引起 Windows 显卡驱动 TDR 和 CPU 侧内存雪崩。 |
| 非原子覆写 | 解析前直接删除旧 `documents` 和 `chunks`，失败后无法保留旧数据。 |
| 阻塞事件循环 | `pipe.ingest_file` 里同步调 `self.parser.parse()`，解析大文件期间会卡住 FastAPI 事件循环。 |

## 3. CPU vs GPU 分段解析对照实验

为了验证切到纯 CPU 分段解析会不会丢精度、慢多少，在两个隔离的独立子进程里，拿厂商A目录全部 3 份文档做了对照测试（统一设 `batch_size=2`、`queue_max_size=4`，每段后执行 `gc.collect()`）：

- CPU 组：`device=cpu`、`num_threads=4`、`page_chunk_size=20`
- GPU 组：`device=cuda`（RTX 3070 Ti 8 GB）、`page_chunk_size=15` + 段间 `torch.cuda.empty_cache()`

| 文档 | 页数 | 模式 | 耗时 | 内存峰值（RSS） | 显存峰值（VRAM） | 表格（总行数） | 切片数 | 提取字数 | 全文 SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `方案A-固体制剂MES方案.pdf` | 147 | CPU | 218.4 s | 1.73 GB | 0 MB | 65 表（521 行） | 421 | 60,766 | `6846afa437115897` |
| `方案A-固体制剂MES方案.pdf` | 147 | GPU | 177.3 s | 2.09 GB | 667 MB | 65 表（521 行） | 421 | 60,766 | `6846afa437115897`（一致） |
| `方案A-MES系统介绍.pptx` | 44 | CPU | 4.39 s | 1.74 GB | 0 MB | 3 表（22 行） | 20 | 10,257 | `3e85c95576006a0c` |
| `方案A-MES系统介绍.pptx` | 44 | GPU | 4.65 s | 2.05 GB | 390 MB | 3 表（22 行） | 20 | 10,257 | `3e85c95576006a0c`（一致） |
| `方案A-制造MES部门介绍.pptx` | 27 | CPU | 6.51 s | 1.73 GB | 0 MB | 2 表（9 行） | 3 | 2,172 | `1a05f76d2bf5914c` |
| `方案A-制造MES部门介绍.pptx` | 27 | GPU | 7.94 s | 2.11 GB | 390 MB | 2 表（9 行） | 3 | 2,172 | `1a05f76d2bf5914c`（一致） |

实验结论：

1. 3 份文档在 CPU 和 GPU 下抽出来的文本和表格逐字一致（SHA-256 相同）。
2. GPU 加速很有限：147 页 PDF 上只快了 18.8%（主要时间花在 PDFium 几何解析和表格后处理等 CPU 逻辑上）；占语料 66% 的 PPTX 走 XML 解析，GPU 没有任何加速，反而多占 390 MB 显存和 320 MB 内存。
3. 分段限流后，内存从吃满 31.8 GB 降到稳定 1.73 GB、显存占 0，4 核 8 GB 无卡服务器也能正常跑。

## 4. 整改项

1. 默认改为 CPU 分段模式（`config/models.yaml`、`backend/app/core/config.py`、`backend/app/ingestion/docling_parser.py`）：
   - 默认参数：`docling_device: cpu`、`docling_num_threads: 4`、`docling_batch_size: 2`、`docling_page_chunk_size: 20`。
   - 超过 20 页的 PDF 按 `page_range` 每 20 页一段解析，每段结束调 `gc.collect()`。
   - 解析过程放进 `asyncio.to_thread()`，不再阻塞 FastAPI 事件循环。
2. 重入库改成单事务原子替换（`backend/app/ingestion/pipeline.py`）：
   - `force=True` 重跑时保留原 `doc_id`、缓存的 `preview.pdf` 和旧切片。
   - 等新解析、VLM、切片、向量化全部成功后，在同一个数据库事务里替换旧 `document_pages` 和 `chunks`；中途报错时旧数据不受影响。
3. 独立出 VLM 补跑入口（`backend/app/ingestion/vlm_pipeline.py`、`backend/app/main.py`）：
   - 对已就绪文档补跑流程图识别时不再重跑 Docling，直接用 PyMuPDF 读原文或已缓存的 `preview.pdf` 抽候选页，调 VLM 追加 `visual` 切片并记录 `vlm_ms` 和 `render_ms`。

## 5. 部署架构定型

应用服务端的文档解析统一固定为纯 CPU 模式：

- 云 API 模式（推荐 4 核 8 GB 无卡服务器起步）：应用节点跑 CPU 分段 Docling（峰值内存约 1.73 GB），LLM/VLM/Embedding/Rerank 调云端接口。
- 私有化内网模式：应用节点继续用无卡 CPU 跑文档解析，显卡全留给独立推理节点（Ollama / vLLM / Infinity），在 `config/models.yaml` 里修改各角色的 `base_url` 即可切换。
