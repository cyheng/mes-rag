# 1.20 GB 全量语料入库压测与优化记录

> 对应需求文档 [v1_4.md](v1_4.md) FR-F3。以下数据均来自本地 1.20 GB 制造业资料全量入库实测（Mac ARM64 Docker ParadeDB 16.16 + 本地 Windows RTX 3070 Ti 8 GB + OpenRouter `baai/bge-m3`）。

## 1. 环境与语料

- 解析与后端节点：Windows 笔记本，32 GB RAM，RTX 3070 Ti Laptop（8 GB VRAM），Python 3.12 + Docling 2.156 + PyTorch `2.11+cu128`
- 数据库节点（局域网跨机）：Mac mini ARM64 Docker Desktop，ParadeDB 16.16（`pgvector 0.8.6` + `pg_search 0.27.1`）+ Redis 7
- 语料规模：本地制造业语料目录，共 87 个有效文件、1,227.59 MB（1.20 GB），覆盖 APS / EAM / ERP / MES / MES项目方案 / PLM / QMS / SCADA EAP IoT / secgem / WMS 共 10 个子目录：
  - `.pptx`：57 份（879.18 MB，占 71.6%）
  - `.docx`：12 份（210.24 MB，占 17.1%）
  - `.pdf`：18 份（138.18 MB，占 11.3%）

## 2. 首轮压测基线（未开启批插与 PPTX 提速前）

为了控制云端 API 费用，首轮压测默认关闭自动 VLM（保留已入库的 3 份含 VLM 样本，并加上 HTTP 402/429 额度中断保护）。

### 2.1 全局数据

| 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| 扫描文件总数 | 87 份（1.20 GB） | 全部遍历完成，`Quota halted = False` |
| 首轮总耗时 | 833.07 s（13 分 53 秒） | 含 3 份 SHA-256 重复文件直接跳过 |
| 进程内存峰值（RSS） | 2,778.8 MB（2.71 GB） | 低于 32 GB 机器上限，运行期间无持续增长 |
| 显存峰值（VRAM） | 912.1 MB（0.89 GB） | 单进程常驻单例生效，低于 8 GB 上限 |
| 修复后最终状态 | 83 份 `ready` / 3 份 `needs_vlm` / 1 份 `failed` | 有文字层文件入库率 100%（83/83） |
| 全库切片数 | 4,382 chunks | 覆盖全部 10 个目录 |
| ParadeDB 磁盘占用 | 84 MB | `chunks` 表 3.5 MB，`pgvector` HNSW 索引 34 MB，`pg_search` BM25 索引 8.8 MB |
| 全量 Embedding 估算费用 | 约 ¥0.065 | `baai/bge-m3` |

### 2.2 分阶段耗时（首轮 75 份新入库就绪文档）

| 阶段 | 累计耗时 | 占比 | 说明 |
| :--- | :---: | :---: | :--- |
| 文档解析（`parse`） | 548.0 s | 66.1% | 主瓶颈（Docling Layout/TableFormer + PPTX/DOCX XML 解析） |
| 云端向量化（`embed`） | 143.4 s | 17.3% | OpenRouter `baai/bge-m3`（首轮 `batch_size=32`，并发 4） |
| 数据库写入（`db_write`） | 95.4 s | 11.5% | 首轮逐条 `cur.execute()` 循环，跨局域网往返次数多 |
| 后处理与切分（`chunk`） | 0.4 s | 0.05% | 5 条后处理、跨页表合并与工业编码抽取 |

### 2.3 按格式耗时与最慢 5 份文件

| 格式 | 文件数 | 总大小 | 切片数 | 总耗时 | 单文件均值 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `.pptx` | 50 | 733.8 MB | 823 | 362.0 s | 7.2 s |
| `.docx` | 11 | 208.3 MB | 1,281 | 202.0 s | 18.4 s |
| `.pdf` | 14 | 91.3 MB | 1,525 | 264.8 s | 18.9 s |

首轮最慢 5 份文件：

1. `secgem/SECS_GEM_Interface_Spec_1.2.0.pdf`（4.8 MB，535 chunks）：119.7 s（`parse=102.4s`, `embed=6.6s`, `db=9.2s`）
2. `方案D-设备运行状态监测系统投标文件（133页）.docx`（70.7 MB，212 chunks）：59.4 s（`parse=51.3s`, `embed=4.6s`, `db=3.0s`）
3. `方案D-家电产线MES与WMS投标书（166页）.docx`（68.4 MB，271 chunks）：53.0 s（`parse=44.5s`, `embed=3.5s`, `db=4.5s`）
4. `方案F-离散行业MES解决方案.pdf`（2.2 MB，65 chunks）：30.8 s（`parse=26.9s`, `embed=1.8s`, `db=1.8s`）
5. `方案B-汽车整车MES项目介绍（219页）.pptx`（28.1 MB，90 chunks）：27.0 s（`parse=18.5s`, `embed=3.7s`, `db=3.1s`）

## 3. 异常排查与性能优化

### 3.1 首轮异常文件分类与修复

首轮压测出现 6 份 `failed` 和 3 份 `needs_vlm` 扫描件，逐个排查后原因和修复如下：

| 类别 | 文件数 | 原因 | 修复方式 |
| :--- | :---: | :--- | :--- |
| 标题占位符无文本框 | 3 份 PPTX（346 页） | 老 PPT 标题占位符里嵌了图片或图表（`PlaceholderPicture` / `PlaceholderGraphicFrame`），直接读 `.text` 报 `AttributeError` | 改为先检查 `getattr(title_shape, "has_text_frame", False)`，3 份全部正常入库 |
| 空白标题框越界 | 2 份 PPTX | 标题框只有空格或换行，`.strip().splitlines()[0]` 报 `IndexError` | 过滤空行后再取首行，2 份全部正常入库 |
| Docling PPTX 解析失败 | 1 份 PPTX（82 页） | `方案B-MES系统介绍.pptx` 触发 Docling `SimplePipeline failed` | 在 `LocalDoclingParser` 里加 `python-pptx` 文本和表格降级路径，成功入库（89 chunks，9.04 s） |
| 纯图扫描 PDF | 3 份 PDF（291 页） | 整本 0 字符无文字层 | PyMuPDF 在 0.03~0.12 s 内判出并跳过 Docling，标记为 `needs_vlm` |
| ZIP CRC-32 损坏 | 1 份 PPTX（52.2 MB） | `某PLM云方案-损坏样本.pptx` 内部 `image11.jpeg` 物理损坏 | 0.44 s 标记 `failed`，未影响其余 86 份文档 |

### 3.2 写入、向量化与 PPTX 读图优化

针对 `db_write`（11.5%）、`embed`（17.3%）和 PPTX 解析开销做了三处改动，再拿 3 份重文件复跑对比：

1. 数据库写入从逐条 `cur.execute()` 改成 `psycopg3` 的 `cur.executemany()` 批插，减少跨局域网 RTT。
2. `baai/bge-m3` 的 `batch_size` 从 32 调到 64，`max_concurrency` 从 4 调到 6。
3. 无 VLM 模式下跳过 PPTX 图片解压；开启 VLM 时改用“文件长度 + 首尾 4 KB 抽样哈希”做图片去重，替代整图 SHA-1。

| 测试文件 | 优化前 `db_sec` | 优化后 `db_sec` | DB 耗时变化 | 优化前 `embed_sec` | 优化后 `embed_sec` | Embed 耗时变化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `方案D-产线MES方案（236页 PPTX，86 chunks）` | 4.52 s | 1.65 s | -63.5%（2.74×） | 1.95 s | 1.73 s | -11.3%（1.13×） |
| `方案E-离散MES方案（176页 PDF，200 chunks）` | 5.40 s | 2.24 s | -58.5%（2.41×） | 2.90 s | 2.15 s | -25.9%（1.35×） |
| `SECS_GEM_Interface_Spec（PDF，535 chunks）` | 9.18 s | 7.13 s | -22.3%（1.29×） | 6.59 s | 3.79 s | -42.5%（1.74×） |

写入 535 chunks 时网络往返基本消除，剩下的约 7 s 主要是 Mac 端 `pgvector` 逐行更新 HNSW 图索引的 CPU 开销。后续如果做百万级切片冷导入，可以先 `COPY` 灌表再统一建 HNSW 索引。

### 3.3 解析耗时（66.1%）的后续压缩方向

`SECS_GEM_Interface_Spec_1.2.0.pdf` 里有大量英文协议表，Docling 解析占了总耗时 90% 以上。后续要继续压时间可以做两件事：

1. 普通文字页跳过 TableFormer，或对非重点长文档切换到 `TableFormerMode.FAST`。
2. 借助现有的 `DocumentParser` 接口和 ARQ `parse_queue`，在多机环境横向起多个独立解析 Worker。

## 4. 全库扩容后的检索对比（83 份文档 / 4,382 切片）

切片数从阶段 1A 的 582 条（3 份样本）扩到 4,382 条（83 份全库，里面有 5 份厂商B、3 份厂商A、12 份厂商C 等同厂商文档）后，用同一套 28 题评测集做全库盲搜（不限定范围）：

| 场景（28 题全库盲搜） | 语料规模 | Recall@5 | MRR | 拒答准确率 | ParadeDB 检索均值 | 观察结果 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 阶段 1A 样本基线 | 3 份 / 582 切片 | 95.2% | 0.786 | 100.0% (7/7) | 116 ms | 要点覆盖率 92.1%，忠实度 100.0% |
| 全库扩容（未改路由） | 83 份 / 4,382 切片 | 76.2% | 0.702 | 100.0% (7/7) | 187 ms | 单文档题（Q001~Q017）大多仍在 `rank=1`；跨文档对比题因正文缺少文件名且被同厂商文档稀释（`docs_in_ctx=9~10`），Q018 掉到 `0/4` |
| 加文件名路由与 Top-3 均衡 | 83 份 / 4,382 切片 | 81.0% (+4.8%) | 0.718 | 100.0% (7/7) | 291 ms | Q018 从 `0/4` 恢复到 `4/4`；Q012 汇总表从 MISS 回到 `rank=3`；入库 `secgem` 英文手册后 Q027 仍正确拒答 |
| 升级为 IDF 稀缺词路由 | 84 份 / 4,402 切片 | 81.0% | 0.742 (+0.040) | 100.0% (7/7) | 268 ms | 高频厂商词自动降权，Q017 从 MISS 回到 `rank=1`（0.8811），Q018 保持 `rank=1` |

## 5. 纯图扫描 PDF：两段式云端 VLM vs 本地 RapidOCR

测试文件为 39 页整本 0 字符的 `APS/ERP与MES、APS.pdf`（5.69 MB），对比本地 RapidOCR 和两段式云端 VLM（PyMuPDF 渲染 + `glm-5.3-flash` 缩略图筛页 + 高清提取）：

| 维度 | 本地 RapidOCR（见 `code_artifact.md`） | 两段式云端 VLM |
| :--- | :--- | :--- |
| 总耗时 | 339.25 s | 62.73 s（快 5.4×） |
| 本地显存占用 | 需 CPU 或额外维护 `onnxruntime-gpu` | 0 MB |
| 架构图/流程图 | 只输出 `<!-- image -->` 占位符 | 能还原上下游流向（可准确答出 MES 与 ERP/PCS 交互并引用 P25/P26） |
| 表格数值 | 小数点大量丢失（`0.5` → `05`） | 高清图直读数值完整 |
| 入库结果 | 11,492 字符（含较多乱码） | 20 个视觉切片，写库耗时 0.234 s |

几点记录：

1. 4,382 切片规模下，ParadeDB 的混合查询耗时在 187~291 ms，整库磁盘占用 85 MB 左右。
2. 同厂商多版本方案共存时（如 12 份厂商C、5 份厂商B），全库盲搜容易出现同名文档竞争，前端左侧按分类或文档勾选检索范围（FR-B2）很有必要；勾选范围后检索质量可以回到 3 份样本时期的 95%+ Recall@5。
3. 文件名路由已升级为按全库词频计算 IDF 权重，压低高频厂商词和通用词，突出专有项目词。
