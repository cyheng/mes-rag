# MES-RAG 私有化部署与硬件模型选型指南

日期：2026-12-11（已在单卡 48 GB RTX 4090 + Mac ARM64 Docker 完成验证，详细操作记录见 [autodl_vllm_runbook.md](./autodl_vllm_runbook.md)）  
范围：系统从云端 API 迁到企业内网私有化环境时的部署拓扑、服务器硬件、开源模型与验收步骤。

## 1. 部署拓扑

根据 1.20 GB 工业语料实测和 OOM 复盘结果（见 [postmortem_docling_oom.md](./postmortem_docling_oom.md)），私有化环境把应用解析和模型推理拆在两层：应用服务器用纯 CPU，显卡留给独立推理节点。

```mermaid
flowchart LR
    User["内网浏览器"] --> App["应用服务器（纯 CPU）"]
    subgraph AppLayer["应用与数据层（可合设或拆分）"]
        App["FastAPI + Vue 3 SPA\nDocling 分段解析（CPU 4线程）\nLibreOffice 预览缓存"]
        DB[("ParadeDB (PostgreSQL)\nBM25 + pgvector HNSW")]
        Redis[("Redis\n队列与缓存")]
        App --> DB
        App --> Redis
    end

    subgraph InferLayer["推理服务器（GPU 节点）"]
        VLLM["LLM / VLM\n(vLLM 或 Ollama)\n/v1/chat/completions"]
        Emb["Embedding\n(Infinity / TEI / vLLM)\n/embeddings 或 /v1/embeddings"]
        Rerank["Rerank\n(Infinity / TEI / Xinference)\n/rerank 或 /v1/rerank"]
    end

    App -- "内网 HTTP" --> VLLM
    App -- "内网 HTTP" --> Emb
    App -- "内网 HTTP" --> Rerank
```

应用节点不配 GPU 跑文档解析的原因有三点：

1. 厂商A 3 份文档（含 147 页 PDF 和 2 份 PPTX）的对比测试里，Docling 纯 CPU 分段模式（4 线程、每 20 页一段）和 GPU 模式的文本、表格输出 SHA-256 一致。
2. CPU 分段峰值内存稳在约 1.73 GB、显存占 0，不会因为 CUDA 显存溢出把宿主机拖死。
3. 普通 x86 机器就能跑文档解析和数据库，显卡资源留给大模型推理。

## 2. 开源模型选型

系统有 6 个模型角色，在前端「系统设置 → 模型服务配置」和 [models.yaml](../config/models.yaml) 里分开配置。Qwen4 等新一代开源模型支持原生多模态和思考档位调节，内网可以用一套模型同时承担问答和读图 4 个角色，减少要维护的权重数量。

### 2.1 生成与读图（`llm_chat` / `llm_fast` / `vlm_triage` / `vlm_hd`）

| 定位 | 开源模型 | 协议 | 参数与特性 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| 主力方案（四角色复用） | `Qwen4-35B-A3B`（官方 `-FP8`） | Apache 2.0 | 原生多模态（文/图/视频）、1M 上下文、MoE 主干 35B（激活约 3.8B）、支持 `reasoning_effort`（`none`/`low`/`high`） | 单套服务兼任 `llm_chat`、`llm_fast`、`vlm_triage`、`vlm_hd`；开启 `--reasoning-parser qwen4` 时默认进入思考模式，常规角色统一设 `reasoning_effort: none` |
| 小显存备选 | `Qwen3.5-9B` / `Qwen3.5-27B` | Apache 2.0 | 原生多模态，稠密架构，无外置大词表 | 只有单张 16–24 GB 显卡且主机内存不超过 32 GB 时使用 |
| 独立视觉备选 | `Qwen3-VL-30B-A3B-Instruct` / `GLM-4.6V` | Apache 2.0 / MIT | 专职视觉模型，适合密集中文图表和软件截图 | 推理集群有多卡、希望把主问答和高清读图拆成独立服务时使用 |
| 大集群备选 | `Qwen3.5-122B-A10B` / `DeepSeek-V4` 系列 | 开源权重 | 更大激活规模，适合更复杂的跨文档推理 | 2×80 GB 以上多卡集群、百人级并发 |

> `Qwen4-35B-A3B-FP8` 在 RTX 4090 48 GB（`compute_cap 8.9`）上的实测占用：完整权重占磁盘 57 GB（含约 20.5B PLE 词表和 MTP 头），vLLM 在 `--gpu-memory-utilization 0.88`、`--max-model-len 16384`、`--max-num-seqs 16` 下占 41.45 GB 显存；
> - 48 GB 单卡配 ≥ 72 GB 主机内存（生产建议 96–128 GB），压测过程 0 Swap，5 并发 4K 输入单路约 72.7 tokens/s；
> - 4-bit 量化可放进单张 24–32 GB 显卡（显存约 21 GB），但主机内存需 ≥ 64 GB；
> - 原生 FP8 需要算力 `>= 8.9`（RTX 4090 / L40S / RTX 6000D / H20）；Ampere 卡（A100/A40/3090）改用 BF16 或 AWQ 4-bit。

### 2.2 向量与精排（`embedding` / `rerank`）

这两个模型通过 Infinity（`--dtype float16 --batch-size 8`）同卡运行，实测合计占 3.77 GB 显存：

| 角色 | 首选 | 备选 | 实测显存 | 说明 |
| :--- | :--- | :--- | :---: | :--- |
| `embedding` | `BAAI/bge-m3`（MIT，1024 维） | `Qwen3-Embedding-4B` 或 `0.6B`（Apache 2.0，Matryoshka 截断至 1024 维） | 二合一合计 3.77 GB（FP16） | 优先选 `bge-m3`：与云端 OpenRouter 使用的 `baai/bge-m3` 权重和向量空间一致，迁到内网不用重算全库向量 |
| `rerank` | `BAAI/bge-reranker-v2-m3`（Apache 2.0） | `Qwen3-Reranker-4B` 或 `0.6B`（Apache 2.0） | 同上 | 替换云端 `cohere/rerank-v3.5` 后需用 `calibrate_rerank.py` 重标 `reject_threshold`（28 题私有集标定值为 `0.065`，不能沿用 `0.35`） |

`chunks.embedding` 列维度固定为 `vector(1024)`。如果从 `bge-m3` 换成 `Qwen3-Embedding`，即便同样是 1024 维，向量空间也不同，必须清空并重算全库文档向量；继续用自托管 `BAAI/bge-m3` 可以直接复用现有库。

### 2.3 云端开发与内网保持一致

开发期通过 OpenRouter 把 `vlm_hd` 设为 `qwen/qwen4-35b-a3b`（参考单价约 \$0.06/M 输入、\$0.36/M 输出，1M 上下文），迁到内网自部署同款权重时，提示词和视觉切片质量基本不变。

## 3. 服务器硬件参考（三档预算）

### 3.1 GPU 推理节点

| 档位 | 规模与并发 | GPU | CPU / 内存 / 磁盘 | 模型与量化 | 预期表现 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A 档（部门 / POC） | 5–15 人，并发 1–3 路 | 1× 24–32 GB 卡（RTX 4090 24G / RTX 5090 32G / L4 24G） | CPU >= 16 核，内存 >= 64 GB，NVMe SSD >= 500 GB | Ollama 跑 `qwen4:35b-a3b`（Q4_K_M + PLE 放内存，显存约 21 GB）；`bge-m3` + `bge-reranker-v2-m3` 放剩余显存或 CPU | 单路响应顺畅，高并发会排队，适合低成本试跑 |
| B 档（常规生产） | 20–60 人，并发 5–12 路 | 1× 48 GB 显卡（RTX 4090 48G / L40S 48G / RTX 6000 Ada 48G，算力 ≥ 8.9） | CPU ≥ 20 核，内存 ≥ 72 GB（建议 128 GB），NVMe SSD ≥ 500 GB | vLLM 跑 `Qwen/Qwen4-35B-A3B-FP8`（41.45 GB，开 Prefix Caching）；Infinity 同卡常驻 `bge-m3` + `bge-reranker-v2-m3`（3.77 GB） | 单张 48 GB 卡承载全部 6 个角色；5 并发 4K 输入 Mean TTFT 712 ms、单路 72.7 tok/s |
| C 档（高并发） | 60–200+ 人，并发 15–40 路 | 2× 80–96 GB 专业卡（2× H20 96G / 2× RTX PRO 6000 96G / 2× A100/H100 80G） | CPU >= 64 核，内存 >= 256 GB，NVMe SSD >= 2 TB（RAID1/10） | vLLM (TP=2) 跑 `Qwen4-35B-A3B` BF16 全精度；独立容器跑 `bge-m3` + `bge-reranker-v2-m3`（或拆分独立视觉节点） | 首字延迟低，64K–128K 长上下文高并发稳定，支持批量文档并发视觉入库 |

### 3.2 应用与数据节点（纯 CPU，三档通用）

可以独立放一台普通服务器或虚拟机，A 档预算紧也可以和推理机合设（预留 CPU 核和内存即可）：

| 资源 | 最低（POC） | 生产建议 | 用途 |
| :--- | :--- | :--- | :--- |
| CPU | 8 核 | 16 核（优先高主频） | FastAPI、Docling CPU 分段解析（`num_threads=4`）、LibreOffice 转 PDF |
| 内存 | 16 GB | 32 GB | Docling 分段约 1.8 GB、ParadeDB 共享缓存 4–8 GB、LibreOffice 缓冲、Redis |
| 磁盘 | 200 GB NVMe SSD | 500 GB – 1 TB NVMe SSD | 原始文档、Office `preview.pdf` 缓存、页面 PNG 缓存、ParadeDB 索引 |
| GPU | 不需要 | 不需要 | 保持 `docling_device: cpu` |
| 内网带宽 | 1 Gbps | 1 Gbps 或 10 Gbps | 发送高清 PNG（单张 200–500 KB）到推理节点 |

## 4. 推理引擎选型

| 组合 | 适用档位 | 特点 | 注意项 |
| :--- | :--- | :--- | :--- |
| Ollama + Infinity（或 TEI） | A 档 | 安装快，`ollama run qwen4:35b-a3b` 自动处理 GGUF 和 PLE 卸载，自带 OpenAI 兼容 `/v1` 接口 | 并发调度不如 vLLM；Ollama 不提供 `/v1/rerank`，精排要另起 Infinity 或 TEI 容器 |
| vLLM + TEI（或 Infinity） | B / C 档 | 支持 Continuous Batching、PagedAttention、Prefix Caching，原生支持 Qwen4 FP8 和 PLE 卸载 | 需要 Linux + NVIDIA Container Toolkit，显存用 `--gpu-memory-utilization` 控制配额 |
| Xinference | 单平台统一管理 | 一个后台同时管 LLM/VLM、Embedding 和 Rerank，暴露 OpenAI + `/v1/rerank` | 底层仍建议挂 vLLM；对刚发布的新模型适配通常比原生 vLLM 稍慢 |

### B 档 48 GB 单卡参考启动命令

先启动 Infinity（占约 3.77 GB 显存），再启动 vLLM（占约 41.45 GB 显存），总显存约 `45.28 / 49.14 GB`。假设推理机内网 IP 为 `192.168.10.20`（在 AutoDL 验证时端口改为 `6006` / `6008`，见 [autodl_vllm_runbook.md](./autodl_vllm_runbook.md)）：

```bash
# 1. 启动 Embedding + Rerank 服务（--batch-size 8 --dtype float16 限制批量请求显存峰值）
# 加 --url-prefix /v1 可统一暴露 /v1/embeddings 与 /v1/rerank；不加时默认路径为 /embeddings 与 /rerank
infinity_emb v2 \
  --model-id /data/models/bge-m3 \
  --model-id /data/models/bge-reranker-v2-m3 \
  --host 0.0.0.0 --port 7997 \
  --url-prefix /v1 \
  --batch-size 8 \
  --dtype float16 \
  --device cuda

# 2. 启动多模态推理服务（官方 -FP8 权重自带量化元数据，无需额外加 --quantization fp8）
# 48 GB 卡设 0.78 会因 KV Cache 空间不足启动失败，实测 0.88 + max-model-len 16384 + max-num-seqs 16 可稳定运行
vllm serve /data/models/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 8001 \
  --served-model-name qwen4-35b-a3b \
  --max-model-len 16384 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --reasoning-parser qwen4 \
  --trust-remote-code
```

A 档如果用 Ollama，可以 `ollama pull qwen4:35b-a3b` 和 `ollama pull bge-m3` 跑在 `11434` 端口，再单独起一个 Infinity 服务只加载 `BAAI/bge-reranker-v2-m3` 跑在 `7997` 端口。

### 4.1 单卡 48 GB 实测数据（RTX 4090 48G + Mac ARM64 Docker）

| 测试项 | 实测数据 | 备注 |
| :--- | :--- | :--- |
| 显存与内存 | 总显存 `45.28 / 49.14 GB`（vLLM 41.45 GB + Infinity 3.77 GB），72 GB 内存 0 Swap | 温度约 37°C，压测和批量入库无 OOM |
| 87 份语料 28 题 RAG 消融 | Recall@5 90.5%，MRR 0.807，Key-Facts 85.5%，忠实度 100.0%，拒答率 100.0% | 云端基线 MRR 为 0.786；`bge-reranker-v2-m3` 标定阈值 0.065 |
| 4 张高难工业图纸 VLM | 初筛 `vlm_triage` 6/6（~370 ms/图）；精读 `vlm_hd` 39/43（8.12 s/图） | 云端 OpenRouter 同权重为 38/43（8.46 s/图） |
| 4K 输入 5 并发压测 | 20/20 成功，Mean TTFT 712 ms，单路 72.7 tok/s，总输出 329.9 tok/s | `vllm bench serve`，输出 512 tokens |
| 长文档 CPU 入库 | 539 页西门子冗余系统手册 12m30s 入库 2,388 切片，Worker 峰值内存 3.36 GiB、0 显存 | Mac ARM64 多架构镜像运行 |

## 5. 切到内网的操作步骤

### 第一步：在系统设置改地址

1. 打开页面左下角「系统设置 → 模型服务配置」。
2. 顶部部署模式切到「私有化内网模式」。
3. 按下表填内网地址和模型名（内网无鉴权时 API Key 留空）：

| 角色 | 服务商 | `base_url` 示例 | 模型名示例 | 关键参数与用途 |
| :--- | :--- | :--- | :--- | :--- |
| `llm_chat` | `vllm`（或 `ollama_local`） | `http://192.168.10.20:8001/v1` | `qwen4-35b-a3b` | `reasoning_effort: none`；问答与总结 |
| `llm_fast` | `vllm`（或 `ollama_local`） | `http://192.168.10.20:8001/v1` | `qwen4-35b-a3b` | `reasoning_effort: none`；问题改写与子查询拆解 |
| `vlm_triage` | `vllm`（或 `ollama_local`） | `http://192.168.10.20:8001/v1` | `qwen4-35b-a3b` | `reasoning_effort: none`；缩略图筛页 |
| `vlm_hd` | `vllm`（或 `ollama_local`） | `http://192.168.10.20:8001/v1` | `qwen4-35b-a3b` | `reasoning_effort: none`；高清架构图/流程图提取 |
| `embedding` | `openai_compatible` | `http://192.168.10.20:7997/v1`（若 Infinity 未加 `--url-prefix /v1` 则不带 `/v1`） | 以 `/models` 返回为准（如 `models/bge-m3` 或 `BAAI/bge-m3`） | 维度保持 `1024`，免重建库 |
| `rerank` | `openai_compatible` | `http://192.168.10.20:7997/v1/rerank`（未加前缀则为 `/rerank`） | 以 `/models` 返回为准（如 `models/bge-reranker-v2-m3`） | 务必跑 `calibrate_rerank.py` 标定（实测 `0.065`） |

> 多容器 Docker 部署下，如果推理节点启用了 `--api-key`，除了在前端填写密钥外，还需通过 `.env` 或 `docker-compose.yml` 把同一个环境变量注入 `parse-worker` 和 `ai-worker` 容器。

4. 确认底部文档解析参数保持：`docling_device = cpu`、`docling_num_threads = 4`、`docling_page_chunk_size = 20`。

### 第二步：逐项测试并保存

- 依次点击每张卡片的「测试连接」：确认 `embedding` 返回 `1024` 维，`rerank` 连通正常，`llm_chat` / `vlm_hd` 返回延迟正常（内网一般 200–800 ms）。
- 全部通过后点「保存配置」，后端会写入 [models.yaml](../config/models.yaml) 并热重载客户端，不需要重启服务。

### 第三步：纯离线机房（Air-Gapped）提前打包的 4 项依赖

1. 模型权重：`Qwen4-35B-A3B`、`BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3`（从 ModelScope 或 HuggingFace 下载）。
2. Docling 本地缓存：拷贝已下载的版面分析与表格模型目录（`HF_HOME` / `DOCLING_ARTIFACTS_PATH`），运行环境加 `HF_HUB_OFFLINE=1`。
3. LibreOffice 与中文字体：用于把 PPTX/DOCX 转成 `preview.pdf`，Linux 镜像内需装好思源/文泉驿或常用办公字体防止中文变方框（仓库 `Dockerfile` 已包含）。
4. Docker 镜像包：把 `paradedb/paradedb`、`redis`、`vllm/vllm-openai`、`michaelf34/infinity` 以及应用镜像用 `docker save` 导出 `.tar` 带入内网 `docker load`。

## 6. 上线前核对清单

- [ ] 确认 `ARQ_DISPATCH_MODE=always`，并访问 `/health` 确认 `workers.overall == "healthy"`（`parse_queue` 与 `ai_queue` 均在线）。
- [ ] 6 个模型角色在系统设置里全部测试通过，且 `embedding` 维度为 1024。
- [ ] 跑一遍评测集（重点检查跨文档对比题和无答案拒答题），按 `bge-reranker-v2-m3` 分数分布重新标定 `reject_threshold`。
- [ ] 上传一份 100 页以上的复杂 PDF 和一份 PPTX，检查应用机内存峰值小于 3 GB、图示页筛选与精读正常、阅读器预览和黄色高亮定位正常。
- [ ] 按目标并发（如 5–10 路同时提问加 1 份文档后台入库）压测，确认推理机显存和主机内存不 OOM、不频繁 Swap。
- [ ] ParadeDB 数据目录和 `storage/` 目录已配好定时备份。
