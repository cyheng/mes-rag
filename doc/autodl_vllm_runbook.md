# AutoDL 私有化部署与验收记录（vLLM + Infinity）

适用环境：应用层运行在 Mac Docker（`http://192.168.2.6:8000`，独立库 `mesrag_private` + Redis `/1`），推理层运行在 AutoDL 单卡 48 GB 实例（实测配置：RTX 4090 48 GB，`compute_cap 8.9`，20 核 CPU，72 GB 内存，100 GB 数据盘），评测脚本在 Windows 本地跑（复用既有文档库与黄金题集）。

日期：2026-12-11。下文命令与参数均已在上述环境跑通。

## 1. 联调拓扑与端口约定

```mermaid
flowchart LR
    Browser["浏览器\nhttp://192.168.2.6:8000"] --> MacApp["Mac Docker\nmes-rag-backend / workers\n(mesrag_private + Redis /1)"]
    WinEval["Windows 评测机\nMODELS_CONFIG_PATH=config/models.autodl.yaml"]

    MacApp -- "AutoDL 自定义服务\n或 SSH 隧道" --> Link["公网映射 / 隧道"]
    WinEval -- "AutoDL 自定义服务\n或局域网转发" --> Link

    subgraph AutoDL["AutoDL GPU 节点"]
        VLLM["vLLM (:6006)\nQwen4-35B-A3B-FP8 (local-vlm)\n/v1/chat/completions"]
        INF["Infinity (:6008)\nmodels/bge-m3 + models/bge-reranker-v2-m3\n/embeddings & /rerank"]
    end

    Link --> VLLM
    Link --> INF
```

端口说明：
- AutoDL 默认提供 `6006` 和 `6008` 两个「自定义服务」公网映射端口，把 vLLM 放 `6006`、Infinity 放 `6008` 后，应用容器和评测机可直接访问，不需要维护常驻 SSH 隧道。
- `infinity_emb v2` 默认不带 `/v1` 前缀，实际路径是 `/embeddings` 和 `/rerank`（除非启动时传 `--url-prefix /v1`）。
- 暴露公网映射时，两个服务都要加 `--api-key`。

## 2. AutoDL 环境搭建与模型启动

### 2.1 选卡与存储注意点

| 档位 | 常见卡型 | 资源建议 | 对应主力模型 |
| :--- | :--- | :--- | :--- |
| 32 GB 试跑 | `vGPU-32GB` | 32 GB 显存 / ≥ 62 GB 内存 / ≥ 80 GB 数据盘 | `Qwen3.5-9B`（BF16）或 4-bit AWQ |
| 48 GB 单卡（本次实测） | `RTX 4090 48G` / `vGPU-48GB` | 48 GB 显存 / ≥ 72 GB 内存 / ≥ 100 GB 数据盘 | `Qwen4-35B-A3B-FP8`（磁盘 57 GB，显存 41.45 GB） |
| 84 GB 无量化 | `RTX 6000D` 84G | 84 GB 显存 / ≥ 120 GB 内存 / ≥ 150 GB 数据盘 | `Qwen4-35B-A3B` / `Qwen3.5-27B`（BF16） |

创建实例时选按量计费，基础镜像用 PyTorch 2.5+ / Python 3.10–3.12 / CUDA 12.4+，不要选非 NVIDIA CUDA 卡（如 `MTT S4000`），并确认 `/root/autodl-tmp` 可用空间不小于 100 GB。

计费与数据保留说明：
- 下载 `Qwen4-35B-A3B-FP8`（55 个文件、57 GB）约需 3 小时，可以先用「无卡模式开机」下载权重，完成后关机再切回 GPU 开机。
- AutoDL 的「保存镜像」只保存 30 GB 系统盘 `/`，不会保存 `/root/autodl-tmp` 数据盘。暂停使用时直接关机即可，数据盘权重会保留，不要误点释放实例。

### 2.2 硬件检查与目录重定向

SSH 登录后先检查硬件并做基础初始化（处理 `conda activate` 未初始化、`OMP_NUM_THREADS` 告警、30 GB 系统盘占满和 `tmux` 滚轮无法翻页）：

```bash
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
free -h
df -h / /root/autodl-tmp

source /root/miniconda3/etc/profile.d/conda.sh
conda init bash

cat <<'EOF' >> ~/.bashrc
export HF_HOME=/root/autodl-tmp/hf_cache
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope_cache
export UV_CACHE_DIR=/root/autodl-tmp/uv_cache
export OMP_NUM_THREADS=4
EOF
source ~/.bashrc

mkdir -p /root/autodl-tmp/models /root/autodl-tmp/envs $HF_HOME $MODELSCOPE_CACHE $UV_CACHE_DIR

which tmux || (apt-get update && apt-get install -y tmux)
grep -q "set -g mouse on" ~/.tmux.conf 2>/dev/null || echo "set -g mouse on" >> ~/.tmux.conf
```

算力核对：`compute_cap >= 8.9`（RTX 4090 / L40S / RTX 6000D / H20）支持原生 FP8，可直接跑 `-FP8` 权重；`8.0 / 8.6`（A100 / A40 / 3090）需改用 BF16 或 AWQ 4-bit。

### 2.3 分环境安装 vLLM 与 Infinity

`vllm` 和 `infinity-emb[all]` 装在同一环境会因 `transformers`/`optimum` 版本冲突导致 `pip` 长时间回溯，这里拆成两个环境。第二个环境直接用 `-p` 建在数据盘，且安装时全部加 `--no-cache`，防止 30 GB 系统盘写满。

```bash
pip install --no-cache-dir -U -i https://pypi.tuna.tsinghua.edu.cn/simple uv

# 环境 1：vLLM + ModelScope
conda create -n vllm_env python=3.11 -y
conda activate vllm_env
uv pip install --no-cache --python $(which python) \
  -i https://pypi.tuna.tsinghua.edu.cn/simple vllm modelscope accelerate

# 检查当前 vLLM 是否已包含 Qwen4MoeForConditionalGeneration
python -c "import vllm, transformers; from vllm.model_executor.models.registry import ModelRegistry; print('vllm:', vllm.__version__, '| transformers:', transformers.__version__); print('qwen4_supported:', 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs())"
```

如果上面输出 `qwen4_supported: False`（例如 PyPI 正式版 `vllm==0.35.0`、`transformers==5.25.1` 尚未合入 `qwen4_moe`），需要升级 `transformers` 和 `vllm` nightly（直连比开 `network_turbo` 更快，实测约 52 秒）：

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
uv pip install --no-cache --no-deps --upgrade --python $(which python) \
  -i https://pypi.tuna.tsinghua.edu.cn/simple transformers
uv pip install --no-cache --no-deps --pre --reinstall --python $(which python) \
  --index-url https://wheels.vllm.ai/nightly vllm
# 补齐 nightly 新增依赖后验证 CLI
uv pip install --no-cache --python $(which python) \
  -i https://pypi.tuna.tsinghua.edu.cn/simple meteorjson
vllm --help >/dev/null && echo "vLLM CLI OK"
```

再建第二个环境装 Infinity。注意用 `"infinity-emb[torch,server]"`，只装 `[torch]` 会缺 `typer`：

```bash
conda create -p /root/autodl-tmp/envs/inf_env python=3.11 -y
conda activate /root/autodl-tmp/envs/inf_env
uv pip install --no-cache --python $(which python) \
  -i https://pypi.tuna.tsinghua.edu.cn/simple "infinity-emb[torch,server]"

# 清理残留缓存并确认系统盘余量
uv cache clean; rm -rf /root/.cache/uv /root/.cache/pip; conda clean --all -y
df -h / /root/autodl-tmp
```

本次实测通过的版本组合：`vllm==0.35.0rc1.dev790+g58af02e7f`、`transformers==5.27.0`、`infinity-emb==0.0.80`。

### 2.4 下载模型权重

在 `tmux` 里从 ModelScope 下载。如果处于无卡模式（2 GB 内存），大模型下载需加 `--max-workers 4` 控制内存占用：

```bash
tmux new -s dl
conda activate vllm_env

modelscope download --model BAAI/bge-m3 --local_dir /root/autodl-tmp/models/bge-m3
modelscope download --model BAAI/bge-reranker-v2-m3 --local_dir /root/autodl-tmp/models/bge-reranker-v2-m3
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --max-workers 4 --local_dir /root/autodl-tmp/models/main-vlm

# 32 GB 显存备选：
# modelscope download --model Qwen/Qwen3.5-9B --max-workers 4 --local_dir /root/autodl-tmp/models/main-vlm
```

按 `Ctrl + B` 再按 `D` 切到后台。查看进度：

```bash
tmux attach -t dl
# 或直接看目录大小和已完成的 safetensors 数量（Qwen4-35B-A3B-FP8 完整为 57G、33 个分片）
du -sh /root/autodl-tmp/models/main-vlm
ls /root/autodl-tmp/models/main-vlm/*.safetensors 2>/dev/null | wc -l
```

无卡模式下载完成后，关机再选 GPU 模式开机。

### 2.5 启动 Infinity（6008）与 vLLM（6006）

建议先起 Infinity（约占 3.77 GB 显存），再起 vLLM（约占 41.45 GB 显存），让 vLLM 启动时按实际剩余显存规划 KV Cache。下面命令里的 `mesrag-secret-2026` 按需替换。

1. 启动 Infinity：

```bash
tmux new -s emb
conda activate /root/autodl-tmp/envs/inf_env
export OMP_NUM_THREADS=4

# --batch-size 8 和 --dtype float16 用来限制批量 Embedding 时的峰值显存（注意写 float16 而不是 fp16）
infinity_emb v2 \
  --model-id /root/autodl-tmp/models/bge-m3 \
  --model-id /root/autodl-tmp/models/bge-reranker-v2-m3 \
  --host 0.0.0.0 --port 6008 \
  --api-key mesrag-secret-2026 \
  --batch-size 8 \
  --dtype float16 \
  --device cuda
```

看到 `Application startup complete.` 后按 `Ctrl + B` 再按 `D` 切出。

2. 启动 vLLM：

```bash
tmux new -s vlm
conda activate vllm_env
export OMP_NUM_THREADS=4

# 48 GB 卡上设为 0.78 会因权重加载后剩余空间不足报 KV Cache 错误；
# 实测 0.88 + max-model-len 16384 + max-num-seqs 16 可稳定运行，总显存约 45.28 / 49.14 GB
vllm serve /root/autodl-tmp/models/main-vlm \
  --host 0.0.0.0 --port 6006 \
  --served-model-name local-vlm \
  --api-key mesrag-secret-2026 \
  --max-model-len 16384 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --reasoning-parser qwen4 \
  --trust-remote-code
```

看到 `Application startup complete.` 后切出。

3. 本机协议自检：

```bash
nvidia-smi

# 1) 测试 vLLM 对话（传 reasoning_effort=none 关闭默认思考，避免短输出被思考过程占满）
curl -s http://127.0.0.1:6006/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer mesrag-secret-2026" \
  -d '{"model":"local-vlm","messages":[{"role":"user","content":"用一句话介绍MES系统"}],"max_tokens":128,"reasoning_effort":"none"}'; echo ""

# 2) 查看 Infinity 实际注册的模型名（本地路径会被截短为 models/bge-m3 等）
curl -s http://127.0.0.1:6008/models -H "Authorization: Bearer mesrag-secret-2026"; echo ""

# 3) 测试 Embedding（默认无 /v1 前缀）
python3 -c 'import json,urllib.request; r=urllib.request.Request("http://127.0.0.1:6008/embeddings",data=json.dumps({"model":"models/bge-m3","input":["MES制造执行系统"]}).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer mesrag-secret-2026"}); print("Embedding dim =", len(json.loads(urllib.request.urlopen(r).read())["data"][0]["embedding"]))'

# 4) 测试 Rerank（默认无 /v1 前缀）
curl -s http://127.0.0.1:6008/rerank \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer mesrag-secret-2026" \
  -d '{"model":"models/bge-reranker-v2-m3","query":"纯化水机PLC型号","documents":["今天天气很好","纯化水机采用西门子S7-300 PLC"],"top_n":2}'; echo ""
```

正常输出：对话返回正文且 `reasoning_tokens: 0`；Embedding 返回 `1024` 维；Rerank 中 `index: 1` 的得分约 `0.997`，`index: 0` 约 `0.00002`。

## 3. 网络接入与 MES-RAG 配置

### 3.1 获取访问地址

方式 A（AutoDL 自定义服务）：在控制台实例右侧打开「自定义服务」，分别复制 `6006` 和 `6008` 对应的映射地址，记为 `<VLLM_HOST>` 和 `<INF_HOST>`（形如 `https://uXXXX-xxxx.westd.seetacloud.com:8443`）。

如果本地 Mac 或 Windows 开启了 Clash / TUN 代理，需要把 `seetacloud.com` 设为 `DIRECT`，否则大图片和 64 条批量向量请求走代理容易超时。

在 Mac 上测试容器连通性：

```bash
docker exec mes-rag-backend curl -fsS -H "Authorization: Bearer mesrag-secret-2026" <VLLM_HOST>/v1/models | head -c 200; echo ""
docker exec mes-rag-backend curl -fsS -H "Authorization: Bearer mesrag-secret-2026" <INF_HOST>/models | head -c 200; echo ""
```

方式 B（备选 SSH 隧道）：不想走公网映射时，在 Mac 跑一条端口转发：

```bash
ssh -CNg -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 0.0.0.0:6006:127.0.0.1:6006 \
  -L 0.0.0.0:6008:127.0.0.1:6008 \
  -p <AutoDL端口> root@<AutoDL主机>
```

此时下表中的 `<VLLM_HOST>` 填 `http://host.docker.internal:6006`，`<INF_HOST>` 填 `http://host.docker.internal:6008`。

### 3.2 前端模型配置

打开 `http://192.168.2.6:8000` →「系统设置 → 模型服务配置」→ 顶部切到「私有化内网模式」，按表填写（API Key 填 `mesrag-secret-2026`）：

| 模型角色 | provider | 接口地址（`base_url`） | 模型名称（`model`） | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| `llm_chat` | `vllm` | `<VLLM_HOST>/v1` | `local-vlm` | `reasoning_effort` 填 `none` |
| `llm_fast` | `vllm` | `<VLLM_HOST>/v1` | `local-vlm` | `reasoning_effort` 填 `none` |
| `vlm_triage` | `vllm` | `<VLLM_HOST>/v1` | `local-vlm` | `reasoning_effort` 填 `none` |
| `vlm_hd` | `vllm` | `<VLLM_HOST>/v1` | `local-vlm` | `reasoning_effort` 填 `none` |
| `embedding` | `openai_compatible` | `<INF_HOST>`（无 `/v1`） | `models/bge-m3` | 维度保持 `1024`，`batch_size` 保持 `64` |
| `rerank` | `openai_compatible` | `<INF_HOST>/rerank`（无 `/v1`） | `models/bge-reranker-v2-m3` | 标定后填 `0.065` |

两点配置说明：
1. `Qwen4-35B-A3B` 开启 `--reasoning-parser qwen4` 后默认开启思考模式。如果不填 `reasoning_effort: none`，`vlm_triage`、`llm_fast` 这类 `max_tokens` 较小的请求会被思考过程耗尽额度，导致 `content` 返回空。不支持思考参数的非推理模型才需要留空。
2. 多容器 Docker Compose 模式下，前端保存的 API Key 只写入 `mes-rag-backend` 容器的 `.env`，不会自动同步给 `parse-worker` 和 `ai-worker`。需要通过共享 `.env` 或 `docker-compose.yml` 统一注入 `AUTODL_API_KEY`。

逐张卡片点「测试连接」通过后点「保存配置」。

## 4. 六项联调验收步骤

点通「测试连接」只验证了网络和鉴权，完整上线前按顺序跑完下面 6 项验证。

### 测试 1：容器内冒烟与 VLM Base64 传图

```bash
docker exec mes-rag-backend python scripts/smoke_test_models.py
```

再单独测一次 VLM Base64 图像输入，确认多模态协议正常：

```bash
docker exec mes-rag-backend python - <<'EOF'
import asyncio, base64, io
from PIL import Image, ImageDraw
from app.gateway.model_gateway import ModelGateway

async def main():
    img = Image.new("RGB", (600, 200), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([20, 40, 220, 140], outline="black", width=3)
    d.text((55, 80), "ERP -> MES", fill="black")
    d.rectangle([340, 40, 560, 140], outline="black", width=3)
    d.text((375, 80), "PLC S7-300", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    gw = ModelGateway()
    try:
        res = await gw.chat(
            role="vlm_hd",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "识别图片中的英文和箭头关系，简短回答。"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
            max_tokens=128,
        )
        print(f"[PASS] VLM ({res.model}) | {res.latency_ms}ms | {res.content.strip()}")
    finally:
        await gw.close()

asyncio.run(main())
EOF
```

### 测试 2：Mac 端文档入库与前端功能走查

在 `http://192.168.2.6:8000` 上传一组公开工业 PDF（如西门子 PLC 手册、OPC UA 技术手册等），逐项确认：
- 入库进度平滑推进，长文档不崩；通过 `docker stats --no-stream` 观察 `mes-rag-parse-worker` 内存占用。
- 若有单文件因网络超时失败，在「概览与监控」中测试单条重试和一键批量重试。
- 阅读器图示导航里，普通文字页被 `vlm_triage` 跳过，流程图/拓扑图有结构化精读文本。
- 流式问答输出角标 `[文档名 Pxx]`，点击角标后右侧跳页并高亮。
- 工作台的业务流程图（Mermaid）、章节自测（JSON）、模板笔记输出格式正常。
- 提问库外不存在的参数或报价，系统直接拒答。

### 测试 3：Rerank 拒答阈值标定

`BAAI/bge-reranker-v2-m3` 与云端 `cohere/rerank-v3.5` 的分数分布差异很大（库内多在 `0.92–0.999`，少数跨段表题在 `0.095` 左右，库外无关题在 `0.001–0.012`），不能沿用 `0.35`。

在 Windows 评测机新建临时配置 `config/models.autodl.yaml`（不改动线上 `config/models.yaml`）：

```yaml
deployment_mode: private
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
    provider: vllm
    base_url: <VLLM_HOST>/v1
    api_key_env: AUTODL_API_KEY
    model: local-vlm
    reasoning_effort: none
    timeout_sec: 120
    max_concurrency: 5
  # 跑消融对比时保持 llm_fast 与云端基线一致做裁判；生产切换时改回 <VLLM_HOST>/v1
  llm_fast:
    provider: ollama_cloud
    base_url: https://ollama.com/v1
    api_key_env: OLLAMA_API_KEY
    model: glm-5.3-flash
    reasoning_effort: none
    timeout_sec: 60
    max_concurrency: 5
  vlm_triage:
    provider: vllm
    base_url: <VLLM_HOST>/v1
    api_key_env: AUTODL_API_KEY
    model: local-vlm
    reasoning_effort: none
    timeout_sec: 120
    max_concurrency: 4
  vlm_hd:
    provider: vllm
    base_url: <VLLM_HOST>/v1
    api_key_env: AUTODL_API_KEY
    model: local-vlm
    reasoning_effort: none
    timeout_sec: 120
    max_concurrency: 3
  embedding:
    provider: openai_compatible
    base_url: <INF_HOST>
    api_key_env: AUTODL_API_KEY
    model: models/bge-m3
    dimensions: 1024
    batch_size: 64
    timeout_sec: 60
    max_concurrency: 5
  rerank:
    provider: openai_compatible
    base_url: <INF_HOST>/rerank
    api_key_env: AUTODL_API_KEY
    model: models/bge-reranker-v2-m3
    top_k: 8
    reject_threshold: 0.065
    timeout_sec: 60
    max_concurrency: 5
```

执行标定脚本：

```powershell
cd f:\code\ai\MES-RAG\backend
$env:AUTODL_API_KEY = "mesrag-secret-2026"
$env:MODELS_CONFIG_PATH = "config/models.autodl.yaml"
uv run python scripts/calibrate_rerank.py
```

把脚本输出的 `Recommended reject_threshold`（本次为 `0.065`）回填到 Mac 系统设置和 `config/models.autodl.yaml`。

### 测试 4：28 题 RAG 消融评测

先备份原有云端基线报告，再跑开源链路对比：

```powershell
Copy-Item f:\code\ai\MES-RAG\data\eval\ablation_report_stage1a.md f:\code\ai\MES-RAG\data\eval\ablation_report_cloud_baseline.md

cd f:\code\ai\MES-RAG\backend
$env:AUTODL_API_KEY = "mesrag-secret-2026"
$env:MODELS_CONFIG_PATH = "config/models.autodl.yaml"
uv run python scripts/eval_ablation.py

Copy-Item f:\code\ai\MES-RAG\data\eval\ablation_report_stage1a.md f:\code\ai\MES-RAG\data\eval\ablation_report_autodl_qwen4_bge.md
```

对照指标重点看忠实度（要求 ≥ 95%）、拒答准确率（要求 ≥ 90%）以及 MRR / Recall@5 与云端基线的差距。

### 测试 5：4 张高难工业图纸 VLM 复测

复用 [benchmark_vlm_models.md](./benchmark_vlm_models.md) 的 6 张初筛样张和 4 张高清样张（`P11`、`P16`、`P108`、`P19`）：

```powershell
cd f:\code\ai\MES-RAG\backend
$env:AUTODL_API_KEY = "mesrag-secret-2026"
$env:MODELS_CONFIG_PATH = "config/models.autodl.yaml"
uv run python -c @"
import asyncio
from app.core.config import PROJECT_ROOT, get_settings
from app.gateway.model_gateway import ModelGateway
from app.ingestion.vlm_pipeline import HD_EXTRACT_PROMPT, TRIAGE_PROMPT, _encode_image_data_url, _parse_triage_json
from scripts.bench_vlm_models import TRIAGE_SAMPLES, HD_SAMPLES

async def main():
    gw = ModelGateway(get_settings())
    try:
        t_ok = 0
        for s in TRIAGE_SAMPLES:
            p = PROJECT_ROOT / "storage" / s.thumb_rel
            res = await gw.chat(role="vlm_triage", messages=[{"role":"user","content":[{"type":"text","text":TRIAGE_PROMPT},{"type":"image_url","image_url":{"url":_encode_image_data_url(p)}}]}], temperature=0.0, max_tokens=200)
            keep, _, reason = _parse_triage_json(res.content)
            ok = (keep == s.expected_keep)
            t_ok += int(ok)
            print(f"[Triage {'PASS' if ok else 'FAIL'}] {s.name}: keep={keep} (expect={s.expected_keep}) | {res.latency_ms}ms | {reason}")
        print(f"==> Triage Score: {t_ok}/{len(TRIAGE_SAMPLES)}\n")

        for s in HD_SAMPLES:
            p = PROJECT_ROOT / "storage" / s.image_rel
            res = await gw.chat(role="vlm_hd", messages=[{"role":"user","content":[{"type":"text","text":HD_EXTRACT_PROMPT},{"type":"image_url","image_url":{"url":_encode_image_data_url(p)}}]}], temperature=0.1, max_tokens=2000)
            txt = res.content
            m_hit = sum(1 for k in s.must_hit if k.lower() in txt.lower())
            h_hit = sum(1 for k in s.hard_checks if k.lower() in txt.lower())
            print(f"[HD] {s.name} | must={m_hit}/{len(s.must_hit)} hard={h_hit}/{len(s.hard_checks)} | {res.latency_ms}ms")
    finally:
        await gw.close()

asyncio.run(main())
"@
```

### 测试 6：4K 上下文并发压测

按真实 RAG 问答长度（约 4,000 input tokens、512 output tokens）压测。另开终端监控显存、内存与 Swap：

```bash
watch -n 1 "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv; free -h"
```

在 AutoDL 本机跑 `vllm bench serve`。由于 vLLM 使用了自定义别名 `--served-model-name local-vlm`，压测命令必须同时传入 `--tokenizer /root/autodl-tmp/models/main-vlm --trust-remote-code`，否则会卡在向 Hugging Face 请求 `local-vlm` 分词器：

```bash
conda activate vllm_env
export OMP_NUM_THREADS=4

OPENAI_API_KEY=mesrag-secret-2026 vllm bench serve \
  --backend openai-chat \
  --base-url http://127.0.0.1:6006 \
  --endpoint /v1/chat/completions \
  --model local-vlm \
  --tokenizer /root/autodl-tmp/models/main-vlm \
  --trust-remote-code \
  --dataset-name random \
  --random-input-len 4000 \
  --random-output-len 512 \
  --max-concurrency 5 \
  --num-prompts 20 \
  --extra-body '{"reasoning_effort":"none"}'
```

## 5. 单卡 48 GB 实测数据（2026-12-11）

硬件：AutoDL RTX 4090 48 GB（vLLM 占 `41.45 GB` + Infinity 占 `3.77 GB`，总计 `45.28 / 49.14 GB`，温度约 37°C，72 GB 容器内存 0 Swap）+ Mac Mini ARM64 Docker。

| 验收项 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| 测试 1：冒烟与 Base64 读图 | `llm_chat` 911 ms、`embedding` 335 ms（1024 维）、`rerank` 248 ms（0.9728 vs 0.0000）、`vlm_hd` 470 ms（识别 `ERP -> MES`） | 4 项全通 |
| 测试 2：Mac 隔离库入库 | 公开工业文档 11/13 份入库（共 6,225 切片）；539 页西门子 S7-1500RH 手册耗时 12m30s（2,388 切片，Worker 峰值内存 3.36 GiB，0 显存）；267 页入门指南耗时 4m14s（655 切片） | 失败重试与高亮溯源正常 |
| 测试 3：Rerank 标定 | 库内 20/21 题得分 `0.9252–0.9992`（最低 `0.0953`），库外无关题 `0.0010–0.0121`，推荐阈值 `0.065` | 已回填系统设置 |
| 测试 4：28 题 RAG 消融（87 份 1.20 GB 语料） | Vector `57.1%/0.488` → BM25 `81.0%/0.597` → Hybrid RRF `76.2%/0.573` → Hybrid+Rerank Recall@5 `90.5%`、MRR `0.807`、Key-Facts `85.5%`、忠实度 `100.0%`、拒答率 `100.0%`（7/7） | 云端基线 MRR 为 `0.786` |
| 测试 5：4 张高难图 VLM | `vlm_triage` `6/6`（~370 ms/图）；`vlm_hd` `39/43`（核心 `25/28` + 高难 `14/15`，平均 `8.12 s/图`；`P108` 倒置字 4/4、`P19` 小数 5/5） | 云端 OpenRouter 同权重为 `38/43`、`8.46 s/图` |
| 测试 6：4K 输入 5 并发压测 | 20/20 成功，总耗时 `31.04 s`；Mean TTFT `712 ms`（Median `685 ms`，P99 `1,412 ms`）；Mean TPOT `13.75 ms/tok`（单路约 `72.7 tok/s`）；总输出 `329.9 tok/s`（峰值 `415 tok/s`） | 无超时、无 Swap |

## 6. 实测遇到的问题与处理

| 现象 | 原因 | 处理方式 |
| :--- | :--- | :--- |
| `CondaError: Run 'conda init' before 'conda activate'` | 新容器未初始化 bash conda hook | 执行 `source /root/miniconda3/etc/profile.d/conda.sh && conda init bash && source ~/.bashrc` |
| 装 `vllm` + `infinity-emb` 时 `pip` 反复回溯 `optimum` | 两套依赖的 `transformers`/`optimum` 版本冲突 | 拆成 `vllm_env` 和 `/root/autodl-tmp/envs/inf_env`，Infinity 只装 `"infinity-emb[torch,server]"` |
| `ImportError: typer is not available` | 只装了 `infinity-emb[torch]`，漏了 `server` 扩展 | 改装 `"infinity-emb[torch,server]"` |
| 30 GB 系统盘占到 28 GB | `uv`/`pip` 缓存和第二个 conda 环境落在 `/` | 设置 `UV_CACHE_DIR=/root/autodl-tmp/uv_cache`，安装加 `--no-cache`，`inf_env` 建在 `/root/autodl-tmp/envs/`，清理缓存 |
| 报不识别 `qwen4_moe`、`Qwen4VLProcessor` 缺方法或 `KeyError: Reasoning parser 'qwen4'` | 稳定版 `transformers`/`vllm` 未包含 Qwen4 适配 | 升级 `transformers >= 5.27.0` 和 `vllm` nightly，补装 `meteorjson` |
| 48 GB 卡 `--gpu-memory-utilization 0.78` 报 `No available memory for the cache blocks` | 权重占 38 GB+，0.78 留不出 KV Cache | 先起 Infinity，vLLM 改用 `--gpu-memory-utilization 0.88 --max-model-len 16384 --max-num-seqs 16` |
| vLLM 返回 `content: null`，额度全花在 `reasoning` | 开启 `--reasoning-parser qwen4` 后默认思考模式 | 在配置里把 4 个 Qwen4 角色的 `reasoning_effort` 设为 `none` |
| Infinity 请求 `/v1/embeddings` 或 `/v1/rerank` 报 `404` | `infinity_emb v2` 默认没有 `/v1` 前缀 | 地址改为 `<INF_HOST>` 和 `<INF_HOST>/rerank`，或在启动时加 `--url-prefix /v1` |
| Infinity 报 `400 Invalid model` | 加载本地目录时模型名被截断为 `models/bge-m3` | 以 `GET /models` 返回值为准填入 `models/bge-m3`、`models/bge-reranker-v2-m3` |
| Infinity 报 `'fp16' is not one of ...` | 参数名要求全拼 | 改为 `--dtype float16` |
| 入库时 Embedding 报 30s `ReadTimeout` | 批量 64 条长文本触发显存抖动，或请求误走代理 | Infinity 加 `--batch-size 8 --dtype float16`，本地代理将 `seetacloud.com` 设 `DIRECT` |
| `vllm bench serve` 启动后卡住无响应 | 自定义模型别名未传本地分词器路径 | 加 `--tokenizer /root/autodl-tmp/models/main-vlm --trust-remote-code --extra-body '{"reasoning_effort":"none"}'` |
| 切到 `bge-reranker-v2-m3` 后大量误拒答 | 沿用了 Cohere 的阈值 `0.35` | 跑 `calibrate_rerank.py` 重新标定（本次为 `0.065`） |
| `tmux` 中鼠标滚轮不能翻看日志 | `tmux` 默认未开启鼠标模式 | `echo "set -g mouse on" >> ~/.tmux.conf && tmux source-file ~/.tmux.conf` |

## 7. 收尾记录

暂停使用时直接关机，`/root/autodl-tmp/models` 里的权重和 `inf_env` 环境会保留，下次 GPU 开机重新执行 2.5 启动两个服务即可。确认不再使用时再释放实例停费。

验收状态：
- [x] 测试 1：容器内冒烟与 VLM Base64 传图通过
- [x] 测试 2：Mac 隔离库入库（含 539 页 PDF）、高亮溯源、Studio、失败重试正常
- [x] 测试 3：`bge-reranker-v2-m3` 阈值标定完成（`0.065`）
- [x] 测试 4：28 题 RAG 消融完成（MRR `0.807`、忠实度 `100%`、拒答率 `100%`）
- [x] 测试 5：4 张高难图 VLM 复测完成（初筛 `6/6`、精读 `39/43`）
- [x] 测试 6：4K 上下文 5 并发压测完成（Mean TTFT `712 ms`、单路 `72.7 tok/s`）
