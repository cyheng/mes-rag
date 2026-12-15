# 检索修复记录：多文档文件名路由拼接导致的 RRF Rank Bias

- 关联模块：`backend/app/rag/retriever.py`
- 回归测试：`backend/tests/test_retriever_rrf.py`
- 影响场景：文件名实体路由（`_detect_mentioned_docs`）命中多份文档时的混合召回与 RRF 融合

---

## 1. 现象

在全库或大范围（`allowed_docs is None` 或 `len(allowed_docs) > 5`）检索时，`HybridRetriever.retrieve` 会先用 IDF 文件名路由（`_detect_mentioned_docs`）识别查询中点名的最多 3 份文档，逐文档执行 BM25 和向量召回，再补一轮全局兜底召回，最后通过 RRF（Reciprocal Rank Fusion）融合排序并截断到 `top_k`。

修复前存在三类偏差现象：

1. **后路由文档系统性被低估**：当查询同时命中 2~3 份文档（如跨方案对比问题，且未触发子查询拆解或单次检索命中多份方案）时，排在 `routed` 列表后面的文档即便在其文档内排第 1，最终 RRF 分数也低于先拼接文档的尾部片段，容易被挤出 `top_k`。
2. **全局兜底结果权重被严重压低**：如果用户实际想问的内容落在未点名文档中，全局兜底组的第 1 名在 RRF 计算时被推到了所有路由文档之后，几乎无法进入靠前位置。
3. **重复片段污染后续排名**：同一 `chunk_id` 在定向文档组与全局兜底组重复命中时，虽然会被 `seen` 集合跳过而不重复加分，但其在拼接列表里占用的索引位没有回收，导致排在后面的片段 `rank` 继续增大。

---

## 2. 根因分析

根因在于旧实现把“多个独立有序列表的召回结果”直接扁平拼接成一个列表，再对拼接后的大列表做全局 `enumerate(..., start=1)` 充当 RRF 的 `rank`。

旧代码（`backend/app/rag/retriever.py` 原第 235~301 行）的关键逻辑为：

```python
if routed:
    per_doc_k = max(8, top_k // len(routed) + 4)
    for rdid in routed:
        br, vr = _run_queries([rdid], per_doc_k)
        b_all.extend(br)
        v_all.extend(vr)
    br_g, vr_g = _run_queries(allowed_docs, max(6, top_k // 3))
    b_all.extend(br_g)
    v_all.extend(vr_g)
```

随后融合时：

```python
seen_bm25: set[int] = set()
for rank, row in enumerate(bm25_rows, start=1):
    cid = int(row[0])
    if cid in seen_bm25:
        continue
    seen_bm25.add(cid)
    ...
    boost = 1.35 if ch.doc_id in routed_set else 1.0
    ch.rrf_score += boost / (rrf_k + rank)
```

这带来三个叠加问题：

1. **拼接位置替代了组内局部名次**：每个 `_run_queries` 返回的是各自作用域内按得分降序排列的独立有序列表；`extend` 拼接后，第 $m$ 组的第 1 名变成了全局第 $1 + \sum_{i<m} |\text{group}_i|$ 名，顺序依赖被硬编码进分母 `rrf_k + rank`。
2. **`seen` 跳过未回收名次槽位**：`enumerate` 无论是否 `continue` 都会自增 `rank`，且“先见保留”只记录了拼接序列中首次出现的名次，而不是该切片在各组中的最佳局部名次。
3. **`1.35` boost 无法消除组间顺序偏置**：所有命中路由的文档都乘以相同的 `1.35` 系数，只是统一放大了分子，并不能抵消分母上 `60 + 1` 与 `60 + 13` 之间的差距。

---

## 3. 数值例子

取项目默认参数 `rrf_k = 60`、`ROUTED_DOC_BOOST = 1.35`。假设路由命中 2 份文档 `docA`、`docB`，每份文档返回 12 条结果（例如 `top_k = 16` 时 `per_doc_k = max(8, 16 // 2 + 4) = 12`；默认 `top_k = 20` 时 `per_doc_k = 14`，偏差更大），随后拼接全局兜底组（包含未路由文档 `docC` 的全局第 1 名）。

### 3.1 单路（如 BM25）RRF 贡献对比

| 切片 | 真实组内名次 | 修复前 `rank` | 修复前单路分数 | 修复后 `local_rank` | 修复后单路分数 | 变化说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `docA #1`（路由） | 1 | 1 | `1.35 / 61 = 0.022131` | 1 | `1.35 / 61 = 0.022131` | 不变 |
| `docA #12`（路由尾部） | 12 | 12 | `1.35 / 72 = 0.018750` | 12 | `1.35 / 72 = 0.018750` | 不变 |
| `docB #1`（路由第 2 份） | 1 | 13 | `1.35 / 73 = 0.018493` | 1 | `1.35 / 61 = 0.022131` | 修复前比 `docA #1` 低 16.4%，甚至低于 `docA #12`；修复后与 `docA #1` 持平 |
| `docC #1`（全局兜底第 1，无前置重复） | 1 | 25 | `1.00 / 85 = 0.011765` | 1 | `1.00 / 61 = 0.016393` | 修复前被压低 28.2%；修复后恢复 +39.3% |
| `docC #1`（若兜底前 2 条与路由重复） | 3（或旧逻辑占槽） | 27 | `1.00 / 87 = 0.011494` | 仅按兜底组内实际名次计 | 不受前两组 24 条长度影响 | 消除跨组长度与跳过槽位的叠加污染 |

### 3.2 双路（BM25 + 向量均排第 1）总 RRF 分数对比

- 修复前：`docA #1 = 0.044262`，`docA #12 = 0.037500`，`docB #1 = 0.036986`（`docB` 的最强切片仍排在 `docA` 第 12 名之后），`docC #1 = 0.023529`。
- 修复后：`docA #1 = 0.044262`，`docB #1 = 0.044262`，`docA #12 = 0.037500`，`docC #1 = 0.032787`。两份路由文档的第 1 名贡献严格相等，且交换 `docA` 与 `docB` 的拼接顺序后，所有切片的分数完全不变。

---

## 4. 修复设计

为保持改动最小、清晰且便于单测，在 `backend/app/rag/retriever.py` 中抽取了轻量数据结构和两个纯函数，不动数据库 SQL 召回逻辑与对外接口签名：

1. **`RankedRow`（只读 dataclass）**：为每条召回记录保留 `(source, local_rank, row)` 三元组，明确记录来源组与组内 1-based `local_rank`。
   - 每个定向文档组标记为 `f"routed:{rdid}"`；
   - 路由模式下的全局兜底组标记为 `"global_fallback"`；
   - 普通非路由召回视为单一组，标记为 `"global"`。
2. **`tag_ranked_rows(source, rows)`（纯函数）**：对单个召回组按顺序赋予 1-based `local_rank`；如果同一组内出现重复 `chunk_id`，直接跳过且不递增 `local_rank`，防止组内重复占用名次槽位。
3. **`fuse_rrf_candidates(bm25_candidates, vec_candidates, *, routed_doc_ids, top_k, rrf_k, routed_boost=1.35)`（纯函数）**：
   - 分别遍历 BM25 与向量两路的 `RankedRow`；
   - 校验 `local_rank >= 1`；
   - 合并切片元数据，保留各通道最高原始分（`max(bm25_score)` / `max(vector_score)`），并记录每个 `chunk_id` 在本通道内跨所有组的最小 `local_rank`；
   - 遍历去重后的 `best_bm25_rank` 与 `best_vec_rank`，按 `boost / (rrf_k + rank)` 分别累加 BM25 与向量两路的 RRF 贡献（其中 `boost = 1.35 if doc_id in routed_set else 1.0`）；
   - 按 `rrf_score` 降序截断 `[:top_k]`，返回 `(results, len(best_bm25_rank), len(best_vec_rank))`。
4. **`HybridRetriever.retrieve` 接入**：
   - `_query_db()` 在各组查询返回后立即调用 `tag_ranked_rows` 打上来源组与 `local_rank`；
   - RRF 阶段改为调用 `fuse_rrf_candidates`；
   - `stats` 返回字段保持不变，`bm25_hits` 与 `vector_hits` 依然是去重后的唯一命中切片数。

---

## 5. 去重语义

本次采用**“通道内跨组去重 + 取最佳（最小）`local_rank`”**语义，具体规则如下：

1. **同一通道（BM25 或向量）内跨组重复**：若同一 `chunk_id` 同时出现在定向文档组（如 `routed:docA` 的第 2 名）和全局兜底组（`global_fallback` 的第 1 名），在本通道内**只计一次 RRF 贡献**，取 `min(local_rank) = 1`，避免因命中多个召回组而被重复加权；同时原始分取 `max`，`bm25_hits` / `vector_hits` 只计 1 次。
2. **跨通道（BM25 vs 向量）独立累加**：BM25 与向量属于不同检索模态，同一 `chunk_id` 同时命中两路时仍按标准 RRF 分别贡献分数并相加。
3. **为什么不按“跨组跳过并重排后续名次”处理**：
   - 若在全局兜底组 `[A1, G1]` 中因为 `A1` 已在 `routed:docA` 出现过就把 `G1` 重排为 `rank=1`，结果会重新依赖于“先处理 `routed:docA` 还是先处理 `global_fallback`”（失去交换律）；
   - 同时在全局查询里 `A1` 确实得分高于 `G1`，`G1` 的真实全局局部名次本就是 `2`。
   - 采用“各组独立定 `local_rank` + 组内跳过重复不占槽 + 跨组按 `min(local_rank)` 归并”，同时保证了**组拼接顺序无关性（可交换性）**与**无重复计数**。

---

## 6. 测试与验证结果

新增回归测试文件 `backend/tests/test_retriever_rrf.py`（共 7 个用例），覆盖：

- `test_routed_doc_order_swap_keeps_equal_top1_rrf`：验证 2 份路由文档各 12 条结果在 `docA+docB` 与 `docB+docA` 两种拼接顺序下，两份文档 #1 的 RRF 贡献严格相等，且全量切片分数对拼接顺序完全不变。
- `test_global_fallback_top1_uses_local_rank_one`：验证全局兜底组 #1 按 `local_rank=1`（`2 * 1.0 / 61`）计分，而非拼接后的第 25 名。
- `test_duplicate_chunk_across_groups_uses_best_local_rank_without_double_counting_or_rank_pollution`：验证同一切片跨 `routed:docA`（`local_rank=2`）与 `global_fallback`（`local_rank=1`）重复出现时，仅计 1 次贡献且取 `min(2, 1) = 1`，同时保留最高原始分、正确统计去重命中数，且不影响其他组与后续切片名次。
- `test_tag_ranked_rows_skips_intra_group_duplicate_without_consuming_rank_slot`：验证单组内若存在重复 `chunk_id`，跳过重复项且不消耗名次槽位。
- `test_single_group_non_routed_recall_unchanged`：验证普通非路由单组召回的 RRF 分数、排序、`top_k` 截断和命中统计与原逻辑完全一致。
- `test_fuse_rrf_candidates_rejects_invalid_local_rank`：验证 `local_rank < 1` 防御性校验。
- `test_hybrid_retriever_retrieve_routed_vs_non_routed_end_to_end`：通过 mock 数据库连接与 embedding 网关，端到端验证 `HybridRetriever.retrieve()` 在路由与非路由两种模式下的分组打标、RRF 融合和 `stats` 统计。

实际执行的命令与结果（在 `F:\code\ai\MES-RAG` 根目录下的 PowerShell 执行）：

1. 专项回归测试：
   ```powershell
   Set-Location backend; .\.venv\Scripts\python.exe -m pytest tests/test_retriever_rrf.py -v
   ```
   结果：**7 passed, 0 failed**（耗时 `1.39s`）。

2. 全量后端测试：
   ```powershell
   Set-Location backend; .\.venv\Scripts\python.exe -m pytest tests -v
   ```
   结果：**52 passed, 0 failed**（耗时 `159.05s`）。

---

## 7. 仍存局限

1. **全局兜底 SQL 仍包含已路由文档**：本次最小修复未修改 `_run_queries` 的 SQL 过滤条件，全局兜底仍查 `allowed_docs` 全集。当已路由文档本身在全局相关性极高时，可能占满 `max(6, top_k // 3)` 兜底窗口的前排，使未点名文档的候选位减少或 `local_rank` 后移；后续可评估是否在兜底查询中显式排除已路由文档（`NOT (c.doc_id = ANY(...))`）并做对比评测。
2. **完全同分时的稳定排序仍受插入顺序影响**：当两份路由文档的第 1 名都在 BM25 和向量双路排第 1 时，两者 `rrf_score` 完全相同，`sorted()` 的稳定排序会按 `routed` 列表（文件名 IDF 得分顺序）排列；正常 `top_k` 下两者都会进入候选池交由 Rerank 精排，但在极小 `top_k` 边界处仍存在并列截断顺序依赖。
3. **组内局部名次不包含跨文档绝对分差**：RRF 本质是纯名次融合，若文件名路由误命中了一份低相关文档，该文档组内第 1 名仍会拿到 `1.35 / (rrf_k + 1)`。因此高置信过滤仍依赖下游 Rerank 与精排拒答阈值。
4. **未重跑真实 87 份语料离线指标**：本次仅完成了单元测试与 mock 端到端回归，尚未在真实 ParadeDB 语料库上重新执行 `backend/scripts/eval_ablation.py` 以量化真实 Recall@5 / MRR 变化。

---

## 8. 面试时如何讲述

可以按 **“问题发现 -> 根因量化 -> 设计取舍 -> 验证与边界”** 四个层次在 1~2 分钟内讲清楚：

1. **背景与问题发现（15s）**：
   “在 MES-RAG 里，为了解决 87 份相似工业方案全库盲搜掉召回的问题，我们加了 IDF 文件名路由——命中多份文档时逐文档做 BM25 和向量召回，再补一轮全局兜底，最后做 RRF 融合。后来复查代码发现一个隐蔽的排序偏置：代码把各组召回结果直接 `extend` 拼成一个列表再做全局 `enumerate` 当 RRF 的 rank。”
2. **根因与量化影响（25s）**：
   “这会导致严重的顺序偏差。比如 `rrf_k=60`、每份文档取 12 条时，第一份文档第 1 名是 `1.35/61=0.0221`，但第二份文档的组内第 1 名会被算成全局 rank=13（`1.35/73=0.0185`），比第一份文档的第 12 名（`0.01875`）还低；全局兜底第 1 名更会被推到 rank=25 以后。而且重复切片被 `seen` 跳过时名次槽位没回收，继续往后挤占排名。之前给路由文档加的 1.35 boost 只是放大分子，解决不了分母的顺序偏置。”
3. **修复方案与关键取舍（35s）**：
   “修复上我把融合逻辑抽成纯函数，给每条召回结果绑定来源组（定向文档组 / 全局兜底组 / 普通单组）和组内 1-based `local_rank`。RRF 统一用 `local_rank` 计算，并在单通道跨组去重时取 `min(local_rank)` 且只计一次贡献。这里有个关键设计考量：为什么跨组去重时不把兜底组里剩余元素往前重排？因为重排会重新引入‘先处理哪一组’的顺序依赖，破坏交换律，也会篡改切片在全局召回中的真实相对位置。取各组独立 `local_rank` + `min` 归并，既消除了重复计分，又严格保证了拼接顺序无关性。”
4. **验证与工程边界意识（20s）**：
   “我补了 7 个单测和 mock 端到端回归测试，覆盖路由文档换序等分、全局兜底按 rank=1 计分、跨组重复不双计且不污染排名、非路由单组行为不变，后端全量 52 个用例全过。同时也清楚它的边界：RRF 只看组内名次、不衡量跨文档绝对相关性，最终还是靠下游 Rerank 和阈值拒答兜底；如果后续发现兜底窗口被路由文档占满，再考虑在兜底 SQL 里排除已路由文档并用离线评测集验证。”
