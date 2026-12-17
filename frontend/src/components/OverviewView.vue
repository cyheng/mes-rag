<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { RefreshCw, FileCheck2, Layers, Clock, Coins, Activity, ThumbsUp, ThumbsDown, Download } from 'lucide-vue-next'
import type {
  ArqQueueStatus, ArqWorkersStatus, DocumentItem, FeishuWorkerStatus, FeedbackListResponse, FeedbackSourceFilter,
} from '../api'

const props = defineProps<{
  documents: DocumentItem[]
  obsData: any
  tasks: any[]
  feedbackData: FeedbackListResponse | null
  feedbackSource?: FeedbackSourceFilter
  feishuStatus?: FeishuWorkerStatus | null
}>()

const emit = defineEmits<{
  (e: 'refresh'): void
  (e: 'retry-task', jobId: string): void
  (e: 'retry-all-failed'): void
  (e: 'feedback-source-change', source: FeedbackSourceFilter): void
}>()

const activeFeedbackSource = computed<FeedbackSourceFilter>(() => props.feedbackSource || 'all')
const feishuStatusInfo = computed(() => {
  const status = props.feishuStatus?.status || 'disabled'
  const map: Record<string, { label: string; cls: string }> = {
    disabled: { label: '未启用', cls: 'tag-gray' },
    connected: { label: '已连接', cls: 'tag-green' },
    reconnecting: { label: '重连中', cls: 'tag-amber' },
    error: { label: '异常', cls: 'tag-red' },
  }
  return map[status] || { label: '异常', cls: 'tag-red' }
})
const workersStatus = computed<ArqWorkersStatus | null>(() => props.obsData?.workers ?? null)
const arqOverallInfo = computed(() => {
  const w = workersStatus.value
  if (!w) return { label: '未知', cls: 'tag-gray' }
  if (w.overall === 'disabled') return { label: '已禁用', cls: 'tag-gray' }
  if (w.overall === 'degraded' || w.redis_ok === false) {
    if (w.dispatch_mode === 'auto') return { label: '自动降级（Worker 离线/异常）', cls: 'tag-red' }
    return { label: '异常', cls: 'tag-red' }
  }
  if (w.dispatch_mode === 'auto') return { label: '自动降级模式（auto）', cls: 'tag-amber' }
  if (w.overall === 'healthy') return { label: '健康', cls: 'tag-green' }
  return { label: '异常', cls: 'tag-red' }
})
const arqDegradedDetail = computed(() => {
  const w = workersStatus.value
  if (!w || w.overall !== 'degraded') return ''
  if (w.redis_ok === false) return 'Redis 连接异常，无法获取 Worker 心跳与队列积压状态。'
  const offline = [w.parse_queue, w.ai_queue]
    .filter((q): q is ArqQueueStatus => !!q && !q.alive)
    .map((q) => `${q.queue_name}：${q.detail || 'Worker 离线'}`)
  return offline.length ? `队列异常：${offline.join('；')}` : 'Worker 状态异常'
})
function arqQueueLabel(q?: ArqQueueStatus | null): string {
  if (!q) return '未知'
  const map: Record<string, string> = {
    alive: '在线',
    offline: '离线',
    redis_error: 'Redis 异常',
    disabled: '已禁用',
  }
  return map[q.status] || q.status
}
const exportFeedbackHref = computed(() => {
  const src = activeFeedbackSource.value
  return src === 'all' ? '/api/feedback/export-eval' : `/api/feedback/export-eval?source=${src}`
})

const sortBy = ref<'recent' | 'slowest'>('recent')
const retryingId = ref<string | null>(null)
const retryingAll = ref(false)
let pollTimer: number | null = null

const hasActiveTasks = computed(() => props.tasks.some((t) => t.status === 'running' || t.status === 'queued'))
const failedTasks = computed(() => props.tasks.filter((t) => t.status === 'failed'))
const visibleTasks = computed(() => {
  const rank = (s: string) => (s === 'running' ? 0 : s === 'failed' ? 1 : s === 'queued' ? 2 : 3)
  return [...props.tasks].sort((a, b) => rank(a.status) - rank(b.status)).slice(0, 20)
})

function onRetryOne(jobId: string) {
  retryingId.value = jobId
  emit('retry-task', jobId)
  window.setTimeout(() => {
    if (retryingId.value === jobId) retryingId.value = null
  }, 1200)
}

function onRetryAll() {
  retryingAll.value = true
  emit('retry-all-failed')
  window.setTimeout(() => {
    retryingAll.value = false
  }, 1500)
}

onMounted(() => {
  pollTimer = window.setInterval(() => {
    if (hasActiveTasks.value) emit('refresh')
  }, 3500)
})
onUnmounted(() => {
  if (pollTimer) clearInterval(pollTimer)
})

const STAGES = [
  { key: 'parse_ms', label: '结构解析', color: '#2563eb' },
  { key: 'render_ms', label: '图示渲染', color: '#8b5cf6' },
  { key: 'vlm_ms', label: '流程图识别', color: '#ec4899' },
  { key: 'embed_ms', label: '向量化', color: '#10b981' },
  { key: 'db_ms', label: '索引入库', color: '#f59e0b' },
  { key: 'summary_ms', label: '摘要生成', color: '#06b6d4' },
]

const stageBreakdown = computed(() => {
  const totals = props.obsData?.ingest_summary?.stage_totals_ms || {}
  const sum = Object.values(totals).reduce((a: number, b: any) => a + Number(b || 0), 0) || 1
  return STAGES.map((st) => {
    const ms = Number(totals[st.key] || 0)
    return {
      ...st,
      ms,
      avgMs: Number(props.obsData?.ingest_summary?.stage_avgs_ms?.[st.key] || 0),
      pct: Math.round((ms / sum) * 1000) / 10,
    }
  })
})

const sortedHistory = computed(() => {
  const list = [...(props.obsData?.ingest_history || [])]
  if (sortBy.value === 'slowest') {
    list.sort((a, b) => Number(b.metrics?.total_ms || 0) - Number(a.metrics?.total_ms || 0))
  }
  return list
})

const categoryStats = computed(() => {
  const counts: Record<string, number> = {}
  for (const d of props.documents) {
    const k = d.category || '未分类'
    counts[k] = (counts[k] || 0) + 1
  }
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1])
  const max = entries[0]?.[1] || 1
  return entries.map(([name, count]) => ({ name, count, pct: Math.round((count / max) * 100) }))
})

function fmtSec(ms: number | undefined): string {
  if (!ms) return '-'
  if (ms < 1000) return `${ms} ms`
  return `${(ms / 1000).toFixed(2)} s`
}

function sceneLabel(scene: string): string {
  const map: Record<string, string> = {
    ingest_embed: '文档入库向量化',
    embedding: '检索提问向量化',
    rerank: '精排打分',
    qa_answer: '问答生成',
    qa_stream: '流式问答生成',
    qa_rewrite: '多轮追问改写',
    qa_decompose: '复杂问题子查询拆解',
    vlm_manual_page: '单页图示解析',
    vlm_manual_embed: '单页图示向量化',
    studio_quiz: '自测题生成',
    doc_flow_topics: '文档流程主题推荐',
    studio_mermaid_check: '流程图可画性判定',
    studio_mermaid_gen: '交互式流程图生成',
    studio_mermaid_fallback: '流程图降级清单',
    doc_summary: '文档智能摘要',
    note_glossary: '术语表提炼',
    note_glossary_stream: '术语表流式提炼',
    note_interface_table: '接口表提炼',
    note_interface_table_stream: '接口表流式提炼',
    note_chapter_note: '章节笔记提炼',
    note_chapter_note_stream: '章节笔记流式提炼',
    chat: '摘要 / 视觉 / 辅助推理',
    feishu_vlm_query: '飞书识图提取',
  }
  return map[scene] || scene
}

function stageWidth(metrics: Record<string, any>, key: string): string {
  const tot = Math.max(1, STAGES.reduce((acc, s) => acc + Number(metrics?.[s.key] || 0), 0))
  const val = Number(metrics?.[key] || 0)
  return `${(val / tot) * 100}%`
}

function taskStageName(stage: string): string {
  const map: Record<string, string> = {
    queued: '排队中',
    parsing: '结构化解析',
    rendering: '页面渲染',
    vlm_triage: 'VLM 图示筛选',
    vlm_extract: 'VLM 精读',
    chunking: '切片后处理',
    embedding: '向量化',
    indexing: '写入索引',
    vlm_backfill: 'VLM 补全',
    summarizing: '生成智能摘要',
    ready: '处理完成',
    failed: '处理失败',
  }
  return map[stage] || stage
}
function reasonLabel(tag: string): string {
  const map: Record<string, string> = {
    not_retrieved: '未搜到原文',
    hallucination: '存在幻觉',
    wrong_citation: '引用错位',
    false_reject: '误拒答',
    incomplete: '回答不全',
    other: '其他问题',
    unspecified: '未标注原因',
  }
  return map[tag] || tag
}
</script>

<template>
  <div class="overview-page">
    <div class="ov-header">
      <h2>监控概览</h2>
      <div class="ov-actions">
        <span v-if="hasActiveTasks" class="tag tag-blue">任务处理中（自动刷新）</span>
        <button class="btn btn-sm" @click="emit('refresh')"><RefreshCw :size="13" /> 刷新数据</button>
      </div>
    </div>

    <!-- Top KPI Cards -->
    <div class="stat-cards">
      <div class="card kpi-card">
        <div class="kpi-ico" style="background: #eff6ff; color: #2563eb"><FileCheck2 :size="20" /></div>
        <div>
          <div class="kpi-val">{{ obsData?.storage?.docs_ready ?? documents.filter((d) => d.status === 'ready').length }}</div>
          <div class="kpi-lbl">已就绪文档（共 {{ documents.length }} 份）</div>
        </div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-ico" style="background: #f0fdf4; color: #16a34a"><Layers :size="20" /></div>
        <div>
          <div class="kpi-val">{{ obsData?.storage?.total_chunks ?? '-' }}</div>
          <div class="kpi-lbl">知识切片（占用 {{ obsData?.storage?.db_size ?? '-' }}）</div>
        </div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-ico" style="background: #fffbeb; color: #d97706"><Clock :size="20" /></div>
        <div>
          <div class="kpi-val">{{ fmtSec(obsData?.ingest_summary?.avg_total_ms) }}</div>
          <div class="kpi-lbl">单文档平均处理耗时（P95: {{ fmtSec(obsData?.ingest_summary?.p95_total_ms) }}）</div>
        </div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-ico" style="background: #faf5ff; color: #7c3aed"><Coins :size="20" /></div>
        <div>
          <div class="kpi-val">¥{{ obsData?.totals?.estimated_cost_cny ?? '0.00' }}</div>
          <div class="kpi-lbl">累计估算费用（{{ obsData?.totals?.calls ?? 0 }} 次调用）</div>
        </div>
      </div>
    </div>

    <!-- Feishu Bot Connection Status -->
    <div class="card ov-panel feishu-status-panel">
      <div class="panel-top">
        <h3>飞书机器人连接状态</h3>
        <span class="tag" :class="feishuStatusInfo.cls">{{ feishuStatusInfo.label }}</span>
      </div>
      <div class="muted" style="font-size: 12px">
        <template v-if="(feishuStatus?.status || 'disabled') === 'disabled'">当前未开启（FEISHU_ENABLED=false）。</template>
        <template v-else-if="feishuStatus?.status === 'connected'">在线，正在正常收发飞书私聊消息。</template>
        <template v-else-if="feishuStatus?.status === 'reconnecting'">正在重连飞书服务，稍等一下。</template>
        <template v-else>连接异常（{{ feishuStatus?.detail || 'feishu_worker 未启动或心跳超时' }}）。</template>
      </div>
    </div>

    <!-- ARQ Async Queue Worker Status -->
    <div class="card ov-panel arq-status-panel">
      <div class="panel-top">
        <div>
          <h3>异步任务队列状态（ARQ）</h3>
          <div class="panel-sub">调度模式：{{ workersStatus?.dispatch_mode || '-' }}</div>
        </div>
        <span class="tag" :class="arqOverallInfo.cls">{{ arqOverallInfo.label }}</span>
      </div>
      <div class="muted" style="font-size: 12px">
        <div>
          parse_queue：{{ arqQueueLabel(workersStatus?.parse_queue) }}
          （待处理 {{ workersStatus?.parse_queue?.queued_jobs ?? 0 }}）
        </div>
        <div>
          ai_queue：{{ arqQueueLabel(workersStatus?.ai_queue) }}
          （待处理 {{ workersStatus?.ai_queue?.queued_jobs ?? 0 }}）
        </div>
        <div v-if="arqDegradedDetail" style="color: #b91c1c; margin-top: 4px">
          {{ arqDegradedDetail }}
        </div>
        <div v-if="workersStatus?.dispatch_mode === 'auto'" style="color: #b45309; margin-top: 4px">
          当前为本地开发 auto 模式：Worker 离线时会降级到 Web 进程内解析，生产环境请设置 ARQ_DISPATCH_MODE=always。
        </div>
      </div>
    </div>

    <!-- Active / Recent Upload & Parse Tasks -->
    <div v-if="tasks.length" class="card ov-panel">
      <div class="panel-top">
        <h3>实时上传与后台处理任务进度</h3>
        <button
          v-if="failedTasks.length"
          class="btn btn-xs btn-soft"
          :disabled="retryingAll"
          @click="onRetryAll"
        >
          <RefreshCw :size="12" /> {{ retryingAll ? '正在入队...' : `一键重试全部失败 (${failedTasks.length})` }}
        </button>
      </div>
      <table class="ov-table">
        <thead>
          <tr><th>文档名称</th><th>当前阶段</th><th>进度</th><th>状态</th><th>总耗时 / 说明</th><th style="width: 84px">操作</th></tr>
        </thead>
        <tbody>
          <tr v-for="t in visibleTasks" :key="t.id">
            <td style="font-weight: 500">
              {{ t.detail?.file_name || t.job_type }}
              <span v-if="t.detail?.retry_count" class="muted" style="font-size: 11px; margin-left: 4px">(重试×{{ t.detail.retry_count }})</span>
            </td>
            <td>
              {{ taskStageName(t.stage) }}
              <span v-if="t.status === 'running' && t.detail?.progress_text" class="muted stage-sub">{{ t.detail.progress_text }}</span>
            </td>
            <td style="width: 160px">
              <div class="mini-track" :title="`${t.progress_pct}%`"><div class="mini-fill" :style="{ width: `${t.progress_pct}%` }"></div></div>
            </td>
            <td>
              <span class="tag" :class="t.status === 'succeeded' ? 'tag-green' : t.status === 'failed' ? 'tag-red' : 'tag-blue'">
                {{ t.status === 'succeeded' ? '已完成' : t.status === 'failed' ? '失败' : '处理中' }}
              </span>
            </td>
            <td class="muted" :title="t.error_message || ''">
              <template v-if="t.detail?.elapsed_sec">{{ t.detail.elapsed_sec }} s（{{ t.detail.chunks }} 切片）</template>
              <template v-else-if="t.error_message">{{ t.error_message.slice(0, 48) }}</template>
              <template v-else>-</template>
            </td>
            <td>
              <button
                v-if="t.status === 'failed'"
                class="btn btn-xs btn-soft"
                :disabled="retryingId === t.id || retryingAll"
                @click="onRetryOne(t.id)"
              >
                <RefreshCw :size="11" /> {{ retryingId === t.id ? '入队中' : '重试' }}
              </button>
              <span v-else class="muted">-</span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Overall Ingestion Stage Timing Breakdown -->
    <div class="card ov-panel">
      <div class="panel-top">
        <h3>入库各阶段耗时占比（{{ obsData?.ingest_summary?.measured_docs ?? 0 }} 份文档）</h3>
      </div>
      <div class="stacked-bar-lg">
        <div
          v-for="st in stageBreakdown.filter((x) => x.pct > 0)"
          :key="st.key"
          class="stack-seg"
          :style="{ width: `${Math.max(st.pct, 1.5)}%`, background: st.color }"
          :title="`${st.label}：总计 ${fmtSec(st.ms)}（占比 ${st.pct}%，均值 ${fmtSec(st.avgMs)}）`"
        ></div>
      </div>
      <div class="legend-grid">
        <div v-for="st in stageBreakdown" :key="st.key" class="legend-item">
          <span class="dot" :style="{ background: st.color }"></span>
          <span class="lg-name">{{ st.label }}</span>
          <span class="lg-val">{{ st.pct }}%（均 {{ fmtSec(st.avgMs) }}）</span>
        </div>
      </div>
    </div>

    <!-- Per-Document Stage Timing Table -->
    <div class="card ov-panel">
      <div class="panel-top">
        <h3>逐文档上传与解析耗时明细</h3>
        <div class="sort-btns">
          <button class="btn btn-xs" :class="{ 'btn-soft': sortBy === 'recent' }" @click="sortBy = 'recent'">按最新处理</button>
          <button class="btn btn-xs" :class="{ 'btn-soft': sortBy === 'slowest' }" @click="sortBy = 'slowest'">按耗时最慢</button>
        </div>
      </div>
      <div class="table-scroll">
        <table class="ov-table">
          <thead>
            <tr>
              <th>文档名称</th>
              <th style="width: 75px">大小</th>
              <th style="width: 65px">切片</th>
              <th style="width: 85px">总耗时</th>
              <th style="width: 240px">分阶段耗时分布（悬停看明细）</th>
              <th style="width: 190px">关键阶段</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="doc in sortedHistory.slice(0, 25)" :key="doc.id">
              <td class="doc-td" :title="doc.file_name">{{ doc.file_name }}</td>
              <td class="muted">{{ doc.size_mb }} MB</td>
              <td class="muted">{{ doc.chunk_count }}</td>
              <td style="font-weight: 600; color: var(--text-main)">{{ fmtSec(doc.metrics?.total_ms) }}</td>
              <td>
                <div class="stacked-bar-sm">
                  <div
                    v-for="st in STAGES"
                    :key="st.key"
                    :style="{ width: stageWidth(doc.metrics, st.key), background: st.color }"
                    :title="`${st.label}: ${fmtSec(doc.metrics?.[st.key])}`"
                  ></div>
                </div>
              </td>
              <td class="muted" style="font-size: 11.5px">
                解析 {{ fmtSec(doc.metrics?.parse_ms) }}
                <template v-if="doc.metrics?.vlm_ms"> / 看图 {{ fmtSec(doc.metrics.vlm_ms) }}</template>
                <template v-else-if="doc.metrics?.render_ms"> / 渲染 {{ fmtSec(doc.metrics.render_ms) }}</template>
                / 入库 {{ fmtSec(doc.metrics?.db_ms) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Bottom Grid: Model Call Latency + Category Distribution -->
    <div class="ov-grid">
      <div class="card ov-panel">
        <h3><Activity :size="15" style="vertical-align: -2px; margin-right: 4px" />AI 服务调用耗时与费用明细</h3>
        <table v-if="obsData?.by_scene?.length" class="ov-table">
          <thead>
            <tr><th>业务环节</th><th>次数</th><th>平均耗时</th><th>P95 耗时</th><th>估算费用</th></tr>
          </thead>
          <tbody>
            <tr v-for="r in obsData.by_scene" :key="r.scene + r.model">
              <td>{{ sceneLabel(r.scene) }}</td>
              <td>{{ r.calls }}</td>
              <td>{{ fmtSec(r.avg_ms) }}</td>
              <td>{{ fmtSec(r.p95_ms) }}</td>
              <td>¥{{ r.cost_cny }}</td>
            </tr>
          </tbody>
        </table>
        <div v-else class="empty-msg">暂无调用记录</div>
      </div>

      <div class="card ov-panel">
        <h3>各业务方向资料分布</h3>
        <div class="bar-list">
          <div v-for="c in categoryStats" :key="c.name" class="bar-row">
            <div class="bar-name" :title="c.name">{{ c.name }}</div>
            <div class="bar-track"><div class="bar-fill" :style="{ width: `${c.pct}%` }"></div></div>
            <div class="bar-num">{{ c.count }} 份</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Online Badcase Feedback Panel -->
    <div class="card ov-panel">
      <div class="panel-top">
        <h3>问答反馈记录</h3>
        <div class="ov-actions">
          <span class="tag tag-green"><ThumbsUp :size="11" style="margin-right: 3px" /> {{ feedbackData?.summary?.positive ?? 0 }}</span>
          <span class="tag tag-red"><ThumbsDown :size="11" style="margin-right: 3px" /> {{ feedbackData?.summary?.negative ?? 0 }}</span>
          <div class="sort-btns">
            <button
              class="btn btn-xs"
              :class="{ 'btn-soft': activeFeedbackSource === 'all' }"
              @click="emit('feedback-source-change', 'all')"
            >全部</button>
            <button
              class="btn btn-xs"
              :class="{ 'btn-soft': activeFeedbackSource === 'web' }"
              @click="emit('feedback-source-change', 'web')"
            >Web</button>
            <button
              class="btn btn-xs"
              :class="{ 'btn-soft': activeFeedbackSource === 'feishu' }"
              @click="emit('feedback-source-change', 'feishu')"
            >飞书</button>
          </div>
          <a
            :href="exportFeedbackHref"
            download="mesrag_badcases_eval.json"
            class="btn btn-soft btn-xs"
            style="text-decoration: none"
          >
            <Download :size="12" /> 导出评测集 JSON
          </a>
        </div>
      </div>

      <div v-if="feedbackData?.summary?.by_reason?.length" class="reason-pills">
        <span v-for="r in feedbackData.summary.by_reason" :key="r.reason_tag" class="tag tag-amber">
          {{ reasonLabel(r.reason_tag) }}：{{ r.count }}
        </span>
      </div>

      <table v-if="feedbackData?.items?.length" class="ov-table">
        <thead>
          <tr>
            <th style="width: 68px">评价</th>
            <th style="width: 78px">来源</th>
            <th style="width: 110px">问题归类</th>
            <th>用户问题</th>
            <th>补充说明 / 诊断</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="fb in feedbackData.items.slice(0, 15)" :key="fb.id">
            <td>
              <span class="tag" :class="fb.rating > 0 ? 'tag-green' : 'tag-red'">
                {{ fb.rating > 0 ? '有帮助' : '待改进' }}
              </span>
            </td>
            <td>
              <span class="tag" :class="fb.source === 'feishu' ? 'tag-blue' : 'tag-gray'">
                {{ fb.source === 'feishu' ? '飞书' : 'Web' }}
              </span>
            </td>
            <td>{{ fb.rating < 0 ? reasonLabel(fb.reason_tag || 'unspecified') : '-' }}</td>
            <td class="doc-td" :title="fb.question">{{ fb.question || '(无问题快照)' }}</td>
            <td class="muted" style="font-size: 12px">
              {{ fb.comment || (fb.diagnostics?.top1_score != null ? `top1=${Number(fb.diagnostics.top1_score).toFixed(3)}` : '-') }}
            </td>
          </tr>
        </tbody>
      </table>
      <div v-else class="empty-msg">暂无反馈记录</div>
    </div>
  </div>
</template>

<style scoped>
.overview-page { height: 100%; overflow-y: auto; padding: 22px 26px; display: flex; flex-direction: column; gap: 18px; max-width: 1200px; margin: 0 auto; width: 100%; }
.ov-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
.ov-header h2 { font-size: 19px; color: var(--text-main); }
.ov-header p { font-size: 13px; color: var(--text-muted); margin-top: 3px; }
.ov-actions { display: flex; align-items: center; gap: 8px; }
.stat-cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
.kpi-card { padding: 16px 18px; display: flex; align-items: center; gap: 13px; }
.kpi-ico { width: 42px; height: 42px; border-radius: 11px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.kpi-val { font-size: 20px; font-weight: 700; color: var(--text-main); }
.kpi-lbl { font-size: 11.5px; color: var(--text-muted); margin-top: 2px; }

.ov-panel { padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; }
.ov-panel h3 { font-size: 14.5px; color: var(--text-main); }
.panel-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.panel-sub { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
.sort-btns { display: flex; gap: 6px; }

.stacked-bar-lg { height: 14px; border-radius: 999px; overflow: hidden; display: flex; background: #f1f5f9; }
.stacked-bar-sm { height: 9px; border-radius: 999px; overflow: hidden; display: flex; background: #f1f5f9; }
.stack-seg { height: 100%; transition: width 0.25s; }
.legend-grid { display: flex; flex-wrap: wrap; gap: 14px; }
.legend-item { display: flex; align-items: center; gap: 6px; font-size: 12px; }
.dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
.lg-name { font-weight: 500; color: var(--text-body); }
.lg-val { color: var(--text-muted); }

.table-scroll { max-height: 360px; overflow-y: auto; }
.ov-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.ov-table th, .ov-table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #f1f5f9; }
.ov-table th { color: var(--text-muted); font-weight: 600; background: var(--bg-subtle); position: sticky; top: 0; }
.doc-td { max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.muted { color: var(--text-muted); }
.mini-track { height: 6px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.mini-fill { height: 100%; background: var(--primary); transition: width 0.8s ease-out; }
.stage-sub { margin-left: 6px; font-size: 12px; }

.ov-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }
.bar-list { display: flex; flex-direction: column; gap: 9px; }
.bar-row { display: grid; grid-template-columns: 155px 1fr 48px; align-items: center; gap: 10px; font-size: 12.5px; }
.bar-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-body); }
.bar-track { height: 8px; background: #f1f5f9; border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; background: var(--primary); border-radius: 999px; }
.bar-num { text-align: right; color: var(--text-muted); font-weight: 500; }
.reason-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.empty-msg { color: var(--text-dim); text-align: center; padding: 24px; }
</style>
