<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import {
  Send, Plus, BookmarkPlus, Image as ImageIcon, ShieldAlert,
  FolderOpen, X, MessageSquare, ChevronRight, Search,
  Download, Maximize2, PanelLeftOpen, PanelLeftClose, FileText,
  ThumbsUp, ThumbsDown,
} from 'lucide-vue-next'
import { api, type ChatMessage, type CitationItem, type ConversationItem, type DocumentItem } from '../api'
import {
  extractInlineCitationTarget,
  getReferencedCitations,
  renderAnswerWithCitations,
  renderMarkdownSafe,
} from '../utils/citations'

const props = defineProps<{
  messages: ChatMessage[]
  conversations: ConversationItem[]
  activeConvId: string | null
  sending: boolean
  statusHint: string
  allDocuments: DocumentItem[]
  selectedDocIds: string[]
}>()

const emit = defineEmits<{
  (e: 'send', question: string): void
  (e: 'clip-note', msg: ChatMessage): void
  (e: 'new-conversation'): void
  (e: 'switch-conversation', id: string): void
  (e: 'update:selectedDocIds', ids: string[]): void
  (e: 'submit-feedback', payload: { msg: ChatMessage; question: string; rating: number; reason_tag: string; comment: string }): void
  (e: 'go-library'): void
  (e: 'open-lightbox', url: string): void
  (e: 'open-citation', payload: { docId: string; docName: string; page?: number; chunkId: number; query?: string; answer?: string }): void
}>()

const input = ref('')
const chatScroll = ref<HTMLElement | null>(null)
const showScopePicker = ref(false)
const pickerQuery = ref('')
const railCollapsed = ref(false)

// Online Badcase Feedback inline popover state
const badcaseIdx = ref<number | null>(null)
const badcaseReason = ref('not_retrieved')
const badcaseComment = ref('')
const FEEDBACK_REASONS = [
  { code: 'not_retrieved', label: '未搜到原文' },
  { code: 'hallucination', label: '存在幻觉' },
  { code: 'wrong_citation', label: '引用错位' },
  { code: 'false_reject', label: '误拒答' },
  { code: 'incomplete', label: '回答不全' },
]

function onThumbsUp(m: ChatMessage, idx: number) {
  badcaseIdx.value = null
  emit('submit-feedback', {
    msg: m,
    question: getQuestionForMsg(idx),
    rating: 1,
    reason_tag: '',
    comment: '',
  })
}

function openBadcaseForm(m: ChatMessage, idx: number) {
  if (badcaseIdx.value === idx) {
    badcaseIdx.value = null
    return
  }
  badcaseIdx.value = idx
  badcaseReason.value = m.feedback?.reason_tag || 'not_retrieved'
  badcaseComment.value = m.feedback?.comment || ''
}

function submitBadcase(m: ChatMessage, idx: number) {
  emit('submit-feedback', {
    msg: m,
    question: getQuestionForMsg(idx),
    rating: -1,
    reason_tag: badcaseReason.value,
    comment: badcaseComment.value.trim(),
  })
  badcaseIdx.value = null
  badcaseComment.value = ''
}

interface SplitPreviewState {
  docId: string
  docName: string
  chunkId: number | null
  page: number
  hits: number
  hasDiagram: boolean
  query: string
  answer: string
  nonce: number
}

const splitPreview = ref<SplitPreviewState | null>(null)
const previewLocating = ref(false)
const previewIframeLoading = ref(false)
const previewMdHtml = ref('')
let locateSeq = 0

const showConvRail = computed(() => !railCollapsed.value && !splitPreview.value)

const splitPreviewIsMd = computed(() => (splitPreview.value?.docName || '').toLowerCase().endsWith('.md'))
const splitPreviewPdfUrl = computed(() => {
  const sp = splitPreview.value
  if (!sp || splitPreviewIsMd.value) return ''
  const params = new URLSearchParams()
  if (sp.chunkId) {
    params.set('chunk_id', String(sp.chunkId))
    if (sp.query) params.set('q', sp.query.slice(0, 240))
    if (sp.answer) params.set('a', sp.answer.slice(0, 420))
  }
  if (sp.nonce > 0) params.set('j', String(sp.nonce))
  const qs = params.toString() ? `?${params.toString()}` : ''
  return `/api/documents/${sp.docId}/preview-pdf${qs}#page=${sp.page || 1}`
})
const splitPreviewFrameKey = computed(() =>
  splitPreview.value ? `${splitPreview.value.docId}-${splitPreview.value.nonce}` : '',
)

const selectedDocs = computed(() => props.allDocuments.filter((d) => props.selectedDocIds.includes(d.id)))
const readyDocs = computed(() => props.allDocuments.filter((d) => d.status === 'ready'))
const filteredPickerDocs = computed(() => {
  const q = pickerQuery.value.trim().toLowerCase()
  if (!q) return readyDocs.value
  return readyDocs.value.filter(
    (d) => d.file_name.toLowerCase().includes(q) || (d.folder_path || '').toLowerCase().includes(q),
  )
})

const quickPrompts = [
  '梳理当前资料中的核心系统架构、主要模块与业务流程',
  '汇总当前资料中涉及的关键硬件型号、规格参数或配置清单',
  '对比所选多份技术方案在系统集成方式与数据交互上的异同',
  '总结文档中的关键防错校验规则、异常处理机制或验收标准',
]

watch(
  () => props.activeConvId,
  () => {
    splitPreview.value = null
  },
)

watch(
  () => props.messages.length,
  async () => {
    await nextTick()
    if (chatScroll.value) chatScroll.value.scrollTop = chatScroll.value.scrollHeight
  },
)

function renderAnswer(m: ChatMessage): string {
  return renderAnswerWithCitations(m.content || (m.streaming ? '正在整理回答...' : ''), m.citations || [], false)
}

function getDisplayCitations(m: ChatMessage): CitationItem[] {
  if (isApproximateRef(m)) return (m.citations || []).slice(0, 3)
  return getReferencedCitations(m.content || '', m.citations || [])
}

function isApproximateRef(m: ChatMessage): boolean {
  return m.diagnostics?.citation_mode === 'approximate_reference' || Boolean(m.rejected && m.citations?.length)
}

function getSoftAlerts(m: ChatMessage): Array<{ code: string; dimension: string; level: string; message: string }> {
  const arr = m.diagnostics?.soft_alerts
  return Array.isArray(arr) ? arr : []
}

function getGrounding(m: ChatMessage): any | null {
  return m.diagnostics?.grounding || null
}

function openEvidenceSource(item: any, m: ChatMessage, msgIdx: number) {
  const cites = m.citations || []
  const matched =
    cites.find((c) => item.chunk_id != null && c.chunk_id === item.chunk_id) ||
    cites.find((c) => item.ref_no != null && c.ref_no === item.ref_no)
  if (matched) {
    openCitationSource(matched, msgIdx)
  }
}

function getQuestionForMsg(msgIdx: number): string {
  for (let i = msgIdx - 1; i >= 0; i--) {
    if (props.messages[i]?.role === 'user') return props.messages[i].content || ''
  }
  return ''
}

function submit(qOverride?: string) {
  const q = (qOverride ?? input.value).trim()
  if (!q || props.sending) return
  if (!qOverride) input.value = ''
  emit('send', q)
}

function toggleDocId(id: string) {
  const set = new Set(props.selectedDocIds)
  if (set.has(id)) set.delete(id)
  else set.add(id)
  emit('update:selectedDocIds', Array.from(set))
}

function parsePageNum(locator: string): number | undefined {
  const m = (locator || '').match(/(\d+)/)
  return m ? Number(m[1]) : undefined
}

async function openCitationSource(c: CitationItem, msgIdx: number) {
  const q = getQuestionForMsg(msgIdx)
  const ans = props.messages[msgIdx]?.content || ''
  const fallbackPage = parsePageNum(c.locator_label) || 1
  const nextNonce = (splitPreview.value?.nonce || 0) + 1
  const mySeq = ++locateSeq

  if (c.doc_name.toLowerCase().endsWith('.md')) {
    splitPreview.value = {
      docId: c.doc_id,
      docName: c.doc_name,
      chunkId: c.chunk_id,
      page: 1,
      hits: 0,
      hasDiagram: false,
      query: q,
      answer: ans,
      nonce: nextNonce,
    }
    previewLocating.value = true
    try {
      const res = await fetch(`/api/documents/${c.doc_id}/file`)
      previewMdHtml.value = renderMarkdownSafe(await res.text())
    } catch {
      previewMdHtml.value = '<p>文档加载失败</p>'
    } finally {
      if (mySeq === locateSeq) previewLocating.value = false
    }
    return
  }

  previewLocating.value = true
  previewIframeLoading.value = true
  splitPreview.value = {
    docId: c.doc_id,
    docName: c.doc_name,
    chunkId: c.chunk_id,
    page: fallbackPage,
    hits: 0,
    hasDiagram: false,
    query: q,
    answer: ans,
    nonce: nextNonce,
  }

  try {
    const loc = await api.locateHighlight(c.doc_id, c.chunk_id, q, ans)
    if (mySeq !== locateSeq || !splitPreview.value) return
    splitPreview.value = {
      ...splitPreview.value,
      page: loc.matched_page || fallbackPage,
      hits: loc.hit_count || 0,
      hasDiagram: Boolean(loc.has_diagram_box),
      nonce: nextNonce + 1,
    }
  } catch {
    // keep fallbackPage
  } finally {
    if (mySeq === locateSeq) previewLocating.value = false
  }
}

function clearSplitHighlight() {
  if (!splitPreview.value) return
  splitPreview.value = {
    ...splitPreview.value,
    chunkId: null,
    hits: 0,
    hasDiagram: false,
    nonce: splitPreview.value.nonce + 1,
  }
}

function openSplitFullscreen() {
  const sp = splitPreview.value
  if (!sp) return
  emit('open-citation', {
    docId: sp.docId,
    docName: sp.docName,
    page: sp.page,
    chunkId: sp.chunkId || 0,
    query: sp.query,
    answer: sp.answer,
  })
}

function onChatMdClick(ev: MouseEvent, m: ChatMessage, msgIdx: number) {
  const hit = extractInlineCitationTarget(ev, m.citations || [])
  if (hit?.citation) {
    openCitationSource(hit.citation, msgIdx)
  }
}
</script>

<template>
  <div class="chat-shell">
    <!-- Left Conversation List (auto-hides while split doc preview is open) -->
    <aside v-if="showConvRail" class="conv-rail">
      <div class="rail-head">
        <button class="btn btn-primary" style="flex: 1" @click="emit('new-conversation')">
          <Plus :size="14" /> 新建对话
        </button>
        <button class="btn btn-ghost btn-xs" title="收起会话列表" @click="railCollapsed = true">
          <PanelLeftClose :size="15" />
        </button>
      </div>
      <div class="conv-list">
        <div class="rail-label">近期会话</div>
        <div v-if="!conversations.length" class="rail-empty">暂无历史对话</div>
        <button
          v-for="c in conversations"
          :key="c.id"
          class="conv-item"
          :class="{ active: c.id === activeConvId }"
          @click="emit('switch-conversation', c.id)"
        >
          <MessageSquare :size="13" />
          <span class="conv-title">{{ c.title }}</span>
          <span v-if="c.source === 'feishu'" class="conv-source-badge">飞书</span>
        </button>
      </div>
    </aside>

    <!-- Center Chat Area -->
    <section class="chat-center" :class="{ 'split-active': Boolean(splitPreview) }">
      <!-- Clear Selected Scope Bar -->
      <div class="scope-header">
        <div class="scope-top-row">
          <div class="scope-left">
            <button
              v-if="!showConvRail"
              class="btn btn-ghost btn-xs"
              title="展开会话列表"
              @click="splitPreview = null; railCollapsed = false"
            >
              <PanelLeftOpen :size="14" /> 会话
            </button>
            <span class="scope-lbl">对话范围：</span>
            <span v-if="!selectedDocs.length" class="tag tag-blue">全部资料（{{ readyDocs.length }}）</span>
            <span v-else class="tag tag-blue">已选 {{ selectedDocs.length }} 份</span>
          </div>
          <div class="scope-right">
            <button v-if="selectedDocs.length" class="btn btn-ghost btn-xs" @click="emit('update:selectedDocIds', [])">恢复全库</button>
            <button class="btn btn-soft btn-xs" @click="showScopePicker = true">
              <Plus :size="12" /> 管理文档
            </button>
            <button v-if="!splitPreview" class="btn btn-ghost btn-xs" @click="emit('go-library')">
              <FolderOpen :size="12" /> 资料库
            </button>
          </div>
        </div>
        <!-- Show every selected document explicitly as removable chips -->
        <div v-if="selectedDocs.length" class="scope-chips">
          <span v-for="d in selectedDocs" :key="d.id" class="doc-chip">
            <span class="doc-chip-txt" :title="d.file_name">{{ d.file_name }}</span>
            <button class="doc-chip-x" title="移出本次对话范围" @click="toggleDocId(d.id)"><X :size="11" /></button>
          </span>
        </div>
      </div>

      <!-- Messages -->
      <div ref="chatScroll" class="chat-scroll">
        <div v-if="!messages.length" class="welcome">
          <h2>知识库问答</h2>
          <div v-if="readyDocs.length" class="prompt-grid">
            <button v-for="qp in quickPrompts" :key="qp" class="prompt-card" @click="submit(qp)">
              <span>{{ qp }}</span>
              <ChevronRight :size="14" color="#94a3b8" />
            </button>
          </div>
          <div v-else class="empty-kb-card">
            <p class="empty-kb-desc">当前资料库暂无可用文档。请先上传 PDF / PPTX / DOCX 技术资料，解析完成后即可开始强溯源问答。</p>
            <button class="btn btn-primary" @click="emit('go-library')">
              <FolderOpen :size="14" /> 前往资料库上传
            </button>
          </div>
        </div>

        <div class="msg-container" v-else>
          <div v-for="(m, idx) in messages" :key="idx" class="msg-row" :class="m.role">
            <div class="bubble" :class="[m.role, { rejected: m.rejected }]">
              <div v-if="m.rejected" class="reject-tip">
                <ShieldAlert :size="14" />
                <span>当前资料中未检索到直接依据</span>
              </div>

              <div
                v-if="m.role === 'assistant' && (getSoftAlerts(m).length || getGrounding(m)?.summary_warnings?.length)"
                class="soft-alert-box"
                :class="{ warn: getSoftAlerts(m).some((a) => a.level === 'warn') || Boolean(getGrounding(m)?.has_risk) }"
              >
                <div class="soft-alert-head">
                  <ShieldAlert :size="13" />
                  <span>资料核对提示</span>
                </div>
                <ul class="soft-alert-list">
                  <li v-for="(a, ai) in getSoftAlerts(m)" :key="`sa-${ai}`">{{ a.message }}</li>
                  <li v-for="(w, wi) in getGrounding(m)?.summary_warnings || []" :key="`gw-${wi}`">{{ w }}</li>
                </ul>
              </div>

              <div v-if="m.role === 'user'" class="user-text">{{ m.content }}</div>
              <div
                v-else
                class="md-body"
                v-html="renderAnswer(m)"
                @click="onChatMdClick($event, m, idx)"
              ></div>

              <div v-if="getDisplayCitations(m).length" class="cite-row">
                <span class="cite-lbl" :class="{ approx: isApproximateRef(m) }">
                  {{ isApproximateRef(m) ? '近似参考（非直接依据，仅供对照）：' : '参考来源：' }}
                </span>
                <button
                  v-for="(c, cIdx) in getDisplayCitations(m)"
                  :key="c.chunk_id"
                  class="cite-pill"
                  :class="{ active: splitPreview?.chunkId === c.chunk_id, approx: isApproximateRef(m) }"
                  :title="`${c.doc_name} (${c.locator_label})\n${c.snippet}`"
                  @click="openCitationSource(c, idx)"
                >
                  <span>[{{ cIdx + 1 }}] {{ c.doc_name.slice(0, 18) }} {{ c.locator_label }}</span>
                  <ImageIcon v-if="c.image_url || c.related_images?.length" :size="11" />
                </button>
              </div>

              <details
                v-if="m.role === 'assistant' && !m.streaming && getGrounding(m)?.items?.length"
                class="evidence-details"
                :class="{ risky: getGrounding(m)?.has_risk }"
                :open="Boolean(getGrounding(m)?.has_risk)"
              >
                <summary>
                  <template v-if="getGrounding(m)?.has_risk">
                    原文摘录核验提醒：逐字命中 {{ getGrounding(m).verified_quotes }}/{{ getGrounding(m).items.length }} 条
                    <template v-if="getGrounding(m).entity_mismatches > 0">
                      ，实体/条件不一致 {{ getGrounding(m).entity_mismatches }} 条
                    </template>
                  </template>
                  <template v-else>
                    原文摘录已核验（{{ getGrounding(m).verified_quotes }}/{{ getGrounding(m).items.length }} 条逐字命中）
                  </template>
                </summary>
                <div class="evidence-list">
                  <div
                    v-for="(ev, ei) in getGrounding(m).items"
                    :key="ei"
                    class="evidence-card"
                    :class="{ bad: !ev.quote_verified || !ev.entity_aligned }"
                  >
                    <div class="ev-top">
                      <span class="ev-pair">
                        <strong>问：</strong>{{ ev.question_entity || '—' }}
                        <span class="ev-sep">↔</span>
                        <strong>文：</strong>{{ ev.source_entity || '—' }}
                      </span>
                      <span class="ev-badges">
                        <span class="ev-badge" :class="ev.entity_aligned ? 'ok' : 'warn'">
                          {{ ev.entity_aligned ? '实体一致' : '实体不一致' }}
                        </span>
                        <span class="ev-badge" :class="ev.quote_verified ? 'ok' : 'warn'">
                          {{ ev.quote_verified ? '原话逐字命中' : '未逐字命中' }}
                        </span>
                      </span>
                    </div>
                    <blockquote v-if="ev.quote" class="ev-quote">“{{ ev.quote }}”</blockquote>
                    <div class="ev-foot">
                      <button
                        v-if="ev.doc_name"
                        type="button"
                        class="ev-src-btn"
                        @click="openEvidenceSource(ev, m, idx)"
                      >
                        定位原文：{{ ev.doc_name }} {{ ev.locator_label }}
                      </button>
                      <span v-if="ev.mismatch_reasons?.length" class="ev-reasons">
                        {{ ev.mismatch_reasons.join('；') }}
                      </span>
                    </div>
                  </div>
                </div>
              </details>

              <div v-if="m.role === 'assistant' && !m.streaming" class="msg-actions">
                <button v-if="!m.rejected" class="btn btn-ghost btn-xs" @click="emit('clip-note', m)">
                  <BookmarkPlus :size="12" /> 收藏为笔记
                </button>
                <button
                  class="btn btn-ghost btn-xs fb-btn"
                  :class="{ active: m.feedback?.rating === 1 }"
                  title="回答准确有帮助"
                  @click="onThumbsUp(m, idx)"
                >
                  <ThumbsUp :size="12" />
                </button>
                <button
                  class="btn btn-ghost btn-xs fb-btn neg"
                  :class="{ active: m.feedback?.rating === -1 }"
                  title="标记 Badcase 反馈原因"
                  @click="openBadcaseForm(m, idx)"
                >
                  <ThumbsDown :size="12" />
                </button>
                <details v-if="m.diagnostics" class="trace-details">
                  <summary>查看检索耗时（共 {{ ((m.diagnostics.total_ms || 0) / 1000).toFixed(1) }}s）</summary>
                  <div class="trace-inner">
                    <div v-if="m.rewritten_query"><strong>理解问题：</strong>{{ m.rewritten_query }}</div>
                    <div v-if="m.diagnostics.sub_queries?.length">
                      <strong>子查询拆解（{{ m.diagnostics.decompose_ms || 0 }}ms）：</strong>
                      <ul class="subq-list">
                        <li v-for="(sq, si) in m.diagnostics.sub_queries" :key="si">{{ sq }}</li>
                      </ul>
                    </div>
                    <div>
                      <strong>各阶段耗时：</strong>
                      检索 {{ (m.diagnostics.embed_ms || 0) + (m.diagnostics.db_ms || 0) }}ms /
                      精排 {{ m.diagnostics.rerank_ms || 0 }}ms /
                      回答生成 {{ m.diagnostics.llm_ms || 0 }}ms
                      <template v-if="m.diagnostics.prompt_tokens || m.diagnostics.completion_tokens">
                        （{{ m.diagnostics.prompt_tokens || 0 }} in / {{ m.diagnostics.completion_tokens || 0 }} out tokens）
                      </template>
                    </div>
                  </div>
                </details>
              </div>

              <!-- Inline Badcase Reason Picker -->
              <div v-if="badcaseIdx === idx" class="badcase-box">
                <div class="badcase-title">选择问题原因：</div>
                <div class="badcase-tags">
                  <button
                    v-for="r in FEEDBACK_REASONS"
                    :key="r.code"
                    class="badcase-chip"
                    :class="{ active: badcaseReason === r.code }"
                    @click="badcaseReason = r.code"
                  >
                    {{ r.label }}
                  </button>
                </div>
                <div class="badcase-row">
                  <input
                    v-model="badcaseComment"
                    type="text"
                    class="badcase-input"
                    placeholder="可选：补充期望答案或缺失页码..."
                    @keydown.enter="submitBadcase(m, idx)"
                  />
                  <button class="btn btn-primary btn-xs" @click="submitBadcase(m, idx)">提交反馈</button>
                  <button class="btn btn-ghost btn-xs" @click="badcaseIdx = null">取消</button>
                </div>
              </div>
            </div>
          </div>

          <div v-if="sending && statusHint" class="thinking-bar">{{ statusHint }}</div>
        </div>
      </div>

      <!-- Composer -->
      <div class="composer-wrap">
        <div class="composer">
          <input
            v-model="input"
            type="text"
            class="composer-input"
            placeholder="输入问题，按 Enter 发送..."
            :disabled="sending"
            @keydown.enter="submit()"
          />
          <button class="btn btn-primary" :disabled="sending || !input.trim()" @click="submit()">
            <Send :size="14" /> 发送
          </button>
        </div>
      </div>
    </section>

    <!-- Docked Right Split-Screen Source Preview (Chat stays 100% visible & clickable on the left!) -->
    <aside v-if="splitPreview" class="split-doc-pane">
      <div class="sdp-head">
        <div class="sdp-title-wrap">
          <FileText :size="15" color="#2563eb" style="flex-shrink: 0" />
          <span class="sdp-title" :title="splitPreview.docName">{{ splitPreview.docName }}</span>
          <span v-if="!splitPreviewIsMd" class="sdp-page-pill">
            第 {{ splitPreview.page }} 页{{ splitPreview.hits > 0 ? '（已高亮）' : '' }}
            <button
              v-if="splitPreview.chunkId"
              class="sdp-pill-x"
              title="清除高亮"
              @click="clearSplitHighlight"
            >
              <X :size="11" />
            </button>
          </span>
        </div>
        <div class="sdp-ops">
          <button class="btn btn-ghost btn-xs" title="全屏精读（含摘要与图示导航）" @click="openSplitFullscreen">
            <Maximize2 :size="13" />
          </button>
          <a
            :href="`/api/documents/${splitPreview.docId}/file?download=true`"
            class="btn btn-ghost btn-xs"
            style="text-decoration: none"
            title="下载原文件"
          >
            <Download :size="13" />
          </a>
          <button class="btn btn-ghost btn-xs" title="关闭右侧预览" @click="splitPreview = null">
            <X :size="15" />
          </button>
        </div>
      </div>

      <div class="sdp-body">
        <template v-if="splitPreviewIsMd">
          <div v-if="previewLocating" class="sdp-loading">
            <div class="sdp-spin"></div>
            <div>正在加载文档...</div>
          </div>
          <article v-else class="sdp-md" v-html="previewMdHtml"></article>
        </template>

        <template v-else>
          <div v-if="previewLocating || previewIframeLoading" class="sdp-loading">
            <div class="sdp-spin"></div>
            <div>{{ previewLocating ? '正在定位并高亮原文...' : '正在加载文档预览...' }}</div>
          </div>
          <iframe
            v-if="!previewLocating"
            :key="splitPreviewFrameKey"
            :src="splitPreviewPdfUrl"
            class="sdp-frame"
            title="引用原文对照预览"
            @load="previewIframeLoading = false"
          ></iframe>
        </template>
      </div>
    </aside>

    <!-- Quick Document Scope Picker Modal -->
    <div v-if="showScopePicker" class="picker-backdrop" @click="showScopePicker = false">
      <div class="picker-modal card" @click.stop>
        <div class="picker-head">
          <div>
            <h3>选择对话文档</h3>
            <div class="picker-sub">共 {{ readyDocs.length }} 份可用，已选 {{ selectedDocIds.length }} 份</div>
          </div>
          <button class="btn btn-ghost btn-xs" @click="showScopePicker = false"><X :size="16" /></button>
        </div>
        <div class="picker-search">
          <Search :size="14" class="ps-ico" />
          <input v-model="pickerQuery" type="text" placeholder="按文件名或目录筛选..." class="ps-input" />
          <button v-if="selectedDocIds.length" class="btn btn-xs" @click="emit('update:selectedDocIds', [])">清空已选</button>
        </div>
        <div class="picker-list">
          <label
            v-for="d in filteredPickerDocs"
            :key="d.id"
            class="picker-row"
            :class="{ checked: selectedDocIds.includes(d.id) }"
          >
            <input type="checkbox" :checked="selectedDocIds.includes(d.id)" @change="toggleDocId(d.id)" />
            <div class="picker-doc-info">
              <div class="picker-fname">{{ d.file_name }}</div>
              <div class="picker-fpath">{{ d.folder_path || d.category }} / {{ d.page_count || '-' }} 页</div>
            </div>
          </label>
        </div>
        <div class="picker-foot">
          <button class="btn btn-primary btn-sm" @click="showScopePicker = false">确定（{{ selectedDocIds.length ? `已选 ${selectedDocIds.length} 份` : '默认全部资料' }}）</button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.chat-shell { display: flex; height: 100%; overflow: hidden; background: var(--bg-canvas); }
.conv-rail { width: 226px; flex-shrink: 0; background: var(--bg-surface); border-right: 1px solid var(--border); display: flex; flex-direction: column; }
.rail-head { padding: 12px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 6px; }
.conv-list { flex: 1; overflow-y: auto; padding: 10px 8px; display: flex; flex-direction: column; gap: 3px; }
.rail-label { font-size: 11px; color: var(--text-dim); padding: 4px 8px 6px; font-weight: 600; }
.rail-empty { font-size: 12px; color: var(--text-dim); padding: 20px 8px; text-align: center; }
.conv-item {
  display: flex; align-items: center; gap: 7px; padding: 8px 10px; border: none; border-radius: 8px;
  background: transparent; color: var(--text-body); text-align: left; font-size: 12.5px;
}
.conv-item:hover { background: var(--bg-hover); }
.conv-item.active { background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.conv-title { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }
.conv-source-badge {
  flex-shrink: 0; font-size: 10px; line-height: 1; padding: 3px 5px; border-radius: 5px;
  background: #e0f2fe; color: #0369a1; font-weight: 600;
}

.chat-center { flex: 1; display: flex; flex-direction: column; min-width: 0; background: var(--bg-canvas); }
.chat-center.split-active { flex: 0 0 44%; min-width: 360px; max-width: 620px; border-right: 1px solid var(--border); }
.scope-header {
  padding: 10px 20px; background: var(--bg-surface); border-bottom: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 8px;
}
.scope-top-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.scope-left { display: flex; align-items: center; gap: 8px; }
.scope-lbl { font-size: 12.5px; color: var(--text-muted); white-space: nowrap; }
.scope-right { display: flex; align-items: center; gap: 6px; }
.scope-chips { display: flex; flex-wrap: wrap; gap: 6px; max-height: 68px; overflow-y: auto; }
.doc-chip {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px;
  background: var(--primary-soft); border: 1px solid var(--primary-border); color: var(--primary);
  font-size: 11.5px; max-width: 260px;
}
.doc-chip-txt { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.doc-chip-x { border: none; background: none; color: var(--text-muted); display: inline-flex; align-items: center; padding: 0; }
.doc-chip-x:hover { color: var(--danger); }

.chat-scroll { flex: 1; overflow-y: auto; padding: 24px 20px; }
.welcome { max-width: 720px; margin: 44px auto 0; text-align: center; }
.welcome h2 { font-size: 20px; color: var(--text-main); font-weight: 700; margin-bottom: 22px; }
.prompt-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; text-align: left; }
.prompt-card {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  padding: 14px 16px; border-radius: 12px; border: 1px solid var(--border);
  background: var(--bg-surface); color: var(--text-body); font-size: 13px; line-height: 1.5;
  box-shadow: var(--shadow-sm); transition: all 0.15s;
}
.prompt-card:hover { border-color: var(--primary-border); background: var(--primary-soft); color: var(--primary); }
.empty-kb-card {
  max-width: 480px; margin: 0 auto; padding: 24px 28px; border-radius: 12px;
  border: 1px dashed var(--border-strong); background: var(--bg-surface);
  display: flex; flex-direction: column; align-items: center; gap: 14px;
}
.empty-kb-desc { font-size: 13.5px; color: var(--text-muted); line-height: 1.65; margin: 0; }

.msg-container { max-width: 860px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
.msg-row { display: flex; }
.msg-row.user { justify-content: flex-end; }
.msg-row.assistant { justify-content: flex-start; }
.bubble { border-radius: 14px; padding: 14px 18px; max-width: 92%; }
.bubble.user { background: var(--primary); color: #fff; border-bottom-right-radius: 4px; }
.bubble.assistant { background: var(--bg-surface); border: 1px solid var(--border); box-shadow: var(--shadow-sm); width: 100%; border-bottom-left-radius: 4px; }
.bubble.rejected { border-color: #fde68a; background: #fffdf5; }
.reject-tip { display: flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 600; color: var(--warn); margin-bottom: 8px; }
.user-text { font-size: 14px; line-height: 1.6; white-space: pre-wrap; }

.cite-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-top: 12px; padding-top: 10px; border-top: 1px solid #f1f5f9; }
.cite-lbl { font-size: 11.5px; color: var(--text-dim); }
.cite-lbl.approx { color: #b45309; font-weight: 600; }
.cite-pill {
  display: inline-flex; align-items: center; gap: 4px; padding: 3px 10px; border-radius: 999px;
  border: 1px solid var(--primary-border); background: var(--primary-soft); color: var(--primary);
  font-size: 11.5px; transition: all 0.15s;
}
.cite-pill.approx { border-color: #fcd34d; background: #fffbeb; color: #92400e; }
.cite-pill:hover, .cite-pill.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.cite-pill.approx:hover, .cite-pill.approx.active { background: #d97706; color: #fff; border-color: #d97706; }

.soft-alert-box {
  margin-bottom: 10px; padding: 8px 11px; border-radius: 9px;
  background: #f8fafc; border: 1px solid #cbd5e1; color: #475569; font-size: 12px;
}
.soft-alert-box.warn { background: #fffbeb; border-color: #fcd34d; color: #92400e; }
.soft-alert-head { display: flex; align-items: center; gap: 5px; font-weight: 600; margin-bottom: 4px; }
.soft-alert-list { margin: 0; padding-left: 16px; display: flex; flex-direction: column; gap: 2px; line-height: 1.5; }

.evidence-details {
  margin-top: 8px; padding: 7px 10px; border-radius: 9px;
  background: #f8fafc; border: 1px solid var(--border); font-size: 12px; color: var(--text-muted);
}
.evidence-details.risky { background: #fffbeb; border-color: #fcd34d; color: #92400e; }
.evidence-details summary { cursor: pointer; font-weight: 600; }
.evidence-list { margin-top: 8px; display: flex; flex-direction: column; gap: 8px; }
.evidence-card {
  padding: 8px 10px; border-radius: 8px; background: #ffffff; border: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 5px;
}
.evidence-card.bad { border-color: #fbbf24; background: #fffdf5; }
.ev-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.ev-pair { font-size: 12px; color: var(--text-main); }
.ev-sep { margin: 0 5px; color: var(--text-dim); }
.ev-badges { display: flex; gap: 5px; flex-wrap: wrap; }
.ev-badge { font-size: 11px; padding: 1px 7px; border-radius: 999px; font-weight: 600; }
.ev-badge.ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.ev-badge.warn { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
.ev-quote {
  margin: 0; padding: 5px 9px; border-left: 3px solid #cbd5e1; background: #f8fafc;
  color: var(--text-body); font-size: 12px; line-height: 1.55;
}
.ev-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 11.5px; }
.ev-src-btn {
  border: none; background: transparent; color: var(--primary); padding: 0; font-size: 11.5px;
  cursor: pointer; text-decoration: underline;
}
.ev-reasons { color: #b91c1c; font-weight: 500; }

.msg-actions { margin-top: 8px; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.trace-details { font-size: 11.5px; color: var(--text-dim); }
.trace-details summary { cursor: pointer; }
.trace-inner { margin-top: 6px; padding: 8px 10px; background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 8px; color: var(--text-muted); display: flex; flex-direction: column; gap: 4px; }
.thinking-bar { font-size: 12.5px; color: var(--primary); padding: 4px 8px; }

.composer-wrap { padding: 14px 20px 18px; background: linear-gradient(to top, var(--bg-canvas) 75%, transparent); }
.composer {
  max-width: 860px; margin: 0 auto; display: flex; gap: 10px; align-items: center;
  background: var(--bg-surface); border: 1px solid var(--border-strong); border-radius: 12px;
  padding: 8px 10px; box-shadow: var(--shadow-md);
}
.composer-input { flex: 1; border: none !important; box-shadow: none !important; padding: 6px 8px; font-size: 14px; }

.md-body :deep(.inline-cite-btn) {
  display: inline-flex; align-items: center; padding: 0 6px; margin: 0 2px;
  border-radius: 999px; border: 1px solid #bfdbfe; background: #eff6ff; color: var(--primary);
  font-size: 11px; font-weight: 600; line-height: 1.55; vertical-align: baseline; cursor: pointer;
  transition: background 0.14s, border-color 0.14s;
}
.md-body :deep(.inline-cite-btn:hover) { background: #dbeafe; border-color: #93c5fd; }

/* Docked Right Split-Screen Source Preview Pane */
.split-doc-pane {
  flex: 1; min-width: 420px; display: flex; flex-direction: column;
  background: var(--bg-surface); overflow: hidden;
}
.sdp-head {
  padding: 10px 14px; border-bottom: 1px solid var(--border); background: var(--bg-surface);
  display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-shrink: 0;
}
.sdp-title-wrap { display: flex; align-items: center; gap: 8px; min-width: 0; flex: 1; }
.sdp-title {
  font-size: 13.5px; font-weight: 600; color: var(--text-main);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.sdp-page-pill {
  flex-shrink: 0; display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 8px; border-radius: 999px; background: #fef08a; border: 1px solid #facc15;
  color: #713f12; font-size: 11px; font-weight: 600;
}
.sdp-pill-x {
  border: none; background: transparent; color: #854d0e; display: inline-flex; align-items: center; padding: 0;
}
.sdp-ops { display: flex; align-items: center; gap: 4px; flex-shrink: 0; }
.sdp-body { position: relative; flex: 1; min-height: 0; display: flex; flex-direction: column; background: #525659; }
.sdp-frame { flex: 1; width: 100%; height: 100%; border: none; background: #525659; }
.sdp-loading {
  position: absolute; inset: 0; z-index: 5; background: #f8fafc;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
  font-size: 13px; color: var(--text-muted);
}
.sdp-spin {
  width: 26px; height: 26px; border: 3px solid #dbeafe; border-top-color: var(--primary);
  border-radius: 50%; animation: sdpSpin 0.8s linear infinite;
}
@keyframes sdpSpin { to { transform: rotate(360deg); } }
.sdp-md { flex: 1; overflow-y: auto; padding: 24px 28px; background: #ffffff; color: var(--text-body); line-height: 1.8; font-size: 13.5px; }

.picker-backdrop { position: fixed; inset: 0; z-index: 80; background: rgba(15, 23, 42, 0.45); display: flex; align-items: center; justify-content: center; padding: 20px; }
.picker-modal { width: 620px; max-width: 95vw; max-height: 82vh; display: flex; flex-direction: column; overflow: hidden; }
.picker-head { padding: 15px 18px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: flex-start; }
.picker-head h3 { font-size: 15px; color: var(--text-main); }
.picker-sub { font-size: 12px; color: var(--text-muted); margin-top: 3px; }
.picker-search { padding: 10px 18px; border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 8px; position: relative; }
.ps-ico { position: absolute; left: 27px; color: var(--text-dim); }
.ps-input { flex: 1; padding: 7px 10px 7px 28px; font-size: 12.5px; }
.picker-list { flex: 1; overflow-y: auto; padding: 10px 14px; display: flex; flex-direction: column; gap: 5px; }
.picker-row { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 8px; border: 1px solid transparent; cursor: pointer; }
.picker-row:hover { background: var(--bg-hover); }
.picker-row.checked { background: var(--primary-soft); border-color: var(--primary-border); }
.picker-doc-info { min-width: 0; }
.picker-fname { font-size: 13px; font-weight: 500; color: var(--text-main); word-break: break-all; }
.picker-fpath { font-size: 11px; color: var(--text-dim); }
.picker-foot { padding: 12px 18px; border-top: 1px solid var(--border); display: flex; justify-content: flex-end; }
.fb-btn.active { color: #16a34a; background: #f0fdf4; }
.fb-btn.neg.active { color: #dc2626; background: #fef2f2; }
.subq-list { margin: 4px 0 4px 16px; padding: 0; font-size: 11.5px; color: var(--text-body); }
.badcase-box {
  margin-top: 8px; padding: 10px 12px; border-radius: 9px;
  background: #fff7ed; border: 1px solid #fed7aa; display: flex; flex-direction: column; gap: 8px;
}
.badcase-title { font-size: 12px; font-weight: 600; color: #9a3412; }
.badcase-tags { display: flex; flex-wrap: wrap; gap: 6px; }
.badcase-chip {
  padding: 3px 9px; border-radius: 999px; font-size: 11.5px;
  border: 1px solid #fdba74; background: #ffffff; color: #9a3412; cursor: pointer;
}
.badcase-chip.active { background: #ea580c; border-color: #ea580c; color: #ffffff; }
.badcase-row { display: flex; align-items: center; gap: 6px; }
.badcase-input { flex: 1; padding: 5px 9px; font-size: 12px; border-radius: 6px; border: 1px solid #fdba74; background: #fff; }
</style>
