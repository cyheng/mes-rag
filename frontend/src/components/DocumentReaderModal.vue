<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  FileText, Presentation, FileSpreadsheet, FileCode2,
  Download, X, PanelRightClose, PanelRightOpen, Sparkles, Image as ImageIcon,
  RefreshCw, MessageSquare, Check, Plus, Maximize2, Minimize2, Wand2, ChevronDown, ChevronUp,
  ArrowUpRight, Eye, Send, RotateCcw, BookmarkPlus, ExternalLink, GitBranch, Trash2, Loader2,
} from 'lucide-vue-next'
import {
  api, streamChat,
  type ChatMessage, type CitationItem, type DocFlowchartItem, type DocumentItem, type FlowNodeMeta,
} from '../api'
import InteractiveMermaid from './InteractiveMermaid.vue'
import {
  extractInlineCitationTarget,
  getReferencedCitations,
  renderAnswerWithCitations,
  renderMarkdownSafe,
} from '../utils/citations'

const props = defineProps<{
  doc: DocumentItem
  initialPage?: number | null
  initialChunkId?: number | null
  initialHighlightQuery?: string
  initialHighlightAnswer?: string
  initialTab?: 'summary' | 'pages' | 'flow' | 'chat'
  isSelected: boolean
  preview: any | null
  previewLoading: boolean
  pages: any[]
  pagesLoading: boolean
  renderingPages: boolean
  busyAction: boolean
}>()

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'toggle-select'): void
  (e: 'refresh-preview'): void
  (e: 'render-pages'): void
  (e: 'manual-vlm', pageNo: number): void
  (e: 'open-lightbox', url: string): void
  (e: 'conversation-updated'): void
  (e: 'open-in-chat', convId: string): void
  (e: 'clip-note', msg: ChatMessage): void
  (e: 'note-saved', title: string): void
}>()

const activeTab = ref<'summary' | 'pages' | 'flow' | 'chat'>(props.initialTab || 'summary')
const rightCollapsed = ref(false)
const isFullscreen = ref(false)
const readerModalRef = ref<HTMLElement | null>(null)
const currentPage = ref<number | null>(props.initialPage || null)
const activeHighlightChunkId = ref<number | null>(props.initialChunkId || null)
const activeHighlightQuery = ref(props.initialHighlightQuery || '')
const activeHighlightAnswer = ref(props.initialHighlightAnswer || '')
const highlightStatus = ref<{ page: number; hits: number; hasDiagram?: boolean } | null>(null)
const locatingHighlight = ref(false)
const jumpNonce = ref(0)
const jumpToast = ref('')
const iframeLoading = ref(true)
const markdownHtml = ref('')
const markdownLoading = ref(false)
const expandedCaptions = ref<Record<number, boolean>>({})

// Inline document-scoped chat state
const chatConvId = ref<string | null>(null)
const chatMessages = ref<ChatMessage[]>([])
const chatInput = ref('')
const chatSending = ref(false)
const chatStatus = ref('')
const chatScrollRef = ref<HTMLDivElement | null>(null)
const chatInputRef = ref<HTMLTextAreaElement | null>(null)

// Inline document-scoped interactive flowchart state
const flowLoadedDocId = ref<string | null>(null)
const flowTopics = ref<string[]>([])
const flowList = ref<DocFlowchartItem[]>([])
const activeFlow = ref<DocFlowchartItem | null>(null)
const flowTopicInput = ref('')
const flowDirection = ref<'TD' | 'LR'>('TD')
const flowLoadingTopics = ref(false)
const flowGenerating = ref(false)
const flowSavingNote = ref(false)
const flowErr = ref('')
const flowElapsedSec = ref('0.0')
let flowTimer: number | null = null

function stopFlowTimer() {
  if (flowTimer !== null) {
    window.clearInterval(flowTimer)
    flowTimer = null
  }
}

async function loadDocFlowcharts(refreshTopics = false) {
  if (props.doc.status !== 'ready') return
  const docId = props.doc.id
  if (!refreshTopics && flowLoadedDocId.value === docId) return
  flowLoadingTopics.value = true
  flowErr.value = ''
  try {
    const res = await api.getDocFlowcharts(docId, refreshTopics)
    if (props.doc.id !== docId) return
    flowLoadedDocId.value = docId
    flowTopics.value = res.suggested_topics || []
    flowList.value = res.flowcharts || []
    if (!activeFlow.value && flowList.value.length) {
      activeFlow.value = flowList.value[0]
    }
  } catch (e: any) {
    if (props.doc.id === docId) {
      flowErr.value = e?.message || '加载流程图推荐失败'
    }
  } finally {
    if (props.doc.id === docId) {
      flowLoadingTopics.value = false
    }
  }
}

function openFlowTab() {
  activeTab.value = 'flow'
  rightCollapsed.value = false
  loadDocFlowcharts(false)
}

function hasCachedFlowForTopic(topic: string): boolean {
  const t = topic.trim().toLowerCase()
  return flowList.value.some((f) => f.topic.trim().toLowerCase() === t && f.drawable)
}

async function generateFlowchart(topicOverride?: string, forceRefresh = false) {
  const topic = (topicOverride ?? flowTopicInput.value).trim()
  if (!topic || flowGenerating.value || props.doc.status !== 'ready') return
  flowTopicInput.value = topic
  flowErr.value = ''

  // Fast switch if cached with same direction and not forcing refresh
  if (!forceRefresh) {
    const existing = flowList.value.find(
      (f) => f.topic.trim().toLowerCase() === topic.toLowerCase() && (f.direction || 'TD') === flowDirection.value && f.drawable,
    )
    if (existing) {
      activeFlow.value = existing
      return
    }
  }

  const docId = props.doc.id
  flowGenerating.value = true
  flowElapsedSec.value = '0.0'
  const startedAt = Date.now()
  stopFlowTimer()
  flowTimer = window.setInterval(() => {
    flowElapsedSec.value = ((Date.now() - startedAt) / 1000).toFixed(1)
  }, 100)

  try {
    const res = await api.generateDocFlowchart(docId, topic, flowDirection.value, forceRefresh)
    if (props.doc.id !== docId) return
    flowList.value = res.flowcharts || flowList.value
    activeFlow.value = res.flowchart
  } catch (e: any) {
    if (props.doc.id === docId) {
      flowErr.value = e?.message || '流程图生成失败'
    }
  } finally {
    if (props.doc.id === docId) {
      flowGenerating.value = false
      stopFlowTimer()
    }
  }
}

async function removeDocFlowchart(flowId: string) {
  const docId = props.doc.id
  try {
    const res = await api.deleteDocFlowchart(docId, flowId)
    if (props.doc.id !== docId) return
    flowList.value = res.flowcharts || []
    if (activeFlow.value?.id === flowId) {
      activeFlow.value = flowList.value[0] || null
    }
  } catch (e: any) {
    flowErr.value = e?.message || '删除失败'
  }
}

async function saveActiveFlowAsNote() {
  if (!activeFlow.value?.id || flowSavingNote.value) return
  const docId = props.doc.id
  const flowId = activeFlow.value.id
  flowSavingNote.value = true
  try {
    const res = await api.saveDocFlowchartAsNote(docId, flowId)
    if (props.doc.id !== docId) return
    flowList.value = res.flowcharts || flowList.value
    const updated = flowList.value.find((f) => f.id === flowId)
    if (updated) activeFlow.value = updated
    emit('note-saved', res.note?.title || activeFlow.value?.title || '业务流程图')
  } catch (e: any) {
    flowErr.value = e?.message || '收藏失败'
  } finally {
    flowSavingNote.value = false
  }
}

function onFlowNodeClick(meta: FlowNodeMeta) {
  const topic = activeFlow.value?.topic || ''
  const hint = [meta.label, meta.note].filter(Boolean).join(' ')
  if (isPdfPreviewable.value && meta.chunk_id) {
    locateAndHighlightChunk(meta.chunk_id, meta.page_no || null, topic, hint)
  } else if (meta.page_no && isPdfPreviewable.value) {
    jumpToPage(meta.page_no)
  }
}

function onAskFlowNode(meta: FlowNodeMeta) {
  const loc = meta.locator_label ? `（参考 ${meta.locator_label}）` : ''
  prefillAndOpenChat(`请结合本文档详细说明“${meta.label}”这一步骤的具体执行要求、输入输出数据或防错规则${loc}。`)
}

function renderFlowFallbackMd(flow: DocFlowchartItem): string {
  return renderAnswerWithCitations(flow.fallback_markdown || '', flow.citations || [], true)
}

function onFlowFallbackClick(ev: MouseEvent) {
  if (!activeFlow.value) return
  const hit = extractInlineCitationTarget(ev, activeFlow.value.citations || [])
  if (!hit) return
  if (hit.citation) {
    const pno = parseCitationPage(hit.citation)
    if (isPdfPreviewable.value && hit.citation.chunk_id) {
      locateAndHighlightChunk(hit.citation.chunk_id, pno, activeFlow.value.topic, activeFlow.value.fallback_markdown || '')
    } else if (pno && isPdfPreviewable.value) {
      jumpToPage(pno)
    }
  } else if (hit.jumpPage && isPdfPreviewable.value) {
    jumpToPage(hit.jumpPage)
  }
}

const extLower = computed(() => props.doc.file_ext.toLowerCase())
const isOfficeFile = computed(() => ['.pptx', '.docx', '.ppt', '.doc'].includes(extLower.value))
const isPdfPreviewable = computed(() => (extLower.value === '.pdf' || isOfficeFile.value) && Boolean(props.doc.has_source_file))
const isMarkdown = computed(() => extLower.value === '.md' && Boolean(props.doc.has_source_file))
const supportsPagesTab = computed(() => extLower.value === '.pdf' || extLower.value === '.pptx')
const hasVisualStage = computed(() => isPdfPreviewable.value || isMarkdown.value)

const visualPages = computed(() =>
  props.pages.filter((p) => (p.thumb_url || p.image_url) && p.vlm_triage_keep !== false),
)
const parsedVisualCount = computed(() => visualPages.value.filter((p) => p.vlm_parsed).length)

function formatVisualTitle(p: any): string {
  // Prefer clean AI triage label (e.g. "物料接收工艺流程图") over noisy PDF first-line text
  const rawReason = String(p.vlm_triage_reason || '').trim()
  if (rawReason.includes(':')) {
    const label = rawReason.split(':').slice(1).join(':').trim()
    if (label && label.length >= 3 && !/err|missing|fallback/i.test(rawReason.split(':')[0])) {
      return label
    }
  }
  const cleanPageTitle = String(p.page_title || '').replace(/^[\uf000-\uf8ff•\-–—\s]+/, '').trim()
  if (cleanPageTitle && cleanPageTitle.length >= 2 && !/^[\d.]+$/.test(cleanPageTitle)) {
    return cleanPageTitle
  }
  return `第 ${p.page_no} 页图示`
}
const suggestedQuestions = computed<string[]>(() => props.preview?.suggested_questions || [])

const pdfUrl = computed(() => {
  const base = `/api/documents/${props.doc.id}/preview-pdf`
  const params = new URLSearchParams()
  if (activeHighlightChunkId.value) {
    params.set('chunk_id', String(activeHighlightChunkId.value))
    if (activeHighlightQuery.value) params.set('q', activeHighlightQuery.value.slice(0, 240))
    if (activeHighlightAnswer.value) params.set('a', activeHighlightAnswer.value.slice(0, 420))
  }
  if (jumpNonce.value > 0) params.set('j', String(jumpNonce.value))
  const qs = params.toString() ? `?${params.toString()}` : ''
  const hash = currentPage.value ? `#page=${currentPage.value}` : ''
  return `${base}${qs}${hash}`
})

const pdfFrameKey = computed(() => `${props.doc.id}-${jumpNonce.value}`)
const downloadUrl = computed(() => `/api/documents/${props.doc.id}/file?download=true`)

function inferPointLabel(text: string, idx: number): string {
  if (/架构|系统|模块|平台|集成|层次|技术|接口|数据库|硬件|软件/.test(text)) return '系统架构'
  if (/流程|排产|计划|报工|追溯|质量|质检|仓储|执行|调度|采集|工艺/.test(text)) return '核心流程'
  if (/目标|痛点|背景|面向|适用|行业|企业|工厂|车间|转型/.test(text)) return '适用场景'
  if (/价值|亮点|提升|降低|效率|效益|闭环|透明|精细|优势|落地|实施/.test(text)) return '方案亮点'
  return `要点 ${idx + 1}`
}

interface StructuredSummary {
  oneLiner: string
  highlights: Array<{ label: string; text: string }>
}

const structuredSummary = computed<StructuredSummary>(() => {
  const p = props.preview
  if (!p) return { oneLiner: '', highlights: [] }

  if (p.one_liner || (Array.isArray(p.highlights) && p.highlights.length > 0)) {
    return {
      oneLiner: String(p.one_liner || p.summary || '').trim(),
      highlights: (p.highlights || [])
        .filter((h: any) => h && String(h.text || '').trim())
        .map((h: any, idx: number) => ({
          label: String(h.label || inferPointLabel(String(h.text), idx)).trim(),
          text: String(h.text).trim(),
        })),
    }
  }

  const raw = String(p.summary || '').replace(/\s+/g, ' ').trim()
  if (!raw) return { oneLiner: '', highlights: [] }

  const rawSentences = raw
    .split(/(?<=[。！？!?；;])\s*/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 6)

  if (rawSentences.length <= 1) {
    return { oneLiner: raw, highlights: [] }
  }

  const merged: string[] = []
  for (const s of rawSentences) {
    if (merged.length > 0 && s.length < 18) {
      merged[merged.length - 1] += s
    } else {
      merged.push(s)
    }
  }

  const [lead, ...rest] = merged
  const usedLabels = new Set<string>()
  const highlights = rest.map((sentence, idx) => {
    let lbl = inferPointLabel(sentence, idx)
    if (usedLabels.has(lbl)) lbl = `要点 ${idx + 1}`
    usedLabels.add(lbl)
    return { label: lbl, text: sentence }
  })

  return { oneLiner: lead, highlights }
})

async function loadMarkdownIfNeeded() {
  if (!isMarkdown.value) {
    markdownHtml.value = ''
    return
  }
  markdownLoading.value = true
  try {
    const res = await fetch(`/api/documents/${props.doc.id}/file`)
    const text = await res.text()
    markdownHtml.value = renderMarkdownSafe(text)
  } catch {
    markdownHtml.value = '<p>Markdown 文档读取失败，请点击右上角下载原文件。</p>'
  } finally {
    markdownLoading.value = false
  }
}

async function locateAndHighlightChunk(
  chunkId: number,
  fallbackPage?: number | null,
  query = '',
  answer = '',
) {
  if (!isPdfPreviewable.value) return
  locatingHighlight.value = true
  iframeLoading.value = true
  activeHighlightQuery.value = query
  activeHighlightAnswer.value = answer
  try {
    const loc = await api.locateHighlight(props.doc.id, chunkId, query, answer)
    currentPage.value = loc.matched_page || fallbackPage || 1
    activeHighlightChunkId.value = chunkId
    highlightStatus.value = { page: currentPage.value, hits: loc.hit_count, hasDiagram: loc.has_diagram_box }
    jumpNonce.value += 1
  } catch {
    currentPage.value = fallbackPage || 1
    activeHighlightChunkId.value = chunkId
    highlightStatus.value = { page: currentPage.value, hits: 0 }
    jumpNonce.value += 1
  } finally {
    locatingHighlight.value = false
  }
}

function clearHighlight() {
  activeHighlightChunkId.value = null
  activeHighlightQuery.value = ''
  activeHighlightAnswer.value = ''
  highlightStatus.value = null
  jumpNonce.value += 1
}

watch(
  () => [props.doc.id, props.initialPage, props.initialChunkId, props.initialTab] as const,
  ([, initPage, initChunkId, initTab]) => {
    currentPage.value = initPage || null
    activeHighlightChunkId.value = null
    activeHighlightQuery.value = props.initialHighlightQuery || ''
    activeHighlightAnswer.value = props.initialHighlightAnswer || ''
    highlightStatus.value = null
    jumpNonce.value = 0
    activeTab.value = initTab || 'summary'
    expandedCaptions.value = {}
    iframeLoading.value = true
    chatConvId.value = null
    chatMessages.value = []
    chatInput.value = ''
    chatSending.value = false
    chatStatus.value = ''
    flowLoadedDocId.value = null
    flowTopics.value = Array.isArray(props.preview?.suggested_flow_topics) ? props.preview.suggested_flow_topics : []
    flowList.value = Array.isArray(props.preview?.flowcharts) ? props.preview.flowcharts : []
    activeFlow.value = flowList.value[0] || null
    flowTopicInput.value = ''
    flowDirection.value = 'TD'
    flowErr.value = ''
    flowGenerating.value = false
    stopFlowTimer()
    loadMarkdownIfNeeded()
    if (initTab === 'flow') {
      loadDocFlowcharts(false)
    }
    if (initChunkId && isPdfPreviewable.value) {
      locateAndHighlightChunk(initChunkId, initPage, props.initialHighlightQuery || '', props.initialHighlightAnswer || '')
    }
  },
  { immediate: true },
)

watch(
  () => props.preview,
  (p) => {
    if (!p) return
    if (!flowTopics.value.length && Array.isArray(p.suggested_flow_topics)) {
      flowTopics.value = p.suggested_flow_topics
    }
    if (!flowList.value.length && Array.isArray(p.flowcharts) && p.flowcharts.length) {
      flowList.value = p.flowcharts
      if (!activeFlow.value) activeFlow.value = p.flowcharts[0]
    }
  },
)

function scrollChatBottom() {
  nextTick(() => {
    if (chatScrollRef.value) {
      chatScrollRef.value.scrollTop = chatScrollRef.value.scrollHeight
    }
  })
}

function focusChatInput() {
  nextTick(() => {
    chatInputRef.value?.focus()
    if (chatInputRef.value) {
      const len = chatInputRef.value.value.length
      chatInputRef.value.setSelectionRange(len, len)
    }
  })
}

function jumpToPage(pageNo: number) {
  currentPage.value = pageNo
  if (isPdfPreviewable.value) {
    iframeLoading.value = false
    jumpNonce.value += 1
    jumpToast.value = `已定位至第 ${pageNo} 页`
    setTimeout(() => {
      if (jumpToast.value === `已定位至第 ${pageNo} 页`) jumpToast.value = ''
    }, 2400)
  }
}

function parseCitationPage(cit: CitationItem): number | null {
  const m = (cit.locator_label || '').match(/(\d+)/)
  return m ? parseInt(m[1], 10) : null
}

function getMessageQuestion(msgIdx: number): string {
  for (let i = msgIdx - 1; i >= 0; i--) {
    if (chatMessages.value[i]?.role === 'user') return chatMessages.value[i].content || ''
  }
  return ''
}

function onClickCitation(cit: CitationItem, msgIdx: number) {
  const pno = parseCitationPage(cit)
  const q = getMessageQuestion(msgIdx)
  const ans = chatMessages.value[msgIdx]?.content || ''
  if (isPdfPreviewable.value && cit.chunk_id) {
    locateAndHighlightChunk(cit.chunk_id, pno, q, ans)
  } else if (pno && isPdfPreviewable.value) {
    jumpToPage(pno)
  } else if (cit.image_url) {
    emit('open-lightbox', cit.image_url)
  }
}

function onInlineMdClick(ev: MouseEvent, m: ChatMessage, msgIdx: number) {
  const hit = extractInlineCitationTarget(ev, m.citations || [])
  if (!hit) return
  if (hit.citation) {
    onClickCitation(hit.citation, msgIdx)
  } else if (hit.jumpPage) {
    jumpToPage(hit.jumpPage)
  }
}

function renderInlineAnswer(m: ChatMessage): string {
  return renderAnswerWithCitations(m.content || '', m.citations || [], true)
}

function displayCitationsForMsg(m: ChatMessage): CitationItem[] {
  return getReferencedCitations(m.content || '', m.citations || [])
}

async function sendInlineQuestion(rawText?: string) {
  const q = (rawText ?? chatInput.value).trim()
  if (!q || chatSending.value) return
  if (props.doc.status !== 'ready') return

  activeTab.value = 'chat'
  rightCollapsed.value = false
  chatInput.value = ''

  if (!chatConvId.value) {
    const title = `研读：${props.doc.file_name.replace(/\.[^.]+$/, '').slice(0, 26)}`
    const c = await api.createConversation(title)
    chatConvId.value = c.id
    emit('conversation-updated')
  }

  const history = chatMessages.value
    .filter((m) => !m.streaming)
    .slice(-6)
    .map((m) => ({ role: m.role, content: m.content }))

  chatMessages.value.push({ role: 'user', content: q })
  chatMessages.value.push({ role: 'assistant', content: '', streaming: true })
  const reactiveRef = chatMessages.value[chatMessages.value.length - 1]
  scrollChatBottom()

  chatSending.value = true
  chatStatus.value = '正在检索当前文档...'

  await streamChat(
    {
      question: q,
      conversation_id: chatConvId.value,
      history,
      doc_ids: [props.doc.id],
      retrieval_mode: 'hybrid',
      use_rerank: true,
    },
    {
      onStatus(d) {
        chatStatus.value = d.stage === 'rewriting' ? '正在理解上下文追问...' : '正在匹配本文档原文与表格...'
      },
      onMeta(d) {
        chatStatus.value = ''
        reactiveRef.rewritten_query = d.rewritten_query
        reactiveRef.citations = d.citations || []
        reactiveRef.diagnostics = d.diagnostics
      },
      onDelta(text) {
        reactiveRef.content += text
        scrollChatBottom()
      },
      onDone(d) {
        reactiveRef.streaming = false
        reactiveRef.content = d.answer || reactiveRef.content
        reactiveRef.rejected = d.rejected
        reactiveRef.reject_stage = d.reject_stage
        reactiveRef.diagnostics = d.diagnostics
        chatSending.value = false
        chatStatus.value = ''
        emit('conversation-updated')
        scrollChatBottom()
      },
      onError(err) {
        reactiveRef.streaming = false
        reactiveRef.content = `请求异常：${err}`
        chatSending.value = false
        chatStatus.value = ''
      },
    },
  )
}

function prefillAndOpenChat(draft: string) {
  activeTab.value = 'chat'
  rightCollapsed.value = false
  chatInput.value = draft
  focusChatInput()
}

function resetInlineChat() {
  if (chatSending.value) return
  chatConvId.value = null
  chatMessages.value = []
  chatInput.value = ''
  focusChatInput()
}

function onChatKeydown(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    sendInlineQuestion()
  }
}

function toggleCaption(pageNo: number) {
  expandedCaptions.value[pageNo] = !expandedCaptions.value[pageNo]
}

function askAboutDiagram(page: any) {
  const titleHint = page.page_title ? `（${page.page_title}）` : ''
  prefillAndOpenChat(`请结合第 ${page.page_no} 页${titleHint}的图示内容，详细解读其中的核心架构、流程步骤与关键要点。`)
}

function askAboutTerm(term: string) {
  prefillAndOpenChat(`请结合本文档详细解释“${term}”的概念、作用以及在业务流程中的应用。`)
}

function fileColor(ext: string): string {
  const e = ext.toLowerCase()
  if (e === '.pdf') return '#ef4444'
  if (e === '.pptx') return '#f97316'
  if (e === '.docx') return '#2563eb'
  return '#10b981'
}

function formatSize(bytes: number): string {
  if (!bytes) return ''
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

async function toggleFullscreen() {
  const el = readerModalRef.value
  if (!isFullscreen.value) {
    isFullscreen.value = true
    try {
      if (el && el.requestFullscreen && !document.fullscreenElement) {
        await el.requestFullscreen()
      }
    } catch {
      // Fallback to 100vw x 100vh CSS fullscreen cleanly
    }
  } else {
    isFullscreen.value = false
    try {
      if (document.fullscreenElement && document.exitFullscreen) {
        await document.exitFullscreen()
      }
    } catch {
      // ignore
    }
  }
}

function onFullscreenChange() {
  if (!document.fullscreenElement && isFullscreen.value) {
    isFullscreen.value = false
  }
}

function onKeyDown(e: KeyboardEvent) {
  if (e.key === 'Escape') {
    if (isFullscreen.value) {
      toggleFullscreen()
    } else {
      emit('close')
    }
  }
}

onMounted(() => {
  window.addEventListener('keydown', onKeyDown)
  document.addEventListener('fullscreenchange', onFullscreenChange)
})
onBeforeUnmount(() => {
  stopFlowTimer()
  window.removeEventListener('keydown', onKeyDown)
  document.removeEventListener('fullscreenchange', onFullscreenChange)
  if (document.fullscreenElement && document.exitFullscreen) {
    document.exitFullscreen().catch(() => {})
  }
})
</script>

<template>
  <div class="reader-backdrop" :class="{ 'is-fs': isFullscreen }" @click="emit('close')">
    <div
      ref="readerModalRef"
      class="reader-modal card"
      :class="{ 'doc-only': !hasVisualStage, fullscreen: isFullscreen }"
      @click.stop
    >
      <!-- Top Unified Header -->
      <header class="reader-head">
        <div class="rh-left">
          <Presentation v-if="extLower === '.pptx'" :size="18" :color="fileColor(doc.file_ext)" />
          <FileCode2 v-else-if="extLower === '.md'" :size="18" :color="fileColor(doc.file_ext)" />
          <FileSpreadsheet v-else-if="extLower === '.docx'" :size="18" :color="fileColor(doc.file_ext)" />
          <FileText v-else :size="18" :color="fileColor(doc.file_ext)" />
          <div class="rh-title-wrap">
            <div class="rh-title" :title="doc.file_name">{{ doc.file_name }}</div>
            <div class="rh-meta">
              <span>{{ doc.file_ext.replace('.', '').toUpperCase() }}</span>
              <span v-if="doc.page_count">/ {{ doc.page_count }} 页</span>
              <span v-if="doc.file_size_bytes">/ {{ formatSize(doc.file_size_bytes) }}</span>
              <span v-if="doc.folder_path">/ {{ doc.folder_path }}</span>
            </div>
          </div>
        </div>

        <div class="rh-ops">
          <button
            v-if="doc.status === 'ready'"
            class="btn btn-sm"
            :class="isSelected ? 'btn-soft' : ''"
            @click="emit('toggle-select')"
          >
            <Check v-if="isSelected" :size="13" />
            <Plus v-else :size="13" />
            {{ isSelected ? '已在对话范围' : '加入对话范围' }}
          </button>

          <a
            v-if="doc.has_source_file"
            :href="downloadUrl"
            class="btn btn-sm"
            style="text-decoration: none"
            title="下载原文件"
          >
            <Download :size="13" /> 下载
          </a>

          <button
            v-if="hasVisualStage"
            class="btn btn-sm"
            :title="rightCollapsed ? '展开右侧伴读面板' : '收起右侧伴读面板'"
            @click="rightCollapsed = !rightCollapsed"
          >
            <PanelRightOpen v-if="rightCollapsed" :size="14" />
            <PanelRightClose v-else :size="14" />
            {{ rightCollapsed ? '伴读栏' : '收起伴读' }}
          </button>

          <button
            class="btn btn-sm"
            :title="isFullscreen ? '退出全屏 (Esc)' : '全屏阅读'"
            @click="toggleFullscreen"
          >
            <Minimize2 v-if="isFullscreen" :size="14" />
            <Maximize2 v-else :size="14" />
            {{ isFullscreen ? '退出全屏' : '全屏' }}
          </button>

          <button class="btn btn-ghost btn-sm" title="关闭 (Esc)" @click="emit('close')">
            <X :size="16" />
          </button>
        </div>
      </header>

      <!-- Main Split Workspace -->
      <div class="reader-body">
        <!-- LEFT PANE: High-Fidelity Native Preview (PDF / PPTX / DOCX / Markdown) -->
        <section v-if="hasVisualStage" class="reader-left" :class="{ 'md-bg': isMarkdown }">
          <template v-if="isPdfPreviewable">
            <div v-if="highlightStatus" class="hl-pill">
              <span>第 {{ highlightStatus.page }} 页{{ highlightStatus.hits > 0 ? '（已高亮）' : '' }}</span>
              <button class="hl-pill-x" title="清除高亮" @click="clearHighlight"><X :size="12" /></button>
            </div>
            <div v-else-if="jumpToast" class="jump-pill">{{ jumpToast }}</div>
            <div v-if="iframeLoading || locatingHighlight" class="iframe-loading-mask">
              <div class="spinner-lg"></div>
              <div class="il-title">
                {{ locatingHighlight ? '正在定位并高亮原文...' : '正在加载文档预览...' }}
              </div>
            </div>
            <iframe
              v-if="!locatingHighlight"
              :key="pdfFrameKey"
              :src="pdfUrl"
              class="pdf-frame"
              title="文档原文预览"
              @load="iframeLoading = false"
            ></iframe>
          </template>

          <template v-else-if="isMarkdown">
            <div v-if="markdownLoading" class="comp-loading" style="margin: auto">
              <div class="spinner"></div>
              <div>正在加载 Markdown 文档...</div>
            </div>
            <article v-else class="md-article" v-html="markdownHtml"></article>
          </template>
        </section>

        <!-- RIGHT PANE: 3-Tab AI Companion (Summary | Visual Nav | Ask This Doc) -->
        <aside v-if="!rightCollapsed || !hasVisualStage" class="reader-right" :class="{ full: !hasVisualStage }">
          <!-- Companion Tabs -->
          <div class="comp-tabs">
            <button
              class="comp-tab"
              :class="{ active: activeTab === 'summary' }"
              @click="activeTab = 'summary'"
            >
              <Sparkles :size="14" /> 智能摘要
            </button>
            <button
              v-if="supportsPagesTab"
              class="comp-tab"
              :class="{ active: activeTab === 'pages' }"
              @click="activeTab = 'pages'"
            >
              <ImageIcon :size="14" /> 图示导航
              <span v-if="visualPages.length" class="tab-cnt">{{ visualPages.length }}</span>
            </button>
            <button
              v-if="doc.status === 'ready'"
              class="comp-tab"
              :class="{ active: activeTab === 'flow' }"
              @click="openFlowTab"
            >
              <GitBranch :size="14" /> 流程图
              <span v-if="flowList.length" class="tab-cnt">{{ flowList.length }}</span>
            </button>
            <button
              v-if="doc.status === 'ready'"
              class="comp-tab"
              :class="{ active: activeTab === 'chat' }"
              @click="activeTab = 'chat'; focusChatInput()"
            >
              <MessageSquare :size="14" /> 问本文档
              <span v-if="chatMessages.length" class="tab-cnt">{{ Math.ceil(chatMessages.length / 2) }}</span>
            </button>
          </div>

          <!-- TAB 1: SCANNABLE STRUCTURED SUMMARY -->
          <div v-if="activeTab === 'summary'" class="comp-scroll">
            <div v-if="previewLoading" class="comp-loading">
              <div class="spinner"></div>
              <div>正在生成摘要...</div>
            </div>

            <div v-else-if="preview" class="summary-panel">
              <div class="sp-head">
                <span class="sp-label">摘要</span>
                <button class="btn btn-ghost btn-xs" title="重新生成摘要" @click="emit('refresh-preview')">
                  <RefreshCw :size="12" /> 重新生成
                </button>
              </div>

              <div v-if="structuredSummary.oneLiner" class="lead-card">
                {{ structuredSummary.oneLiner }}
              </div>

              <div v-if="structuredSummary.highlights.length" class="hl-section">
                <div class="sp-label">核心要点</div>
                <div class="hl-list">
                  <div v-for="(item, idx) in structuredSummary.highlights" :key="idx" class="hl-item">
                    <span class="hl-badge">{{ item.label }}</span>
                    <p class="hl-text">{{ item.text }}</p>
                  </div>
                </div>
              </div>

              <div v-if="(preview.terms || []).length" class="sp-block">
                <div class="sp-label">核心术语与模块</div>
                <div class="terms-wrap">
                  <button
                    v-for="t in preview.terms"
                    :key="t"
                    class="term-chip"
                    @click="askAboutTerm(t)"
                  >
                    {{ t }}
                  </button>
                </div>
              </div>

              <div v-if="suggestedQuestions.length" class="sp-block">
                <div class="sp-label">推荐提问</div>
                <div class="qs-wrap">
                  <button
                    v-for="q in suggestedQuestions"
                    :key="q"
                    class="q-suggest"
                    @click="sendInlineQuestion(q)"
                  >
                    <span>{{ q }}</span>
                    <ArrowUpRight :size="13" class="q-arr" />
                  </button>
                </div>
              </div>
            </div>

            <div v-else class="comp-empty">
              <Sparkles :size="28" color="#94a3b8" />
              <div>暂无缓存摘要</div>
              <button v-if="doc.status === 'ready'" class="btn btn-primary btn-sm" @click="emit('refresh-preview')">
                立即生成智能摘要
              </button>
            </div>
          </div>

          <!-- TAB 2: VISUAL DIAGRAM NAVIGATION -->
          <div v-else-if="activeTab === 'pages'" class="comp-scroll">
            <div v-if="pagesLoading" class="comp-loading">
              <div class="spinner"></div>
              <div>正在加载图示导航...</div>
            </div>

            <div v-else-if="visualPages.length" class="visual-nav">
              <div class="vn-banner">
                <span>共 <strong>{{ visualPages.length }}</strong> 页图示，已解读 <strong>{{ parsedVisualCount }}</strong> 页</span>
                <button
                  class="btn btn-ghost btn-xs"
                  :disabled="renderingPages"
                  title="重新识别图示"
                  @click="emit('render-pages')"
                >
                  <RefreshCw :size="12" :class="{ 'spin-ico': renderingPages }" />
                  {{ renderingPages ? '正在识别...' : '重新识别图示' }}
                </button>
              </div>

              <div class="vn-list">
                <div
                  v-for="p in visualPages"
                  :key="p.page_no"
                  class="vn-card"
                  :class="{ active: currentPage === p.page_no }"
                >
                  <div class="vn-thumb-box" @click="jumpToPage(p.page_no)">
                    <img :src="p.thumb_url || p.image_url" class="vn-thumb" loading="lazy" />
                    <span class="vn-page-pill">第 {{ p.page_no }} 页</span>
                    <button
                      class="vn-zoom-btn"
                      title="全屏高清放大"
                      @click.stop="emit('open-lightbox', p.image_url || p.thumb_url)"
                    >
                      <Maximize2 :size="12" />
                    </button>
                  </div>

                  <div class="vn-info">
                    <div class="vn-top">
                      <span class="vn-title" :title="formatVisualTitle(p)">
                        {{ formatVisualTitle(p) }}
                      </span>
                      <span class="tag" :class="p.vlm_parsed ? 'tag-green' : ''">
                        {{ p.vlm_parsed ? '已解读' : '未解读' }}
                      </span>
                    </div>

                    <div v-if="p.vlm_caption" class="vn-caption-wrap">
                      <button class="vn-cap-toggle" @click="toggleCaption(p.page_no)">
                        <span>AI 图示解读</span>
                        <ChevronUp v-if="expandedCaptions[p.page_no]" :size="13" />
                        <ChevronDown v-else :size="13" />
                      </button>
                      <div v-if="expandedCaptions[p.page_no]" class="vn-caption-body">
                        {{ p.vlm_caption }}
                      </div>
                    </div>

                    <div class="vn-actions">
                      <button class="btn btn-xs" @click="jumpToPage(p.page_no)">
                        跳至该页
                      </button>
                      <button class="btn btn-soft btn-xs" @click="askAboutDiagram(p)">
                        <MessageSquare :size="11" /> 问此图
                      </button>
                      <button
                        v-if="!p.vlm_parsed && p.image_url"
                        class="btn btn-ghost btn-xs"
                        style="margin-left: auto"
                        title="用视觉模型提取该页流程图文字并加入检索"
                        :disabled="busyAction"
                        @click="emit('manual-vlm', p.page_no)"
                      >
                        <Eye :size="11" /> 补解析
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div v-else class="empty-cache-box">
              <ImageIcon :size="32" color="#94a3b8" />
              <div class="ec-title">尚未生成业务图示导航</div>
              <button
                class="btn btn-primary btn-sm"
                :disabled="renderingPages"
                @click="emit('render-pages')"
              >
                <Wand2 :size="13" /> {{ renderingPages ? '正在识别业务图示，请稍候...' : '立即识别业务图示' }}
              </button>
            </div>
          </div>

          <!-- TAB 3: INTERACTIVE DOCUMENT FLOWCHART -->
          <div v-else-if="activeTab === 'flow'" class="comp-scroll flow-tab-scroll">
            <div class="flow-composer-card">
              <div class="fc-head">
                <span class="fc-title"><GitBranch :size="13" color="#2563eb" /> 流程主题</span>
                <button
                  type="button"
                  class="btn btn-ghost btn-xs"
                  :disabled="flowLoadingTopics || flowGenerating"
                  title="刷新推荐主题"
                  @click="loadDocFlowcharts(true)"
                >
                  <RefreshCw :size="11" :class="{ 'spin-ico': flowLoadingTopics }" /> 刷新
                </button>
              </div>

              <!-- Recommended Flow Topics from TOC -->
              <div v-if="flowLoadingTopics && !flowTopics.length" class="fc-topics-loading">
                <Loader2 :size="13" class="spin-ico" color="#2563eb" /> 加载推荐主题...
              </div>
              <div v-else-if="flowTopics.length" class="fc-topics">
                <button
                  v-for="tp in flowTopics"
                  :key="tp"
                  type="button"
                  class="fc-topic-chip"
                  :class="{
                    active: activeFlow?.topic?.toLowerCase() === tp.toLowerCase(),
                    cached: hasCachedFlowForTopic(tp),
                  }"
                  :disabled="flowGenerating"
                  @click="generateFlowchart(tp, false)"
                >
                  <span v-if="hasCachedFlowForTopic(tp)" class="fc-dot" title="已缓存，点击秒开"></span>
                  <span>{{ tp }}</span>
                </button>
              </div>

              <!-- Custom Topic Input + Direction -->
              <div class="fc-input-row">
                <input
                  v-model="flowTopicInput"
                  type="text"
                  class="fc-input"
                  :disabled="flowGenerating"
                  placeholder="输入流程主题..."
                  @keydown.enter="generateFlowchart()"
                />
                <select v-model="flowDirection" class="fc-dir-select" :disabled="flowGenerating" title="流程图布局方向">
                  <option value="TD">纵向</option>
                  <option value="LR">横向</option>
                </select>
                <button
                  type="button"
                  class="btn btn-primary btn-xs"
                  :disabled="flowGenerating || !flowTopicInput.trim()"
                  @click="generateFlowchart()"
                >
                  {{ flowGenerating ? `${flowElapsedSec}s` : '生成' }}
                </button>
              </div>
            </div>

            <div v-if="flowErr" class="flow-err-banner">{{ flowErr }}</div>

            <!-- Cached Flowcharts Switcher -->
            <div v-if="flowList.length > 1" class="flow-history-bar">
              <button
                v-for="item in flowList"
                :key="item.id || item.topic"
                type="button"
                class="fh-pill"
                :class="{ active: activeFlow?.id === item.id }"
                @click="activeFlow = item; flowTopicInput = item.topic; flowDirection = item.direction || 'TD'"
              >
                <span class="fh-txt">{{ item.title || item.topic }}</span>
                <span
                  v-if="item.id"
                  class="fh-del"
                  title="删除缓存"
                  @click.stop="removeDocFlowchart(item.id)"
                >×</span>
              </button>
            </div>

            <!-- Generating Skeleton -->
            <div v-if="flowGenerating" class="flow-gen-box">
              <Loader2 :size="20" class="spin-ico" color="#2563eb" />
              <div class="fg-title">生成中：{{ flowTopicInput }}</div>
              <div class="fg-sub">{{ flowElapsedSec }}s</div>
            </div>

            <!-- Active Flowchart Stage -->
            <div v-else-if="activeFlow" class="flow-active-card">
              <div v-if="!activeFlow.drawable" class="flow-warn-box">
                暂不适合画图：{{ activeFlow.reason }}
              </div>

              <template v-else>
                <div class="fa-head">
                  <div class="fa-title-wrap">
                    <div class="fa-title">{{ activeFlow.title || activeFlow.topic }}</div>
                    <div class="fa-sub">
                      {{ activeFlow.direction === 'LR' ? '横向布局' : '纵向布局' }}
                      <span v-if="activeFlow.node_meta && Object.keys(activeFlow.node_meta).length">
                        · {{ Object.keys(activeFlow.node_meta).length }} 个节点
                      </span>
                    </div>
                  </div>
                  <div class="fa-ops">
                    <button
                      type="button"
                      class="btn btn-ghost btn-xs"
                      title="重新生成"
                      @click="generateFlowchart(activeFlow.topic, true)"
                    >
                      <RefreshCw :size="12" />
                    </button>
                    <button
                      v-if="activeFlow.id"
                      type="button"
                      class="btn btn-xs"
                      :class="activeFlow.note_id ? 'btn-soft' : ''"
                      :disabled="flowSavingNote"
                      @click="saveActiveFlowAsNote"
                    >
                      <Check v-if="activeFlow.note_id" :size="12" color="#16a34a" />
                      <BookmarkPlus v-else :size="12" />
                      {{ activeFlow.note_id ? '已存笔记' : '存为笔记' }}
                    </button>
                    <button
                      v-if="activeFlow.id"
                      type="button"
                      class="btn btn-ghost btn-xs"
                      style="color: #dc2626"
                      title="删除此图"
                      @click="removeDocFlowchart(activeFlow.id)"
                    >
                      <Trash2 :size="12" />
                    </button>
                  </div>
                </div>

                <InteractiveMermaid
                  v-if="activeFlow.mermaid_code"
                  :code="activeFlow.mermaid_code"
                  :nodeMeta="activeFlow.node_meta"
                  :title="activeFlow.title || activeFlow.topic"
                  :showAskAction="true"
                  :compact="true"
                  @node-click="onFlowNodeClick"
                  @ask-node="onAskFlowNode"
                />

                <div
                  v-else-if="activeFlow.fallback_markdown"
                  class="md-body flow-fallback-md"
                  v-html="renderFlowFallbackMd(activeFlow)"
                  @click="onFlowFallbackClick"
                ></div>
              </template>
            </div>

            <!-- Empty Guide -->
            <div v-else class="empty-cache-box">
              <GitBranch :size="24" color="#94a3b8" />
              <div class="ec-desc">选择或输入主题生成流程图</div>
            </div>
          </div>

          <!-- TAB 4: INLINE ASK-THIS-DOCUMENT CHAT -->
          <div v-else class="inline-chat-pane">
            <div v-if="chatConvId || chatMessages.length" class="ic-bar">
              <div class="ic-bar-ops">
                <button
                  v-if="chatConvId"
                  class="btn btn-ghost btn-xs"
                  title="在问答页继续此对话"
                  @click="emit('open-in-chat', chatConvId)"
                >
                  <ExternalLink :size="11" /> 去问答页
                </button>
                <button
                  v-if="chatMessages.length"
                  class="btn btn-ghost btn-xs"
                  title="新对话"
                  :disabled="chatSending"
                  @click="resetInlineChat"
                >
                  <RotateCcw :size="11" />
                </button>
              </div>
            </div>

            <div ref="chatScrollRef" class="ic-messages">
              <div v-if="!chatMessages.length && suggestedQuestions.length" class="ic-empty">
                <div class="ic-starters">
                  <button
                    v-for="q in suggestedQuestions"
                    :key="q"
                    class="q-suggest"
                    @click="sendInlineQuestion(q)"
                  >
                    <span>{{ q }}</span>
                    <ArrowUpRight :size="13" class="q-arr" />
                  </button>
                </div>
              </div>

              <!-- Messages -->
              <div
                v-for="(m, idx) in chatMessages"
                :key="idx"
                class="ic-msg"
                :class="m.role"
              >
                <div v-if="m.role === 'user'" class="ic-user-bubble">{{ m.content }}</div>
                <div v-else class="ic-ai-bubble">
                  <div v-if="m.streaming && !m.content" class="ic-thinking">
                    <span class="mini-spin"></span>
                    <span>{{ chatStatus || '正在检索...' }}</span>
                  </div>
                  <div
                    v-else
                    class="ic-md"
                    v-html="renderInlineAnswer(m)"
                    @click="onInlineMdClick($event, m, idx)"
                  ></div>

                  <!-- Clickable Jump-to-Page Citations (Referenced Only) -->
                  <div v-if="displayCitationsForMsg(m).length" class="ic-cits">
                    <button
                      v-for="(cit, cIdx) in displayCitationsForMsg(m)"
                      :key="`${cit.chunk_id}-${cIdx}`"
                      class="ic-cit-pill"
                      :title="`${cit.section_path || cit.locator_label}\n${cit.snippet}`"
                      @click="onClickCitation(cit, idx)"
                    >
                      <span class="ic-cit-no">[{{ cIdx + 1 }}]</span>
                      <span>{{ cit.locator_label || '定位' }}</span>
                    </button>
                  </div>

                  <div v-if="!m.streaming && m.content" class="ic-ai-foot">
                    <button class="btn btn-ghost btn-xs" @click="emit('clip-note', m)">
                      <BookmarkPlus :size="11" /> 收藏笔记
                    </button>
                  </div>
                </div>
              </div>
            </div>

            <div class="ic-composer">
              <textarea
                ref="chatInputRef"
                v-model="chatInput"
                class="ic-textarea"
                rows="2"
                placeholder="针对本文档提问...（Enter 发送，Shift+Enter 换行）"
                :disabled="chatSending"
                @keydown="onChatKeydown"
              ></textarea>
              <button
                class="btn btn-primary btn-sm ic-send"
                :disabled="chatSending || !chatInput.trim()"
                @click="sendInlineQuestion()"
              >
                <Send :size="13" />
              </button>
            </div>
          </div>
        </aside>
      </div>
    </div>
  </div>
</template>

<style scoped>
.reader-backdrop {
  position: fixed; inset: 0; z-index: 90; background: rgba(15, 23, 42, 0.56);
  display: flex; align-items: center; justify-content: center; padding: 16px;
  backdrop-filter: blur(3px);
}
.reader-backdrop.is-fs { padding: 0; }
.reader-modal {
  width: 94vw; height: 92vh; max-width: 1520px;
  display: flex; flex-direction: column; overflow: hidden;
  box-shadow: 0 24px 60px rgba(15, 23, 42, 0.28);
  transition: width 0.16s ease, height 0.16s ease, border-radius 0.16s ease;
}
.reader-modal.doc-only { width: 760px; max-width: 92vw; height: 84vh; }
.reader-modal.fullscreen,
.reader-modal:fullscreen {
  width: 100vw !important; height: 100vh !important; max-width: none !important;
  border-radius: 0 !important; border: none !important; box-shadow: none !important;
}

.reader-head {
  padding: 11px 16px; background: var(--bg-surface); border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-shrink: 0;
}
.rh-left { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1; }
.rh-title-wrap { min-width: 0; }
.rh-title { font-size: 14.5px; font-weight: 600; color: var(--text-main); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.rh-meta { font-size: 11.5px; color: var(--text-dim); display: flex; gap: 6px; margin-top: 1px; }
.rh-ops { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

.reader-body { flex: 1; display: flex; min-height: 0; overflow: hidden; background: var(--bg-canvas); }

.reader-left {
  position: relative; flex: 1; min-width: 0; display: flex; flex-direction: column;
  background: #525659; overflow: hidden;
}
.reader-left.md-bg { background: #ffffff; overflow-y: auto; }
.pdf-frame { flex: 1; width: 100%; height: 100%; border: none; background: #525659; }

.iframe-loading-mask {
  position: absolute; inset: 0; z-index: 5; background: #f8fafc;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 12px; text-align: center; padding: 24px;
}
.spinner-lg {
  width: 30px; height: 30px; border: 3px solid #dbeafe; border-top-color: var(--primary);
  border-radius: 50%; animation: spin 0.8s linear infinite;
}
.il-title { font-size: 14px; font-weight: 600; color: var(--text-main); }
.il-sub { font-size: 12.5px; color: var(--text-muted); max-width: 380px; line-height: 1.5; }

.jump-pill {
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%); z-index: 10;
  background: rgba(15, 23, 42, 0.86); color: #ffffff; padding: 5px 14px; border-radius: 999px;
  font-size: 12px; font-weight: 500; pointer-events: none; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
}
.hl-pill {
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%); z-index: 10;
  background: #fef08a; color: #713f12; border: 1px solid #facc15;
  padding: 4px 10px 4px 13px; border-radius: 999px; font-size: 12px; font-weight: 600;
  display: inline-flex; align-items: center; gap: 6px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.16);
}
.hl-pill-x {
  border: none; background: transparent; color: #854d0e; display: inline-flex; align-items: center;
  padding: 1px; border-radius: 999px;
}
.hl-pill-x:hover { background: rgba(133, 77, 14, 0.14); }

.md-article {
  max-width: 820px; width: 100%; margin: 0 auto; padding: 28px 36px;
  color: var(--text-body); font-size: 14px; line-height: 1.8;
}
.md-article :deep(h1), .md-article :deep(h2), .md-article :deep(h3) {
  color: var(--text-main); margin: 18px 0 8px;
}
.md-article :deep(table) { border-collapse: collapse; width: 100%; margin: 12px 0; }
.md-article :deep(th), .md-article :deep(td) { border: 1px solid var(--border); padding: 7px 10px; font-size: 13px; }
.md-article :deep(pre) { background: #f1f5f9; padding: 12px; border-radius: 8px; overflow-x: auto; }

.reader-right {
  width: 424px; flex-shrink: 0; background: var(--bg-surface); border-left: 1px solid var(--border);
  display: flex; flex-direction: column; min-height: 0;
}
.reader-right.full { width: 100%; border-left: none; }

.comp-tabs {
  display: flex; border-bottom: 1px solid var(--border); padding: 0 10px; background: var(--bg-subtle);
  flex-shrink: 0; gap: 2px;
}
.comp-tab {
  display: inline-flex; align-items: center; gap: 5px; padding: 11px 11px; border: none;
  border-bottom: 2px solid transparent; background: transparent; color: var(--text-muted);
  font-size: 12.8px; font-weight: 500; transition: all 0.14s; white-space: nowrap;
}
.comp-tab:hover { color: var(--text-main); }
.comp-tab.active { color: var(--primary); border-bottom-color: var(--primary); font-weight: 600; }
.tab-cnt {
  font-size: 10.5px; padding: 0 5px; border-radius: 999px; background: var(--bg-hover); color: var(--text-muted);
}
.comp-tab.active .tab-cnt { background: #dbeafe; color: var(--primary); }

.comp-scroll { flex: 1; overflow-y: auto; padding: 16px; }
.comp-loading, .comp-empty {
  padding: 48px 16px; text-align: center; color: var(--text-muted);
  display: flex; flex-direction: column; align-items: center; gap: 10px; font-size: 13px;
}
.spinner { width: 24px; height: 24px; border: 3px solid #dbeafe; border-top-color: var(--primary); border-radius: 50%; animation: spin 0.8s linear infinite; }
.spin-ico { animation: spin 0.9s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

/* Structured Scannable Summary Styles */
.summary-panel { display: flex; flex-direction: column; gap: 14px; }
.sp-head { display: flex; justify-content: space-between; align-items: center; }
.sp-label { font-size: 12px; font-weight: 600; color: var(--text-muted); display: flex; align-items: center; gap: 6px; }
.sp-sub-hint { font-size: 11px; font-weight: 400; color: var(--text-dim); }
.sp-block { display: flex; flex-direction: column; gap: 8px; padding-top: 6px; border-top: 1px solid #f1f5f9; }

.lead-card {
  background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
  border: 1px solid #bfdbfe; border-left: 3px solid var(--primary);
  border-radius: 9px; padding: 11px 13px;
  font-size: 13.5px; font-weight: 500; line-height: 1.65; color: var(--text-main);
}

.hl-section { display: flex; flex-direction: column; gap: 8px; }
.hl-list { display: flex; flex-direction: column; gap: 8px; }
.hl-item {
  background: var(--bg-subtle); border: 1px solid var(--border); border-radius: 9px;
  padding: 10px 12px; display: flex; flex-direction: column; gap: 5px;
}
.hl-badge {
  align-self: flex-start; font-size: 11px; font-weight: 600; color: var(--primary);
  background: #eff6ff; border: 1px solid #dbeafe; padding: 1px 8px; border-radius: 999px;
}
.hl-text { margin: 0; font-size: 12.8px; line-height: 1.65; color: var(--text-body); }

.terms-wrap { display: flex; flex-wrap: wrap; gap: 6px; }
.term-chip {
  padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border-strong);
  background: #ffffff; color: var(--text-body); font-size: 12px; font-weight: 500;
  transition: all 0.14s;
}
.term-chip:hover { border-color: var(--primary-border); background: var(--primary-soft); color: var(--primary); }
.qs-wrap { display: flex; flex-direction: column; gap: 7px; }
.q-suggest {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 8px;
  text-align: left; padding: 9px 12px; border-radius: 9px;
  border: 1px solid var(--primary-border); background: var(--primary-soft);
  color: var(--primary); font-size: 12.5px; line-height: 1.5; transition: background 0.14s;
}
.q-suggest:hover { background: #dbeafe; }
.q-arr { flex-shrink: 0; margin-top: 2px; opacity: 0.75; }

/* Visual Diagram Navigation */
.visual-nav { display: flex; flex-direction: column; gap: 12px; }
.vn-banner {
  padding: 8px 12px; border-radius: 8px; background: var(--bg-subtle); border: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  font-size: 12px; color: var(--text-body);
}
.vn-hint { font-size: 11px; color: var(--text-dim); }
.vn-list { display: flex; flex-direction: column; gap: 10px; }
.vn-card {
  border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
  background: var(--bg-surface); transition: border-color 0.14s, box-shadow 0.14s;
}
.vn-card.active { border-color: var(--primary); box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12); }
.vn-thumb-box {
  position: relative; background: #f8fafc; border-bottom: 1px solid var(--border);
  cursor: pointer; overflow: hidden;
}
.vn-thumb { width: 100%; height: 152px; object-fit: contain; display: block; background: #ffffff; }
.vn-page-pill {
  position: absolute; top: 8px; left: 8px; background: rgba(15, 23, 42, 0.78); color: #ffffff;
  font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
}
.vn-zoom-btn {
  position: absolute; top: 8px; right: 8px; width: 26px; height: 26px; border-radius: 7px;
  border: 1px solid rgba(15, 23, 42, 0.12); background: rgba(255, 255, 255, 0.92); color: var(--text-body);
  display: inline-flex; align-items: center; justify-content: center;
}
.vn-zoom-btn:hover { color: var(--primary); background: #ffffff; }
.vn-info { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
.vn-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.vn-title {
  font-size: 12.5px; font-weight: 600; color: var(--text-main);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1;
}
.vn-caption-wrap { border: 1px solid var(--border); border-radius: 8px; background: var(--bg-subtle); overflow: hidden; }
.vn-cap-toggle {
  width: 100%; padding: 6px 10px; border: none; background: transparent;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 11.5px; font-weight: 600; color: var(--primary);
}
.vn-caption-body {
  padding: 0 10px 10px; font-size: 12px; line-height: 1.65; color: var(--text-body);
  white-space: pre-wrap; max-height: 220px; overflow-y: auto;
}
.vn-actions { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

.empty-cache-box {
  padding: 28px 16px; border-radius: 10px; border: 1px dashed var(--border-strong); background: var(--bg-subtle);
  display: flex; flex-direction: column; align-items: center; text-align: center; gap: 10px;
}
.ec-title { font-size: 13.5px; font-weight: 600; color: var(--text-main); }
.ec-desc { font-size: 12px; color: var(--text-muted); line-height: 1.55; }

/* Inline Document Chat Tab */
.inline-chat-pane { flex: 1; display: flex; flex-direction: column; min-height: 0; }
.ic-bar {
  padding: 6px 12px; background: #f8fafc; border-bottom: 1px solid var(--border);
  display: flex; justify-content: flex-end; align-items: center; gap: 8px; flex-shrink: 0;
}
.ic-scope { font-size: 11px; color: var(--text-dim); }
.ic-bar-ops { display: flex; align-items: center; gap: 4px; }

.ic-messages {
  flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px;
}
.ic-empty { display: flex; flex-direction: column; gap: 8px; padding: 12px 4px; }
.ic-empty-title { font-size: 14px; font-weight: 600; color: var(--text-main); }
.ic-empty-sub { font-size: 12px; color: var(--text-muted); line-height: 1.55; }
.ic-starters { display: flex; flex-direction: column; gap: 7px; margin-top: 8px; }

.ic-msg { display: flex; flex-direction: column; }
.ic-msg.user { align-items: flex-end; }
.ic-msg.assistant { align-items: stretch; }
.ic-user-bubble {
  max-width: 88%; background: var(--primary); color: #ffffff;
  padding: 8px 12px; border-radius: 12px 12px 3px 12px;
  font-size: 13px; line-height: 1.55; word-break: break-word;
}
.ic-ai-bubble {
  background: var(--bg-subtle); border: 1px solid var(--border);
  border-radius: 11px; padding: 11px 13px; display: flex; flex-direction: column; gap: 8px;
}
.ic-thinking {
  display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--text-muted);
}
.mini-spin {
  width: 14px; height: 14px; border: 2px solid #dbeafe; border-top-color: var(--primary);
  border-radius: 50%; animation: spin 0.8s linear infinite; flex-shrink: 0;
}
.ic-md { font-size: 13px; line-height: 1.7; color: var(--text-body); word-break: break-word; }
.ic-md :deep(p) { margin: 0 0 8px; }
.ic-md :deep(p:last-child) { margin-bottom: 0; }
.ic-md :deep(ul), .ic-md :deep(ol) { margin: 4px 0 8px; padding-left: 18px; }
.ic-md :deep(li) { margin-bottom: 4px; }
.ic-md :deep(code) { background: #e2e8f0; padding: 1px 4px; border-radius: 4px; font-size: 12px; }
.ic-md :deep(table) { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 12px; }
.ic-md :deep(th), .ic-md :deep(td) { border: 1px solid var(--border); padding: 4px 7px; }
.ic-md :deep(.inline-cite-btn) {
  display: inline-flex; align-items: center; padding: 0 6px; margin: 0 2px;
  border-radius: 999px; border: 1px solid #bfdbfe; background: #eff6ff; color: var(--primary);
  font-size: 11px; font-weight: 600; line-height: 1.55; vertical-align: baseline; cursor: pointer;
  transition: background 0.14s, border-color 0.14s;
}
.ic-md :deep(.inline-cite-btn:hover) { background: #dbeafe; border-color: #93c5fd; }

.ic-cits { display: flex; flex-wrap: wrap; gap: 5px; padding-top: 4px; border-top: 1px dashed var(--border); }
.ic-cit-pill {
  display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 999px;
  border: 1px solid #bfdbfe; background: #eff6ff; color: var(--primary); font-size: 11px; font-weight: 500;
  transition: background 0.14s;
}
.ic-cit-pill:hover { background: #dbeafe; }
.ic-cit-no { font-weight: 700; }
.ic-ai-foot { display: flex; justify-content: flex-end; }

.ic-composer {
  padding: 10px 12px; border-top: 1px solid var(--border); background: var(--bg-surface);
  display: flex; align-items: flex-end; gap: 8px; flex-shrink: 0;
}
.ic-textarea {
  flex: 1; resize: none; border: 1px solid var(--border-strong); border-radius: 9px;
  padding: 8px 10px; font-size: 12.8px; line-height: 1.5; font-family: inherit;
  background: var(--bg-subtle); color: var(--text-main); outline: none;
}
.ic-textarea:focus { border-color: var(--primary); background: #ffffff; }
.ic-send { height: 34px; width: 38px; padding: 0; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; }

/* Inline Interactive Flowchart Tab */
.flow-tab-scroll { display: flex; flex-direction: column; gap: 12px; }
.flow-composer-card {
  padding: 12px; border-radius: 10px; background: var(--bg-subtle); border: 1px solid var(--border);
  display: flex; flex-direction: column; gap: 9px;
}
.fc-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.fc-title { display: inline-flex; align-items: center; gap: 5px; font-size: 12.5px; font-weight: 600; color: var(--text-main); }
.fc-topics-loading { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-muted); padding: 4px 0; }
.fc-topics { display: flex; flex-wrap: wrap; gap: 6px; }
.fc-topic-chip {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 999px; font-size: 11.5px;
  border: 1px solid var(--border-strong); background: #ffffff; color: var(--text-body);
  transition: all 0.14s;
}
.fc-topic-chip:hover:not(:disabled) { border-color: var(--primary); color: var(--primary); background: var(--primary-soft); }
.fc-topic-chip.active { background: var(--primary); border-color: var(--primary); color: #ffffff; font-weight: 500; }
.fc-topic-chip:disabled { opacity: 0.5; cursor: not-allowed; }
.fc-dot { width: 6px; height: 6px; border-radius: 50%; background: #16a34a; flex-shrink: 0; }
.fc-topic-chip.active .fc-dot { background: #86efac; }

.fc-input-row { display: flex; align-items: center; gap: 6px; }
.fc-input { flex: 1; padding: 6px 9px; font-size: 12px; min-width: 0; }
.fc-dir-select { padding: 5px 7px; font-size: 12px; border-radius: 7px; }

.flow-err-banner {
  padding: 8px 11px; border-radius: 8px; background: var(--danger-bg); color: var(--danger); font-size: 12px;
}
.flow-history-bar { display: flex; flex-wrap: wrap; gap: 6px; }
.fh-pill {
  display: inline-flex; align-items: center; gap: 5px; max-width: 100%;
  padding: 3px 9px; border-radius: 999px; font-size: 11.5px;
  border: 1px solid var(--border); background: #ffffff; color: var(--text-muted);
}
.fh-pill:hover { border-color: var(--primary-border); color: var(--primary); }
.fh-pill.active { border-color: var(--primary); background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.fh-txt { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 180px; }
.fh-del { font-size: 13px; line-height: 1; opacity: 0.6; padding: 0 2px; }
.fh-del:hover { opacity: 1; color: var(--danger); }

.flow-gen-box {
  padding: 30px 16px; border-radius: 10px; border: 1px dashed var(--primary-border);
  background: #f8fbff; display: flex; flex-direction: column; align-items: center; text-align: center; gap: 8px;
}
.fg-title { font-size: 13px; font-weight: 600; color: var(--text-main); }
.fg-sub { font-size: 11.5px; color: var(--text-muted); }

.flow-active-card { display: flex; flex-direction: column; gap: 10px; }
.flow-warn-box {
  padding: 12px 14px; border-radius: 9px; background: var(--warn-bg); color: var(--warn);
  border: 1px solid #fde68a; font-size: 12.5px; line-height: 1.55;
}
.fa-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; }
.fa-title-wrap { min-width: 0; flex: 1; }
.fa-title { font-size: 13.5px; font-weight: 700; color: var(--text-main); }
.fa-sub { font-size: 11px; color: var(--text-dim); margin-top: 2px; }
.fa-ops { display: flex; align-items: center; gap: 4px; flex-shrink: 0; }
.flow-fallback-md { padding: 12px; border-radius: 9px; border: 1px solid var(--border); background: #ffffff; }
</style>
