<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  MessageSquareText, FolderKanban, Sparkles, BarChart3, Settings, Layers,
  PanelLeftClose, PanelLeftOpen,
} from 'lucide-vue-next'
import LibraryView from './components/LibraryView.vue'
import ChatView from './components/ChatView.vue'
import StudioView from './components/StudioView.vue'
import OverviewView from './components/OverviewView.vue'
import SettingsView from './components/SettingsView.vue'
import DocumentReaderModal from './components/DocumentReaderModal.vue'
import {
  api, streamChat, streamGenerateTemplateNote,
  type ChatMessage, type CitationItem, type ConversationItem, type DocumentItem,
  type FeishuWorkerStatus, type FeedbackListResponse, type FeedbackSourceFilter, type FolderNode,
  type IngestionSettings, type ModelsSettingsBundle, type NoteItem,
} from './api'

type NavPage = 'library' | 'chat' | 'studio' | 'overview' | 'settings'
const activePage = ref<NavPage>('library')
const navCollapsed = ref(typeof window !== 'undefined' && localStorage.getItem('mesrag_nav_collapsed') === '1')

function toggleNavCollapsed() {
  navCollapsed.value = !navCollapsed.value
  try {
    localStorage.setItem('mesrag_nav_collapsed', navCollapsed.value ? '1' : '0')
  } catch {
    // ignore storage errors
  }
}

const tree = ref<FolderNode | null>(null)
const documents = ref<DocumentItem[]>([])
const selectedDocIds = ref<string[]>([])
const docsLoading = ref(false)
const uploading = ref(false)
const uploadPct = ref(0)

// Unified Split-Screen Document Reader State
const readerDoc = ref<DocumentItem | null>(null)
const readerInitialPage = ref<number | null>(null)
const readerInitialChunkId = ref<number | null>(null)
const readerHighlightQuery = ref('')
const readerHighlightAnswer = ref('')
const readerInitialTab = ref<'summary' | 'pages' | 'flow' | 'chat'>('summary')
const readerPreview = ref<any | null>(null)
const readerPreviewLoading = ref(false)
let readerPreviewAbort: AbortController | null = null
const readerPages = ref<any[]>([])
const readerPagesLoading = ref(false)
const renderingPages = ref(false)
const busyAction = ref(false)

const ingestSettings = ref<IngestionSettings>({
  auto_vlm_enabled: true,
  auto_render_pages: true,
  auto_generate_summary: true,
  vlm_budget_limit: 10,
})
const modelSettings = ref<ModelsSettingsBundle | null>(null)
const savingSettings = ref(false)
const savingModelSettings = ref(false)

const conversations = ref<ConversationItem[]>([])
const activeConvId = ref<string | null>(null)
const messages = ref<ChatMessage[]>([])
const sending = ref(false)
const statusHint = ref('')

const notes = ref<NoteItem[]>([])
const streamingNote = ref<{
  template: string
  title: string
  stage: string
  statusMessage: string
  content: string
  citations: CitationItem[]
  matchedDocs: number
  matchedChunks: number
  startedAt: number
} | null>(null)
const latestNoteId = ref<string | null>(null)
const quizResult = ref<any | null>(null)

const obsData = ref<any>(null)
const feishuStatus = computed<FeishuWorkerStatus | null>(() => obsData.value?.feishu ?? null)
const tasks = ref<any[]>([])
const feedbackData = ref<FeedbackListResponse | null>(null)
const feedbackSource = ref<FeedbackSourceFilter>('all')
const lightboxUrl = ref<string | null>(null)
const toast = ref('')

const selectedDocs = computed(() => documents.value.filter((d) => selectedDocIds.value.includes(d.id)))

function showToast(msg: string) {
  toast.value = msg
  setTimeout(() => {
    if (toast.value === msg) toast.value = ''
  }, 3800)
}

async function loadTree() {
  docsLoading.value = true
  try {
    const res = await api.getDocumentTree()
    tree.value = res.tree
    documents.value = res.documents
  } finally {
    docsLoading.value = false
  }
}

async function handleActivateDocVersion(docId: string) {
  try {
    const res = await api.activateDocumentVersion(docId)
    showToast(`已切换《${res.file_name}》生效版本为 v${res.version}`)
    await loadTree()
  } catch (e: any) {
    showToast(`版本切换失败：${e.message}`)
  }
}

async function handleSubmitFeedback(payload: {
  msg: ChatMessage
  question: string
  rating: number
  reason_tag: string
  comment: string
}) {
  try {
    await api.submitFeedback({
      message_id: payload.msg.id || null,
      conversation_id: activeConvId.value,
      rating: payload.rating,
      reason_tag: payload.reason_tag,
      comment: payload.comment,
      question: payload.question,
      rewritten_query: payload.msg.rewritten_query,
      answer_snapshot: payload.msg.content,
      citations: payload.msg.citations || [],
      diagnostics: payload.msg.diagnostics || {},
    })
    payload.msg.feedback = {
      rating: payload.rating,
      reason_tag: payload.reason_tag,
      comment: payload.comment,
    }
    showToast(payload.rating > 0 ? '已记录反馈' : '反馈已保存')
    loadOverview()
  } catch (e: any) {
    showToast(`反馈提交失败：${e.message}`)
  }
}

async function loadSettings() {
  const [res, mRes] = await Promise.all([api.getSettings(), api.getModelSettings()])
  ingestSettings.value = res.ingestion
  modelSettings.value = mRes
}

async function handleSaveSettings(payload: IngestionSettings) {
  savingSettings.value = true
  try {
    const res = await api.updateSettings(payload)
    ingestSettings.value = res.ingestion
    showToast('解析设置已保存')
  } catch (e: any) {
    showToast(`保存失败：${e.message}`)
  } finally {
    savingSettings.value = false
  }
}

async function handleSaveModelSettings(payload: ModelsSettingsBundle) {
  savingModelSettings.value = true
  try {
    const res = await api.updateModelSettings(payload)
    modelSettings.value = res
    showToast('模型配置已保存')
  } catch (e: any) {
    showToast(`保存失败：${e.message}`)
  } finally {
    savingModelSettings.value = false
  }
}

async function loadStudio() {
  const nRes = await api.listNotes()
  notes.value = nRes.notes
}

async function loadConversations() {
  const res = await api.listConversations()
  conversations.value = res.conversations
}

async function loadOverview(sourceOverride?: FeedbackSourceFilter) {
  if (sourceOverride) feedbackSource.value = sourceOverride
  const sourceParam = feedbackSource.value === 'all' ? undefined : feedbackSource.value
  const [o, t, fb] = await Promise.all([api.getObservability(), api.listTasks(), api.listFeedback(50, sourceParam)])
  obsData.value = o
  tasks.value = t.tasks
  feedbackData.value = fb
}

async function handleFeedbackSourceChange(source: FeedbackSourceFilter) {
  feedbackSource.value = source
  await loadOverview(source)
}

async function handleRetryTask(jobId: string) {
  try {
    const res = await api.retryTask(jobId)
    showToast(
      res.warning
        ? `已提交重试：${res.file_name}（${res.warning}）`
        : `已重新加入解析队列：${res.file_name}`,
    )
    await loadOverview()
  } catch (e: any) {
    showToast(`重试失败：${e.message}`)
  }
}

async function handleRetryAllFailed() {
  try {
    const res = await api.retryFailedTasks()
    if (res.retried > 0) {
      const skipMsg = res.skipped?.length ? `（${res.skipped.length} 个跳过）` : ''
      const warnMsg = res.warning ? `（${res.warning}）` : ''
      const prefix = res.degraded || res.warning ? '已提交重试' : '已重新入队'
      showToast(`${prefix} ${res.retried} 个失败任务${skipMsg}${warnMsg}`)
    } else if (res.skipped?.length) {
      showToast(`未能重试：${res.skipped[0].reason}`)
    } else {
      showToast('当前没有失败的任务')
    }
    await loadOverview()
  } catch (e: any) {
    showToast(`批量重试失败：${e.message}`)
  }
}

async function handleUploadEntries(payload: {
  entries: Array<{ file: File; relativePath: string }>
  targetFolder: string
}) {
  uploading.value = true
  uploadPct.value = 0
  try {
    const res = await api.uploadFiles(payload.entries, payload.targetFolder, (pct) => {
      uploadPct.value = pct
    })
    showToast(
      res.warning
        ? `已上传 ${res.accepted} 份文档（提示：${res.warning}）`
        : `已上传 ${res.accepted} 份文档`,
    )
    await Promise.all([loadTree(), loadOverview()])
    setTimeout(() => {
      loadTree()
      loadOverview()
    }, 5000)
  } catch (e: any) {
    showToast(`上传失败：${e.message}`)
  } finally {
    uploading.value = false
    uploadPct.value = 0
  }
}

function handleCloseReader() {
  if (readerPreviewAbort) {
    readerPreviewAbort.abort()
    readerPreviewAbort = null
  }
  readerDoc.value = null
  readerInitialPage.value = null
  readerInitialChunkId.value = null
  readerHighlightQuery.value = ''
  readerHighlightAnswer.value = ''
  readerPreview.value = null
  readerPreviewLoading.value = false
  readerPages.value = []
  readerPagesLoading.value = false
}

async function fetchReaderPreview(doc: DocumentItem, refresh = false) {
  if (readerPreviewAbort) readerPreviewAbort.abort()
  readerPreviewAbort = new AbortController()
  readerPreviewLoading.value = true
  try {
    const res = await api.getPreview(doc.id, refresh, readerPreviewAbort.signal)
    if (readerDoc.value?.id === doc.id) {
      readerPreview.value = res.preview
    }
  } catch (e: any) {
    if (e?.name !== 'AbortError') {
      showToast(`摘要加载失败：${e.message}`)
    }
  } finally {
    if (readerDoc.value?.id === doc.id) {
      readerPreviewLoading.value = false
    }
  }
}

async function fetchReaderPages(doc: DocumentItem) {
  if (doc.file_ext !== '.pdf' && doc.file_ext !== '.pptx') {
    readerPages.value = []
    return
  }
  readerPagesLoading.value = true
  try {
    const res = await api.getDocPages(doc.id)
    if (readerDoc.value?.id === doc.id) {
      readerPages.value = res.pages
    }
  } finally {
    if (readerDoc.value?.id === doc.id) {
      readerPagesLoading.value = false
    }
  }
}

function handleOpenReader(payload: {
  doc: DocumentItem
  page?: number
  chunkId?: number
  query?: string
  answer?: string
  tab?: 'summary' | 'pages' | 'flow' | 'chat'
}) {
  readerDoc.value = payload.doc
  readerInitialPage.value = payload.page || null
  readerInitialChunkId.value = payload.chunkId || null
  readerHighlightQuery.value = payload.query || ''
  readerHighlightAnswer.value = payload.answer || ''
  readerInitialTab.value = payload.tab || 'summary'
  readerPreview.value = null
  readerPages.value = []
  if (payload.doc.status === 'ready') {
    fetchReaderPreview(payload.doc, false)
  }
  fetchReaderPages(payload.doc)
}

function handleOpenCitation(payload: {
  docId?: string
  docName?: string
  docHint?: string
  page?: number
  chunkId?: number
  query?: string
  answer?: string
}) {
  let existing = payload.docId ? documents.value.find((d) => d.id === payload.docId) : undefined
  if (!existing && (payload.docHint || payload.docName)) {
    const norm = (s: string) => s.toLowerCase().replace(/\s+/g, '').replace(/\.(pdf|pptx?|docx?|md)$/i, '')
    const target = norm(payload.docHint || payload.docName || '')
    if (target) {
      existing = documents.value.find((d) => {
        const dn = norm(d.file_name)
        return dn === target || dn.includes(target) || target.includes(dn)
      })
    }
  }
  if (!existing && !payload.docId) {
    showToast(`未在资料库中找到匹配文档：${payload.docHint || payload.docName || '未知文档'}`)
    return
  }
  const resolvedName = existing?.file_name || payload.docName || payload.docHint || '文档预览'
  const extMatch = resolvedName.match(/(\.[^.]+)$/)
  const doc: DocumentItem = existing || {
    id: payload.docId!,
    file_name: resolvedName,
    rel_path: resolvedName,
    folder_path: '',
    category: '',
    file_ext: extMatch ? extMatch[1].toLowerCase() : '.pdf',
    file_size_bytes: 0,
    page_count: 0,
    status: 'ready',
    error_message: null,
    vlm_pages_used: 0,
    chunk_count: 0,
    has_preview: false,
    has_source_file: true,
    rendered_pages_count: 0,
    created_at: '',
  }
  handleOpenReader({
    doc,
    page: payload.page,
    chunkId: payload.chunkId || undefined,
    query: payload.query,
    answer: payload.answer,
    tab: 'summary',
  })
}

function handleToggleReaderSelect() {
  if (!readerDoc.value) return
  const id = readerDoc.value.id
  const set = new Set(selectedDocIds.value)
  if (set.has(id)) set.delete(id)
  else set.add(id)
  selectedDocIds.value = Array.from(set)
}

async function handleOpenReaderConvInChat(convId: string) {
  if (readerDoc.value && readerDoc.value.status === 'ready' && !selectedDocIds.value.includes(readerDoc.value.id)) {
    selectedDocIds.value = [...selectedDocIds.value, readerDoc.value.id]
  }
  handleCloseReader()
  activePage.value = 'chat'
  await loadConversations()
  await handleSwitchConversation(convId)
}

async function handleRenderReaderPages() {
  if (!readerDoc.value) return
  const doc = readerDoc.value
  renderingPages.value = true
  try {
    const res = await api.refreshDiagrams(doc.id)
    const sec = (((res.render_ms || 0) + (res.vlm_ms || 0)) / 1000).toFixed(1)
    showToast(`已识别 ${res.total_vlm_pages} 页图示（${sec}s）`)
    await fetchReaderPages(doc)
    await loadTree()
  } catch (e: any) {
    showToast(`图示识别失败：${e.message}`)
  } finally {
    renderingPages.value = false
  }
}

async function handleRunDocVlm(doc: DocumentItem) {
  busyAction.value = true
  try {
    const res = await api.runDocVlm(doc.id)
    showToast(
      res.warning
        ? `已提交《${doc.file_name}》图示识别（${res.warning}）`
        : `已启动《${doc.file_name}》图示识别`,
    )
    await loadOverview()
  } catch (e: any) {
    showToast(`启动失败：${e.message}`)
  } finally {
    busyAction.value = false
  }
}

async function handleReaderManualVlm(pageNo: number) {
  if (!readerDoc.value) return
  const doc = readerDoc.value
  busyAction.value = true
  try {
    await api.manualVlmPage(doc.id, pageNo)
    showToast(`第 ${pageNo} 页图示已解读并加入检索`)
    await fetchReaderPages(doc)
    await loadTree()
  } catch (e: any) {
    showToast(`解析失败：${e.message}`)
  } finally {
    busyAction.value = false
  }
}

async function handleDeleteDoc(doc: DocumentItem) {
  if (!confirm(`确认删除《${doc.file_name}》？删除后相关索引也会一并移除。`)) return
  await api.deleteDocument(doc.id)
  selectedDocIds.value = selectedDocIds.value.filter((id) => id !== doc.id)
  if (readerDoc.value?.id === doc.id) handleCloseReader()
  showToast(`已删除：${doc.file_name}`)
  await loadTree()
}

async function handleNewConversation() {
  const c = await api.createConversation('新对话')
  activeConvId.value = c.id
  messages.value = []
  await loadConversations()
}

async function handleSwitchConversation(id: string) {
  activeConvId.value = id
  const res = await api.getMessages(id)
  messages.value = res.messages
}

async function handleSendQuestion(question: string) {
  activePage.value = 'chat'
  if (!activeConvId.value) {
    const c = await api.createConversation(question.slice(0, 36))
    activeConvId.value = c.id
    await loadConversations()
  }

  const history = messages.value
    .filter((m) => !m.streaming)
    .slice(-6)
    .map((m) => ({ role: m.role, content: m.content }))

  messages.value.push({ role: 'user', content: question })
  messages.value.push({ role: 'assistant', content: '', streaming: true })
  const reactiveRef = messages.value[messages.value.length - 1]

  sending.value = true
  statusHint.value = '正在检索相关资料...'

  await streamChat(
    {
      question,
      conversation_id: activeConvId.value,
      history,
      doc_ids: selectedDocIds.value,
      retrieval_mode: 'hybrid',
      use_rerank: true,
    },
    {
      onStatus(d) {
        if (d.stage === 'rewriting') statusHint.value = '正在改写问题...'
        else if (d.stage === 'verifying') statusHint.value = '正在核对原文证据...'
        else statusHint.value = '正在检索文档...'
      },
      onMeta(d) {
        statusHint.value = ''
        reactiveRef.rewritten_query = d.rewritten_query
        reactiveRef.citations = d.citations || []
        reactiveRef.diagnostics = d.diagnostics
      },
      onDelta(text) {
        reactiveRef.content += text
      },
      onDone(d) {
        reactiveRef.streaming = false
        if (d.message_id) reactiveRef.id = d.message_id
        reactiveRef.content = d.answer || reactiveRef.content
        reactiveRef.rejected = d.rejected
        reactiveRef.reject_stage = d.reject_stage
        if (Array.isArray(d.citations)) reactiveRef.citations = d.citations
        reactiveRef.diagnostics = d.diagnostics
        sending.value = false
        statusHint.value = ''
        loadConversations()
      },
      onError(err) {
        reactiveRef.streaming = false
        reactiveRef.content = `请求异常：${err}`
        sending.value = false
        statusHint.value = ''
      },
    },
  )
}

async function handleClipNote(msg: ChatMessage) {
  const title = (msg.rewritten_query || '问答收藏笔记').slice(0, 36)
  await api.saveNote({
    title,
    note_type: 'chat_clip',
    content_md: msg.content,
    structured_json: msg.citations?.length ? { citations: msg.citations } : undefined,
    source_doc_ids: selectedDocIds.value,
  })
  showToast('已收藏到笔记')
  await loadStudio()
}

async function handleGenerateTemplateNote(payload: { template: string; topic: string }) {
  if (busyAction.value || streamingNote.value) return
  const tplNames: Record<string, string> = {
    glossary: '核心术语表',
    interface_table: '跨系统接口对照表',
    chapter_note: '章节重点笔记',
  }
  const baseTitle = tplNames[payload.template] || '模板笔记'
  const topic = payload.topic.trim()

  busyAction.value = true
  streamingNote.value = {
    template: payload.template,
    title: topic ? `${baseTitle} - ${topic.slice(0, 24)}` : baseTitle,
    stage: 'retrieving',
    statusMessage: '检索相关资料...',
    content: '',
    citations: [],
    matchedDocs: 0,
    matchedChunks: 0,
    startedAt: Date.now(),
  }

  let finishedOk = false
  try {
    await streamGenerateTemplateNote(
      {
        template_type: payload.template,
        doc_ids: selectedDocIds.value,
        custom_topic: topic,
      },
      {
        onStatus(d) {
          if (!streamingNote.value) return
          streamingNote.value.stage = d.stage || streamingNote.value.stage
          if (d.message) streamingNote.value.statusMessage = d.message
          if (d.title) streamingNote.value.title = d.title
        },
        onMeta(d) {
          if (!streamingNote.value) return
          if (d.title) streamingNote.value.title = d.title
          streamingNote.value.citations = d.citations || []
          streamingNote.value.matchedDocs = d.matched_docs || 0
          streamingNote.value.matchedChunks = d.matched_chunks || 0
        },
        onDelta(text) {
          if (!streamingNote.value) return
          streamingNote.value.content += text
        },
        onDone(saved) {
          finishedOk = true
          notes.value = [saved, ...notes.value.filter((n) => n.id !== saved.id)]
          latestNoteId.value = saved.id
          streamingNote.value = null
          showToast('笔记已生成并保存')
        },
        onError(err) {
          streamingNote.value = null
          showToast(`生成失败：${err}`)
        },
      },
    )
    if (finishedOk) {
      await loadStudio()
    }
  } catch (e: any) {
    streamingNote.value = null
    showToast(`生成失败：${e.message}`)
  } finally {
    streamingNote.value = null
    busyAction.value = false
  }
}

async function handleDeleteNote(id: string) {
  await api.deleteNote(id)
  await loadStudio()
}

async function handleReaderNoteSaved(title: string) {
  showToast(`已收藏流程图《${title}》到笔记`)
  await loadStudio()
}

async function handleGenerateQuiz(payload: { topic: string; count: number }) {
  busyAction.value = true
  try {
    quizResult.value = await api.generateQuiz(payload.topic, selectedDocIds.value, payload.count)
    await loadStudio()
  } catch (e: any) {
    showToast(`出题失败：${e.message}`)
  } finally {
    busyAction.value = false
  }
}

function switchPage(p: NavPage) {
  activePage.value = p
  if (p === 'overview') loadOverview()
  if (p === 'studio') loadStudio()
  if (p === 'settings') loadSettings()
}

onMounted(async () => {
  await Promise.all([loadTree(), loadSettings(), loadConversations(), loadStudio(), loadOverview()])
  const urlConvId = new URLSearchParams(window.location.search).get('conversation_id')
  if (urlConvId) {
    activePage.value = 'chat'
    try {
      await handleSwitchConversation(urlConvId)
    } catch (e: any) {
      showToast(`打开会话失败：${e.message}`)
    }
  }
})
</script>

<template>
  <div class="app-layout">
    <!-- Left Primary Navigation Menu (Collapsible) -->
    <nav class="main-nav" :class="{ collapsed: navCollapsed }">
      <div class="nav-brand">
        <div class="brand-logo" :title="navCollapsed ? '智造知识库' : undefined">
          <Layers :size="18" color="#ffffff" />
        </div>
        <div v-if="!navCollapsed" class="brand-text">
          <div class="brand-title">智造知识库</div>
        </div>
      </div>

      <div class="nav-menu">
        <button
          class="nav-item"
          :class="{ active: activePage === 'library' }"
          :title="navCollapsed ? `资料库 (${documents.filter((d) => d.status === 'ready').length})` : undefined"
          @click="switchPage('library')"
        >
          <FolderKanban :size="17" />
          <span v-if="!navCollapsed" class="nav-label">资料库</span>
          <span v-if="!navCollapsed" class="nav-badge">{{ documents.filter((d) => d.status === 'ready').length }}</span>
        </button>

        <button
          class="nav-item"
          :class="{ active: activePage === 'chat' }"
          :title="navCollapsed ? '知识问答' : undefined"
          @click="switchPage('chat')"
        >
          <MessageSquareText :size="17" />
          <span v-if="!navCollapsed" class="nav-label">知识问答</span>
        </button>

        <button
          class="nav-item"
          :class="{ active: activePage === 'studio' }"
          :title="navCollapsed ? `学习工作台${notes.length ? ` (${notes.length})` : ''}` : undefined"
          @click="switchPage('studio')"
        >
          <Sparkles :size="17" />
          <span v-if="!navCollapsed" class="nav-label">学习工作台</span>
          <span v-if="!navCollapsed && notes.length" class="nav-badge">{{ notes.length }}</span>
        </button>

        <button
          class="nav-item"
          :class="{ active: activePage === 'overview' }"
          :title="navCollapsed ? '概览与监控' : undefined"
          @click="switchPage('overview')"
        >
          <BarChart3 :size="17" />
          <span v-if="!navCollapsed" class="nav-label">概览与监控</span>
        </button>

        <button
          class="nav-item"
          :class="{ active: activePage === 'settings' }"
          :title="navCollapsed ? '系统设置' : undefined"
          @click="switchPage('settings')"
        >
          <Settings :size="17" />
          <span v-if="!navCollapsed" class="nav-label">系统设置</span>
        </button>
      </div>

      <div class="nav-footer">
        <template v-if="selectedDocs.length">
          <div v-if="!navCollapsed" class="scope-box">
            <div class="scope-box-title">已选 {{ selectedDocs.length }} 份对话文档</div>
            <div class="scope-mini-list">
              <div v-for="sd in selectedDocs.slice(0, 3)" :key="sd.id" class="scope-mini-item" :title="sd.file_name">
                {{ sd.file_name }}
              </div>
              <div v-if="selectedDocs.length > 3" class="scope-mini-more">等共 {{ selectedDocs.length }} 份...</div>
            </div>
            <button class="btn btn-primary btn-xs" style="width: 100%" @click="switchPage('chat')">
              基于所选去提问
            </button>
          </div>
          <button
            v-else
            class="scope-pill-collapsed"
            :title="`已选 ${selectedDocs.length} 份对话文档，点击基于所选去提问`"
            @click="switchPage('chat')"
          >
            <MessageSquareText :size="16" />
            <span class="scope-pill-cnt">{{ selectedDocs.length }}</span>
          </button>
        </template>

        <button
          class="nav-toggle-bottom"
          :title="navCollapsed ? '展开左侧栏' : '收起左侧栏'"
          @click="toggleNavCollapsed"
        >
          <PanelLeftOpen v-if="navCollapsed" :size="17" />
          <PanelLeftClose v-else :size="17" />
          <span v-if="!navCollapsed">收起侧栏</span>
        </button>
      </div>
    </nav>

    <!-- Active View Area -->
    <main class="main-stage">
      <LibraryView
        v-if="activePage === 'library'"
        :tree="tree"
        :documents="documents"
        v-model:selectedDocIds="selectedDocIds"
        :loading="docsLoading"
        :uploading="uploading"
        :uploadPct="uploadPct"
        :busyAction="busyAction"
        @refresh="loadTree"
        @upload-entries="handleUploadEntries"
        @open-reader="handleOpenReader"
        @run-doc-vlm="handleRunDocVlm"
        @delete-doc="handleDeleteDoc"
        @activate-doc-version="handleActivateDocVersion"
        @ask-with-selected="switchPage('chat')"
        @open-settings="switchPage('settings')"
      />

      <ChatView
        v-else-if="activePage === 'chat'"
        :messages="messages"
        :conversations="conversations"
        :activeConvId="activeConvId"
        :sending="sending"
        :statusHint="statusHint"
        :allDocuments="documents"
        v-model:selectedDocIds="selectedDocIds"
        @submit-feedback="handleSubmitFeedback"
        @send="handleSendQuestion"
        @clip-note="handleClipNote"
        @new-conversation="handleNewConversation"
        @switch-conversation="handleSwitchConversation"
        @go-library="switchPage('library')"
        @open-lightbox="lightboxUrl = $event"
        @open-citation="handleOpenCitation"
      />

      <StudioView
        v-else-if="activePage === 'studio'"
        :notes="notes"
        :selectedDocs="selectedDocs"
        :busy="busyAction"
        :streamingNote="streamingNote"
        :latestNoteId="latestNoteId"
        :quizResult="quizResult"
        @generate-template-note="handleGenerateTemplateNote"
        @delete-note="handleDeleteNote"
        @generate-quiz="handleGenerateQuiz"
        @go-library="switchPage('library')"
        @open-citation="handleOpenCitation"
      />

      <OverviewView
        v-else-if="activePage === 'overview'"
        :documents="documents"
        :obsData="obsData"
        :tasks="tasks"
        :feedbackData="feedbackData"
        :feedbackSource="feedbackSource"
        :feishuStatus="feishuStatus"
        @refresh="loadOverview(); loadTree()"
        @retry-task="handleRetryTask"
        @retry-all-failed="handleRetryAllFailed"
        @feedback-source-change="handleFeedbackSourceChange"
      />

      <SettingsView
        v-else
        :settings="ingestSettings"
        :modelSettings="modelSettings"
        :saving="savingSettings"
        :savingModels="savingModelSettings"
        @save="handleSaveSettings"
        @save-models="handleSaveModelSettings"
      />
    </main>

    <!-- Toast Notification -->
    <div v-if="toast" class="toast">{{ toast }}</div>

    <!-- Image Lightbox -->
    <div v-if="lightboxUrl" class="lightbox" @click="lightboxUrl = null">
      <img :src="lightboxUrl" class="lightbox-img" @click.stop />
    </div>

    <!-- Unified Split-Screen Document Reader (PDF/PPTX/DOCX + Summary + Visual Nav + Inline Chat) -->
    <DocumentReaderModal
      v-if="readerDoc"
      :doc="readerDoc"
      :initialPage="readerInitialPage"
      :initialChunkId="readerInitialChunkId"
      :initialHighlightQuery="readerHighlightQuery"
      :initialHighlightAnswer="readerHighlightAnswer"
      :initialTab="readerInitialTab"
      :isSelected="selectedDocIds.includes(readerDoc.id)"
      :preview="readerPreview"
      :previewLoading="readerPreviewLoading"
      :pages="readerPages"
      :pagesLoading="readerPagesLoading"
      :renderingPages="renderingPages"
      :busyAction="busyAction"
      @close="handleCloseReader"
      @toggle-select="handleToggleReaderSelect"
      @refresh-preview="fetchReaderPreview(readerDoc, true)"
      @render-pages="handleRenderReaderPages"
      @manual-vlm="handleReaderManualVlm"
      @open-lightbox="lightboxUrl = $event"
      @conversation-updated="loadConversations"
      @open-in-chat="handleOpenReaderConvInChat"
      @clip-note="handleClipNote"
      @note-saved="handleReaderNoteSaved"
    />
  </div>
</template>

<style scoped>
.app-layout { display: flex; height: 100vh; overflow: hidden; background: var(--bg-canvas); }
.main-nav {
  width: 214px; flex-shrink: 0; background: var(--bg-surface); border-right: 1px solid var(--border);
  display: flex; flex-direction: column; padding: 14px 10px;
  transition: width 0.2s cubic-bezier(0.4, 0, 0.2, 1), padding 0.2s ease;
}
.main-nav.collapsed { width: 64px; padding: 14px 8px; }
.nav-brand {
  display: flex; align-items: center; gap: 10px; padding: 4px 6px 16px; border-bottom: 1px solid #f1f5f9;
}
.main-nav.collapsed .nav-brand { justify-content: center; padding: 4px 0 12px; }
.brand-logo {
  width: 34px; height: 34px; border-radius: 10px; background: linear-gradient(135deg, #2563eb, #3b82f6);
  display: flex; align-items: center; justify-content: center; flex-shrink: 0; box-shadow: 0 3px 10px rgba(37, 99, 235, 0.25);
}
.brand-text { min-width: 0; flex: 1; }
.brand-title { font-size: 15px; font-weight: 700; color: var(--text-main); white-space: nowrap; }
.brand-sub { font-size: 11px; color: var(--text-dim); margin-top: 1px; white-space: nowrap; }

.nav-menu { flex: 1; padding-top: 12px; display: flex; flex-direction: column; gap: 4px; }
.nav-item {
  display: flex; align-items: center; gap: 10px; padding: 10px 12px; border: none; border-radius: 9px;
  background: transparent; color: var(--text-body); font-size: 13.5px; font-weight: 500; transition: all 0.14s;
  white-space: nowrap;
}
.main-nav.collapsed .nav-item { justify-content: center; padding: 10px 0; }
.nav-item:hover { background: var(--bg-hover); color: var(--text-main); }
.nav-item.active { background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.nav-label { overflow: hidden; text-overflow: ellipsis; }
.nav-badge {
  margin-left: auto; font-size: 11px; padding: 1px 7px; border-radius: 999px;
  background: var(--bg-hover); color: var(--text-muted);
}
.nav-item.active .nav-badge { background: #dbeafe; color: var(--primary); }

.nav-footer { padding-top: 10px; border-top: 1px solid #f1f5f9; display: flex; flex-direction: column; gap: 8px; }
.scope-box { background: var(--primary-soft); border: 1px solid var(--primary-border); border-radius: 9px; padding: 10px; display: flex; flex-direction: column; gap: 6px; }
.scope-box-title { font-size: 12px; font-weight: 600; color: var(--primary); }
.scope-mini-list { display: flex; flex-direction: column; gap: 2px; }
.scope-mini-item { font-size: 11px; color: var(--text-body); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.scope-mini-more { font-size: 11px; color: var(--text-muted); }
.scope-pill-collapsed {
  position: relative; width: 42px; height: 40px; margin: 0 auto; border-radius: 10px;
  border: 1px solid var(--primary-border); background: var(--primary-soft); color: var(--primary);
  display: flex; align-items: center; justify-content: center; transition: background 0.14s;
}
.scope-pill-collapsed:hover { background: #dbeafe; }
.scope-pill-cnt {
  position: absolute; top: -5px; right: -5px; min-width: 17px; height: 17px; padding: 0 4px;
  border-radius: 999px; background: var(--primary); color: #ffffff; font-size: 10px; font-weight: 700;
  display: inline-flex; align-items: center; justify-content: center;
}
.nav-toggle-bottom {
  width: 100%; height: 38px; display: flex; align-items: center; gap: 10px; padding: 0 12px;
  border: none; border-radius: 9px; background: transparent; color: var(--text-muted);
  font-size: 13px; font-weight: 500; transition: background 0.14s, color 0.14s; white-space: nowrap;
}
.main-nav.collapsed .nav-toggle-bottom { justify-content: center; padding: 0; }
.nav-toggle-bottom:hover { background: var(--bg-hover); color: var(--text-main); }

.main-stage { flex: 1; min-width: 0; height: 100%; overflow: hidden; }
.toast {
  position: fixed; top: 18px; right: 24px; z-index: 95;
  background: #0f172a; color: #ffffff; padding: 10px 16px; border-radius: 9px;
  font-size: 13px; box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
}
.lightbox {
  position: fixed; inset: 0; z-index: 100; background: rgba(15, 23, 42, 0.72);
  display: flex; align-items: center; justify-content: center; padding: 24px; backdrop-filter: blur(2px);
}
.lightbox-img { max-width: 92vw; max-height: 90vh; border-radius: 10px; background: #fff; box-shadow: 0 18px 48px rgba(0,0,0,0.35); }
</style>
