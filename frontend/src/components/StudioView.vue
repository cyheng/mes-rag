<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import mermaid from 'mermaid'
import {
  BookOpen, HelpCircle, Trash2,
  Copy, Check, CheckCircle2, XCircle, FolderOpen,
  Sparkles, BookMarked, Network, FileText, Loader2, ArrowRight, Image as ImageIcon,
} from 'lucide-vue-next'
import type { CitationItem, DocumentItem, FlowNodeMeta, NoteItem } from '../api'
import InteractiveMermaid from './InteractiveMermaid.vue'
import {
  extractInlineCitationTarget,
  extractTextCitations,
  getReferencedCitations,
  parsePageRange,
  parseSingleCitationText,
  renderAnswerWithCitations,
  type TextCitationRef,
} from '../utils/citations'

mermaid.initialize({ startOnLoad: false, theme: 'neutral', securityLevel: 'strict' })

export interface StreamingNoteState {
  template: string
  title: string
  stage: string
  statusMessage: string
  content: string
  citations: CitationItem[]
  matchedDocs: number
  matchedChunks: number
  startedAt: number
}

const props = defineProps<{
  notes: NoteItem[]
  selectedDocs: DocumentItem[]
  busy: boolean
  streamingNote: StreamingNoteState | null
  latestNoteId: string | null
  quizResult: any | null
}>()

const emit = defineEmits<{
  (e: 'generate-template-note', payload: { template: string; topic: string }): void
  (e: 'delete-note', id: string): void
  (e: 'generate-quiz', payload: { topic: string; count: number }): void
  (e: 'go-library'): void
  (
    e: 'open-citation',
    payload: {
      docId?: string
      docName?: string
      docHint?: string
      page?: number
      chunkId?: number
      query?: string
      answer?: string
    },
  ): void
}>()

const activeSub = ref<'notes' | 'quiz'>('notes')
const activeNoteId = ref<string | null>(null)
const viewingStream = ref(false)
const copiedNoteId = ref<string | null>(null)
const readerBodyRef = ref<HTMLElement | null>(null)

const noteTopic = ref('')
const quizTopic = ref('')
const quizCount = ref(5)

const savedMdBodyRef = ref<HTMLElement | null>(null)
let mermaidRenderSeq = 0
const quizAnswers = ref<Record<number, string>>({})
const showReveal = ref<Record<number, boolean>>({})

const QUICK_TOPICS = ['ERP 集成', '防错规范', '硬件配置', '质量追溯']

const NOTE_TEMPLATES = [
  {
    key: 'glossary',
    label: '核心术语表',
    desc: '提取专业缩写、中英文定义与业务作用',
    icon: BookMarked,
  },
  {
    key: 'interface_table',
    label: '跨系统接口表',
    desc: '梳理上下游系统、协议与交互单据字段',
    icon: Network,
  },
  {
    key: 'chapter_note',
    label: '章节重点笔记',
    desc: '提炼系统架构、业务流程与关键软硬件参数',
    icon: FileText,
  },
] as const

// Live elapsed seconds ticker during streaming note generation
const elapsedSec = ref('0.0')
let elapsedTimer: number | null = null

function stopElapsedTimer() {
  if (elapsedTimer !== null) {
    window.clearInterval(elapsedTimer)
    elapsedTimer = null
  }
}

watch(
  () => props.streamingNote,
  (sn, prev) => {
    if (sn && !prev) {
      viewingStream.value = true
      elapsedSec.value = '0.0'
      stopElapsedTimer()
      elapsedTimer = window.setInterval(() => {
        if (props.streamingNote) {
          elapsedSec.value = ((Date.now() - props.streamingNote.startedAt) / 1000).toFixed(1)
        }
      }, 100)
    } else if (!sn) {
      viewingStream.value = false
      stopElapsedTimer()
    }
  },
  { immediate: true },
)

watch(
  () => props.streamingNote?.content,
  async () => {
    if (!viewingStream.value || !readerBodyRef.value) return
    await nextTick()
    const el = readerBodyRef.value
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 120
    if (nearBottom) {
      el.scrollTop = el.scrollHeight
    }
  },
)

onBeforeUnmount(() => {
  stopElapsedTimer()
})

watch(
  () => props.latestNoteId,
  (nid) => {
    if (nid) {
      activeNoteId.value = nid
      viewingStream.value = false
    }
  },
)

watch(
  () => props.notes,
  (list) => {
    if (!list.length) {
      activeNoteId.value = null
      return
    }
    if (!activeNoteId.value || !list.some((x) => x.id === activeNoteId.value)) {
      activeNoteId.value = list[0].id
    }
  },
  { immediate: true },
)

const activeNote = computed<NoteItem | null>(() => {
  if (!activeNoteId.value) return null
  return props.notes.find((x) => x.id === activeNoteId.value) || null
})

function extractStandaloneMermaid(note: NoteItem | null): string {
  if (!note) return ''
  if (note.mermaid_code && note.mermaid_code.trim()) {
    return note.mermaid_code.trim()
  }
  if (note.note_type === 'mermaid_flow') {
    const m = (note.content_md || '').match(/```mermaid\s*([\s\S]*?)```/i)
    if (m && m[1].trim()) return m[1].trim()
  }
  return ''
}

const activeNoteMermaidCode = computed<string>(() => extractStandaloneMermaid(activeNote.value))

const activeNoteNodeMeta = computed<Record<string, FlowNodeMeta> | undefined>(() => {
  const m = activeNote.value?.structured_json?.node_meta
  return m && typeof m === 'object' ? (m as Record<string, FlowNodeMeta>) : undefined
})

const activeNoteExtraMd = computed<string>(() => {
  const note = activeNote.value
  if (!note) return ''
  const raw = (note.content_md || '').trim()
  if (!activeNoteMermaidCode.value) return raw
  // Strip the redundant ```mermaid ... ``` block when we already render the dedicated SVG stage
  return raw.replace(/```mermaid\s*[\s\S]*?```/gi, '').trim()
})

async function renderEmbeddedMermaidBlocks() {
  const root = savedMdBodyRef.value
  if (!root) return
  const codeNodes = Array.from(root.querySelectorAll('pre > code.language-mermaid'))
  for (const codeEl of codeNodes) {
    const preEl = codeEl.parentElement
    if (!preEl || preEl.dataset.mermaidRendered === '1') continue
    const codeText = (codeEl.textContent || '').trim()
    if (!codeText) continue
    preEl.dataset.mermaidRendered = '1'
    try {
      const { svg } = await mermaid.render(`mmd_inline_${++mermaidRenderSeq}`, codeText)
      const stage = document.createElement('div')
      stage.className = 'mermaid-stage inline-mermaid-stage'
      stage.innerHTML = svg
      preEl.replaceWith(stage)
    } catch {
      // keep raw code block if invalid syntax
    }
  }
}

watch(
  () => [activeNote.value?.id, activeSub.value, viewingStream.value] as const,
  async ([, sub, isStream]) => {
    if (sub !== 'notes' || isStream) return
    await nextTick()
    await renderEmbeddedMermaidBlocks()
  },
  { immediate: true },
)

function onNoteFlowNodeClick(meta: FlowNodeMeta) {
  if (!meta.doc_id && !meta.doc_name) return
  emit('open-citation', {
    docId: meta.doc_id,
    docName: meta.doc_name,
    page: meta.page_no || undefined,
    chunkId: meta.chunk_id,
    query: activeNote.value?.title || meta.label,
    answer: [meta.label, meta.note].filter(Boolean).join(' '),
  })
}

function getNoteCitations(note: NoteItem | null): CitationItem[] {
  const list = note?.structured_json?.citations
  return Array.isArray(list) ? list : []
}

const activeNoteCitations = computed<CitationItem[]>(() => getNoteCitations(activeNote.value))

const activeDisplayCitations = computed<CitationItem[]>(() => {
  if (!activeNote.value || !activeNoteCitations.value.length) return []
  return getReferencedCitations(activeNote.value.content_md || '', activeNoteCitations.value)
})

const activeLegacyRefs = computed<TextCitationRef[]>(() => {
  if (!activeNote.value || activeDisplayCitations.value.length > 0) return []
  return extractTextCitations(activeNote.value.content_md || '')
})

const streamDisplayCitations = computed<CitationItem[]>(() => {
  if (!props.streamingNote?.citations?.length) return []
  return getReferencedCitations(props.streamingNote.content || '', props.streamingNote.citations)
})

function isSingleDocCitations(citations: CitationItem[], legacyRefs: TextCitationRef[] = []): boolean {
  if (citations.length) {
    return new Set(citations.map((c) => c.doc_id)).size === 1
  }
  if (legacyRefs.length) {
    return new Set(legacyRefs.map((r) => r.docHint.toLowerCase())).size === 1
  }
  return false
}

function renderNoteHtml(note: NoteItem, mdOverride?: string): string {
  const cits = getNoteCitations(note)
  const content = mdOverride !== undefined ? mdOverride : (note.content_md || '')
  const legacy = cits.length ? [] : extractTextCitations(content)
  return renderAnswerWithCitations(content, cits, isSingleDocCitations(cits, legacy))
}

function renderStreamHtml(sn: StreamingNoteState): string {
  const cits = sn.citations || []
  return renderAnswerWithCitations(sn.content || '', cits, isSingleDocCitations(cits))
}

function openStructuredCitation(c: CitationItem, titleHint = '', contentHint = '') {
  const pr = parsePageRange(c.locator_label)
  emit('open-citation', {
    docId: c.doc_id,
    docName: c.doc_name,
    page: pr?.start || 1,
    chunkId: c.chunk_id,
    query: titleHint,
    answer: contentHint.slice(0, 420),
  })
}

function openLegacyCitation(refItem: TextCitationRef) {
  emit('open-citation', {
    docHint: refItem.docHint,
    docName: refItem.docHint,
    page: refItem.page,
  })
}

function formatQuizSourceRef(raw: string): string {
  const parsed = parseSingleCitationText(raw)
  if (!parsed) return raw
  return `${shortPillName(parsed.docHint, 16)} ${parsed.locator}`
}

function openQuizSourceRef(raw: string) {
  const parsed = parseSingleCitationText(raw)
  if (!parsed) return
  openLegacyCitation(parsed)
}

function onNoteMdClick(ev: MouseEvent, citations: CitationItem[], titleHint = '', contentHint = '') {
  const hit = extractInlineCitationTarget(ev, citations)
  if (!hit) return
  if (hit.citation) {
    openStructuredCitation(hit.citation, titleHint, contentHint)
  } else if (hit.jumpPage) {
    emit('open-citation', {
      docHint: hit.docHint,
      docName: hit.docHint,
      page: hit.jumpPage,
    })
  }
}

function shortPillName(name: string, maxLen = 18): string {
  const cleaned = (name || '')
    .trim()
    .replace(/\.(pdf|pptx?|docx?|md)$/i, '')
    .replace(/[（(]共\d+页[)）]/g, '')
    .trim()
  if (cleaned.length <= maxLen) return cleaned
  return `${cleaned.slice(0, maxLen)}…`
}

function triggerTemplate(templateKey: string) {
  if (props.busy || props.streamingNote) return
  emit('generate-template-note', { template: templateKey, topic: noteTopic.value.trim() })
}

function toggleQuickTopic(topic: string) {
  noteTopic.value = noteTopic.value.trim() === topic ? '' : topic
}

function selectSavedNote(id: string) {
  activeNoteId.value = id
  viewingStream.value = false
}

function copyNoteMd(note: NoteItem) {
  const text = extractStandaloneMermaid(note) || note.content_md || ''
  navigator.clipboard?.writeText(text)
  copiedNoteId.value = note.id
  window.setTimeout(() => {
    if (copiedNoteId.value === note.id) copiedNoteId.value = null
  }, 1800)
}

function noteTypeName(t: string): string {
  const map: Record<string, string> = {
    chat_clip: '问答收藏',
    glossary: '核心术语表',
    interface_table: '接口对照表',
    chapter_note: '章节笔记',
    mermaid_flow: '流程图',
    quiz: '自测题',
  }
  return map[t] || t
}
</script>

<template>
  <div class="studio-shell">
    <!-- Top Sub-Navigation -->
    <div class="studio-header">
      <div class="sub-tabs">
        <button class="sub-tab" :class="{ active: activeSub === 'notes' }" @click="activeSub = 'notes'">
          <BookOpen :size="15" /> 我的笔记 ({{ notes.length }})
        </button>
        <button class="sub-tab" :class="{ active: activeSub === 'quiz' }" @click="activeSub = 'quiz'">
          <HelpCircle :size="15" /> 章节自测
        </button>
      </div>
      <div class="studio-scope">
        <span class="tag tag-blue">
          素材范围：{{ selectedDocs.length ? `已选 ${selectedDocs.length} 份文档` : '全部资料' }}
        </span>
        <button class="btn btn-sm" @click="emit('go-library')"><FolderOpen :size="13" /> 调整资料</button>
      </div>
    </div>

    <!-- 1. NOTES -->
    <div v-if="activeSub === 'notes'" class="notes-layout">
      <div class="notes-left">
        <div class="card gen-card">
          <div class="gen-card-head">
            <div class="card-title"><Sparkles :size="14" color="#2563eb" /> 按模板生成笔记</div>
          </div>

          <div class="topic-block">
            <input
              v-model="noteTopic"
              type="text"
              class="full-input"
              :disabled="busy || Boolean(streamingNote)"
              placeholder="可选：聚焦主题（如 ERP 集成）"
            />
            <div class="quick-topic-row">
              <button
                v-for="qt in QUICK_TOPICS"
                :key="qt"
                type="button"
                class="topic-chip"
                :class="{ active: noteTopic.trim() === qt }"
                :disabled="busy || Boolean(streamingNote)"
                @click="toggleQuickTopic(qt)"
              >
                {{ qt }}
              </button>
            </div>
          </div>

          <div class="tpl-grid">
            <button
              v-for="tpl in NOTE_TEMPLATES"
              :key="tpl.key"
              type="button"
              class="tpl-card"
              :class="{ loading: streamingNote?.template === tpl.key }"
              :disabled="busy || Boolean(streamingNote)"
              @click="triggerTemplate(tpl.key)"
            >
              <div class="tpl-ico">
                <Loader2 v-if="streamingNote?.template === tpl.key" :size="15" class="spin-ico" />
                <component :is="tpl.icon" v-else :size="15" />
              </div>
              <div class="tpl-text">
                <div class="tpl-name">
                  {{ tpl.label }}
                  <span v-if="streamingNote?.template === tpl.key" class="tpl-live-tag">生成中 {{ elapsedSec }}s</span>
                </div>
                <div class="tpl-desc">{{ tpl.desc }}</div>
              </div>
              <ArrowRight v-if="streamingNote?.template !== tpl.key" :size="14" class="tpl-arrow" />
            </button>
          </div>
        </div>

        <div class="note-list-head">
          <span>已保存笔记</span>
          <span class="note-count">{{ notes.length }} 篇</span>
        </div>

        <div class="note-list">
          <!-- Active Streaming Placeholder Card -->
          <div
            v-if="streamingNote"
            class="note-row streaming-row"
            :class="{ active: viewingStream }"
            @click="viewingStream = true"
          >
            <div class="note-row-top">
              <span class="note-row-title">{{ streamingNote.title }}</span>
              <Loader2 :size="13" class="spin-ico" color="#2563eb" />
            </div>
            <div class="note-row-meta">
              <span class="tag tag-blue">实时生成中 · {{ elapsedSec }}s</span>
            </div>
          </div>

          <div v-if="!notes.length && !streamingNote" class="empty-msg">
            暂无笔记，点击上方模板即可生成
          </div>

          <div
            v-for="n in notes"
            :key="n.id"
            class="note-row"
            :class="{ active: !viewingStream && activeNoteId === n.id }"
            @click="selectSavedNote(n.id)"
          >
            <div class="note-row-top">
              <span class="note-row-title">{{ n.title }}</span>
              <button class="btn btn-ghost btn-xs" style="color: #dc2626" title="删除笔记" @click.stop="emit('delete-note', n.id)">
                <Trash2 :size="12" />
              </button>
            </div>
            <div class="note-row-meta">
              <span class="tag tag-blue">{{ noteTypeName(n.note_type) }}</span>
              <span>{{ n.created_at.slice(0, 16).replace('T', ' ') }}</span>
            </div>
          </div>
        </div>
      </div>

      <div class="notes-reader card">
        <!-- Streaming Note Reader -->
        <template v-if="streamingNote && viewingStream">
          <div class="reader-head">
            <div class="reader-head-main">
              <h3>{{ streamingNote.title }}</h3>
              <div class="reader-head-meta">
                <span class="tag tag-blue">{{ noteTypeName(streamingNote.template) }}</span>
                <span class="live-status-pill">
                  <Loader2 :size="12" class="spin-ico" />
                  <span>{{ streamingNote.statusMessage }}</span>
                  <span class="live-timer">{{ elapsedSec }}s</span>
                </span>
              </div>
            </div>
          </div>

          <div ref="readerBodyRef" class="reader-body">
            <div v-if="!streamingNote.content" class="stream-skeleton">
              <div class="sk-banner">
                <Loader2 :size="16" class="spin-ico" color="#2563eb" />
                <div class="sk-title">{{ streamingNote.statusMessage }}</div>
              </div>
              <div class="sk-lines">
                <div class="sk-line w-45"></div>
                <div class="sk-line w-90"></div>
                <div class="sk-line w-80"></div>
                <div class="sk-line w-65"></div>
                <div class="sk-line w-85"></div>
              </div>
            </div>

            <template v-else>
              <div
                class="md-body streaming-md"
                v-html="renderStreamHtml(streamingNote)"
                @click="onNoteMdClick($event, streamingNote.citations, streamingNote.title, streamingNote.content)"
              ></div>
              <span class="stream-cursor"></span>
            </template>

            <div v-if="streamDisplayCitations.length" class="cite-row">
              <span class="cite-lbl">参考来源：</span>
              <button
                v-for="(c, cIdx) in streamDisplayCitations"
                :key="c.chunk_id"
                type="button"
                class="cite-pill"
                :title="`${c.doc_name} (${c.locator_label})\n${c.snippet || ''}`"
                @click="openStructuredCitation(c, streamingNote.title, streamingNote.content)"
              >
                <span>[{{ cIdx + 1 }}] {{ shortPillName(c.doc_name) }} {{ c.locator_label }}</span>
                <ImageIcon v-if="c.image_url || c.related_images?.length" :size="11" />
              </button>
            </div>
          </div>
        </template>

        <!-- Saved Note Reader -->
        <template v-else-if="activeNote">
          <div class="reader-head">
            <div class="reader-head-main">
              <h3>{{ activeNote.title }}</h3>
              <div class="reader-head-meta">
                <span class="tag tag-blue">{{ noteTypeName(activeNote.note_type) }}</span>
                <span class="reader-time">{{ activeNote.created_at.slice(0, 16).replace('T', ' ') }}</span>
              </div>
            </div>
            <div class="reader-head-ops">
              <button class="btn btn-sm" @click="copyNoteMd(activeNote)">
                <Check v-if="copiedNoteId === activeNote.id" :size="13" color="#16a34a" />
                <Copy v-else :size="13" />
                {{ copiedNoteId === activeNote.id ? '已复制' : (activeNoteMermaidCode ? '复制图表代码' : '复制 Markdown') }}
              </button>
            </div>
          </div>

          <div class="reader-body">
            <!-- Interactive Mermaid Diagram Stage (supports zoom, fullscreen & node->source jump) -->
            <div v-if="activeNoteMermaidCode" class="note-mermaid-wrap">
              <InteractiveMermaid
                :code="activeNoteMermaidCode"
                :nodeMeta="activeNoteNodeMeta"
                :title="activeNote.title"
                @node-click="onNoteFlowNodeClick"
              />
            </div>

            <div
              v-if="activeNoteExtraMd"
              ref="savedMdBodyRef"
              class="md-body"
              v-html="renderNoteHtml(activeNote, activeNoteExtraMd)"
              @click="onNoteMdClick($event, activeNoteCitations, activeNote.title, activeNote.content_md)"
            ></div>

            <!-- Structured Citations (same sleek pill bar as ChatView) -->
            <div v-if="activeDisplayCitations.length" class="cite-row">
              <span class="cite-lbl">参考来源：</span>
              <button
                v-for="(c, cIdx) in activeDisplayCitations"
                :key="c.chunk_id"
                type="button"
                class="cite-pill"
                :title="`${c.doc_name} (${c.locator_label})\n${c.snippet || ''}`"
                @click="openStructuredCitation(c, activeNote.title, activeNote.content_md)"
              >
                <span>[{{ cIdx + 1 }}] {{ shortPillName(c.doc_name) }} {{ c.locator_label }}</span>
                <ImageIcon v-if="c.image_url || c.related_images?.length" :size="11" />
              </button>
            </div>

            <!-- Legacy Notes Fallback Citations -->
            <div v-else-if="activeLegacyRefs.length" class="cite-row">
              <span class="cite-lbl">参考来源：</span>
              <button
                v-for="(r, rIdx) in activeLegacyRefs"
                :key="`${r.docHint}-${r.locator}`"
                type="button"
                class="cite-pill"
                :title="`${r.docHint} (${r.locator}) — 点击定位原文`"
                @click="openLegacyCitation(r)"
              >
                <span>[{{ rIdx + 1 }}] {{ shortPillName(r.docHint) }} {{ r.locator }}</span>
              </button>
            </div>
          </div>
        </template>

        <div v-else class="empty-reader">
          <BookOpen :size="26" color="#cbd5e1" />
          <div class="empty-reader-sub">选择或生成一篇笔记</div>
        </div>
      </div>
    </div>

    <!-- 2. QUIZ -->
    <div v-else class="single-page">
      <div class="card tool-bar-card">
        <div class="card-title">章节自测题生成</div>
        <div class="tool-row">
          <input v-model="quizTopic" type="text" class="full-input" placeholder="输入考核知识点范围（例如：核心架构、权限管理与接口集成）" />
          <select v-model.number="quizCount" style="padding: 7px 10px">
            <option :value="5">5 题</option>
            <option :value="8">8 题</option>
            <option :value="10">10 题</option>
          </select>
          <button class="btn btn-primary" :disabled="busy || !quizTopic.trim()" @click="emit('generate-quiz', { topic: quizTopic, count: quizCount })">
            {{ busy ? '出题中...' : '开始出题' }}
          </button>
        </div>
      </div>

      <div v-if="quizResult?.quiz" class="quiz-grid">
        <div v-for="q in quizResult.quiz.questions" :key="q.id" class="card quiz-card">
          <div class="quiz-q">{{ q.id }}. {{ q.question }}</div>
          <div v-if="q.options?.length" class="quiz-opts">
            <button
              v-for="opt in q.options"
              :key="opt"
              class="opt-btn"
              :class="{ selected: quizAnswers[q.id] === opt[0] }"
              @click="quizAnswers[q.id] = opt[0]; showReveal[q.id] = true"
            >
              {{ opt }}
            </button>
          </div>
          <button v-else class="btn btn-soft btn-sm" style="align-self: flex-start" @click="showReveal[q.id] = !showReveal[q.id]">
            显示参考答案与解析
          </button>
          <div v-if="showReveal[q.id]" class="quiz-exp">
            <div class="exp-head">
              <CheckCircle2 v-if="!q.options?.length || quizAnswers[q.id] === q.answer" :size="15" color="#16a34a" />
              <XCircle v-else :size="15" color="#dc2626" />
              <strong>标准答案：{{ q.answer }}</strong>
            </div>
            <div class="exp-body">{{ q.explanation }}</div>
            <button
              v-if="q.source_ref"
              type="button"
              class="cite-pill"
              style="align-self: flex-start"
              :title="q.source_ref"
              @click="openQuizSourceRef(q.source_ref)"
            >
              <span>{{ formatQuizSourceRef(q.source_ref) }}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.studio-shell { display: flex; flex-direction: column; height: 100%; overflow: hidden; background: var(--bg-canvas); }
.studio-header {
  padding: 10px 20px; background: var(--bg-surface); border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
}
.sub-tabs { display: flex; gap: 6px; }
.sub-tab {
  display: inline-flex; align-items: center; gap: 6px; padding: 7px 14px; border-radius: 8px;
  border: 1px solid transparent; background: transparent; color: var(--text-muted); font-size: 13px; font-weight: 500;
}
.sub-tab:hover { background: var(--bg-hover); color: var(--text-main); }
.sub-tab.active { background: var(--primary-soft); color: var(--primary); font-weight: 600; border-color: var(--primary-border); }
.studio-scope { display: flex; align-items: center; gap: 8px; }

.notes-layout { flex: 1; display: grid; grid-template-columns: 360px 1fr; gap: 16px; padding: 16px 20px; overflow: hidden; }
.notes-left { display: flex; flex-direction: column; gap: 10px; overflow: hidden; min-height: 0; }
.gen-card { padding: 14px; display: flex; flex-direction: column; gap: 11px; flex-shrink: 0; }
.gen-card-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; }
.card-title { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; font-weight: 600; color: var(--text-main); }
.gen-sub { font-size: 11.5px; color: var(--text-muted); margin-top: 3px; line-height: 1.45; }
.topic-block { display: flex; flex-direction: column; gap: 7px; }
.full-input { width: 100%; padding: 8px 11px; font-size: 12.5px; }
.quick-topic-row { display: flex; flex-wrap: wrap; gap: 5px; }
.topic-chip {
  padding: 2px 9px; border-radius: 999px; font-size: 11px;
  border: 1px solid var(--border); background: var(--bg-subtle); color: var(--text-muted);
  transition: all 0.14s;
}
.topic-chip:hover:not(:disabled) { border-color: var(--primary-border); color: var(--primary); background: var(--primary-soft); }
.topic-chip.active { background: var(--primary); border-color: var(--primary); color: #ffffff; }
.topic-chip:disabled { opacity: 0.45; cursor: not-allowed; }

.tpl-grid { display: flex; flex-direction: column; gap: 7px; }
.tpl-card {
  display: flex; align-items: center; gap: 10px; width: 100%; text-align: left;
  padding: 9px 11px; border-radius: 10px; border: 1px solid var(--border);
  background: var(--bg-subtle); transition: all 0.15s;
}
.tpl-card:hover:not(:disabled) {
  border-color: var(--primary-border); background: var(--primary-soft);
  transform: translateY(-1px);
}
.tpl-card.loading {
  border-color: var(--primary); background: var(--primary-soft);
}
.tpl-card:disabled:not(.loading) { opacity: 0.55; cursor: not-allowed; }
.tpl-ico {
  width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
  background: #ffffff; border: 1px solid var(--border); color: var(--primary);
  display: flex; align-items: center; justify-content: center;
}
.tpl-card.loading .tpl-ico { border-color: var(--primary-border); }
.tpl-text { flex: 1; min-width: 0; }
.tpl-name { display: flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 600; color: var(--text-main); }
.tpl-desc { font-size: 11px; color: var(--text-muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tpl-arrow { color: var(--text-dim); flex-shrink: 0; transition: transform 0.14s, color 0.14s; }
.tpl-card:hover:not(:disabled) .tpl-arrow { color: var(--primary); transform: translateX(2px); }
.tpl-live-tag {
  font-size: 10.5px; font-weight: 600; color: var(--primary);
  background: #ffffff; border: 1px solid var(--primary-border);
  padding: 0 6px; border-radius: 999px;
}

.note-list-head {
  display: flex; justify-content: space-between; align-items: center;
  padding: 2px 4px 0; font-size: 12px; font-weight: 600; color: var(--text-muted);
}
.note-count { font-size: 11px; font-weight: 500; color: var(--text-dim); }
.note-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; min-height: 0; padding-right: 2px; }
.note-row {
  background: var(--bg-surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 11px 12px; cursor: pointer; display: flex; flex-direction: column; gap: 6px;
  transition: border-color 0.14s, background 0.14s;
}
.note-row:hover { border-color: var(--primary-border); }
.note-row.active { border-color: var(--primary); background: var(--primary-soft); }
.note-row.streaming-row { border-style: dashed; border-color: var(--primary); background: #f8fbff; }
.note-row-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.note-row-title { font-weight: 600; font-size: 13px; color: var(--text-main); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.note-row-meta { display: flex; align-items: center; gap: 8px; font-size: 11.5px; color: var(--text-dim); }

.notes-reader { display: flex; flex-direction: column; overflow: hidden; min-height: 0; }
.reader-head {
  padding: 14px 22px; border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-shrink: 0;
}
.reader-head-main { min-width: 0; flex: 1; }
.reader-head-main h3 { font-size: 16px; font-weight: 700; color: var(--text-main); margin-bottom: 5px; }
.reader-head-meta { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.reader-time { font-size: 11.5px; color: var(--text-dim); }
.reader-head-ops { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.reader-body { flex: 1; overflow-y: auto; padding: 20px 24px 26px; }

.live-status-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 2px 10px; border-radius: 999px;
  background: #eff6ff; border: 1px solid #bfdbfe; color: var(--primary);
  font-size: 11.5px; font-weight: 500;
}
.live-timer { font-variant-numeric: tabular-nums; font-weight: 600; }

.stream-skeleton { display: flex; flex-direction: column; gap: 18px; padding: 6px 0; }
.sk-banner {
  display: flex; align-items: flex-start; gap: 10px; padding: 14px 16px;
  border-radius: 10px; background: var(--primary-soft); border: 1px solid var(--primary-border);
}
.sk-title { font-size: 13.5px; font-weight: 600; color: var(--text-main); }
.sk-sub { font-size: 12px; color: var(--text-muted); margin-top: 3px; }
.sk-lines { display: flex; flex-direction: column; gap: 12px; }
.sk-line {
  height: 14px; border-radius: 6px;
  background: linear-gradient(90deg, #f1f5f9 25%, #e2e8f0 50%, #f1f5f9 75%);
  background-size: 200% 100%; animation: skShimmer 1.3s ease-in-out infinite;
}
.sk-line.w-45 { width: 45%; height: 18px; }
.sk-line.w-65 { width: 65%; }
.sk-line.w-80 { width: 80%; }
.sk-line.w-85 { width: 85%; }
.sk-line.w-90 { width: 90%; }
@keyframes skShimmer {
  0% { background-position: 200% 0; }
  100% { background-position: -200% 0; }
}

.stream-cursor {
  display: inline-block; width: 7px; height: 15px; margin-left: 3px;
  background: var(--primary); border-radius: 2px; vertical-align: middle;
  animation: blinkCursor 0.9s steps(2) infinite;
}
@keyframes blinkCursor { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
.spin-ico { animation: spin360 0.9s linear infinite; flex-shrink: 0; }
@keyframes spin360 { to { transform: rotate(360deg); } }

.cite-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
  margin-top: 18px; padding-top: 14px; border-top: 1px solid #f1f5f9;
}
.cite-lbl { font-size: 11.5px; color: var(--text-dim); }
.cite-pill {
  display: inline-flex; align-items: center; gap: 4px; padding: 3px 10px; border-radius: 999px;
  border: 1px solid var(--primary-border); background: var(--primary-soft); color: var(--primary);
  font-size: 11.5px; transition: all 0.15s;
}
.cite-pill:hover { background: var(--primary); color: #fff; border-color: var(--primary); }

.empty-reader {
  margin: auto; display: flex; flex-direction: column; align-items: center; gap: 8px;
  padding: 40px 20px; text-align: center;
}
.empty-reader-title { font-size: 14px; font-weight: 600; color: var(--text-body); }
.empty-reader-sub { font-size: 12px; color: var(--text-dim); }

.single-page { flex: 1; overflow-y: auto; padding: 18px 24px; display: flex; flex-direction: column; gap: 16px; max-width: 1080px; width: 100%; margin: 0 auto; }
.tool-bar-card { padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; }
.tool-row { display: flex; gap: 10px; align-items: center; }
.flow-result { padding: 18px 20px; display: flex; flex-direction: column; gap: 14px; }
.flow-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.mermaid-stage { background: #ffffff; border: 1px solid var(--border); border-radius: 10px; padding: 16px; overflow-x: auto; text-align: center; }
.mermaid-stage :deep(svg) { max-width: 100%; height: auto; }
.note-mermaid-wrap { display: flex; flex-direction: column; gap: 12px; margin-bottom: 14px; }
.inline-mermaid-stage { margin: 12px 0; }
.mermaid-loading {
  display: flex; align-items: center; justify-content: center; gap: 8px;
  padding: 28px 16px; border: 1px dashed var(--border-strong); border-radius: 10px;
  color: var(--text-muted); font-size: 13px; background: var(--bg-subtle);
}
.mermaid-src-pre {
  background: #f8fafc; border: 1px solid var(--border); border-radius: 8px;
  padding: 12px 14px; font-size: 12px; line-height: 1.6; color: var(--text-body);
  overflow-x: auto; white-space: pre;
}

.quiz-grid { display: flex; flex-direction: column; gap: 12px; }
.quiz-card { padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; }
.quiz-q { font-size: 14.5px; font-weight: 600; color: var(--text-main); line-height: 1.5; }
.quiz-opts { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.opt-btn { text-align: left; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--bg-subtle); color: var(--text-body); font-size: 13px; }
.opt-btn:hover { border-color: var(--primary-border); background: var(--primary-soft); }
.opt-btn.selected { border-color: var(--primary); background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.quiz-exp { padding: 12px; border-radius: 8px; background: var(--bg-subtle); border: 1px solid var(--border); display: flex; flex-direction: column; gap: 6px; }
.exp-head { display: flex; align-items: center; gap: 6px; font-size: 13px; }
.exp-body { font-size: 13px; color: var(--text-muted); line-height: 1.6; }

.empty-msg { text-align: center; color: var(--text-dim); padding: 28px 16px; font-size: 12.5px; }
</style>
