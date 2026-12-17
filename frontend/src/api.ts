export interface DocumentItem {
  id: string
  file_name: string
  rel_path: string
  folder_path?: string
  category: string
  file_ext: string
  file_size_bytes: number
  page_count: number
  status: string
  error_message: string | null
  vlm_pages_used: number
  has_preview: boolean
  has_source_file?: boolean
  rendered_pages_count?: number
  ingest_metrics?: Record<string, any>
  chunk_count: number
  created_at: string
  doc_key?: string
  version?: number
  is_active?: boolean
  version_count?: number
}

export interface DocumentVersionItem {
  id: string
  file_name: string
  version: number
  is_active: boolean
  status: string
  sha256_short: string
  page_count: number
  file_size_bytes: number
  chunk_count: number
  created_at: string
}

export interface MessageFeedback {
  rating: number
  reason_tag: string
  comment: string
}

export interface FeedbackListResponse {
  summary: {
    total: number
    positive: number
    negative: number
    by_reason: Array<{ reason_tag: string; count: number }>
    by_source?: Array<{ source: string; count: number }>
  }
  items: Array<{
    id: string
    message_id: string | null
    conversation_id: string | null
    rating: number
    reason_tag: string
    comment: string
    question: string
    rewritten_query: string | null
    answer_snapshot: string
    citations: CitationItem[]
    diagnostics: Record<string, any>
    created_at: string
    source?: 'web' | 'feishu' | string
  }>
}

export type FeedbackSourceFilter = 'all' | 'web' | 'feishu'

export interface ConversationItem {
  id: string
  title: string
  scope_filter?: Record<string, any>
  updated_at?: string
  source?: 'web' | 'feishu' | string
}

export interface FeishuWorkerStatus {
  enabled: boolean
  status: 'disabled' | 'connected' | 'reconnecting' | 'error'
  updated_at?: number | null
  detail?: string
}

export interface ArqQueueStatus {
  queue_name: string
  status: 'alive' | 'offline' | 'redis_error' | 'disabled' | string
  alive: boolean
  queued_jobs: number
  detail: string
}

export interface ArqWorkersStatus {
  dispatch_mode: string
  overall: 'healthy' | 'degraded' | 'disabled' | string
  redis_ok?: boolean | null
  parse_queue: ArqQueueStatus
  ai_queue: ArqQueueStatus
}

export interface IngestionSettings {
  auto_vlm_enabled: boolean
  auto_render_pages: boolean
  auto_generate_summary: boolean
  vlm_budget_limit: number
}

export interface ModelRoleConfig {
  provider: string
  base_url: string
  model: string
  api_key_env: string
  api_key_masked?: string
  api_key_set?: boolean
  api_key?: string
  timeout_sec: number
  max_concurrency: number
  reasoning_effort?: string
  dimensions?: number
  batch_size?: number
  top_k?: number
  reject_threshold?: number
}

export interface ParserSettings {
  docling_device: string
  docling_num_threads: number
  docling_page_chunk_size: number
}

export interface ModelsSettingsBundle {
  deployment_mode: string
  parser: ParserSettings
  models: Record<string, ModelRoleConfig>
}

export interface FolderNode {
  name: string
  path: string
  doc_count: number
  total_bytes: number
  children: FolderNode[]
}

export interface CitationItem {
  ref_no: number
  chunk_id: number
  doc_id: string
  doc_name: string
  locator_label: string
  section_path: string
  chunk_type: string
  snippet: string
  image_url: string | null
  related_images?: Array<{ page_no: number; page_title: string; image_url: string }>
  rerank_score: number | null
}

export interface ChatMessage {
  id?: string
  role: 'user' | 'assistant'
  content: string
  rewritten_query?: string
  rejected?: boolean
  reject_stage?: string | null
  citations?: CitationItem[]
  diagnostics?: Record<string, any>
  feedback?: MessageFeedback | null
  streaming?: boolean
}

export interface NoteItem {
  id: string
  title: string
  note_type: string
  content_md: string
  structured_json?: any
  mermaid_code?: string | null
  source_doc_ids: string[]
  created_at: string
}

export interface FlowNodeMeta {
  id: string
  label: string
  shape?: string
  note?: string
  chunk_id?: number
  doc_id?: string
  doc_name?: string
  locator_label?: string
  section_path?: string
  page_no?: number | null
}

export interface DocFlowchartItem {
  id?: string
  doc_id?: string
  topic: string
  title?: string
  direction?: 'TD' | 'LR'
  drawable: boolean
  degraded?: boolean
  reason?: string | null
  mermaid_code?: string | null
  node_meta?: Record<string, FlowNodeMeta>
  citations?: CitationItem[]
  graph_json?: any
  fallback_markdown?: string | null
  note_id?: string | null
  created_at?: string
}

function withAdminHeaders(init?: RequestInit): RequestInit | undefined {
  const token = typeof window !== 'undefined' ? localStorage.getItem('mes_rag_admin_token')?.trim() : ''
  if (!token) return init
  const headers = new Headers(init?.headers)
  if (!headers.has('X-Admin-Token')) headers.set('X-Admin-Token', token)
  return { ...init, headers }
}

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, withAdminHeaders(init))
  if (!res.ok) {
    let msg = `请求失败 (${res.status})`
    try {
      const errObj = await res.json()
      msg = errObj.detail || msg
    } catch {
      const txt = await res.text()
      if (txt) msg = txt
    }
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  getSettings: () => reqJson<{ ingestion: IngestionSettings }>('/api/settings'),
  updateSettings: (payload: IngestionSettings) =>
    reqJson<{ ingestion: IngestionSettings }>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getModelSettings: () => reqJson<ModelsSettingsBundle>('/api/settings/models'),
  updateModelSettings: (payload: ModelsSettingsBundle) =>
    reqJson<ModelsSettingsBundle>('/api/settings/models', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  testModelEndpoint: (payload: {
    role: string
    provider: string
    base_url: string
    model: string
    api_key_env: string
    api_key?: string
    reasoning_effort?: string
  }) =>
    reqJson<{ ok: boolean; latency_ms: number; detail: string }>('/api/settings/models/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getDocumentTree: () => reqJson<{ tree: FolderNode; documents: DocumentItem[] }>('/api/documents/tree'),

  listDocumentVersions: (docId: string) =>
    reqJson<{ doc_id: string; doc_key: string; versions: DocumentVersionItem[] }>(
      `/api/documents/${docId}/versions`,
    ),

  activateDocumentVersion: (docId: string) =>
    reqJson<{ ok: boolean; doc_id: string; version: number; file_name: string }>(
      `/api/documents/${docId}/activate`,
      { method: 'POST' },
    ),

  submitFeedback: (payload: {
    message_id?: string | null
    conversation_id?: string | null
    rating: number
    reason_tag?: string
    comment?: string
    question?: string
    rewritten_query?: string
    answer_snapshot?: string
    citations?: CitationItem[]
    diagnostics?: Record<string, any>
  }) =>
    reqJson<{ ok: boolean; id: string; rating: number; reason_tag: string; comment: string }>('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listFeedback: (limit = 50, source?: string) => {
    const params = new URLSearchParams({ limit: String(limit) })
    if (source) params.set('source', source)
    return reqJson<FeedbackListResponse>(`/api/feedback?${params.toString()}`)
  },

  uploadFiles: (
    entries: Array<{ file: File; relativePath: string }>,
    targetFolder = '',
    onProgress?: (pct: number) => void,
  ): Promise<{
    accepted: number
    skipped: number
    files: string[]
    job_ids: string[]
    dispatch_mode?: string
    degraded?: boolean
    warning?: string | null
  }> => {
    return new Promise((resolve, reject) => {
      const fd = new FormData()
      for (const item of entries) {
        fd.append('files', item.file)
        fd.append('relative_paths', item.relativePath)
      }
      fd.append('target_folder', targetFolder)

      const xhr = new XMLHttpRequest()
      xhr.open('POST', '/api/documents/upload')
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100))
        }
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText))
        } else {
          try {
            const j = JSON.parse(xhr.responseText)
            reject(new Error(j.detail || `上传失败 (${xhr.status})`))
          } catch {
            reject(new Error(xhr.responseText || `上传失败 (${xhr.status})`))
          }
        }
      }
      xhr.onerror = () => reject(new Error('网络错误，上传中断'))
      xhr.send(fd)
    })
  },

  deleteDocument: (docId: string) => reqJson<{ ok: boolean }>(`/api/documents/${docId}`, { method: 'DELETE' }),
  getPreview: (docId: string, refresh = false, signal?: AbortSignal) =>
    reqJson<{ doc_id: string; preview: any; cached: boolean }>(
      `/api/documents/${docId}/preview?refresh=${refresh}`,
      { signal },
    ),
  getDocPages: (docId: string) => reqJson<{ doc_id: string; pages: any[] }>(`/api/documents/${docId}/pages`),
  getDocFlowcharts: (docId: string, refreshTopics = false) =>
    reqJson<{
      doc_id: string
      file_name: string
      suggested_topics: string[]
      flowcharts: DocFlowchartItem[]
    }>(`/api/documents/${docId}/flowcharts?refresh_topics=${refreshTopics}`),
  generateDocFlowchart: (docId: string, topic: string, direction: 'TD' | 'LR' = 'TD', forceRefresh = false) =>
    reqJson<{
      cached: boolean
      flowchart: DocFlowchartItem
      flowcharts: DocFlowchartItem[]
    }>(`/api/documents/${docId}/flowcharts/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic, direction, force_refresh: forceRefresh }),
    }),
  deleteDocFlowchart: (docId: string, flowId: string) =>
    reqJson<{ ok: boolean; flowcharts: DocFlowchartItem[] }>(`/api/documents/${docId}/flowcharts/${flowId}`, {
      method: 'DELETE',
    }),
  saveDocFlowchartAsNote: (docId: string, flowId: string) =>
    reqJson<{ ok: boolean; note: NoteItem; flowcharts: DocFlowchartItem[] }>(
      `/api/documents/${docId}/flowcharts/${flowId}/save-note`,
      { method: 'POST' },
    ),
  locateHighlight: (docId: string, chunkId: number, query = '', answer = '') => {
    const params = new URLSearchParams({ chunk_id: String(chunkId) })
    if (query) params.set('q', query.slice(0, 240))
    if (answer) params.set('a', answer.slice(0, 420))
    return reqJson<{ doc_id: string; matched_page: number; hit_count: number; has_diagram_box?: boolean }>(
      `/api/documents/${docId}/locate-highlight?${params.toString()}`,
    )
  },
  renderDocPages: (docId: string, maxPages = 30) =>
    reqJson<{ ok: boolean; rendered_count: number; render_ms: number }>(
      `/api/documents/${docId}/render-pages?max_pages=${maxPages}`,
      { method: 'POST' },
    ),
  refreshDiagrams: (docId: string) =>
    reqJson<{ ok: boolean; file_name: string; rendered: number; vlm_parsed: number; total_vlm_pages: number; render_ms: number; vlm_ms: number }>(
      `/api/documents/${docId}/refresh-diagrams`,
      { method: 'POST' },
    ),
  runDocVlm: (docId: string) =>
    reqJson<{
      ok: boolean
      job_id: string
      file_name: string
      dispatch_mode?: string
      degraded?: boolean
      warning?: string | null
    }>(`/api/documents/${docId}/run-vlm`, { method: 'POST' }),
  manualVlmPage: (docId: string, pageNo: number) =>
    reqJson<any>(`/api/documents/${docId}/pages/${pageNo}/vlm`, { method: 'POST' }),

  listConversations: () => reqJson<{ conversations: ConversationItem[] }>('/api/conversations'),
  createConversation: (title = '新对话') =>
    reqJson<{ id: string; title: string }>('/api/conversations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    }),
  getMessages: (convId: string) => reqJson<{ messages: ChatMessage[] }>(`/api/conversations/${convId}/messages`),

  listNotes: () => reqJson<{ notes: NoteItem[] }>('/api/notes'),
  saveNote: (payload: {
    title: string
    note_type: string
    content_md: string
    structured_json?: Record<string, any>
    mermaid_code?: string
    source_doc_ids?: string[]
  }) =>
    reqJson<NoteItem>('/api/notes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteNote: (id: string) => reqJson<{ ok: boolean }>(`/api/notes/${id}`, { method: 'DELETE' }),
  generateTemplateNote: (template_type: string, doc_ids: string[], custom_topic = '') =>
    reqJson<NoteItem>('/api/notes/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ template_type, doc_ids, custom_topic }),
    }),
  generateMermaid: (topic: string, doc_ids: string[], save_as_note = true) =>
    reqJson<any>('/api/studio/mermaid', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic, doc_ids, save_as_note }),
    }),
  generateQuiz: (topic: string, doc_ids: string[], count = 6) =>
    reqJson<any>('/api/studio/quiz', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic, doc_ids, count }),
    }),
  listTasks: () => reqJson<{ tasks: any[] }>('/api/tasks'),
  retryTask: (jobId: string) =>
    reqJson<{ ok: boolean; job_id: string; file_name: string; dispatch_mode: string; degraded?: boolean; warning?: string | null }>(
      `/api/tasks/${jobId}/retry`,
      {
        method: 'POST',
      },
    ),
  retryFailedTasks: () =>
    reqJson<{
      ok: boolean
      retried: number
      skipped: Array<{ job_id: string; file_name: string; reason: string }>
      job_ids: string[]
      dispatch_mode?: string
      degraded?: boolean
      warning?: string | null
    }>(
      '/api/tasks/retry-failed',
      { method: 'POST' },
    ),
  getObservability: () => reqJson<any>('/api/observability/stats'),
}

export async function streamChat(
  body: Record<string, any>,
  handlers: {
    onStatus?: (data: any) => void
    onMeta?: (data: any) => void
    onDelta?: (text: string) => void
    onDone?: (data: any) => void
    onError?: (msg: string) => void
  },
): Promise<void> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) {
    handlers.onError?.(`服务响应异常 (${res.status})`)
    return
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let currentEvent = 'message'

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''

    for (const rawLine of lines) {
      const line = rawLine.trim()
      if (!line) continue
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        const jsonStr = line.slice(5).trim()
        try {
          const parsed = JSON.parse(jsonStr)
          if (currentEvent === 'status') handlers.onStatus?.(parsed)
          else if (currentEvent === 'meta') handlers.onMeta?.(parsed)
          else if (currentEvent === 'delta') handlers.onDelta?.(parsed.text || '')
          else if (currentEvent === 'done') handlers.onDone?.(parsed)
          else if (currentEvent === 'error') handlers.onError?.(parsed.message || '请求失败')
        } catch {
          // ignore partial chunks
        }
      }
    }
  }
}

export async function streamGenerateTemplateNote(
  body: {
    template_type: string
    doc_ids: string[]
    custom_topic?: string
    notebook_id?: string | null
  },
  handlers: {
    onStatus?: (data: any) => void
    onMeta?: (data: any) => void
    onDelta?: (text: string) => void
    onDone?: (data: NoteItem) => void
    onError?: (msg: string) => void
  },
): Promise<void> {
  const res = await fetch('/api/notes/generate/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) {
    handlers.onError?.(`服务响应异常 (${res.status})`)
    return
  }
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let currentEvent = 'message'

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''

    for (const rawLine of lines) {
      const line = rawLine.trim()
      if (!line) continue
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        const jsonStr = line.slice(5).trim()
        try {
          const parsed = JSON.parse(jsonStr)
          if (currentEvent === 'status') handlers.onStatus?.(parsed)
          else if (currentEvent === 'meta') handlers.onMeta?.(parsed)
          else if (currentEvent === 'delta') handlers.onDelta?.(parsed.text || '')
          else if (currentEvent === 'done') handlers.onDone?.(parsed)
          else if (currentEvent === 'error') handlers.onError?.(parsed.message || '笔记生成失败')
        } catch {
          // ignore partial chunks
        }
      }
    }
  }
}

export async function extractDroppedEntries(dataTransfer: DataTransfer): Promise<Array<{ file: File; relativePath: string }>> {
  const results: Array<{ file: File; relativePath: string }> = []

  async function walkEntry(entry: any, prefix = ''): Promise<void> {
    if (!entry) return
    if (entry.isFile) {
      await new Promise<void>((resolve) => {
        entry.file(
          (f: File) => {
            results.push({ file: f, relativePath: prefix ? `${prefix}/${f.name}` : f.name })
            resolve()
          },
          () => resolve(),
        )
      })
    } else if (entry.isDirectory) {
      const reader = entry.createReader()
      const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name
      const readAll = async (): Promise<any[]> => {
        const all: any[] = []
        while (true) {
          const batch: any[] = await new Promise((resolve) => reader.readEntries(resolve, () => resolve([])))
          if (!batch.length) break
          all.push(...batch)
        }
        return all
      }
      const children = await readAll()
      for (const child of children) {
        await walkEntry(child, nextPrefix)
      }
    }
  }

  const items = Array.from(dataTransfer.items || [])
  const entries = items.map((it) => (it as any).webkitGetAsEntry?.()).filter(Boolean)
  if (entries.length) {
    for (const entry of entries) {
      await walkEntry(entry)
    }
  } else {
    for (const f of Array.from(dataTransfer.files || [])) {
      results.push({ file: f, relativePath: (f as any).webkitRelativePath || f.name })
    }
  }
  return results
}
