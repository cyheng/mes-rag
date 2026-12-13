<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  Folder, FileText, FileSpreadsheet, Presentation, FileCode2,
  LayoutGrid, List, Search, Upload, FolderUp, MessageSquare,
  BookOpen, Trash2, ChevronRight, X, RefreshCw, CheckSquare,
  Download, Wand2, HelpCircle, PanelLeftClose, PanelLeftOpen, History,
} from 'lucide-vue-next'
import FolderTreeNode from './FolderTreeNode.vue'
import { api, extractDroppedEntries, type DocumentItem, type DocumentVersionItem, type FolderNode } from '../api'

const props = defineProps<{
  tree: FolderNode | null
  documents: DocumentItem[]
  selectedDocIds: string[]
  loading: boolean
  uploading: boolean
  uploadPct: number
  busyAction: boolean
}>()

const emit = defineEmits<{
  (e: 'update:selectedDocIds', ids: string[]): void
  (e: 'refresh'): void
  (e: 'upload-entries', payload: { entries: Array<{ file: File; relativePath: string }>; targetFolder: string }): void
  (e: 'open-reader', payload: { doc: DocumentItem; tab?: 'summary' | 'pages' }): void
  (e: 'run-doc-vlm', doc: DocumentItem): void
  (e: 'delete-doc', doc: DocumentItem): void
  (e: 'activate-doc-version', docId: string): void
  (e: 'ask-with-selected'): void
  (e: 'open-settings'): void
}>()

const currentPath = ref('')
const viewMode = ref<'list' | 'grid'>('list')
const searchText = ref('')
const isDragging = ref(false)
const showHelpTip = ref(false)
const treeCollapsed = ref(typeof window !== 'undefined' && localStorage.getItem('mesrag_tree_collapsed') === '1')
let dragDepth = 0

function toggleTreeCollapsed() {
  treeCollapsed.value = !treeCollapsed.value
  try {
    localStorage.setItem('mesrag_tree_collapsed', treeCollapsed.value ? '1' : '0')
  } catch {
    // ignore storage errors
  }
}

const fileInputRef = ref<HTMLInputElement | null>(null)
const folderInputRef = ref<HTMLInputElement | null>(null)

// Document Version history modal
const verModalDoc = ref<DocumentItem | null>(null)
const verList = ref<DocumentVersionItem[]>([])
const verLoading = ref(false)

async function openVersionModal(doc: DocumentItem) {
  verModalDoc.value = doc
  verLoading.value = true
  verList.value = []
  try {
    const res = await api.listDocumentVersions(doc.id)
    verList.value = res.versions
  } finally {
    verLoading.value = false
  }
}

function onActivateVersion(v: DocumentVersionItem) {
  emit('activate-doc-version', v.id)
  verModalDoc.value = null
}

function findFolderNode(node: FolderNode | null, path: string): FolderNode | null {
  if (!node) return null
  if (node.path === path) return node
  for (const child of node.children) {
    const hit = findFolderNode(child, path)
    if (hit) return hit
  }
  return null
}

const currentNode = computed(() => findFolderNode(props.tree, currentPath.value))
const selectedDocs = computed(() => props.documents.filter((d) => props.selectedDocIds.includes(d.id)))

const breadcrumbs = computed(() => {
  const list = [{ name: '全部资料', path: '' }]
  if (!currentPath.value) return list
  const segs = currentPath.value.split('/').filter(Boolean)
  let acc = ''
  for (const s of segs) {
    acc = acc ? `${acc}/${s}` : s
    list.push({ name: s, path: acc })
  }
  return list
})

const visibleSubfolders = computed(() => {
  if (searchText.value.trim()) return []
  return currentNode.value?.children || []
})

const visibleFiles = computed(() => {
  const q = searchText.value.trim().toLowerCase()
  if (q) {
    return props.documents.filter(
      (d) => d.file_name.toLowerCase().includes(q) || (d.folder_path || '').toLowerCase().includes(q),
    )
  }
  return props.documents.filter((d) => (d.folder_path || '') === currentPath.value)
})

const allVisibleReadySelected = computed(() => {
  const ready = visibleFiles.value.filter((d) => d.status === 'ready')
  return ready.length > 0 && ready.every((d) => props.selectedDocIds.includes(d.id))
})

function toggleDoc(id: string) {
  const set = new Set(props.selectedDocIds)
  if (set.has(id)) set.delete(id)
  else set.add(id)
  emit('update:selectedDocIds', Array.from(set))
}

function toggleSelectAllVisible() {
  const ready = visibleFiles.value.filter((d) => d.status === 'ready')
  const set = new Set(props.selectedDocIds)
  if (allVisibleReadySelected.value) {
    ready.forEach((d) => set.delete(d.id))
  } else {
    ready.forEach((d) => set.add(d.id))
  }
  emit('update:selectedDocIds', Array.from(set))
}

function selectFolderDocs(folderPath: string) {
  const matches = props.documents.filter(
    (d) =>
      d.status === 'ready' &&
      ((d.folder_path || '') === folderPath || (d.folder_path || '').startsWith(`${folderPath}/`)),
  )
  const set = new Set(props.selectedDocIds)
  matches.forEach((d) => set.add(d.id))
  emit('update:selectedDocIds', Array.from(set))
}

function onClickFileTitle(doc: DocumentItem) {
  if (doc.status === 'ready' || (doc.file_ext === '.pdf' && doc.has_source_file)) {
    emit('open-reader', { doc, tab: 'summary' })
  }
}

function onDragEnter(e: DragEvent) {
  e.preventDefault()
  dragDepth++
  isDragging.value = true
}
function onDragOver(e: DragEvent) {
  e.preventDefault()
}
function onDragLeave(e: DragEvent) {
  e.preventDefault()
  dragDepth = Math.max(0, dragDepth - 1)
  if (dragDepth === 0) isDragging.value = false
}
async function onDrop(e: DragEvent) {
  e.preventDefault()
  dragDepth = 0
  isDragging.value = false
  if (!e.dataTransfer) return
  const entries = await extractDroppedEntries(e.dataTransfer)
  if (entries.length) {
    emit('upload-entries', { entries, targetFolder: currentPath.value })
  }
}

function handleFileInput(ev: Event) {
  const input = ev.target as HTMLInputElement
  const files = Array.from(input.files || [])
  if (!files.length) return
  const entries = files.map((f) => ({
    file: f,
    relativePath: (f as any).webkitRelativePath || f.name,
  }))
  emit('upload-entries', { entries, targetFolder: currentPath.value })
  input.value = ''
}

function statusMeta(status: string): { label: string; cls: string; tip: string } {
  if (status === 'ready') return { label: '已就绪', cls: 'tag-green', tip: '已解析完成，可勾选加入问答范围' }
  if (status === 'needs_vlm') return { label: '纯图待解析', cls: 'tag-amber', tip: '该文件为纯扫描版无文字层，点击“立即解析”后即可加入问答' }
  if (status === 'failed') return { label: '文件损坏', cls: 'tag-red', tip: '原文件已损坏无法解析，不可参与问答' }
  return { label: '解析中', cls: 'tag-blue', tip: '正在后台解析，完成后自动可选' }
}

function fileColor(ext: string): string {
  const e = ext.toLowerCase()
  if (e === '.pdf') return '#ef4444'
  if (e === '.pptx') return '#f97316'
  if (e === '.docx') return '#2563eb'
  return '#10b981'
}

function formatSize(bytes: number): string {
  if (!bytes) return '-'
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
</script>

<template>
  <div
    class="library-shell"
    @dragenter="onDragEnter"
    @dragover="onDragOver"
    @dragleave="onDragLeave"
    @drop="onDrop"
  >
    <!-- Full-pane drag & drop overlay -->
    <div v-if="isDragging" class="drop-overlay">
      <div class="drop-box">
        <FolderUp :size="44" color="#2563eb" />
        <div class="drop-title">松开上传文件或文件夹</div>
        <div class="drop-sub">
          导入至：<strong>{{ currentPath || '全部资料（根目录）' }}</strong>
        </div>
        <div class="drop-formats">支持 PDF、PPTX、DOCX、Markdown</div>
      </div>
    </div>

    <!-- Left Nested Directory Tree (Collapsible) -->
    <aside class="tree-pane" :class="{ collapsed: treeCollapsed }">
      <div class="tree-header">
        <span>目录结构</span>
        <div class="tree-head-ops">
          <button class="btn btn-ghost btn-xs" title="刷新目录" @click="emit('refresh')">
            <RefreshCw :size="13" />
          </button>
          <button class="btn btn-ghost btn-xs" title="收起目录树" @click="toggleTreeCollapsed">
            <PanelLeftClose :size="14" />
          </button>
        </div>
      </div>
      <div class="tree-scroll">
        <FolderTreeNode
          v-if="tree"
          :node="tree"
          :currentPath="currentPath"
          @select="currentPath = $event; searchText = ''"
        />
      </div>
      <div class="tree-foot">
        <button class="btn btn-ghost btn-xs" style="width: 100%" @click="emit('open-settings')">
          调整默认解析与看图设置 →
        </button>
      </div>
    </aside>

    <!-- Main Cloud-Drive Browser -->
    <section class="drive-main">
      <!-- Top Action Toolbar -->
      <div class="drive-toolbar">
        <div class="toolbar-left">
          <button
            v-if="treeCollapsed"
            class="btn btn-sm"
            title="展开目录树"
            @click="toggleTreeCollapsed"
          >
            <PanelLeftOpen :size="14" /> 目录
          </button>
          <button class="btn btn-primary btn-sm" :disabled="uploading" @click="folderInputRef?.click()">
            <FolderUp :size="14" /> 上传文件夹
          </button>
          <button class="btn btn-sm" :disabled="uploading" @click="fileInputRef?.click()">
            <Upload :size="14" /> 上传文件
          </button>
          <div class="help-wrap" @mouseenter="showHelpTip = true" @mouseleave="showHelpTip = false">
            <button
              class="btn btn-ghost btn-sm help-btn"
              title="上传与使用提示"
              @click="showHelpTip = !showHelpTip"
            >
              <HelpCircle :size="15" />
            </button>
            <div v-if="showHelpTip" class="help-popover">
              <div class="hp-title">使用说明</div>
              <ul class="hp-list">
                <li>拖拽文件或文件夹到右侧列表即可上传，保留原目录结构。</li>
                <li>点击文档打开阅读器，查看原文、摘要和图示。</li>
                <li>勾选“已就绪”文档可限定问答范围。</li>
                <li>解析和看图选项在“系统设置”中调整。</li>
              </ul>
            </div>
          </div>
          <input ref="fileInputRef" type="file" multiple accept=".pdf,.pptx,.docx,.md" hidden @change="handleFileInput" />
          <input ref="folderInputRef" type="file" webkitdirectory multiple hidden @change="handleFileInput" />

          <button
            v-if="selectedDocIds.length > 0"
            class="btn btn-soft btn-sm"
            @click="emit('ask-with-selected')"
          >
            <MessageSquare :size="14" /> 用所选 {{ selectedDocIds.length }} 份文档去提问
          </button>
        </div>

        <div class="toolbar-right">
          <div class="search-box">
            <Search :size="14" class="s-ico" />
            <input v-model="searchText" type="text" placeholder="搜索全部资料..." class="s-input" />
            <button v-if="searchText" class="s-clear" @click="searchText = ''"><X :size="12" /></button>
          </div>
          <div class="view-switch">
            <button class="vs-btn" :class="{ active: viewMode === 'list' }" title="列表视图" @click="viewMode = 'list'">
              <List :size="15" />
            </button>
            <button class="vs-btn" :class="{ active: viewMode === 'grid' }" title="图标视图" @click="viewMode = 'grid'">
              <LayoutGrid :size="15" />
            </button>
          </div>
        </div>
      </div>

      <!-- Selected Documents Intuitive Chip Bar -->
      <div v-if="selectedDocs.length" class="selected-bar">
        <span class="sel-label">已选入对话范围 ({{ selectedDocs.length }})：</span>
        <div class="sel-chips">
          <span v-for="sd in selectedDocs" :key="sd.id" class="sel-chip">
            <span class="sel-chip-name" :title="sd.file_name">{{ sd.file_name }}</span>
            <button class="sel-chip-x" title="移出" @click="toggleDoc(sd.id)"><X :size="11" /></button>
          </span>
        </div>
        <button class="btn btn-ghost btn-xs" @click="emit('update:selectedDocIds', [])">清空</button>
      </div>

      <!-- Upload Progress Bar -->
      <div v-if="uploading" class="upload-bar">
        <span>正在上传文件（{{ uploadPct }}%）...</span>
        <div class="bar-track"><div class="bar-fill" :style="{ width: `${uploadPct}%` }"></div></div>
      </div>

      <!-- Breadcrumb Bar -->
      <div class="crumb-bar">
        <div class="crumbs">
          <template v-for="(c, i) in breadcrumbs" :key="c.path">
            <ChevronRight v-if="i > 0" :size="13" color="#94a3b8" />
            <button
              class="crumb-btn"
              :class="{ current: i === breadcrumbs.length - 1 }"
              @click="currentPath = c.path; searchText = ''"
            >
              {{ c.name }}
            </button>
          </template>
          <span v-if="searchText" class="crumb-search">/ 搜索“{{ searchText }}”</span>
        </div>
        <div class="crumb-meta">
          共 {{ visibleSubfolders.length }} 个文件夹，{{ visibleFiles.length }} 份文档
        </div>
      </div>

      <!-- LIST VIEW -->
      <div v-if="viewMode === 'list'" class="drive-content">
        <table class="file-table">
          <thead>
            <tr>
              <th style="width: 36px">
                <input
                  type="checkbox"
                  title="全选当前目录中已就绪的文档"
                  :checked="allVisibleReadySelected"
                  :disabled="!visibleFiles.some((f) => f.status === 'ready')"
                  @change="toggleSelectAllVisible"
                />
              </th>
              <th>名称</th>
              <th style="width: 86px">大小</th>
              <th style="width: 68px">页数</th>
              <th style="width: 112px">状态</th>
              <th style="width: 205px; text-align: right">操作</th>
            </tr>
          </thead>
          <tbody>
            <!-- Subfolders -->
            <tr
              v-for="folder in visibleSubfolders"
              :key="folder.path"
              class="folder-row"
              @dblclick="currentPath = folder.path"
            >
              <td>
                <button class="btn btn-ghost btn-xs" title="一键勾选该文件夹下所有已就绪文档" @click.stop="selectFolderDocs(folder.path)">
                  <CheckSquare :size="13" />
                </button>
              </td>
              <td class="name-cell" @click="currentPath = folder.path">
                <Folder :size="18" color="#f59e0b" fill="#fef3c7" />
                <span class="fname">{{ folder.name }}</span>
                <span class="folder-cnt">{{ folder.doc_count }} 项</span>
              </td>
              <td class="muted">{{ formatSize(folder.total_bytes) }}</td>
              <td class="muted">-</td>
              <td><span class="tag">文件夹</span></td>
              <td class="ops-cell">
                <button class="btn btn-ghost btn-xs" @click="currentPath = folder.path">打开</button>
                <button class="btn btn-ghost btn-xs" @click="selectFolderDocs(folder.path)">选中全部</button>
              </td>
            </tr>

            <!-- Files -->
            <tr
              v-for="doc in visibleFiles"
              :key="doc.id"
              class="file-row"
              :class="{ selected: selectedDocIds.includes(doc.id), unselectable: doc.status !== 'ready' }"
            >
              <td>
                <input
                  type="checkbox"
                  :checked="selectedDocIds.includes(doc.id)"
                  :disabled="doc.status !== 'ready'"
                  :title="statusMeta(doc.status).tip"
                  @change="toggleDoc(doc.id)"
                />
              </td>
              <td class="name-cell" @click="onClickFileTitle(doc)">
                <Presentation v-if="doc.file_ext === '.pptx'" :size="18" :color="fileColor(doc.file_ext)" />
                <FileCode2 v-else-if="doc.file_ext === '.md'" :size="18" :color="fileColor(doc.file_ext)" />
                <FileSpreadsheet v-else-if="doc.file_ext === '.docx'" :size="18" :color="fileColor(doc.file_ext)" />
                <FileText v-else :size="18" :color="fileColor(doc.file_ext)" />
                <div class="fname-wrap">
                  <div class="fname-line">
                    <span class="fname">{{ doc.file_name }}</span>
                    <button
                      v-if="(doc.version || 1) > 1 || (doc.version_count || 1) > 1"
                      class="ver-pill"
                      title="点击查看历史版本与一键回滚"
                      @click.stop="openVersionModal(doc)"
                    >
                      v{{ doc.version || 1 }}
                    </button>
                  </div>
                  <span v-if="searchText && doc.folder_path" class="fpath">{{ doc.folder_path }}</span>
                </div>
              </td>
              <td class="muted">{{ formatSize(doc.file_size_bytes) }}</td>
              <td class="muted">{{ doc.page_count || '-' }}</td>
              <td>
                <span class="tag" :class="statusMeta(doc.status).cls" :title="statusMeta(doc.status).tip">
                  {{ statusMeta(doc.status).label }}
                </span>
              </td>
              <td class="ops-cell">
                <button
                  v-if="doc.status === 'ready' || (doc.file_ext === '.pdf' && doc.has_source_file)"
                  class="btn btn-soft btn-xs"
                  title="打开分栏阅读器"
                  @click="emit('open-reader', { doc, tab: 'summary' })"
                >
                  <BookOpen :size="12" /> 阅读
                </button>
                <a
                  v-if="doc.file_ext !== '.pdf' && doc.has_source_file"
                  :href="`/api/documents/${doc.id}/file?download=true`"
                  class="btn btn-ghost btn-xs"
                  style="text-decoration: none"
                  title="下载原文件"
                >
                  <Download :size="12" /> 下载
                </a>
                <button
                  v-if="doc.status === 'needs_vlm'"
                  class="btn btn-soft btn-xs"
                  :disabled="busyAction"
                  @click="emit('run-doc-vlm', doc)"
                >
                  <Wand2 :size="12" /> 立即解析
                </button>
                <button class="btn btn-ghost btn-xs" title="查看文档版本历史" @click="openVersionModal(doc)">
                  <History :size="12" />
                </button>
                <button class="btn btn-ghost btn-xs" style="color: #dc2626" title="删除" @click="emit('delete-doc', doc)">
                  <Trash2 :size="12" />
                </button>
              </td>
            </tr>
          </tbody>
        </table>
        <div v-if="!visibleSubfolders.length && !visibleFiles.length" class="empty-drive">
          <FolderUp :size="36" color="#94a3b8" />
          <div>当前目录为空，拖拽文件或文件夹到此处上传</div>
        </div>
        <div v-else class="drop-footer-hint">
          <FolderUp :size="13" /> 拖拽文件或文件夹到此处上传
        </div>
      </div>

      <!-- ICON GRID VIEW -->
      <div v-else class="drive-content">
        <div class="grid-wrap">
          <div
            v-for="folder in visibleSubfolders"
            :key="folder.path"
            class="grid-card folder-tile"
            @click="currentPath = folder.path"
          >
            <Folder :size="44" color="#f59e0b" fill="#fef3c7" />
            <div class="grid-name" :title="folder.name">{{ folder.name }}</div>
            <div class="grid-sub">{{ folder.doc_count }} 份资料，{{ formatSize(folder.total_bytes) }}</div>
          </div>

          <div
            v-for="doc in visibleFiles"
            :key="doc.id"
            class="grid-card"
            :class="{ selected: selectedDocIds.includes(doc.id), unselectable: doc.status !== 'ready' }"
            @click="doc.status === 'ready' && toggleDoc(doc.id)"
          >
            <input
              type="checkbox"
              class="grid-chk"
              :checked="selectedDocIds.includes(doc.id)"
              :disabled="doc.status !== 'ready'"
              :title="statusMeta(doc.status).tip"
              @click.stop
              @change="toggleDoc(doc.id)"
            />
            <div class="grid-icon-box" :style="{ background: `${fileColor(doc.file_ext)}14` }">
              <Presentation v-if="doc.file_ext === '.pptx'" :size="32" :color="fileColor(doc.file_ext)" />
              <FileCode2 v-else-if="doc.file_ext === '.md'" :size="32" :color="fileColor(doc.file_ext)" />
              <FileSpreadsheet v-else-if="doc.file_ext === '.docx'" :size="32" :color="fileColor(doc.file_ext)" />
              <FileText v-else :size="32" :color="fileColor(doc.file_ext)" />
            </div>
            <div class="grid-name" :title="doc.file_name">{{ doc.file_name }}</div>
            <div class="grid-sub">{{ formatSize(doc.file_size_bytes) }} / {{ statusMeta(doc.status).label }}</div>
            <div class="grid-hover-ops" @click.stop>
              <button
                v-if="doc.status === 'ready' || (doc.file_ext === '.pdf' && doc.has_source_file)"
                class="btn btn-soft btn-xs"
                @click="emit('open-reader', { doc, tab: 'summary' })"
              >
                <BookOpen :size="11" /> 阅读
              </button>
              <button v-if="doc.status === 'needs_vlm'" class="btn btn-soft btn-xs" @click="emit('run-doc-vlm', doc)">立即解析</button>
            </div>
          </div>
        </div>
        <div v-if="!visibleSubfolders.length && !visibleFiles.length" class="empty-drive">
          <FolderUp :size="36" color="#94a3b8" />
          <div>当前目录为空，拖拽文件或文件夹到此处上传</div>
        </div>
        <div v-else class="drop-footer-hint">
          <FolderUp :size="13" /> 拖拽文件或文件夹到此处上传
        </div>
      </div>
    </section>

    <!-- Document Version History Modal -->
    <div v-if="verModalDoc" class="mini-modal-bg" @click="verModalDoc = null">
      <div class="card mini-modal" style="width: 560px" @click.stop>
        <div class="mm-head">
          <div>
            <h3>文档版本历史与回滚</h3>
            <div class="mm-sub">{{ verModalDoc.file_name }}（逻辑键：{{ verModalDoc.doc_key || verModalDoc.rel_path }}）</div>
          </div>
          <button class="btn btn-ghost btn-xs" @click="verModalDoc = null"><X :size="15" /></button>
        </div>
        <div class="mm-body">
          <div v-if="verLoading" class="muted" style="padding: 16px; text-align: center">加载版本记录...</div>
          <div v-else class="ver-list">
            <div v-for="v in verList" :key="v.id" class="ver-item" :class="{ active: v.is_active }">
              <div class="ver-left">
                <div class="ver-top">
                  <span class="tag" :class="v.is_active ? 'tag-green' : 'tag-blue'">v{{ v.version }}{{ v.is_active ? ' 当前生效' : ' 已归档' }}</span>
                  <span class="muted">SHA256: {{ v.sha256_short }}</span>
                  <span class="muted">{{ v.chunk_count }} 切片</span>
                </div>
                <div class="muted" style="font-size: 11.5px">入库时间：{{ v.created_at.slice(0, 19).replace('T', ' ') }}</div>
              </div>
              <button
                v-if="!v.is_active && v.status === 'ready'"
                class="btn btn-soft btn-xs"
                @click="onActivateVersion(v)"
              >
                回滚为此版本
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.library-shell { position: relative; display: flex; height: 100%; overflow: hidden; background: var(--bg-canvas); }
.drop-overlay {
  position: absolute; inset: 12px; z-index: 40;
  background: rgba(239, 246, 255, 0.94); border: 2px dashed var(--primary);
  border-radius: 14px; display: flex; align-items: center; justify-content: center;
  backdrop-filter: blur(4px);
}
.drop-box { text-align: center; display: flex; flex-direction: column; align-items: center; gap: 10px; }
.drop-title { font-size: 18px; font-weight: 600; color: var(--primary); }
.drop-sub { font-size: 13px; color: var(--text-body); }
.drop-formats { font-size: 12px; color: var(--text-muted); }

.tree-pane {
  width: 242px; flex-shrink: 0; background: var(--bg-surface);
  border-right: 1px solid var(--border); display: flex; flex-direction: column;
  transition: width 0.2s cubic-bezier(0.4, 0, 0.2, 1), opacity 0.16s ease;
  overflow: hidden;
}
.tree-pane.collapsed { width: 0; border-right: none; opacity: 0; pointer-events: none; }
.tree-header {
  padding: 13px 12px 13px 14px; font-weight: 600; font-size: 13px; color: var(--text-main);
  border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center;
  white-space: nowrap;
}
.tree-head-ops { display: flex; align-items: center; gap: 2px; }
.tree-scroll { flex: 1; overflow-y: auto; padding: 8px; }
.tree-foot { padding: 8px; border-top: 1px solid var(--border); background: var(--bg-subtle); white-space: nowrap; }

.drive-main { flex: 1; display: flex; flex-direction: column; overflow: hidden; min-width: 0; }
.drive-toolbar {
  padding: 12px 18px; background: var(--bg-surface); border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
}
.toolbar-left, .toolbar-right { display: flex; align-items: center; gap: 8px; }
.help-wrap { position: relative; display: inline-flex; align-items: center; }
.help-btn { padding: 5px 6px; color: var(--text-muted); }
.help-btn:hover { color: var(--primary); }
.help-popover {
  position: absolute; top: calc(100% + 6px); left: 0; z-index: 50; width: 320px;
  background: #ffffff; border: 1px solid var(--border-strong); border-radius: 10px;
  padding: 12px 14px; box-shadow: 0 12px 30px rgba(15, 23, 42, 0.12);
}
.hp-title { font-size: 13px; font-weight: 600; color: var(--text-main); margin-bottom: 8px; }
.hp-list { margin: 0; padding-left: 16px; display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--text-body); line-height: 1.55; }
.hp-list strong { color: var(--text-main); }
.search-box { position: relative; display: flex; align-items: center; }
.s-ico { position: absolute; left: 9px; color: var(--text-dim); }
.s-input { padding: 6px 26px 6px 28px; width: 220px; font-size: 12.5px; }
.s-clear { position: absolute; right: 6px; border: none; background: none; color: var(--text-dim); }
.view-switch { display: inline-flex; border: 1px solid var(--border-strong); border-radius: 8px; overflow: hidden; }
.vs-btn { padding: 5px 9px; border: none; background: var(--bg-surface); color: var(--text-muted); display: flex; align-items: center; }
.vs-btn.active { background: var(--primary-soft); color: var(--primary); }

.selected-bar {
  padding: 8px 18px; background: #eff6ff; border-bottom: 1px solid #bfdbfe;
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
}
.sel-label { font-size: 12px; font-weight: 600; color: var(--primary); white-space: nowrap; }
.sel-chips { display: flex; flex-wrap: wrap; gap: 6px; flex: 1; max-height: 62px; overflow-y: auto; }
.sel-chip {
  display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 999px;
  background: #ffffff; border: 1px solid #93c5fd; color: #1e40af; font-size: 11.5px; max-width: 240px;
}
.sel-chip-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sel-chip-x { border: none; background: none; color: #64748b; display: inline-flex; align-items: center; padding: 0; }
.sel-chip-x:hover { color: #dc2626; }

.upload-bar {
  padding: 8px 18px; background: var(--primary-soft); border-bottom: 1px solid var(--primary-border);
  display: flex; align-items: center; gap: 12px; font-size: 12px; color: var(--primary);
}
.bar-track { flex: 1; height: 6px; background: #dbeafe; border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; background: var(--primary); transition: width 0.2s; }

.crumb-bar {
  padding: 9px 18px; background: var(--bg-subtle); border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
}
.crumbs { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
.crumb-btn { border: none; background: none; font-size: 12.5px; color: var(--text-muted); padding: 2px 4px; border-radius: 4px; }
.crumb-btn:hover { background: var(--bg-hover); color: var(--primary); }
.crumb-btn.current { color: var(--text-main); font-weight: 600; }
.crumb-search { font-size: 12px; color: var(--primary); }
.crumb-meta { font-size: 11.5px; color: var(--text-dim); white-space: nowrap; }

.drive-content { flex: 1; overflow-y: auto; padding: 14px 18px; }
.file-table { width: 100%; border-collapse: collapse; background: var(--bg-surface); border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }
.file-table th { text-align: left; padding: 10px 12px; font-size: 12px; font-weight: 600; color: var(--text-muted); background: var(--bg-subtle); border-bottom: 1px solid var(--border); }
.file-table td { padding: 10px 12px; border-bottom: 1px solid #f1f5f9; font-size: 13px; vertical-align: middle; }
.file-table tr:last-child td { border-bottom: none; }
.file-table tbody tr:hover { background: #f8fafc; }
.file-row.selected { background: var(--primary-soft) !important; }
.file-row.unselectable { opacity: 0.78; }
.name-cell { display: flex; align-items: center; gap: 10px; cursor: pointer; }
.fname-wrap { display: flex; flex-direction: column; min-width: 0; }
.fname { color: var(--text-main); font-weight: 500; word-break: break-all; }
.fname:hover { color: var(--primary); }
.fpath { font-size: 11px; color: var(--text-dim); }
.folder-cnt { font-size: 11.5px; color: var(--text-dim); }
.muted { color: var(--text-muted); font-size: 12px; }
.ops-cell { text-align: right; white-space: nowrap; }

.grid-wrap { display: grid; grid-template-columns: repeat(auto-fill, minmax(172px, 1fr)); gap: 14px; }
.grid-card {
  position: relative; background: var(--bg-surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 16px 12px 12px; display: flex; flex-direction: column;
  align-items: center; text-align: center; gap: 8px; cursor: pointer;
  transition: all 0.15s; box-shadow: var(--shadow-sm);
}
.grid-card:hover { border-color: var(--primary-border); box-shadow: var(--shadow-md); transform: translateY(-1px); }
.grid-card.selected { border-color: var(--primary); background: var(--primary-soft); }
.grid-card.unselectable { opacity: 0.75; }
.grid-chk { position: absolute; top: 10px; left: 10px; }
.grid-icon-box { width: 54px; height: 54px; border-radius: 12px; display: flex; align-items: center; justify-content: center; }
.grid-name { font-size: 12.5px; font-weight: 500; color: var(--text-main); line-height: 1.4; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; word-break: break-all; }
.grid-sub { font-size: 11px; color: var(--text-dim); }
.grid-hover-ops { display: flex; gap: 5px; flex-wrap: wrap; justify-content: center; margin-top: 2px; }

.empty-drive { padding: 60px 20px; text-align: center; color: var(--text-muted); display: flex; flex-direction: column; align-items: center; gap: 10px; }
.drop-footer-hint {
  margin-top: 14px; padding: 10px 14px; border: 1px dashed var(--border-strong); border-radius: 9px;
  background: var(--bg-subtle); color: var(--text-muted); font-size: 12px;
  display: flex; align-items: center; justify-content: center; gap: 6px;
}
.fname-line { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.ver-pill {
  border: 1px solid #bfdbfe; background: #eff6ff; color: #1d4ed8;
  border-radius: 999px; font-size: 10.5px; font-weight: 600; padding: 0 6px; cursor: pointer;
}
.mini-modal-bg {
  position: fixed; inset: 0; z-index: 85; background: rgba(15, 23, 42, 0.45);
  display: flex; align-items: center; justify-content: center; padding: 20px;
}
.mini-modal { width: 460px; max-width: 95vw; display: flex; flex-direction: column; overflow: hidden; }
.mm-head { padding: 14px 18px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
.mm-head h3 { font-size: 15px; color: var(--text-main); }
.mm-sub { font-size: 11.5px; color: var(--text-muted); margin-top: 2px; word-break: break-all; }
.mm-body { padding: 14px 18px; display: flex; flex-direction: column; gap: 10px; max-height: 60vh; overflow-y: auto; }
.ver-list { display: flex; flex-direction: column; gap: 8px; }
.ver-item {
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 10px 12px; border-radius: 9px; border: 1px solid var(--border); background: var(--bg-surface);
}
.ver-item.active { border-color: #bbf7d0; background: #f0fdf4; }
.ver-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }
</style>
