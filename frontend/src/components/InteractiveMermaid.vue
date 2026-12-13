<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import mermaid from 'mermaid'
import {
  ZoomIn, ZoomOut, RotateCcw, Maximize2, X, Copy, Check, Code2,
  Loader2, MapPin, MessageSquare,
} from 'lucide-vue-next'
import type { FlowNodeMeta } from '../api'

mermaid.initialize({
  startOnLoad: false,
  theme: 'neutral',
  securityLevel: 'strict',
  flowchart: { curve: 'basis', padding: 14, nodeSpacing: 36, rankSpacing: 44 },
})

const props = defineProps<{
  code: string
  nodeMeta?: Record<string, FlowNodeMeta>
  title?: string
  showAskAction?: boolean
  compact?: boolean
}>()

const emit = defineEmits<{
  (e: 'node-click', meta: FlowNodeMeta): void
  (e: 'ask-node', meta: FlowNodeMeta): void
}>()

const svgHtml = ref('')
const renderErr = ref('')
const rendering = ref(false)
const zoom = ref(1)
const showSource = ref(false)
const copied = ref(false)
const expandedModal = ref(false)
const modalZoom = ref(1)
const selectedNodeId = ref<string | null>(null)
const stageRef = ref<HTMLElement | null>(null)
const modalStageRef = ref<HTMLElement | null>(null)

let seq = 0

const hasProvenance = computed(() => {
  const m = props.nodeMeta || {}
  return Object.values(m).some((n) => Boolean(n?.chunk_id || n?.page_no || n?.locator_label))
})

const selectedNodeMeta = computed<FlowNodeMeta | null>(() => {
  if (!selectedNodeId.value || !props.nodeMeta) return null
  return props.nodeMeta[selectedNodeId.value] || null
})

function extractSafeNodeId(el: Element): string | null {
  const rawId = el.getAttribute('id') || ''
  // Mermaid generates IDs like "flowchart-N1-0", "flowchart-N12-15", or "N1"
  const m = rawId.match(/(?:^|-)((?:N)\d+)(?:-|$)/)
  if (m && props.nodeMeta?.[m[1]]) return m[1]
  // Fallback: match by label text
  const text = (el.textContent || '').replace(/\s+/g, ' ').trim()
  if (text && props.nodeMeta) {
    for (const [nid, meta] of Object.entries(props.nodeMeta)) {
      if (meta.label && (text === meta.label || text.includes(meta.label))) {
        return nid
      }
    }
  }
  return null
}

function decorateSvg(container: HTMLElement | null) {
  if (!container) return
  const metaMap = props.nodeMeta || {}
  const nodes = Array.from(container.querySelectorAll('g.node'))
  for (const nodeEl of nodes) {
    const nid = extractSafeNodeId(nodeEl)
    if (!nid || !metaMap[nid]) continue
    const meta = metaMap[nid]
    nodeEl.setAttribute('data-flow-node', nid)
    nodeEl.classList.add('flow-interactive-node')
    if (selectedNodeId.value === nid) {
      nodeEl.classList.add('is-selected')
    } else {
      nodeEl.classList.remove('is-selected')
    }
    const existingTitle = nodeEl.querySelector('title')
    const tipParts = [meta.label]
    if (meta.locator_label) tipParts.push(`[${meta.locator_label}]`)
    if (meta.note) tipParts.push(meta.note)
    const tipText = `${tipParts.join(' · ')}（点击定位原文）`
    if (existingTitle) {
      existingTitle.textContent = tipText
    } else {
      const titleEl = document.createElementNS('http://www.w3.org/2000/svg', 'title')
      titleEl.textContent = tipText
      nodeEl.prepend(titleEl)
    }
  }
}

async function renderDiagram() {
  const src = (props.code || '').trim()
  svgHtml.value = ''
  renderErr.value = ''
  selectedNodeId.value = null
  zoom.value = 1
  if (!src) return

  rendering.value = true
  const mySeq = ++seq
  try {
    const { svg } = await mermaid.render(`immd_${Date.now()}_${mySeq}`, src)
    if (mySeq !== seq) return
    svgHtml.value = svg
    await nextTick()
    decorateSvg(stageRef.value)
    if (expandedModal.value) decorateSvg(modalStageRef.value)
  } catch (e: any) {
    if (mySeq !== seq) return
    renderErr.value = e?.message || '流程图渲染失败'
  } finally {
    if (mySeq === seq) rendering.value = false
  }
}

watch(
  () => [props.code, props.nodeMeta] as const,
  () => {
    renderDiagram()
  },
  { immediate: true },
)

watch(selectedNodeId, async () => {
  await nextTick()
  decorateSvg(stageRef.value)
  if (expandedModal.value) decorateSvg(modalStageRef.value)
})

watch(expandedModal, async (open) => {
  if (open) {
    modalZoom.value = 1
    await nextTick()
    decorateSvg(modalStageRef.value)
  }
})

function onStageClick(ev: MouseEvent) {
  const target = (ev.target as Element | null)?.closest?.('[data-flow-node]')
  if (!target) return
  const nid = target.getAttribute('data-flow-node')
  if (!nid || !props.nodeMeta?.[nid]) return
  selectedNodeId.value = nid
  emit('node-click', props.nodeMeta[nid])
}

function adjustZoom(delta: number, isModal = false) {
  if (isModal) {
    modalZoom.value = Math.min(2.4, Math.max(0.5, Number((modalZoom.value + delta).toFixed(2))))
  } else {
    zoom.value = Math.min(2.2, Math.max(0.5, Number((zoom.value + delta).toFixed(2))))
  }
}

function copyCode() {
  navigator.clipboard?.writeText(props.code || '')
  copied.value = true
  window.setTimeout(() => {
    copied.value = false
  }, 1600)
}
</script>

<template>
  <div class="immd-root" :class="{ compact }">
    <!-- Toolbar -->
    <div class="immd-toolbar">
      <div class="immd-hint">
        <template v-if="hasProvenance">
          <MapPin :size="12" color="#2563eb" />
          <span>点击节点定位原文</span>
        </template>
      </div>
      <div class="immd-tools">
        <button type="button" class="tool-btn" title="缩小" @click="adjustZoom(-0.15)">
          <ZoomOut :size="13" />
        </button>
        <span class="zoom-txt">{{ Math.round(zoom * 100) }}%</span>
        <button type="button" class="tool-btn" title="放大" @click="adjustZoom(0.15)">
          <ZoomIn :size="13" />
        </button>
        <button v-if="zoom !== 1" type="button" class="tool-btn" title="重置缩放" @click="zoom = 1">
          <RotateCcw :size="12" />
        </button>
        <button type="button" class="tool-btn" :class="{ active: showSource }" title="查看源码" @click="showSource = !showSource">
          <Code2 :size="13" />
        </button>
        <button type="button" class="tool-btn" title="复制 Mermaid 代码" @click="copyCode">
          <Check v-if="copied" :size="13" color="#16a34a" />
          <Copy v-else :size="13" />
        </button>
        <button type="button" class="tool-btn" title="放大全屏查看" @click="expandedModal = true">
          <Maximize2 :size="13" />
        </button>
      </div>
    </div>

    <!-- Main SVG Stage -->
    <div class="immd-stage-wrap">
      <div v-if="rendering" class="immd-state">
        <Loader2 :size="16" class="spin-ico" color="#2563eb" />
        <span>正在渲染流程图...</span>
      </div>
      <div v-else-if="renderErr" class="immd-err">
        流程图渲染失败：{{ renderErr }}
      </div>
      <div
        v-else-if="svgHtml"
        ref="stageRef"
        class="immd-stage"
        @click="onStageClick"
      >
        <div
          class="immd-zoom-inner"
          :style="{ transform: `scale(${zoom})`, transformOrigin: 'top center' }"
          v-html="svgHtml"
        ></div>
      </div>
    </div>

    <!-- Selected Node Provenance Bar -->
    <div v-if="selectedNodeMeta" class="node-detail-bar">
      <div class="nd-main">
        <div class="nd-top">
          <span class="nd-title">{{ selectedNodeMeta.label }}</span>
          <span v-if="selectedNodeMeta.locator_label" class="nd-loc">
            <MapPin :size="11" /> {{ selectedNodeMeta.locator_label }}
          </span>
        </div>
        <div v-if="selectedNodeMeta.note" class="nd-note">{{ selectedNodeMeta.note }}</div>
      </div>
      <div class="nd-ops">
        <button
          v-if="selectedNodeMeta.chunk_id || selectedNodeMeta.page_no"
          type="button"
          class="btn btn-soft btn-xs"
          @click="emit('node-click', selectedNodeMeta)"
        >
          <MapPin :size="11" /> 定位原文
        </button>
        <button
          v-if="showAskAction"
          type="button"
          class="btn btn-xs"
          @click="emit('ask-node', selectedNodeMeta)"
        >
          <MessageSquare :size="11" /> 追问此步
        </button>
      </div>
    </div>

    <!-- Optional Mermaid Source Code -->
    <pre v-if="showSource || renderErr" class="immd-source"><code>{{ code }}</code></pre>

    <!-- Fullscreen Lightbox Modal for Large Flowcharts -->
    <Teleport to="body">
      <div v-if="expandedModal" class="immd-modal-backdrop" @click="expandedModal = false">
        <div class="immd-modal card" @click.stop>
          <div class="immd-modal-head">
            <div class="immd-modal-title">{{ title || '业务流程图预览' }}</div>
            <div class="immd-tools">
              <button type="button" class="tool-btn" @click="adjustZoom(-0.2, true)"><ZoomOut :size="14" /></button>
              <span class="zoom-txt">{{ Math.round(modalZoom * 100) }}%</span>
              <button type="button" class="tool-btn" @click="adjustZoom(0.2, true)"><ZoomIn :size="14" /></button>
              <button type="button" class="tool-btn" @click="modalZoom = 1"><RotateCcw :size="13" /></button>
              <button type="button" class="tool-btn" @click="copyCode">
                <Check v-if="copied" :size="14" color="#16a34a" />
                <Copy v-else :size="14" />
              </button>
              <button type="button" class="tool-btn" @click="expandedModal = false"><X :size="15" /></button>
            </div>
          </div>
          <div ref="modalStageRef" class="immd-modal-body" @click="onStageClick">
            <div
              class="immd-zoom-inner"
              :style="{ transform: `scale(${modalZoom})`, transformOrigin: 'top center' }"
              v-html="svgHtml"
            ></div>
          </div>
          <div v-if="selectedNodeMeta" class="immd-modal-foot">
            <span class="nd-title">{{ selectedNodeMeta.label }}</span>
            <span v-if="selectedNodeMeta.locator_label" class="nd-loc">
              <MapPin :size="11" /> {{ selectedNodeMeta.locator_label }}
            </span>
            <span v-if="selectedNodeMeta.note" class="nd-note" style="flex: 1">{{ selectedNodeMeta.note }}</span>
            <button
              v-if="selectedNodeMeta.chunk_id || selectedNodeMeta.page_no"
              type="button"
              class="btn btn-primary btn-xs"
              @click="emit('node-click', selectedNodeMeta); expandedModal = false"
            >
              定位到原文
            </button>
          </div>
        </div>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.immd-root {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.immd-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  border-radius: 8px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  flex-wrap: wrap;
}
.immd-hint {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11.5px;
  color: var(--primary);
  font-weight: 500;
}
.immd-hint-muted {
  color: var(--text-dim);
  font-weight: 400;
}
.immd-tools {
  display: flex;
  align-items: center;
  gap: 4px;
}
.tool-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 6px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-muted);
  transition: all 0.14s;
}
.tool-btn:hover {
  background: #ffffff;
  border-color: var(--border);
  color: var(--text-main);
}
.tool-btn.active {
  background: var(--primary-soft);
  border-color: var(--primary-border);
  color: var(--primary);
}
.zoom-txt {
  font-size: 11px;
  color: var(--text-muted);
  min-width: 36px;
  text-align: center;
  font-variant-numeric: tabular-nums;
}

.immd-stage-wrap {
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: auto;
  min-height: 180px;
  max-height: 540px;
  padding: 14px;
}
.immd-root.compact .immd-stage-wrap {
  max-height: 460px;
}
.immd-stage {
  display: flex;
  justify-content: center;
  min-width: fit-content;
}
.immd-zoom-inner {
  transition: transform 0.14s ease;
}
.immd-zoom-inner :deep(svg) {
  max-width: 100%;
  height: auto;
  display: block;
}
.immd-zoom-inner :deep(.flow-interactive-node) {
  cursor: pointer;
}
.immd-zoom-inner :deep(.flow-interactive-node rect),
.immd-zoom-inner :deep(.flow-interactive-node polygon),
.immd-zoom-inner :deep(.flow-interactive-node path),
.immd-zoom-inner :deep(.flow-interactive-node circle) {
  transition: stroke 0.15s, stroke-width 0.15s, filter 0.15s;
}
.immd-zoom-inner :deep(.flow-interactive-node:hover rect),
.immd-zoom-inner :deep(.flow-interactive-node:hover polygon),
.immd-zoom-inner :deep(.flow-interactive-node:hover path) {
  stroke: #2563eb !important;
  stroke-width: 2px !important;
  filter: drop-shadow(0 2px 6px rgba(37, 99, 235, 0.2));
}
.immd-zoom-inner :deep(.flow-interactive-node.is-selected rect),
.immd-zoom-inner :deep(.flow-interactive-node.is-selected polygon),
.immd-zoom-inner :deep(.flow-interactive-node.is-selected path) {
  stroke: #1d4ed8 !important;
  stroke-width: 2.5px !important;
  fill: #eff6ff !important;
}

.immd-state {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 40px 16px;
  color: var(--text-muted);
  font-size: 13px;
}
.immd-err {
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--danger-bg);
  color: var(--danger);
  font-size: 12.5px;
}

.node-detail-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 9px;
  background: #f8fbff;
  border: 1px solid var(--primary-border);
  flex-wrap: wrap;
}
.nd-main {
  flex: 1;
  min-width: 180px;
}
.nd-top {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-wrap: wrap;
}
.nd-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-main);
}
.nd-loc {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 1px 7px;
  border-radius: 999px;
  background: var(--primary-soft);
  border: 1px solid var(--primary-border);
  color: var(--primary);
  font-size: 11px;
  font-weight: 600;
}
.nd-note {
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 3px;
  line-height: 1.45;
}
.nd-ops {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.immd-source {
  background: #f8fafc;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 11.5px;
  line-height: 1.55;
  color: var(--text-body);
  overflow-x: auto;
  white-space: pre;
}

.immd-modal-backdrop {
  position: fixed;
  inset: 0;
  z-index: 140;
  background: rgba(15, 23, 42, 0.58);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
}
.immd-modal {
  width: min(1180px, 94vw);
  height: min(86vh, 860px);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  background: #ffffff;
}
.immd-modal-head {
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.immd-modal-title {
  font-size: 14.5px;
  font-weight: 700;
  color: var(--text-main);
}
.immd-modal-body {
  flex: 1;
  overflow: auto;
  padding: 20px;
  background: #fafcff;
  display: flex;
  justify-content: center;
}
.immd-modal-foot {
  padding: 10px 16px;
  border-top: 1px solid var(--border);
  background: #f8fbff;
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.spin-ico {
  animation: spin360 0.9s linear infinite;
  flex-shrink: 0;
}
@keyframes spin360 {
  to { transform: rotate(360deg); }
}
</style>
