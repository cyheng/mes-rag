<script setup lang="ts">
import { ref } from 'vue'
import { ChevronRight, ChevronDown, Folder, FolderOpen } from 'lucide-vue-next'
import type { FolderNode } from '../api'

const props = defineProps<{
  node: FolderNode
  currentPath: string
  depth?: number
}>()

const emit = defineEmits<{
  (e: 'select', path: string): void
}>()

const expanded = ref((props.depth ?? 0) < 1)

function toggleExpand(ev: Event) {
  ev.stopPropagation()
  expanded.value = !expanded.value
}
</script>

<template>
  <div class="tree-node">
    <div
      class="tree-row"
      :class="{ active: currentPath === node.path }"
      :style="{ paddingLeft: `${8 + (depth ?? 0) * 14}px` }"
      @click="emit('select', node.path)"
    >
      <span class="chev" @click="node.children.length && toggleExpand($event)">
        <ChevronDown v-if="node.children.length && expanded" :size="13" />
        <ChevronRight v-else-if="node.children.length" :size="13" />
      </span>
      <FolderOpen v-if="currentPath === node.path || expanded" :size="15" color="#f59e0b" class="ico" />
      <Folder v-else :size="15" color="#f59e0b" class="ico" />
      <span class="node-name" :title="node.name">{{ node.name }}</span>
      <span class="node-count">{{ node.doc_count }}</span>
    </div>

    <div v-if="expanded && node.children.length">
      <FolderTreeNode
        v-for="child in node.children"
        :key="child.path"
        :node="child"
        :currentPath="currentPath"
        :depth="(depth ?? 0) + 1"
        @select="emit('select', $event)"
      />
    </div>
  </div>
</template>

<style scoped>
.tree-row {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 6px 8px;
  border-radius: 7px;
  cursor: pointer;
  color: var(--text-body);
  font-size: 12.5px;
  user-select: none;
  transition: background 0.12s;
}
.tree-row:hover { background: var(--bg-hover); }
.tree-row.active { background: var(--primary-soft); color: var(--primary); font-weight: 600; }
.chev { width: 14px; display: inline-flex; align-items: center; justify-content: center; color: var(--text-dim); flex-shrink: 0; }
.ico { flex-shrink: 0; }
.node-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.node-count { font-size: 11px; color: var(--text-dim); flex-shrink: 0; }
.tree-row.active .node-count { color: var(--primary); }
</style>
