<script setup lang="ts">
import { ref, watch } from 'vue'
import {
  Save, Sparkles, Image as ImageIcon, FileText, SlidersHorizontal,
  Cpu, Cloud, Server, PlugZap, CheckCircle2, AlertCircle, Eye, EyeOff,
} from 'lucide-vue-next'
import { api, type IngestionSettings, type ModelsSettingsBundle } from '../api'

const props = defineProps<{
  settings: IngestionSettings
  modelSettings: ModelsSettingsBundle | null
  saving: boolean
  savingModels: boolean
}>()

const emit = defineEmits<{
  (e: 'save', payload: IngestionSettings): void
  (e: 'save-models', payload: ModelsSettingsBundle): void
}>()

const activeTab = ref<'models' | 'ingestion'>('models')
const form = ref<IngestionSettings>({ ...props.settings })
const modelForm = ref<ModelsSettingsBundle | null>(
  props.modelSettings ? JSON.parse(JSON.stringify(props.modelSettings)) : null,
)
const showKeys = ref<Record<string, boolean>>({})
const testingRole = ref<string | null>(null)
const testResults = ref<Record<string, { ok: boolean; detail: string }>>({})

const ROLE_META: Array<{ key: string; title: string; desc: string; color: string; bg: string }> = [
  {
    key: 'llm_chat',
    title: '主对话与推理模型',
    desc: '问答生成、笔记提炼与流程图生成',
    color: '#2563eb',
    bg: '#eff6ff',
  },
  {
    key: 'llm_fast',
    title: '轻量快速模型',
    desc: '摘要生成、追问改写与子查询拆解',
    color: '#0891b2',
    bg: '#ecfeff',
  },
  {
    key: 'vlm_triage',
    title: '图示初筛视觉模型',
    desc: '筛选业务图示页，跳过封面与目录',
    color: '#16a34a',
    bg: '#f0fdf4',
  },
  {
    key: 'vlm_hd',
    title: '图示高清精读模型',
    desc: '识别流程图、架构图与拓扑图内容',
    color: '#7c3aed',
    bg: '#faf5ff',
  },
  {
    key: 'embedding',
    title: '文本向量化模型',
    desc: '文档切片与查询向量化（换维度需重建索引）',
    color: '#d97706',
    bg: '#fffbeb',
  },
  {
    key: 'rerank',
    title: '检索结果精排模型',
    desc: '检索结果重排与相关性阈值过滤',
    color: '#dc2626',
    bg: '#fef2f2',
  },
]

watch(
  () => props.settings,
  (v) => {
    form.value = { ...v }
  },
  { deep: true },
)

watch(
  () => props.modelSettings,
  (v) => {
    if (v) {
      modelForm.value = JSON.parse(JSON.stringify(v))
    }
  },
  { deep: true },
)

function submitIngestion() {
  emit('save', { ...form.value })
}

function submitModels() {
  if (!modelForm.value) return
  emit('save-models', JSON.parse(JSON.stringify(modelForm.value)))
}

function applyPrivateTemplate() {
  if (!modelForm.value) return
  modelForm.value.deployment_mode = 'private'
  const host = 'http://127.0.0.1:11434/v1'
  for (const role of ['llm_chat', 'llm_fast', 'vlm_triage', 'vlm_hd', 'embedding']) {
    if (modelForm.value.models[role]) {
      modelForm.value.models[role].provider = 'ollama_local'
      modelForm.value.models[role].base_url = host
    }
  }
  if (modelForm.value.models.rerank) {
    modelForm.value.models.rerank.provider = 'openai_compatible'
    modelForm.value.models.rerank.base_url = 'http://127.0.0.1:8001/v1/rerank'
  }
}

async function handleTestRole(roleKey: string) {
  if (!modelForm.value || !modelForm.value.models[roleKey]) return
  const cfg = modelForm.value.models[roleKey]
  testingRole.value = roleKey
  delete testResults.value[roleKey]
  try {
    const res = await api.testModelEndpoint({
      role: roleKey,
      provider: cfg.provider,
      base_url: cfg.base_url,
      model: cfg.model,
      api_key_env: cfg.api_key_env,
      api_key: cfg.api_key || '',
      reasoning_effort: cfg.reasoning_effort || '',
    })
    testResults.value[roleKey] = { ok: res.ok, detail: res.detail }
  } catch (e: any) {
    testResults.value[roleKey] = { ok: false, detail: e.message || '测试请求失败' }
  } finally {
    testingRole.value = null
  }
}
</script>

<template>
  <div class="settings-page">
    <div class="s-head">
      <h2>系统设置</h2>
      <button
        v-if="activeTab === 'models'"
        class="btn btn-primary"
        :disabled="savingModels || !modelForm"
        @click="submitModels"
      >
        <Save :size="14" /> {{ savingModels ? '保存中...' : '保存模型配置' }}
      </button>
      <button v-else class="btn btn-primary" :disabled="saving" @click="submitIngestion">
        <Save :size="14" /> {{ saving ? '保存中...' : '保存解析设置' }}
      </button>
    </div>

    <!-- Clean 2-tab Switcher -->
    <div class="s-tabs">
      <button class="s-tab" :class="{ active: activeTab === 'models' }" @click="activeTab = 'models'">
        <Cpu :size="15" /> 模型服务配置
      </button>
      <button class="s-tab" :class="{ active: activeTab === 'ingestion' }" @click="activeTab = 'ingestion'">
        <SlidersHorizontal :size="15" /> 文档解析设置
      </button>
    </div>

    <!-- TAB 1: MODEL & DEPLOYMENT SETTINGS -->
    <div v-if="activeTab === 'models' && modelForm" class="m-wrap">
      <!-- Deployment Mode Banner -->
      <div class="card mode-card">
        <div class="mc-left">
          <div class="s-title" style="margin-bottom: 6px">部署模式</div>
          <div class="mode-pills">
            <button
              class="mode-btn"
              :class="{ active: modelForm.deployment_mode === 'cloud' }"
              @click="modelForm.deployment_mode = 'cloud'"
            >
              <Cloud :size="15" /> 云端 API 模式
            </button>
            <button
              class="mode-btn"
              :class="{ active: modelForm.deployment_mode === 'private' }"
              @click="modelForm.deployment_mode = 'private'"
            >
              <Server :size="15" /> 私有化内网模式
            </button>
          </div>
          <div class="s-desc" style="margin-top: 8px">
            内网部署时，将接口地址改为本地推理服务（Ollama / vLLM 兼容接口）保存即可。
          </div>
        </div>
        <button class="btn btn-soft btn-sm" @click="applyPrivateTemplate">
          填充内网示例地址
        </button>
      </div>

      <!-- 6 Model Role Cards -->
      <div class="model-grid">
        <div v-for="meta in ROLE_META" :key="meta.key" class="card m-card">
          <template v-if="modelForm.models[meta.key]">
            <div class="m-card-head">
              <div>
                <div class="m-title">{{ meta.title }}</div>
                <div class="m-desc">{{ meta.desc }}</div>
              </div>
              <button
                class="btn btn-soft btn-xs"
                :disabled="testingRole === meta.key"
                @click="handleTestRole(meta.key)"
              >
                <PlugZap :size="12" /> {{ testingRole === meta.key ? '测试中...' : '测试连接' }}
              </button>
            </div>

            <div class="m-fields">
              <label class="mf-row">
                <span class="mf-lbl">接口地址 (Base URL)</span>
                <input
                  v-model="modelForm.models[meta.key].base_url"
                  type="text"
                  class="mf-inp"
                  placeholder="https://... 或 http://内网IP:11434/v1"
                />
              </label>

              <label class="mf-row">
                <span class="mf-lbl">模型名称</span>
                <input
                  v-model="modelForm.models[meta.key].model"
                  type="text"
                  class="mf-inp"
                  placeholder="例如 deepseek-v4.1-flash / qwen2.5:14b"
                />
              </label>

              <label class="mf-row">
                <span class="mf-lbl">
                  API 密钥
                  <span v-if="modelForm.models[meta.key].api_key_set" class="key-tag">
                    已配置 ({{ modelForm.models[meta.key].api_key_masked }})
                  </span>
                  <span v-else class="key-tag empty">未配置（本地模型可留空）</span>
                </span>
                <div class="key-inp-wrap">
                  <input
                    v-model="modelForm.models[meta.key].api_key"
                    :type="showKeys[meta.key] ? 'text' : 'password'"
                    class="mf-inp"
                    placeholder="留空则保持当前密钥不变，输入新密钥将覆盖保存"
                  />
                  <button
                    type="button"
                    class="key-eye"
                    @click="showKeys[meta.key] = !showKeys[meta.key]"
                  >
                    <EyeOff v-if="showKeys[meta.key]" :size="14" />
                    <Eye v-else :size="14" />
                  </button>
                </div>
              </label>

              <div class="mf-split">
                <label class="mf-row">
                  <span class="mf-lbl">并发上限</span>
                  <input
                    v-model.number="modelForm.models[meta.key].max_concurrency"
                    type="number"
                    min="1"
                    max="32"
                    class="mf-inp"
                  />
                </label>
                <label class="mf-row">
                  <span class="mf-lbl">超时时间（秒）</span>
                  <input
                    v-model.number="modelForm.models[meta.key].timeout_sec"
                    type="number"
                    min="5"
                    max="600"
                    class="mf-inp"
                  />
                </label>
              </div>

              <!-- Role-specific parameters -->
              <div v-if="meta.key === 'rerank'" class="mf-split">
                <label class="mf-row">
                  <span class="mf-lbl">返回条数 (Top-K)</span>
                  <input
                    v-model.number="modelForm.models[meta.key].top_k"
                    type="number"
                    min="1"
                    max="20"
                    class="mf-inp"
                  />
                </label>
                <label class="mf-row">
                  <span class="mf-lbl">相关性拒答阈值 (0~1)</span>
                  <input
                    v-model.number="modelForm.models[meta.key].reject_threshold"
                    type="number"
                    step="0.05"
                    min="0"
                    max="1"
                    class="mf-inp"
                  />
                </label>
              </div>

              <div v-if="meta.key === 'embedding'" class="mf-split">
                <label class="mf-row">
                  <span class="mf-lbl">向量维度</span>
                  <input
                    v-model.number="modelForm.models[meta.key].dimensions"
                    type="number"
                    min="128"
                    max="4096"
                    class="mf-inp"
                  />
                </label>
                <label class="mf-row">
                  <span class="mf-lbl">批处理大小</span>
                  <input
                    v-model.number="modelForm.models[meta.key].batch_size"
                    type="number"
                    min="1"
                    max="128"
                    class="mf-inp"
                  />
                </label>
              </div>
            </div>

            <!-- Live Test Result Banner -->
            <div v-if="testResults[meta.key]" class="test-res" :class="testResults[meta.key].ok ? 'ok' : 'err'">
              <CheckCircle2 v-if="testResults[meta.key].ok" :size="14" />
              <AlertCircle v-else :size="14" />
              <span>{{ testResults[meta.key].detail }}</span>
            </div>
          </template>
        </div>
      </div>

      <!-- Local Document Parser Resource Card -->
      <div class="card parser-card">
        <div class="s-title">本地文档版面解析资源配置</div>
        <div class="s-desc" style="margin-bottom: 12px">
          默认使用 CPU 分段解析，不占用显存。
        </div>
        <div class="parser-grid">
          <label class="mf-row">
            <span class="mf-lbl">解析运行设备</span>
            <select v-model="modelForm.parser.docling_device" class="mf-inp">
              <option value="cpu">纯 CPU 安全模式（推荐）</option>
              <option value="cuda">NVIDIA GPU 加速</option>
              <option value="auto">自动选择</option>
            </select>
          </label>
          <label class="mf-row">
            <span class="mf-lbl">CPU 线程上限</span>
            <input v-model.number="modelForm.parser.docling_num_threads" type="number" min="1" max="16" class="mf-inp" />
          </label>
          <label class="mf-row">
            <span class="mf-lbl">长 PDF 分段页数</span>
            <input v-model.number="modelForm.parser.docling_page_chunk_size" type="number" min="5" max="100" class="mf-inp" />
          </label>
        </div>
      </div>
    </div>

    <!-- TAB 2: DOCUMENT INGESTION SETTINGS -->
    <div v-else-if="activeTab === 'ingestion'" class="s-list">
      <div class="card s-item">
        <div class="s-ico" style="background: #eff6ff; color: #2563eb"><ImageIcon :size="20" /></div>
        <div class="s-info">
          <div class="s-title">上传时自动解析流程图与架构图</div>
          <div class="s-desc">
            自动识别文档中的流程图、架构图和扫描页并加入检索。
          </div>
        </div>
        <label class="switch">
          <input v-model="form.auto_vlm_enabled" type="checkbox" />
          <span class="slider"></span>
        </label>
      </div>

      <div class="card s-item">
        <div class="s-ico" style="background: #f0fdf4; color: #16a34a"><FileText :size="20" /></div>
        <div class="s-info">
          <div class="s-title">开启图示页渲染缓存</div>
          <div class="s-desc">
            将 PDF 和 PPTX 的图示页缓存为图片，用于图示导航与跳页核对。
          </div>
        </div>
        <label class="switch">
          <input v-model="form.auto_render_pages" type="checkbox" />
          <span class="slider"></span>
        </label>
      </div>

      <div class="card s-item">
        <div class="s-ico" style="background: #fffbeb; color: #d97706"><Sparkles :size="20" /></div>
        <div class="s-info">
          <div class="s-title">入库完成后自动生成摘要</div>
          <div class="s-desc">
            入库完成后在后台生成摘要、术语和推荐问题。
          </div>
        </div>
        <label class="switch">
          <input v-model="form.auto_generate_summary" type="checkbox" />
          <span class="slider"></span>
        </label>
      </div>

      <div class="card s-item">
        <div class="s-ico" style="background: #faf5ff; color: #7c3aed"><SlidersHorizontal :size="20" /></div>
        <div class="s-info">
          <div class="s-title">单份文档自动看图页数上限</div>
          <div class="s-desc">
            限制单份文档自动看图的最大页数，超出页可在图示导航中手动补解析。
          </div>
        </div>
        <div class="budget-ctrl">
          <input v-model.number="form.vlm_budget_limit" type="number" min="1" max="60" class="budget-input" />
          <span class="unit">页 / 文档</span>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.settings-page {
  height: 100%; overflow-y: auto; padding: 24px 28px 36px; max-width: 1080px;
  margin: 0 auto; width: 100%; display: flex; flex-direction: column; gap: 18px;
}
.s-head { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
.s-head h2 { font-size: 19px; color: var(--text-main); }
.s-head p { font-size: 13px; color: var(--text-muted); margin-top: 3px; }

.s-tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 0; }
.s-tab {
  display: inline-flex; align-items: center; gap: 7px; padding: 10px 16px;
  border: none; border-bottom: 2px solid transparent; background: transparent;
  color: var(--text-muted); font-size: 13.5px; font-weight: 500; transition: all 0.14s;
}
.s-tab:hover { color: var(--text-main); }
.s-tab.active { color: var(--primary); border-bottom-color: var(--primary); font-weight: 600; }

.m-wrap { display: flex; flex-direction: column; gap: 16px; }
.mode-card { padding: 16px 20px; display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
.mc-left { flex: 1; min-width: 280px; }
.mode-pills { display: flex; gap: 8px; flex-wrap: wrap; }
.mode-btn {
  display: inline-flex; align-items: center; gap: 6px; padding: 7px 14px; border-radius: 8px;
  border: 1px solid var(--border-strong); background: var(--bg-surface); color: var(--text-body);
  font-size: 13px; font-weight: 500; transition: all 0.14s;
}
.mode-btn:hover { border-color: var(--primary-border); color: var(--primary); }
.mode-btn.active { border-color: var(--primary); background: var(--primary-soft); color: var(--primary); font-weight: 600; }

.model-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 14px; }
.m-card { padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; }
.m-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
.m-title { font-size: 14.5px; font-weight: 600; color: var(--text-main); }
.m-desc { font-size: 12px; color: var(--text-muted); margin-top: 2px; line-height: 1.45; }

.m-fields { display: flex; flex-direction: column; gap: 10px; }
.mf-row { display: flex; flex-direction: column; gap: 4px; }
.mf-lbl { font-size: 12px; font-weight: 500; color: var(--text-body); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.mf-inp {
  width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border-strong);
  background: var(--bg-subtle); color: var(--text-main); font-size: 12.5px; outline: none;
}
.mf-inp:focus { border-color: var(--primary); background: #ffffff; }
.mf-split { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

.key-tag {
  font-size: 11px; padding: 1px 7px; border-radius: 999px; background: #dcfce7; color: #15803d; font-weight: 500;
}
.key-tag.empty { background: #f1f5f9; color: var(--text-dim); }
.key-inp-wrap { position: relative; display: flex; align-items: center; }
.key-inp-wrap .mf-inp { padding-right: 34px; }
.key-eye {
  position: absolute; right: 8px; border: none; background: transparent; color: var(--text-dim);
  display: inline-flex; align-items: center; padding: 2px;
}
.key-eye:hover { color: var(--text-main); }

.test-res {
  display: flex; align-items: center; gap: 6px; padding: 7px 10px; border-radius: 8px;
  font-size: 12px; line-height: 1.45;
}
.test-res.ok { background: #f0fdf4; border: 1px solid #bbf7d0; color: #15803d; }
.test-res.err { background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; }

.parser-card { padding: 16px 20px; }
.parser-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }

.s-list { display: flex; flex-direction: column; gap: 12px; }
.s-item { padding: 18px 20px; display: flex; align-items: center; gap: 16px; }
.s-ico { width: 42px; height: 42px; border-radius: 10px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.s-info { flex: 1; }
.s-title { font-size: 14.5px; font-weight: 600; color: var(--text-main); margin-bottom: 4px; }
.s-desc { font-size: 12.5px; color: var(--text-muted); line-height: 1.55; }
.budget-ctrl { display: flex; align-items: center; gap: 6px; }
.budget-input { width: 68px; padding: 6px 8px; text-align: center; font-weight: 600; }
.unit { font-size: 12px; color: var(--text-muted); }

/* Clean iOS-style switch */
.switch { position: relative; display: inline-block; width: 44px; height: 24px; flex-shrink: 0; }
.switch input { opacity: 0; width: 0; height: 0; }
.slider { position: absolute; cursor: pointer; inset: 0; background: #cbd5e1; border-radius: 999px; transition: 0.2s; }
.slider:before { position: absolute; content: ""; height: 18px; width: 18px; left: 3px; bottom: 3px; background: white; border-radius: 50%; transition: 0.2s; box-shadow: 0 1px 3px rgba(0,0,0,0.2); }
input:checked + .slider { background: var(--primary); }
input:checked + .slider:before { transform: translateX(20px); }
</style>
