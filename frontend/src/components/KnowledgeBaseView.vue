<script setup lang="ts">
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue';
import {
  CloudUpload,
  Database,
  FileSpreadsheet,
  FileText,
  Lock,
  Menu,
  Plug,
  Plus,
  RefreshCw,
  Trash2,
  Unlock,
} from 'lucide-vue-next';
import { api } from '../services/api';
import { useConfirm } from '../composables/useConfirm';
import { useToast } from '../composables/useToast';
import type {
  DocumentInfo,
  IngestionJobInfo,
  KnowledgeBaseInfo,
  MCPServerStatus,
  UserInfo,
} from '../types/api';

const KB_FILE_ACCEPT = '.pdf,.doc,.docx,.xls,.xlsx,.md,.markdown,.txt';

const props = defineProps<{
  user: UserInfo | null;
  knowledgeBases: KnowledgeBaseInfo[];
}>();

const emit = defineEmits<{
  'open-mobile-menu': [];
  'refresh-kbs': [];
}>();

const toast = useToast();
const confirm = useConfirm();

const activeKbId = ref('default');
const documents = ref<DocumentInfo[]>([]);
const docsLoading = ref(false);
const jobs = ref<IngestionJobInfo[]>([]);
const activeJob = ref<IngestionJobInfo | null>(null);
const mcpServers = ref<MCPServerStatus[]>([]);
const mcpLoading = ref(false);

const selectedFile = ref<File | null>(null);
const isUploading = ref(false);
const isDragging = ref(false);
const fileInputRef = ref<HTMLInputElement | null>(null);
let pollTimer: number | null = null;

const isAdmin = computed(() => props.user?.role === 'admin');

const newKbForm = reactive({
  name: '',
  description: '',
  is_public: false,
});

const activeKb = computed(() =>
  props.knowledgeBases.find((k) => k.kb_id === activeKbId.value) || props.knowledgeBases[0] || null
);

const canWriteActiveKb = computed(() => {
  if (!props.user || !activeKb.value) return false;
  if (isAdmin.value) return true;
  return activeKb.value.kb_id !== 'default' && activeKb.value.owner_username === props.user.username;
});

function stopPolling() {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
}

async function loadDocuments() {
  docsLoading.value = true;
  try {
    documents.value = await api.listDocuments(activeKbId.value);
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '加载文档失败');
    documents.value = [];
  } finally {
    docsLoading.value = false;
  }
}

async function loadJobs() {
  try {
    jobs.value = await api.listIngestionJobs(12, activeKbId.value);
  } catch {
    // Non-fatal
  }
}

async function loadMcpServers(refresh = false) {
  if (!isAdmin.value) return;
  mcpLoading.value = true;
  try {
    mcpServers.value = await api.listMcpServers(refresh);
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '探测 MCP 服务失败');
  } finally {
    mcpLoading.value = false;
  }
}

async function pollJob(jobId: string) {
  stopPolling();
  try {
    const job = await api.getIngestionJob(jobId);
    activeJob.value = job;
    if (job.status === 'completed') {
      isUploading.value = false;
      toast.success(`文档 ${job.filename} 入库完成（叶子 ${job.leaf_chunks} / 父块 ${job.parent_chunks}）`);
      emit('refresh-kbs');
      await Promise.all([loadDocuments(), loadJobs()]);
      window.setTimeout(() => {
        if (activeJob.value?.job_id === jobId) activeJob.value = null;
      }, 4500);
      return;
    }
    if (job.status === 'failed') {
      isUploading.value = false;
      toast.error(`入库失败：${job.error_message || job.stage_message}`);
      await loadJobs();
      return;
    }
    pollTimer = window.setTimeout(() => pollJob(jobId), 1000);
  } catch (err) {
    isUploading.value = false;
    toast.error(err instanceof Error ? err.message : '轮询任务状态失败');
  }
}

async function createKb() {
  const name = newKbForm.name.trim();
  if (!name) {
    toast.warning('请输入知识库名称');
    return;
  }
  try {
    const created = await api.createKnowledgeBase({
      name,
      description: newKbForm.description.trim(),
      is_public: isAdmin.value ? newKbForm.is_public : false,
    });
    newKbForm.name = '';
    newKbForm.description = '';
    toast.success(`已创建知识库「${created.name}」`);
    emit('refresh-kbs');
    activeKbId.value = created.kb_id;
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '创建知识库失败');
  }
}

async function removeKb(kb: KnowledgeBaseInfo) {
  const ok = await confirm.ask({
    title: '删除知识库',
    message: `确定要删除知识库「${kb.name}」(${kb.kb_id}) 吗？这将级联清除 Milvus 向量、PostgreSQL 父块与语义缓存。`,
    confirmText: '确认删除',
    danger: true,
  });
  if (!ok) return;
  try {
    const res = await api.deleteKnowledgeBase(kb.kb_id);
    toast.success(res.message);
    if (activeKbId.value === kb.kb_id) activeKbId.value = 'default';
    emit('refresh-kbs');
    await loadDocuments();
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '删除知识库失败');
  }
}

function selectFile(file: File | null) {
  selectedFile.value = file;
}

function onFileChange(event: Event) {
  const input = event.target as HTMLInputElement;
  if (input.files?.[0]) selectFile(input.files[0]);
}

function onDropFile(event: DragEvent) {
  isDragging.value = false;
  if (!canWriteActiveKb.value) return;
  const f = event.dataTransfer?.files?.[0];
  if (f) selectFile(f);
}

async function uploadSelectedFile() {
  if (!selectedFile.value || !canWriteActiveKb.value) return;
  isUploading.value = true;
  try {
    const res = await api.uploadDocument(activeKbId.value, selectedFile.value);
    selectedFile.value = null;
    if (fileInputRef.value) fileInputRef.value.value = '';
    toast.info(res.message);
    if (res.job_id && res.status !== 'completed') {
      await loadJobs();
      await pollJob(res.job_id);
    } else {
      isUploading.value = false;
      emit('refresh-kbs');
      await Promise.all([loadDocuments(), loadJobs()]);
    }
  } catch (err) {
    isUploading.value = false;
    toast.error(err instanceof Error ? err.message : '文档上传失败');
  }
}

async function removeDocument(filename: string) {
  const ok = await confirm.ask({
    title: '删除文档',
    message: `确定从知识库「${activeKb.value?.name || activeKbId.value}」中删除文档 "${filename}"？关联向量与语义缓存将同步清理。`,
    confirmText: '删除文档',
    danger: true,
  });
  if (!ok) return;
  try {
    const res = await api.deleteDocument(activeKbId.value, filename);
    toast.success(res.message);
    emit('refresh-kbs');
    await loadDocuments();
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '删除文档失败');
  }
}

watch(activeKbId, () => {
  loadDocuments();
  loadJobs();
});

onMounted(() => {
  if (!props.knowledgeBases.some((k) => k.kb_id === activeKbId.value) && props.knowledgeBases.length) {
    activeKbId.value = props.knowledgeBases[0].kb_id;
  }
  loadDocuments();
  loadJobs();
  if (isAdmin.value) loadMcpServers(false);
});

onUnmounted(stopPolling);
</script>

<template>
  <div class="main-workspace">
    <header class="workspace-header">
      <div class="header-left">
        <button type="button" class="icon-btn mobile-menu-btn" @click="emit('open-mobile-menu')">
          <Menu :size="18" />
        </button>
        <div class="status-pill">
          <Database :size="16" style="color: var(--accent)" />
          <span>多知识库与文档工作台</span>
        </div>
      </div>
      <div class="header-controls">
        <button
          type="button"
          class="btn btn-secondary btn-sm"
          @click="
            emit('refresh-kbs');
            loadDocuments();
            loadJobs();
          "
        >
          <RefreshCw :size="14" /> 刷新全部
        </button>
      </div>
    </header>

    <div class="page-scroll">
      <div class="page-container">
        <div class="page-head">
          <div>
            <h2><Database :size="22" style="color: var(--accent)" /> Multi-KB 租户知识库管理</h2>
            <p>
              支持创建私有/公开知识库（普通用户可在自己的私有库自由上传与删除 PDF / Word / Excel / Markdown / TXT 文档）
            </p>
          </div>
        </div>

        <!-- Create KB & KB Cards -->
        <section class="panel-card">
          <div class="panel-card-title">
            <span>知识库列表（当前选中：{{ activeKb?.name || activeKbId }}）</span>
          </div>

          <div class="kb-form-row">
            <input v-model="newKbForm.name" type="text" class="form-input" placeholder="新知识库名称（如：论文精读库）" />
            <input v-model="newKbForm.description" type="text" class="form-input" placeholder="简短描述（可选）" />
            <label
              v-if="isAdmin"
              style="display: inline-flex; align-items: center; gap: 6px; font-size: 0.84rem; color: var(--text-secondary)"
            >
              <input v-model="newKbForm.is_public" type="checkbox" /> 公开共享
            </label>
            <button type="button" class="btn btn-primary" @click="createKb">
              <Plus :size="15" /> 新建知识库
            </button>
          </div>

          <div class="kb-cards-grid">
            <div
              v-for="kb in knowledgeBases"
              :key="kb.kb_id"
              :class="['kb-card', { active: activeKbId === kb.kb_id }]"
              @click="activeKbId = kb.kb_id"
            >
              <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px">
                <strong style="font-size: 0.92rem">{{ kb.name }}</strong>
                <div style="display: flex; align-items: center; gap: 4px">
                  <span :class="['badge', kb.is_public ? 'success' : '']">
                    <Unlock v-if="kb.is_public" :size="11" />
                    <Lock v-else :size="11" />
                    {{ kb.is_public ? '公开' : '私有' }}
                  </span>
                  <button
                    v-if="kb.kb_id !== 'default' && (isAdmin || kb.owner_username === user?.username)"
                    type="button"
                    class="icon-btn danger"
                    style="width: 24px; height: 24px"
                    title="删除知识库"
                    @click.stop="removeKb(kb)"
                  >
                    <Trash2 :size="13" />
                  </button>
                </div>
              </div>
              <div style="font-size: 0.78rem; color: var(--text-muted)">
                {{ kb.description || '无描述' }}
              </div>
              <div style="font-size: 0.75rem; color: var(--text-secondary); display: flex; justify-content: space-between">
                <span>{{ kb.document_count }} 篇文档 · {{ kb.chunk_count }} 切片</span>
                <code>{{ kb.kb_id }}</code>
              </div>
            </div>
          </div>
        </section>

        <!-- Document Upload Dropzone -->
        <section class="panel-card">
          <div class="panel-card-title">
            <span>上传文档至「{{ activeKb?.name || activeKbId }}」</span>
            <span v-if="!canWriteActiveKb" class="badge warning">只读权限（请新建或切换至你的私有知识库上传）</span>
          </div>

          <div
            :class="['upload-dropzone', { dragging: isDragging }]"
            @dragover.prevent="if (canWriteActiveKb) isDragging = true;"
            @dragleave.prevent="isDragging = false"
            @drop.prevent="onDropFile"
          >
            <input
              ref="fileInputRef"
              type="file"
              :accept="KB_FILE_ACCEPT"
              style="display: none"
              @change="onFileChange"
            />
            <CloudUpload :size="30" style="color: var(--accent)" />
            <div style="font-size: 0.88rem; font-weight: 600">
              拖拽文档到此处，或点击选择文件（支持 PDF / Word / Excel / Markdown / TXT）
            </div>
            <div style="font-size: 0.76rem; color: var(--text-muted)">
              自动执行三级滑动窗口分块 + Anthropic Contextual Retrieval + Milvus 2.5 原生中文 BM25 + 异步进度追踪
            </div>

            <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap; justify-content: center; margin-top: 4px">
              <button
                type="button"
                class="btn btn-secondary"
                :disabled="!canWriteActiveKb || isUploading"
                @click="fileInputRef?.click()"
              >
                选择文档
              </button>
              <template v-if="selectedFile">
                <span class="badge">{{ selectedFile.name }}</span>
                <button
                  type="button"
                  class="btn btn-primary"
                  :disabled="!canWriteActiveKb || isUploading"
                  @click="uploadSelectedFile"
                >
                  {{ isUploading ? '入库处理中...' : '开始异步入库' }}
                </button>
              </template>
            </div>

            <div v-if="activeJob" style="width: 100%; display: flex; flex-direction: column; align-items: center; gap: 6px; margin-top: 6px">
              <div style="font-size: 0.8rem; font-weight: 600; color: var(--accent)">
                [{{ activeJob.progress }}%] {{ activeJob.stage_message }}
              </div>
              <div class="progress-track">
                <div class="progress-fill" :style="{ width: `${activeJob.progress}%` }" />
              </div>
            </div>
          </div>
        </section>

        <!-- Document List -->
        <section class="panel-card">
          <div class="panel-card-title">
            <span>已索引文档 ({{ documents.length }})</span>
            <button type="button" class="btn btn-secondary btn-sm" :disabled="docsLoading" @click="loadDocuments">
              <RefreshCw :size="13" /> 刷新
            </button>
          </div>

          <div v-if="docsLoading" style="font-size: 0.84rem; color: var(--text-muted)">加载中...</div>
          <div v-else-if="documents.length === 0" style="font-size: 0.84rem; color: var(--text-muted); padding: 12px 0">
            当前知识库暂无文档
          </div>
          <div v-else class="list-stack">
            <div v-for="doc in documents" :key="doc.filename" class="list-item">
              <div style="display: flex; align-items: center; gap: 10px; min-width: 0">
                <FileSpreadsheet v-if="doc.file_type === 'Excel'" :size="18" style="color: var(--success); flex-shrink: 0" />
                <FileText v-else :size="18" style="color: var(--accent); flex-shrink: 0" />
                <div style="min-width: 0">
                  <div style="font-size: 0.88rem; font-weight: 700; word-break: break-all">{{ doc.filename }}</div>
                  <div style="font-size: 0.75rem; color: var(--text-muted)">
                    {{ doc.file_type }} · {{ doc.chunk_count }} 个向量切片
                  </div>
                </div>
              </div>
              <button
                v-if="canWriteActiveKb"
                type="button"
                class="btn btn-danger btn-sm"
                @click="removeDocument(doc.filename)"
              >
                <Trash2 :size="13" /> 删除
              </button>
            </div>
          </div>
        </section>

        <!-- Recent Ingestion Jobs -->
        <section v-if="jobs.length" class="panel-card">
          <div class="panel-card-title">
            <span>最近异步入库任务</span>
          </div>
          <div class="list-stack">
            <div v-for="job in jobs.slice(0, 8)" :key="job.job_id" class="list-item">
              <div style="min-width: 0">
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
                  <strong style="font-size: 0.86rem">{{ job.filename }}</strong>
                  <span
                    :class="[
                      'badge',
                      job.status === 'completed' ? 'success' : job.status === 'failed' ? 'danger' : 'warning',
                    ]"
                  >
                    {{ job.status }} ({{ job.progress }}%)
                  </span>
                </div>
                <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 3px">
                  {{ job.stage_message }}
                  <span v-if="job.leaf_chunks"> · 叶子 {{ job.leaf_chunks }} / 父块 {{ job.parent_chunks }}</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        <!-- MCP 2.4 Inspector (Admin) -->
        <section v-if="isAdmin" class="panel-card">
          <div class="panel-card-title">
            <span style="display: inline-flex; align-items: center; gap: 8px">
              <Plug :size="16" style="color: var(--accent)" /> MCP 2.4 工具服务生态
            </span>
            <button type="button" class="btn btn-secondary btn-sm" :disabled="mcpLoading" @click="loadMcpServers(true)">
              <RefreshCw :size="13" /> {{ mcpLoading ? '探测中...' : '实时探测' }}
            </button>
          </div>
          <div v-if="mcpServers.length === 0 && !mcpLoading" style="font-size: 0.84rem; color: var(--text-muted)">
            暂无已注册的 MCP 服务
          </div>
          <div v-else class="list-stack">
            <div v-for="srv in mcpServers" :key="srv.name" class="list-item" style="align-items: flex-start">
              <div style="display: flex; flex-direction: column; gap: 4px">
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
                  <strong>{{ srv.name }}</strong>
                  <span :class="['badge', srv.status === 'connected' ? 'success' : 'danger']">
                    {{ srv.status }} · {{ srv.transport }}
                  </span>
                  <span v-if="srv.latency_ms" style="font-size: 0.74rem; color: var(--text-muted)">
                    {{ srv.latency_ms }} ms
                  </span>
                </div>
                <div style="font-size: 0.78rem; color: var(--text-secondary)">{{ srv.description }}</div>
                <div v-if="srv.tools.length" style="font-size: 0.75rem; color: var(--text-muted)">
                  工具 ({{ srv.tools.length }})：<code>{{ srv.tools.map((t) => t.name).join(', ') }}</code>
                </div>
                <div v-if="srv.resources.length" style="font-size: 0.75rem; color: var(--text-muted)">
                  资源：<code>{{ srv.resources.map((r) => r.uri).join(', ') }}</code>
                </div>
                <div v-if="srv.error" style="font-size: 0.75rem; color: var(--danger)">错误：{{ srv.error }}</div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>
