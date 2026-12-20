<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue';
import {
  ArrowDown,
  BookOpen,
  Database,
  FileText,
  GitBranch,
  Globe,
  Menu,
  Paperclip,
  Send,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  X,
} from 'lucide-vue-next';
import ChatMessageItem from '../components/chat/ChatMessageItem.vue';
import SourceDrawer from '../components/chat/SourceDrawer.vue';
import { useToast } from '../composables/useToast';
import { formatFileSize } from '../utils/format';
import type { ChatMessageItem as ChatMessageModel, KnowledgeBaseInfo } from '../types/api';

const CHAT_ATTACHMENT_ACCEPT =
  '.txt,.text,.md,.markdown,.json,.csv,.py,.js,.ts,.tsx,.sql,.html,.xml,.yaml,.yml,.toml,.log,.pdf,.doc,.docx,.xls,.xlsx';
const MAX_CHAT_FILES = 6;

const STARTER_PROMPTS = [
  {
    tag: 'RAG 2.0 知识库问答',
    title: '检索当前知识库中核心方法架构、超参数与消融实验结果（附页码溯源）',
    prompt: '这篇论文里 ST-Decoupled IES-Former 的电负荷、冷负荷和热负荷分别使用了哪些 patch 大小？请给出依据。',
    icon: 'kb',
  },
  {
    tag: '并行 Deep Research（LangGraph Send）',
    title: 'Planner 拆解多子任务，并发检索本地知识库与 MCP 联网，经反思循环后交叉对比',
    prompt: '请深度研究并对比本地论文 ST-Decoupled IES-Former 与 2026 年主流时间序列预测 SOTA 模型（如 PatchTST / iTransformer）在多尺度建模上的异同，整理对比表格并标注来源。',
    icon: 'web',
  },
  {
    tag: '公式与架构图',
    title: '展示 LaTeX 数学公式排版与 Mermaid 多智能体架构流程图渲染',
    prompt: '请用 LaTeX 写出 Scaled Dot-Product Attention 公式，并用 Mermaid 画出一个 Agentic RAG 检索-精排-核验流程图。',
    icon: 'math',
  },
  {
    tag: '文档附件分析',
    title: '直接拖拽 PDF / Excel / 代码文件到聊天框，自动解析并按需裁剪上下文',
    prompt: '请说明你可以如何帮我分析我即将上传的 PDF、Word、Excel 或代码附件？',
    icon: 'file',
  },
];

const props = defineProps<{
  sessionTitle: string;
  messages: ChatMessageModel[];
  isLoading: boolean;
  knowledgeBases: KnowledgeBaseInfo[];
  selectedKbId: string;
  requireHitlApproval: boolean;
  deepResearch: boolean;
}>();

const emit = defineEmits<{
  'open-mobile-menu': [];
  'update:selectedKbId': [kbId: string];
  'update:requireHitlApproval': [enabled: boolean];
  'update:deepResearch': [enabled: boolean];
  send: [payload: { text: string; files: File[] }];
  stop: [];
  'hitl-decision': [msgIndex: number, approved: boolean];
  regenerate: [];
  'edit-resend': [msgIndex: number, newText: string];
  feedback: [msgIndex: number, rating: -1 | 1];
}>();

const toast = useToast();

const userInput = ref('');
const pendingFiles = ref<File[]>([]);
const isComposing = ref(false);
const isDragging = ref(false);
let dragCounter = 0;

const scrollRef = ref<HTMLElement | null>(null);
const textareaRef = ref<HTMLTextAreaElement | null>(null);
const fileInputRef = ref<HTMLInputElement | null>(null);

// Smart auto-scroll: follow bottom ONLY when user is near the bottom
const userPinnedToBottom = ref(true);

// Right-side Source Drawer state
const drawerOpen = ref(false);
const drawerMsgIndex = ref<number | null>(null);
const drawerHighlightId = ref<number | null>(null);

const activeDrawerMessage = computed(() => {
  if (drawerMsgIndex.value !== null && props.messages[drawerMsgIndex.value]) {
    return props.messages[drawerMsgIndex.value];
  }
  for (let i = props.messages.length - 1; i >= 0; i -= 1) {
    if (!props.messages[i].isUser && props.messages[i].ragTrace?.citations?.length) {
      return props.messages[i];
    }
  }
  return null;
});

const latestCitationsCount = computed(
  () => activeDrawerMessage.value?.ragTrace?.citations?.length || 0
);

const lastBotIndex = computed(() => {
  for (let i = props.messages.length - 1; i >= 0; i -= 1) {
    if (!props.messages[i].isUser) return i;
  }
  return -1;
});

function handleScroll() {
  const el = scrollRef.value;
  if (!el) return;
  const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
  userPinnedToBottom.value = distFromBottom < 96;
}

function scrollToBottom(force = false) {
  const el = scrollRef.value;
  if (!el) return;
  if (force || userPinnedToBottom.value) {
    el.scrollTop = el.scrollHeight;
    if (force) userPinnedToBottom.value = true;
  }
}

watch(
  () => props.messages.length,
  async () => {
    await nextTick();
    scrollToBottom(true);
  }
);

watch(
  () => {
    const last = props.messages[props.messages.length - 1];
    return last ? `${last.text.length}:${last.ragSteps?.length || 0}:${!!last.hitlInterrupt}` : '';
  },
  async () => {
    await nextTick();
    scrollToBottom(false);
  }
);

function autoResize() {
  const el = textareaRef.value;
  if (!el) return;
  el.style.height = 'auto';
  el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
}

function addFiles(incoming: File[]) {
  if (!incoming.length) return;
  const existingKeys = new Set(pendingFiles.value.map((f) => `${f.name}:${f.size}:${f.lastModified}`));
  const next = [...pendingFiles.value];
  for (const file of incoming) {
    const key = `${file.name}:${file.size}:${file.lastModified}`;
    if (!existingKeys.has(key)) {
      next.push(file);
      existingKeys.add(key);
    }
  }
  if (next.length > MAX_CHAT_FILES) {
    toast.warning(`单次最多附加 ${MAX_CHAT_FILES} 个文件`);
  }
  pendingFiles.value = next.slice(0, MAX_CHAT_FILES);
}

function onFileInputChange(event: Event) {
  const input = event.target as HTMLInputElement;
  addFiles(Array.from(input.files || []));
  input.value = '';
}

function onPaste(event: ClipboardEvent) {
  const items = Array.from(event.clipboardData?.files || []);
  if (items.length) {
    addFiles(items);
    toast.info(`已粘贴 ${items.length} 个附件`);
  }
}

function onDragEnter() {
  dragCounter += 1;
  isDragging.value = true;
}

function onDragLeave() {
  dragCounter = Math.max(0, dragCounter - 1);
  if (dragCounter === 0) isDragging.value = false;
}

function onDrop(event: DragEvent) {
  dragCounter = 0;
  isDragging.value = false;
  const files = Array.from(event.dataTransfer?.files || []);
  if (files.length) {
    addFiles(files);
    toast.success(`已添加 ${files.length} 个附件`);
  }
}

function submitMessage() {
  const text = userInput.value.trim();
  const files = [...pendingFiles.value];
  if ((!text && files.length === 0) || props.isLoading || isComposing.value) return;

  userInput.value = '';
  pendingFiles.value = [];
  if (textareaRef.value) textareaRef.value.style.height = 'auto';
  userPinnedToBottom.value = true;
  emit('send', { text, files });
}

function sendStarter(prompt: string) {
  userInput.value = '';
  emit('send', { text: prompt, files: [] });
}

function onKeyDown(event: KeyboardEvent) {
  if (event.key === 'Enter' && !event.shiftKey && !isComposing.value) {
    event.preventDefault();
    submitMessage();
  }
}

function handleOpenCitation(msgIndex: number, citeId: number | null) {
  drawerMsgIndex.value = msgIndex;
  drawerHighlightId.value = citeId;
  drawerOpen.value = true;
}
</script>

<template>
  <div
    class="main-workspace"
    @dragenter.prevent="onDragEnter"
    @dragover.prevent
    @dragleave.prevent="onDragLeave"
    @drop.prevent="onDrop"
  >
    <div v-if="isDragging" class="drop-overlay">
      <Upload :size="36" />
      <span>松开鼠标即可添加聊天附件（PDF / Word / Excel / 代码 / Markdown）</span>
    </div>

    <header class="workspace-header">
      <div class="header-left">
        <button
          type="button"
          class="icon-btn mobile-menu-btn"
          title="展开导航"
          @click="emit('open-mobile-menu')"
        >
          <Menu :size="18" />
        </button>
        <div class="status-pill" :title="sessionTitle">
          <span class="status-dot" />
          <span>{{ sessionTitle || '新对话' }}</span>
        </div>
      </div>

      <div class="header-controls">
        <label class="kb-pill" title="切换当前对话使用的知识库（Multi-KB 租户隔离）">
          <Database :size="14" style="color: var(--accent)" />
          <select
            class="kb-select"
            :value="selectedKbId"
            @change="emit('update:selectedKbId', ($event.target as HTMLSelectElement).value)"
          >
            <option v-for="kb in knowledgeBases" :key="kb.kb_id" :value="kb.kb_id">
              {{ kb.name }} ({{ kb.document_count }})
            </option>
          </select>
        </label>

        <label
          :class="['deep-research-pill', { enabled: deepResearch }]"
          title="开启后由 Planner 拆解多子任务，通过 LangGraph Send 并行扇出本地知识库 + MCP 联网并执行证据反思循环"
        >
          <input
            type="checkbox"
            :checked="deepResearch"
            @change="emit('update:deepResearch', ($event.target as HTMLInputElement).checked)"
          />
          <GitBranch :size="14" />
          <span>深度研究</span>
        </label>

        <label
          :class="['hitl-pill', { enabled: requireHitlApproval }]"
          title="开启后，联网搜索等外部工具调用将暂停并等待人工审批（LangGraph HITL）"
        >
          <input
            type="checkbox"
            :checked="requireHitlApproval"
            @change="emit('update:requireHitlApproval', ($event.target as HTMLInputElement).checked)"
          />
          <ShieldCheck :size="14" />
          <span>人工审批门控</span>
        </label>

        <button
          v-if="latestCitationsCount > 0"
          type="button"
          class="btn btn-secondary btn-sm"
          @click="drawerOpen = !drawerOpen"
        >
          <BookOpen :size="14" />
          <span>来源 ({{ latestCitationsCount }})</span>
        </button>
      </div>
    </header>

    <div class="chat-body-split">
      <div class="chat-column">
        <div ref="scrollRef" class="chat-scroll" @scroll="handleScroll">
          <div v-if="messages.length === 0" class="welcome-hero">
            <div class="welcome-orb">
              <Sparkles :size="30" />
            </div>
            <h1>你好，我是 AuroraAgent</h1>
            <p>
              集成了 <strong>RAG 2.0 混合检索与精排</strong>、<strong>MCP 2.4 工具协议</strong>、
              <strong>Multi-KB 租户隔离</strong>、<strong>Redis 语义缓存</strong> 与
              <strong>Self-RAG 原文溯源</strong> 的全栈智能工作台。
            </p>

            <div class="starter-grid">
              <button
                v-for="(item, idx) in STARTER_PROMPTS"
                :key="idx"
                type="button"
                class="starter-card"
                @click="sendStarter(item.prompt)"
              >
                <span class="starter-tag">
                  <Database v-if="item.icon === 'kb'" :size="13" />
                  <Globe v-else-if="item.icon === 'web'" :size="13" />
                  <FileText v-else-if="item.icon === 'file'" :size="13" />
                  <Sparkles v-else :size="13" />
                  {{ item.tag }}
                </span>
                <span class="starter-title">{{ item.title }}</span>
              </button>
            </div>
          </div>

          <div v-else class="chat-inner">
            <ChatMessageItem
              v-for="(msg, idx) in messages"
              :key="msg.id"
              :message="msg"
              :index="idx"
              :is-last-bot="idx === lastBotIndex"
              :is-loading="isLoading"
              @open-citation="handleOpenCitation"
              @hitl-decision="(i, ok) => emit('hitl-decision', i, ok)"
              @regenerate="emit('regenerate')"
              @edit-resend="(i, txt) => emit('edit-resend', i, txt)"
              @feedback="(i, r) => emit('feedback', i, r)"
            />
          </div>
        </div>

        <div class="composer-dock">
          <button
            v-if="!userPinnedToBottom && messages.length > 0"
            type="button"
            class="scroll-bottom-btn"
            @click="scrollToBottom(true)"
          >
            <ArrowDown :size="14" /> 回到底部
          </button>

          <div class="composer-inner">
            <div v-if="pendingFiles.length" class="attachment-chips">
              <span
                v-for="(file, i) in pendingFiles"
                :key="`${file.name}-${file.lastModified}-${i}`"
                class="attachment-chip"
              >
                <Paperclip :size="12" />
                <span>{{ file.name }}</span>
                <small>{{ formatFileSize(file.size) }}</small>
                <button
                  type="button"
                  class="icon-btn"
                  style="width: 18px; height: 18px"
                  @click="pendingFiles.splice(i, 1)"
                >
                  <X :size="12" />
                </button>
              </span>
            </div>

            <div class="composer-box">
              <input
                ref="fileInputRef"
                type="file"
                multiple
                :accept="CHAT_ATTACHMENT_ACCEPT"
                style="display: none"
                @change="onFileInputChange"
              />
              <button
                type="button"
                class="icon-btn"
                title="添加附件（或直接拖拽到页面）"
                @click="fileInputRef?.click()"
              >
                <Paperclip :size="18" />
              </button>

              <textarea
                ref="textareaRef"
                v-model="userInput"
                class="composer-textarea"
                rows="1"
                placeholder="输入问题，支持拖拽附件、LaTeX 公式、Mermaid 图表与知识库溯源（Enter 发送，Shift+Enter 换行）"
                @input="autoResize"
                @keydown="onKeyDown"
                @paste="onPaste"
                @compositionstart="isComposing = true"
                @compositionend="isComposing = false"
              />

              <button
                v-if="isLoading"
                type="button"
                class="composer-send stop"
                title="终止生成"
                @click="emit('stop')"
              >
                <Square :size="15" />
              </button>
              <button
                v-else
                type="button"
                class="composer-send"
                title="发送消息"
                :disabled="!userInput.trim() && pendingFiles.length === 0"
                @click="submitMessage"
              >
                <Send :size="16" />
              </button>
            </div>
            <div class="composer-hint">
              支持 Multi-KB 检索 · 点击回答中的 [1][2] 即可在右侧展开完整原文溯源抽屉
            </div>
          </div>
        </div>
      </div>

      <SourceDrawer
        :open="drawerOpen"
        :citations="activeDrawerMessage?.ragTrace?.citations || []"
        :retrieved-chunks="activeDrawerMessage?.ragTrace?.retrieved_chunks || []"
        :highlighted-id="drawerHighlightId"
        @close="drawerOpen = false"
      />
    </div>
  </div>
</template>
