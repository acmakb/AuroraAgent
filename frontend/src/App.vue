<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import AuthView from './components/AuthView.vue';
import ChatWorkspace from './components/ChatWorkspace.vue';
import ConfirmModal from './components/ConfirmModal.vue';
import KnowledgeBaseView from './components/KnowledgeBaseView.vue';
import MetricsDashboard from './components/MetricsDashboard.vue';
import SidebarNav from './components/SidebarNav.vue';
import ToastContainer from './components/ToastContainer.vue';
import { useConfirm } from './composables/useConfirm';
import { useToast } from './composables/useToast';
import {
  api,
  consumeSseStream,
  getStoredToken,
  setStoredToken,
  setUnauthorizedHandler,
} from './services/api';
import { formatFileSize, parseStoredUserMessage } from './utils/format';
import type {
  AuthResponse,
  ChatMessageItem,
  KnowledgeBaseInfo,
  SessionInfo,
  UserInfo,
} from './types/api';

const toast = useToast();
const confirm = useConfirm();

const token = ref(getStoredToken());
const user = ref<UserInfo | null>(null);
const activeView = ref<'chat' | 'kb' | 'metrics'>('chat');
const mobileSidebarOpen = ref(false);

const sessions = ref<SessionInfo[]>([]);
const currentSessionId = ref(`session_${Date.now()}`);
const messages = ref<ChatMessageItem[]>([]);
const isLoading = ref(false);
let abortController: AbortController | null = null;

const knowledgeBases = ref<KnowledgeBaseInfo[]>([
  {
    kb_id: 'default',
    name: '默认知识库',
    description: '系统默认共享知识库',
    owner_username: 'system',
    is_public: true,
    document_count: 0,
    chunk_count: 0,
    created_at: '',
    updated_at: '',
  },
]);
const selectedKbId = ref('default');
const requireHitlApproval = ref(false);
const deepResearchEnabled = ref(false);

const isAuthenticated = computed(() => !!token.value && !!user.value);

const activeSessionTitle = computed(() => {
  const found = sessions.value.find((s) => s.session_id === currentSessionId.value);
  return found?.title || (messages.value.length ? messages.value[0].text.slice(0, 32) || '当前对话' : '新对话');
});

function nextId(): string {
  return `m_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

async function refreshKnowledgeBases() {
  try {
    const list = await api.listKnowledgeBases();
    if (list.length) {
      knowledgeBases.value = list;
      if (!list.some((k) => k.kb_id === selectedKbId.value)) {
        selectedKbId.value = list[0].kb_id;
      }
    }
  } catch {
    // Non-fatal
  }
}

async function refreshSessions() {
  try {
    sessions.value = await api.listSessions();
  } catch {
    // Non-fatal
  }
}

function handleLogout(silent = false) {
  abortController?.abort();
  abortController = null;
  isLoading.value = false;
  token.value = '';
  setStoredToken('');
  user.value = null;
  sessions.value = [];
  messages.value = [];
  activeView.value = 'chat';
  mobileSidebarOpen.value = false;
  if (!silent) toast.info('已退出登录');
}

async function onAuthenticated(payload: AuthResponse) {
  token.value = payload.access_token;
  setStoredToken(payload.access_token);
  user.value = { username: payload.username, role: payload.role };
  currentSessionId.value = `session_${Date.now()}`;
  messages.value = [];
  activeView.value = 'chat';
  toast.success(`欢迎回来，${payload.username}`);
  await Promise.all([refreshKnowledgeBases(), refreshSessions()]);
}

function startNewChat() {
  if (isLoading.value) {
    abortController?.abort();
  }
  currentSessionId.value = `session_${Date.now()}`;
  messages.value = [];
  activeView.value = 'chat';
}

async function selectSession(sessionId: string) {
  if (isLoading.value) abortController?.abort();
  currentSessionId.value = sessionId;
  activeView.value = 'chat';
  try {
    const raw = await api.getSessionMessages(sessionId);
    messages.value = raw.map((m) => {
      if (m.type === 'human') {
        const parsed = parseStoredUserMessage(m.content);
        return {
          id: nextId(),
          text: parsed.text,
          isUser: true,
          timestamp: m.timestamp,
          attachments: parsed.attachments,
        };
      }
      return {
        id: nextId(),
        text: m.content,
        isUser: false,
        timestamp: m.timestamp,
        ragTrace: m.rag_trace || null,
        ragSteps: m.rag_trace?.tool_steps || [],
      };
    });
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '加载历史会话失败');
    messages.value = [];
  }
}

async function renameSession(sessionId: string, title: string) {
  try {
    const res = await api.renameSession(sessionId, title);
    const target = sessions.value.find((s) => s.session_id === sessionId);
    if (target) target.title = res.title;
    toast.success('会话标题已更新');
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '重命名失败');
  }
}

async function deleteSession(sessionId: string) {
  const target = sessions.value.find((s) => s.session_id === sessionId);
  const ok = await confirm.ask({
    title: '删除历史会话',
    message: `确定删除会话「${target?.title || sessionId}」吗？该操作不可恢复。`,
    confirmText: '确认删除',
    danger: true,
  });
  if (!ok) return;
  try {
    await api.deleteSession(sessionId);
    sessions.value = sessions.value.filter((s) => s.session_id !== sessionId);
    if (currentSessionId.value === sessionId) {
      startNewChat();
    }
    toast.success('会话已删除');
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '删除会话失败');
  }
}

async function streamTurn(botMsg: ChatMessageItem, fetchFn: (signal: AbortSignal) => Promise<Response>) {
  isLoading.value = true;
  abortController = new AbortController();
  try {
    const response = await fetchFn(abortController.signal);
    await consumeSseStream(response, {
      onContent(chunk) {
        if (botMsg.isThinking) botMsg.isThinking = false;
        botMsg.text += chunk;
      },
      onTrace(trace) {
        botMsg.ragTrace = trace;
        if ((!botMsg.ragSteps || !botMsg.ragSteps.length) && trace.tool_steps?.length) {
          botMsg.ragSteps = trace.tool_steps;
        }
      },
      onStep(step) {
        if (!botMsg.ragSteps) botMsg.ragSteps = [];
        botMsg.ragSteps.push(step);
      },
      onHitlInterrupt(payload) {
        botMsg.isThinking = false;
        botMsg.hitlInterrupt = payload;
        botMsg.hitlResolved = false;
      },
      onError(errMsg) {
        botMsg.isThinking = false;
        botMsg.text += `\n\n> ⚠️ 错误：${errMsg}`;
      },
    });
    if (botMsg.isThinking && !botMsg.hitlInterrupt) {
      botMsg.isThinking = false;
    }
    await refreshSessions();
  } catch (err) {
    botMsg.isThinking = false;
    if (err instanceof DOMException && err.name === 'AbortError') {
      botMsg.text = botMsg.text ? `${botMsg.text}\n\n_(已手动终止生成)_` : '_(已终止回答)_';
    } else {
      const msg = err instanceof Error ? err.message : '请求失败';
      botMsg.text = botMsg.text ? `${botMsg.text}\n\n> ⚠️ ${msg}` : `出错了：${msg}`;
      toast.error(msg);
    }
  } finally {
    isLoading.value = false;
    abortController = null;
  }
}

async function handleSend({ text, files }: { text: string; files: File[] }) {
  messages.value.push({
    id: nextId(),
    text,
    isUser: true,
    attachments: files.map((f) => ({
      filename: f.name,
      content_type: f.type || 'application/octet-stream',
      summary: formatFileSize(f.size),
    })),
  });

  const botMsg: ChatMessageItem = {
    id: nextId(),
    text: '',
    isUser: false,
    isThinking: true,
    ragTrace: null,
    ragSteps: [],
    hitlInterrupt: null,
    hitlResolved: false,
    userRating: null,
  };
  messages.value.push(botMsg);
  const reactiveBot = messages.value[messages.value.length - 1];

  await streamTurn(reactiveBot, (signal) =>
    api.streamChat({
      message: text,
      sessionId: currentSessionId.value,
      kbId: selectedKbId.value,
      requireApproval: requireHitlApproval.value,
      deepResearch: deepResearchEnabled.value,
      files,
      signal,
    })
  );
}

async function handleHitlDecision(msgIndex: number, approved: boolean) {
  const botMsg = messages.value[msgIndex];
  if (!botMsg || !botMsg.hitlInterrupt || botMsg.hitlResolved || isLoading.value) return;

  botMsg.hitlResolved = true;
  botMsg.hitlInterrupt = null;
  botMsg.isThinking = true;

  await streamTurn(botMsg, (signal) =>
    api.resumeChat({
      sessionId: currentSessionId.value,
      approved,
      note: approved ? '用户已批准执行外部操作' : '用户拒绝外部操作，请直接基于已有知识回答',
      signal,
    })
  );
}

async function handleRegenerate() {
  if (isLoading.value) return;
  let lastUserText = '';
  for (let i = messages.value.length - 1; i >= 0; i -= 1) {
    if (messages.value[i].isUser && messages.value[i].text.trim()) {
      lastUserText = messages.value[i].text.trim();
      break;
    }
  }
  if (!lastUserText) {
    toast.warning('未找到可重新生成的提问');
    return;
  }
  await handleSend({ text: lastUserText, files: [] });
}

async function handleEditResend(_msgIndex: number, newText: string) {
  if (isLoading.value || !newText.trim()) return;
  await handleSend({ text: newText.trim(), files: [] });
}

async function handleFeedback(msgIndex: number, rating: -1 | 1) {
  const botMsg = messages.value[msgIndex];
  const reqId = botMsg?.ragTrace?.telemetry?.request_id;
  if (!botMsg || !reqId) return;
  try {
    await api.submitFeedback(reqId, rating);
    botMsg.userRating = rating;
    toast.success(rating === 1 ? '已记录点赞反馈' : '已标记待改进，将沉淀至监控面板');
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '提交反馈失败');
  }
}

onMounted(async () => {
  setUnauthorizedHandler(() => handleLogout(true));
  if (token.value) {
    try {
      user.value = await api.me();
      await Promise.all([refreshKnowledgeBases(), refreshSessions()]);
    } catch {
      handleLogout(true);
    }
  }
});
</script>

<template>
  <ToastContainer />
  <ConfirmModal />

  <AuthView v-if="!isAuthenticated" @authenticated="onAuthenticated" />

  <div v-else class="app-shell">
    <SidebarNav
      v-model:active-view="activeView"
      :sessions="sessions"
      :current-session-id="currentSessionId"
      :user="user"
      :mobile-open="mobileSidebarOpen"
      @close-mobile="mobileSidebarOpen = false"
      @new-chat="startNewChat"
      @select-session="selectSession"
      @rename-session="renameSession"
      @delete-session="deleteSession"
      @logout="handleLogout(false)"
    />

    <ChatWorkspace
      v-show="activeView === 'chat'"
      :session-title="activeSessionTitle"
      :messages="messages"
      :is-loading="isLoading"
      :knowledge-bases="knowledgeBases"
      v-model:selected-kb-id="selectedKbId"
      v-model:require-hitl-approval="requireHitlApproval"
      v-model:deep-research="deepResearchEnabled"
      @open-mobile-menu="mobileSidebarOpen = true"
      @send="handleSend"
      @stop="abortController?.abort()"
      @hitl-decision="handleHitlDecision"
      @regenerate="handleRegenerate"
      @edit-resend="handleEditResend"
      @feedback="handleFeedback"
    />

    <KnowledgeBaseView
      v-if="activeView === 'kb'"
      :user="user"
      :knowledge-bases="knowledgeBases"
      @open-mobile-menu="mobileSidebarOpen = true"
      @refresh-kbs="refreshKnowledgeBases"
    />

    <MetricsDashboard
      v-if="activeView === 'metrics'"
      :user="user"
      @open-mobile-menu="mobileSidebarOpen = true"
    />
  </div>
</template>
