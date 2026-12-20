<script setup lang="ts">
import { onMounted, ref } from 'vue';
import ConfirmModal from './components/common/ConfirmModal.vue';
import ToastContainer from './components/common/ToastContainer.vue';
import SidebarNav from './components/layout/SidebarNav.vue';
import AuthView from './views/AuthView.vue';
import ChatView from './views/ChatView.vue';
import KnowledgeBaseView from './views/KnowledgeBaseView.vue';
import MetricsView from './views/MetricsView.vue';
import { setUnauthorizedHandler } from './api';
import { useAuth } from './composables/useAuth';
import { useChatWorkspace } from './composables/useChatWorkspace';
import { useToast } from './composables/useToast';
import type { AuthResponse } from './types/api';

const toast = useToast();
const auth = useAuth();
const chat = useChatWorkspace();

const activeView = ref<'chat' | 'kb' | 'metrics'>('chat');
const mobileSidebarOpen = ref(false);

function handleLogout(silent = false) {
  chat.resetWorkspace();
  auth.clearSession();
  activeView.value = 'chat';
  mobileSidebarOpen.value = false;
  if (!silent) toast.info('已退出登录');
}

async function onAuthenticated(payload: AuthResponse) {
  auth.setSession(payload);
  chat.startNewChat();
  activeView.value = 'chat';
  toast.success(`欢迎回来，${payload.username}`);
  await Promise.all([chat.refreshKnowledgeBases(), chat.refreshSessions()]);
}

function handleNewChat() {
  chat.startNewChat();
  activeView.value = 'chat';
}

async function handleSelectSession(sessionId: string) {
  activeView.value = 'chat';
  await chat.selectSession(sessionId);
}

onMounted(async () => {
  setUnauthorizedHandler(() => handleLogout(true));
  const ok = await auth.hydrateAuth();
  if (ok) {
    await Promise.all([chat.refreshKnowledgeBases(), chat.refreshSessions()]);
  }
});
</script>

<template>
  <ToastContainer />
  <ConfirmModal />

  <AuthView v-if="!auth.isAuthenticated.value" @authenticated="onAuthenticated" />

  <div v-else class="app-shell">
    <SidebarNav
      v-model:active-view="activeView"
      :sessions="chat.sessions.value"
      :current-session-id="chat.currentSessionId.value"
      :user="auth.user.value"
      :mobile-open="mobileSidebarOpen"
      @close-mobile="mobileSidebarOpen = false"
      @new-chat="handleNewChat"
      @select-session="handleSelectSession"
      @rename-session="chat.renameSession"
      @delete-session="chat.deleteSession"
      @logout="handleLogout(false)"
    />

    <ChatView
      v-show="activeView === 'chat'"
      :session-title="chat.activeSessionTitle.value"
      :messages="chat.messages.value"
      :is-loading="chat.isLoading.value"
      :knowledge-bases="chat.knowledgeBases.value"
      v-model:selected-kb-id="chat.selectedKbId.value"
      v-model:require-hitl-approval="chat.requireHitlApproval.value"
      v-model:deep-research="chat.deepResearchEnabled.value"
      @open-mobile-menu="mobileSidebarOpen = true"
      @send="chat.handleSend"
      @stop="chat.stopStreaming"
      @hitl-decision="chat.handleHitlDecision"
      @regenerate="chat.handleRegenerate"
      @edit-resend="chat.handleEditResend"
      @feedback="chat.handleFeedback"
    />

    <KnowledgeBaseView
      v-if="activeView === 'kb'"
      :user="auth.user.value"
      :knowledge-bases="chat.knowledgeBases.value"
      @open-mobile-menu="mobileSidebarOpen = true"
      @refresh-kbs="chat.refreshKnowledgeBases"
    />

    <MetricsView
      v-if="activeView === 'metrics'"
      :user="auth.user.value"
      @open-mobile-menu="mobileSidebarOpen = true"
    />
  </div>
</template>
