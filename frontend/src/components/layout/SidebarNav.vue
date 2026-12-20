<script setup lang="ts">
import { computed, ref } from 'vue';
import {
  Activity,
  Check,
  Database,
  LogOut,
  MessageSquarePlus,
  Moon,
  Pencil,
  Search,
  Sparkles,
  Sun,
  Trash2,
  X,
} from 'lucide-vue-next';
import { useTheme } from '../../composables/useTheme';
import { formatRelativeTime } from '../../utils/format';
import type { SessionInfo, UserInfo } from '../../types/api';

const props = defineProps<{
  activeView: 'chat' | 'kb' | 'metrics';
  sessions: SessionInfo[];
  currentSessionId: string;
  user: UserInfo | null;
  mobileOpen: boolean;
}>();

const emit = defineEmits<{
  'update:activeView': [view: 'chat' | 'kb' | 'metrics'];
  'close-mobile': [];
  'new-chat': [];
  'select-session': [sessionId: string];
  'rename-session': [sessionId: string, title: string];
  'delete-session': [sessionId: string];
  logout: [];
}>();

const { theme, toggleTheme } = useTheme();
const searchQuery = ref('');
const editingSessionId = ref<string | null>(null);
const editingTitle = ref('');

const filteredSessions = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  if (!q) return props.sessions;
  return props.sessions.filter(
    (s) =>
      (s.title || '').toLowerCase().includes(q) || s.session_id.toLowerCase().includes(q)
  );
});

function startRename(session: SessionInfo) {
  editingSessionId.value = session.session_id;
  editingTitle.value = session.title || session.session_id;
}

function confirmRename(sessionId: string) {
  const trimmed = editingTitle.value.trim();
  editingSessionId.value = null;
  if (trimmed) {
    emit('rename-session', sessionId, trimmed);
  }
}

function cancelRename() {
  editingSessionId.value = null;
}

function navTo(view: 'chat' | 'kb' | 'metrics') {
  emit('update:activeView', view);
  emit('close-mobile');
}
</script>

<template>
  <div v-if="mobileOpen" class="sidebar-backdrop" @click="emit('close-mobile')" />
  <aside :class="['sidebar', { open: mobileOpen }]">
    <div class="sidebar-top">
      <div class="brand-row">
        <div class="brand-identity">
          <div class="brand-mark">
            <Sparkles :size="18" />
          </div>
          <div>
            <div class="brand-title">AuroraAgent</div>
            <div class="brand-sub">极光多智能体工作台</div>
          </div>
        </div>
        <button
          type="button"
          class="icon-btn mobile-menu-btn"
          title="关闭侧栏"
          @click="emit('close-mobile')"
        >
          <X :size="17" />
        </button>
      </div>

      <button
        type="button"
        class="new-chat-btn"
        @click="
          emit('new-chat');
          emit('close-mobile');
        "
      >
        <MessageSquarePlus :size="17" />
        <span>新建对话</span>
      </button>
    </div>

    <nav class="sidebar-nav-tabs">
      <button
        type="button"
        :class="['nav-item', { active: activeView === 'kb' }]"
        @click="navTo('kb')"
      >
        <Database :size="16" />
        <span>知识库与文档</span>
      </button>
      <button
        type="button"
        :class="['nav-item', { active: activeView === 'metrics' }]"
        @click="navTo('metrics')"
      >
        <Activity :size="16" />
        <span>可观测监控看板</span>
      </button>
    </nav>

    <div class="sidebar-sessions">
      <div class="sessions-header">
        <span>历史会话 ({{ sessions.length }})</span>
      </div>
      <div class="session-search-wrap">
        <Search :size="13" class="session-search-icon" />
        <input
          v-model="searchQuery"
          type="text"
          class="session-search-input"
          placeholder="搜索会话标题..."
        />
      </div>

      <div class="sessions-scroll">
        <div
          v-if="filteredSessions.length === 0"
          style="padding: 20px 8px; text-align: center; font-size: 0.8rem; color: var(--text-muted)"
        >
          {{ searchQuery ? '未找到匹配会话' : '暂无历史记录' }}
        </div>

        <div
          v-for="session in filteredSessions"
          :key="session.session_id"
          :class="['session-row', { active: activeView === 'chat' && session.session_id === currentSessionId }]"
          @click="
            if (editingSessionId !== session.session_id) {
              emit('select-session', session.session_id);
              emit('close-mobile');
            }
          "
        >
          <div class="session-row-main">
            <template v-if="editingSessionId === session.session_id">
              <input
                v-model="editingTitle"
                type="text"
                class="session-rename-input"
                autofocus
                @click.stop
                @keydown.enter.prevent="confirmRename(session.session_id)"
                @keydown.esc.prevent="cancelRename"
              />
            </template>
            <template v-else>
              <div class="session-row-title" :title="session.title || session.session_id">
                {{ session.title || session.session_id }}
              </div>
              <div class="session-row-meta">
                {{ session.message_count }} 条 · {{ formatRelativeTime(session.updated_at) }}
              </div>
            </template>
          </div>

          <div class="session-row-actions" @click.stop>
            <template v-if="editingSessionId === session.session_id">
              <button type="button" class="icon-btn" title="保存" @click="confirmRename(session.session_id)">
                <Check :size="13" />
              </button>
              <button type="button" class="icon-btn" title="取消" @click="cancelRename">
                <X :size="13" />
              </button>
            </template>
            <template v-else>
              <button type="button" class="icon-btn" title="重命名" @click="startRename(session)">
                <Pencil :size="13" />
              </button>
              <button
                type="button"
                class="icon-btn danger"
                title="删除会话"
                @click="emit('delete-session', session.session_id)"
              >
                <Trash2 :size="13" />
              </button>
            </template>
          </div>
        </div>
      </div>
    </div>

    <div class="sidebar-footer">
      <div v-if="user" class="user-card">
        <div class="user-card-left">
          <div class="user-avatar">{{ user.username.slice(0, 1).toUpperCase() }}</div>
          <div style="min-width: 0">
            <div class="user-name">{{ user.username }}</div>
            <div class="user-role-tag">{{ user.role === 'admin' ? '管理员' : '普通用户' }}</div>
          </div>
        </div>
        <div class="footer-icon-group">
          <button
            type="button"
            class="icon-btn"
            :title="theme === 'dark' ? '切换浅色模式' : '切换暗黑模式'"
            @click="toggleTheme"
          >
            <Sun v-if="theme === 'dark'" :size="15" />
            <Moon v-else :size="15" />
          </button>
          <button type="button" class="icon-btn danger" title="退出登录" @click="emit('logout')">
            <LogOut :size="15" />
          </button>
        </div>
      </div>
    </div>
  </aside>
</template>
