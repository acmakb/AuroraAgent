<script setup lang="ts">
import { reactive, ref } from 'vue';
import { Moon, Sparkles, Sun } from 'lucide-vue-next';
import { api } from '../services/api';
import { useTheme } from '../composables/useTheme';
import { useToast } from '../composables/useToast';
import type { AuthResponse } from '../types/api';

const emit = defineEmits<{
  authenticated: [payload: AuthResponse];
}>();

const { theme, toggleTheme } = useTheme();
const toast = useToast();

const mode = ref<'login' | 'register'>('login');
const loading = ref(false);
const form = reactive({
  username: '',
  password: '',
  role: 'user',
  adminCode: '',
});

async function submit() {
  if (loading.value) return;
  const username = form.username.trim();
  const password = form.password.trim();
  if (!username || !password) {
    toast.warning('请输入用户名和密码');
    return;
  }

  loading.value = true;
  try {
    const res =
      mode.value === 'login'
        ? await api.login(username, password)
        : await api.register({
            username,
            password,
            role: form.role,
            admin_code: form.role === 'admin' ? form.adminCode : null,
          });
    form.password = '';
    form.adminCode = '';
    emit('authenticated', res);
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '认证失败');
  } finally {
    loading.value = false;
  }
}
</script>

<template>
  <div class="auth-screen">
    <button
      type="button"
      class="icon-btn"
      style="position: fixed; top: 18px; right: 20px; background: var(--bg-surface); border: 1px solid var(--border-subtle)"
      :title="theme === 'dark' ? '切换浅色模式' : '切换暗黑模式'"
      @click="toggleTheme"
    >
      <Sun v-if="theme === 'dark'" :size="17" />
      <Moon v-else :size="17" />
    </button>

    <div class="auth-card">
      <div class="auth-header">
        <div class="welcome-orb" style="width: 52px; height: 52px; border-radius: 15px">
          <Sparkles :size="26" />
        </div>
        <h2 style="font-size: 1.35rem; font-weight: 800">
          {{ mode === 'login' ? '登录 AuroraAgent' : '创建 AuroraAgent 账号' }}
        </h2>
        <p style="font-size: 0.84rem; color: var(--text-muted)">
          Multi-Agent · RAG 2.0 · MCP 2.4 · 私有知识库工作台
        </p>
      </div>

      <form class="auth-form" @submit.prevent="submit">
        <div class="auth-field">
          <label>用户名</label>
          <input
            v-model="form.username"
            type="text"
            class="form-input"
            placeholder="请输入用户名"
            autocomplete="username"
          />
        </div>
        <div class="auth-field">
          <label>密码</label>
          <input
            v-model="form.password"
            type="password"
            class="form-input"
            placeholder="请输入密码"
            autocomplete="current-password"
          />
        </div>
        <div v-if="mode === 'register'" class="auth-field">
          <label>账号角色</label>
          <select v-model="form.role" class="form-input">
            <option value="user">普通用户（可建私有知识库）</option>
            <option value="admin">管理员（全局知识库与 MCP 管理）</option>
          </select>
        </div>
        <div v-if="mode === 'register' && form.role === 'admin'" class="auth-field">
          <label>管理员邀请码</label>
          <input
            v-model="form.adminCode"
            type="password"
            class="form-input"
            placeholder="请输入邀请码"
          />
        </div>

        <button type="submit" class="btn btn-primary" style="margin-top: 4px; padding: 10px" :disabled="loading">
          {{ loading ? '提交中...' : mode === 'login' ? '登录' : '注册并进入' }}
        </button>

        <button
          type="button"
          class="btn btn-secondary"
          @click="mode = mode === 'login' ? 'register' : 'login'"
        >
          {{ mode === 'login' ? '没有账号？去注册' : '已有账号？返回登录' }}
        </button>
      </form>
    </div>
  </div>
</template>
