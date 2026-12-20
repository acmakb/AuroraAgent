import { computed, ref } from 'vue';
import { api, getStoredToken, setStoredToken } from '../api';
import type { AuthResponse, UserInfo } from '../types/api';

export function useAuth() {
  const token = ref(getStoredToken());
  const user = ref<UserInfo | null>(null);

  const isAuthenticated = computed(() => !!token.value && !!user.value);

  function setSession(payload: AuthResponse) {
    token.value = payload.access_token;
    setStoredToken(payload.access_token);
    user.value = { username: payload.username, role: payload.role };
  }

  function clearSession() {
    token.value = '';
    setStoredToken('');
    user.value = null;
  }

  async function hydrateAuth(): Promise<boolean> {
    if (!token.value) return false;
    try {
      user.value = await api.me();
      return true;
    } catch {
      clearSession();
      return false;
    }
  }

  return {
    token,
    user,
    isAuthenticated,
    setSession,
    clearSession,
    hydrateAuth,
  };
}
