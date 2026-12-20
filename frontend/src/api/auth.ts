import type { AuthResponse, UserInfo } from '../types/api';
import { authFetch, parseJsonOrThrow } from './client';

export const authApi = {
  async login(username: string, password: string): Promise<AuthResponse> {
    const res = await fetch('/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    return parseJsonOrThrow<AuthResponse>(res, '登录失败');
  },

  async register(payload: {
    username: string;
    password: string;
    role: string;
    admin_code?: string | null;
  }): Promise<AuthResponse> {
    const res = await fetch('/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return parseJsonOrThrow<AuthResponse>(res, '注册失败');
  },

  async me(): Promise<UserInfo> {
    const res = await authFetch('/auth/me');
    return parseJsonOrThrow<UserInfo>(res, '认证失败');
  },
};
