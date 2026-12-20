import type { RagTrace, SessionInfo } from '../types/api';
import { authFetch, parseJsonOrThrow } from './client';

export const chatApi = {
  async listSessions(): Promise<SessionInfo[]> {
    const res = await authFetch('/sessions');
    const data = await parseJsonOrThrow<{ sessions: SessionInfo[] }>(res, '加载历史会话失败');
    return data.sessions || [];
  },

  async getSessionMessages(sessionId: string): Promise<
    Array<{ type: string; content: string; timestamp: string; rag_trace?: RagTrace | null }>
  > {
    const res = await authFetch(`/sessions/${encodeURIComponent(sessionId)}`);
    const data = await parseJsonOrThrow<{
      messages: Array<{ type: string; content: string; timestamp: string; rag_trace?: RagTrace | null }>;
    }>(res, '加载会话消息失败');
    return data.messages || [];
  },

  async renameSession(sessionId: string, title: string): Promise<{ session_id: string; title: string }> {
    const res = await authFetch(`/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    });
    return parseJsonOrThrow(res, '重命名会话失败');
  },

  async deleteSession(sessionId: string): Promise<{ session_id: string; message: string }> {
    const res = await authFetch(`/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
    return parseJsonOrThrow(res, '删除会话失败');
  },

  async submitFeedback(requestId: string, rating: -1 | 1, comment = ''): Promise<{ message: string }> {
    const res = await authFetch('/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ request_id: requestId, rating, comment }),
    });
    return parseJsonOrThrow(res, '反馈提交失败');
  },

  async streamChat(params: {
    message: string;
    sessionId: string;
    kbId: string;
    requireApproval: boolean;
    deepResearch?: boolean;
    files: File[];
    signal?: AbortSignal;
  }): Promise<Response> {
    const formData = new FormData();
    formData.append('message', params.message);
    formData.append('session_id', params.sessionId);
    formData.append('kb_id', params.kbId || 'default');
    formData.append('require_approval', params.requireApproval ? 'true' : 'false');
    formData.append('deep_research', params.deepResearch ? 'true' : 'false');
    params.files.forEach((f) => formData.append('files', f));

    const res = await authFetch('/chat/stream', {
      method: 'POST',
      body: formData,
      signal: params.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error((err as { detail?: string }).detail || `HTTP ${res.status}`);
    }
    return res;
  },

  async resumeChat(params: {
    sessionId: string;
    approved: boolean;
    note: string;
    signal?: AbortSignal;
  }): Promise<Response> {
    const res = await authFetch('/chat/resume', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: params.sessionId,
        approved: params.approved,
        note: params.note,
      }),
      signal: params.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error((err as { detail?: string }).detail || `HTTP ${res.status}`);
    }
    return res;
  },
};
