import type {
  AuthResponse,
  DocumentInfo,
  HitlInterruptPayload,
  IngestionJobInfo,
  KnowledgeBaseInfo,
  MCPServerStatus,
  MetricsSummaryResponse,
  RagStep,
  RagTrace,
  SessionInfo,
  UserInfo,
} from '../types/api';

let onUnauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(fn: () => void): void {
  onUnauthorizedHandler = fn;
}

export function getStoredToken(): string {
  return typeof window !== 'undefined' ? window.localStorage.getItem('accessToken') || '' : '';
}

export function setStoredToken(token: string): void {
  if (typeof window === 'undefined') return;
  if (token) {
    window.localStorage.setItem('accessToken', token);
  } else {
    window.localStorage.removeItem('accessToken');
  }
}

export async function authFetch(url: string, options: RequestInit = {}): Promise<Response> {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  let response: Response;
  try {
    response = await fetch(url, { ...options, headers });
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error('无法连接到后端服务，请确认后端正在运行');
    }
    throw error;
  }

  if (response.status === 401) {
    onUnauthorizedHandler?.();
    throw new Error('登录已过期，请重新登录');
  }
  return response;
}

async function parseJsonOrThrow<T>(response: Response, fallbackMsg: string): Promise<T> {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error((data as { detail?: string }).detail || fallbackMsg || `HTTP ${response.status}`);
  }
  return data as T;
}

export const api = {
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

  async listKnowledgeBases(): Promise<KnowledgeBaseInfo[]> {
    const res = await authFetch('/kbs');
    const data = await parseJsonOrThrow<{ knowledge_bases: KnowledgeBaseInfo[] }>(res, '加载知识库失败');
    return data.knowledge_bases || [];
  },

  async createKnowledgeBase(payload: {
    name: string;
    description: string;
    is_public: boolean;
  }): Promise<KnowledgeBaseInfo> {
    const res = await authFetch('/kbs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return parseJsonOrThrow<KnowledgeBaseInfo>(res, '创建知识库失败');
  },

  async deleteKnowledgeBase(kbId: string): Promise<{ kb_id: string; chunks_deleted: number; message: string }> {
    const res = await authFetch(`/kbs/${encodeURIComponent(kbId)}`, { method: 'DELETE' });
    return parseJsonOrThrow(res, '删除知识库失败');
  },

  async listDocuments(kbId: string): Promise<DocumentInfo[]> {
    const res = await authFetch(`/documents?kb_id=${encodeURIComponent(kbId || 'default')}`);
    const data = await parseJsonOrThrow<{ documents: DocumentInfo[] }>(res, '加载文档列表失败');
    return data.documents || [];
  },

  async uploadDocument(
    kbId: string,
    file: File
  ): Promise<{
    filename: string;
    message: string;
    job_id?: string | null;
    status: string;
  }> {
    const formData = new FormData();
    formData.append('file', file);
    const res = await authFetch(`/documents/upload?kb_id=${encodeURIComponent(kbId || 'default')}`, {
      method: 'POST',
      body: formData,
    });
    return parseJsonOrThrow(res, '文档上传失败');
  },

  async deleteDocument(kbId: string, filename: string): Promise<{ message: string }> {
    const res = await authFetch(
      `/documents/${encodeURIComponent(filename)}?kb_id=${encodeURIComponent(kbId || 'default')}`,
      { method: 'DELETE' }
    );
    return parseJsonOrThrow(res, '删除文档失败');
  },

  async listIngestionJobs(limit = 15, kbId?: string): Promise<IngestionJobInfo[]> {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (kbId) qs.set('kb_id', kbId);
    const res = await authFetch(`/documents/jobs?${qs.toString()}`);
    const data = await parseJsonOrThrow<{ jobs: IngestionJobInfo[] }>(res, '加载入库任务失败');
    return data.jobs || [];
  },

  async getIngestionJob(jobId: string): Promise<IngestionJobInfo> {
    const res = await authFetch(`/documents/jobs/${encodeURIComponent(jobId)}`);
    return parseJsonOrThrow<IngestionJobInfo>(res, '获取入库进度失败');
  },

  async listMcpServers(refresh = false): Promise<MCPServerStatus[]> {
    const res = await authFetch(`/mcp/servers?refresh=${refresh ? 'true' : 'false'}`);
    const data = await parseJsonOrThrow<{ servers: MCPServerStatus[] }>(res, '探测 MCP 服务失败');
    return data.servers || [];
  },

  async getMetricsSummary(limit = 20): Promise<MetricsSummaryResponse> {
    const res = await authFetch(`/metrics/summary?limit=${limit}`);
    return parseJsonOrThrow<MetricsSummaryResponse>(res, '加载监控指标失败');
  },

  async clearSemanticCache(kbId = 'all'): Promise<{ message: string }> {
    const res = await authFetch(`/cache/semantic?kb_id=${encodeURIComponent(kbId)}`, {
      method: 'DELETE',
    });
    return parseJsonOrThrow(res, '清空语义缓存失败');
  },
};

export interface SseEventHandlers {
  onContent: (chunk: string) => void;
  onTrace: (trace: RagTrace) => void;
  onStep: (step: RagStep) => void;
  onHitlInterrupt: (payload: HitlInterruptPayload) => void;
  onError: (message: string) => void;
}

export async function consumeSseStream(response: Response, handlers: SseEventHandlers): Promise<void> {
  const reader = response.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const eventStr = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 2);
      if (!eventStr.startsWith('data: ')) continue;

      const payload = eventStr.slice(6);
      if (payload === '[DONE]') continue;

      try {
        const parsed = JSON.parse(payload);
        if (parsed.type === 'content' && typeof parsed.content === 'string') {
          handlers.onContent(parsed.content);
        } else if (parsed.type === 'trace' && parsed.rag_trace) {
          handlers.onTrace(parsed.rag_trace as RagTrace);
        } else if (parsed.type === 'rag_step' && parsed.step) {
          handlers.onStep(parsed.step as RagStep);
        } else if (parsed.type === 'hitl_interrupt') {
          handlers.onHitlInterrupt(
            (parsed.interrupt as HitlInterruptPayload) || {
              action: 'external_tool',
              summary: '需要人工审批确认',
            }
          );
        } else if (parsed.type === 'error') {
          handlers.onError(String(parsed.content || '未知流式错误'));
        }
      } catch (err) {
        console.warn('SSE JSON parse error:', err);
      }
    }
  }
}
