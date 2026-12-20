import type { DocumentInfo, IngestionJobInfo, KnowledgeBaseInfo, MCPServerStatus } from '../types/api';
import { authFetch, parseJsonOrThrow } from './client';

export const kbApi = {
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
};
