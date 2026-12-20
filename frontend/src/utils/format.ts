import type { AttachmentMeta } from '../types/api';

export function formatLatency(ms?: number | null): string {
  const val = Number(ms || 0);
  if (!Number.isFinite(val) || val <= 0) return '0 ms';
  if (val >= 1000) return `${(val / 1000).toFixed(2)} s`;
  return `${val.toFixed(0)} ms`;
}

export function formatFileSize(bytes?: number): string {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let size = bytes;
  let idx = 0;
  while (size >= 1024 && idx < units.length - 1) {
    size /= 1024;
    idx += 1;
  }
  return `${idx === 0 ? size.toFixed(0) : size.toFixed(1)} ${units[idx]}`;
}

export function formatRelativeTime(iso?: string): string {
  if (!iso) return '';
  const date = new Date(iso.endsWith('Z') ? iso : `${iso}Z`);
  if (Number.isNaN(date.getTime())) return iso;
  const diffSec = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000));
  if (diffSec < 60) return '刚刚';
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前`;
  if (diffSec < 86400 * 7) return `${Math.floor(diffSec / 86400)} 天前`;
  return date.toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' });
}

export function formatCitationType(type?: string): string {
  const map: Record<string, string> = {
    kb: '知识库',
    web: '网页搜索',
    news: '最新新闻',
    webpage: '网页正文',
    attachment: '用户附件',
    weather: '实时天气',
  };
  return (type && map[type]) || '参考来源';
}

export function formatRouteLabel(route?: string): string {
  const map: Record<string, string> = {
    knowledge_base: 'RAG 知识库',
    web_research: 'MCP 联网研究',
    deep_research: '并行深度研究',
    weather: '实时天气',
    attachment_analyst: '附件分析',
    attachment_analysis: '附件分析',
    direct_chat: '直接对话',
  };
  return (route && map[route]) || route || '未知路由';
}

export function isSafeHttpUrl(url?: string | null): boolean {
  return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
}

export interface WaterfallSegment {
  key: string;
  label: string;
  ms: number;
  pct: number;
}

export function buildWaterfallSegments(
  stageTimings?: Record<string, number> | null,
  totalMs?: number | null
): WaterfallSegment[] {
  if (!stageTimings) return [];
  const order: Array<[string, string]> = [
    ['cache_lookup_ms', '缓存'],
    ['intent_router_ms', '路由'],
    ['specialist_exec_ms', '检索/MCP'],
    ['synthesize_ms', '合成'],
    ['citation_verify_ms', '核验'],
  ];
  const items: Array<{ key: string; label: string; ms: number }> = [];
  let sum = 0;
  for (const [key, label] of order) {
    const v = Number(stageTimings[key] || 0);
    if (v > 0) {
      items.push({ key, label, ms: Math.round(v) });
      sum += v;
    }
  }
  const denom = Math.max(sum, Number(totalMs || 0), 1);
  return items.map((it) => ({
    ...it,
    pct: Math.max(10, Math.round((it.ms / denom) * 100)),
  }));
}

export function parseStoredUserMessage(rawText: string): { text: string; attachments: AttachmentMeta[] } {
  const source = rawText || '';
  const metaMatch = source.match(/\[ATTACHMENTS_META\]\n([\s\S]*?)\n\[ATTACHMENTS_META_END\]/);
  let attachments: AttachmentMeta[] = [];

  if (metaMatch) {
    try {
      const parsed = JSON.parse(metaMatch[1]);
      attachments = Array.isArray(parsed.attachments) ? parsed.attachments : [];
    } catch {
      attachments = [];
    }
  }

  let text = source
    .replace(/\n?\[ATTACHMENTS_META\]\n[\s\S]*?\n\[ATTACHMENTS_META_END\]\n?/g, '\n')
    .replace(/\n?\[ATTACHMENT_CONTENT_BEGIN: .*?\]\n[\s\S]*?\n\[ATTACHMENT_CONTENT_END: .*?\]\n?/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  if (text === '(已发送附件)') {
    text = '';
  }

  return { text, attachments };
}
