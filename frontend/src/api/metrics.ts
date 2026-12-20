import type { MetricsSummaryResponse } from '../types/api';
import { authFetch, parseJsonOrThrow } from './client';

export const metricsApi = {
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
