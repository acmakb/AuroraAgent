<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue';
import {
  ArcElement,
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  DoughnutController,
  Legend,
  LinearScale,
  Tooltip,
} from 'chart.js';
import { Activity, Eraser, Menu, RefreshCw, ThumbsDown, ThumbsUp, Zap } from 'lucide-vue-next';
import { api } from '../services/api';
import { useConfirm } from '../composables/useConfirm';
import { useTheme } from '../composables/useTheme';
import { useToast } from '../composables/useToast';
import { buildWaterfallSegments, formatLatency, formatRouteLabel } from '../utils/format';
import type { MetricsSummaryResponse, UserInfo } from '../types/api';

Chart.register(
  ArcElement,
  BarController,
  BarElement,
  CategoryScale,
  DoughnutController,
  Legend,
  LinearScale,
  Tooltip
);

const props = defineProps<{
  user: UserInfo | null;
}>();

const emit = defineEmits<{
  'open-mobile-menu': [];
}>();

const { theme } = useTheme();
const toast = useToast();
const confirm = useConfirm();

const loading = ref(false);
const summary = ref<MetricsSummaryResponse | null>(null);
const routeCanvasRef = ref<HTMLCanvasElement | null>(null);
const latencyCanvasRef = ref<HTMLCanvasElement | null>(null);

let routeChart: Chart | null = null;
let latencyChart: Chart | null = null;

const isAdmin = computed(() => props.user?.role === 'admin');

function destroyCharts() {
  routeChart?.destroy();
  routeChart = null;
  latencyChart?.destroy();
  latencyChart = null;
}

function renderCharts() {
  destroyCharts();
  if (!summary.value) return;

  const isDark = theme.value === 'dark';
  const textColor = isDark ? '#cbd5e1' : '#334155';
  const gridColor = isDark ? 'rgba(148,163,184,0.12)' : 'rgba(15,23,42,0.08)';

  // 1. Multi-Agent Route Distribution Doughnut
  const routeDist = summary.value.route_distribution || {};
  const routeEntries = Object.entries(routeDist);
  if (routeCanvasRef.value && routeEntries.length > 0) {
    routeChart = new Chart(routeCanvasRef.value, {
      type: 'doughnut',
      data: {
        labels: routeEntries.map(([k]) => formatRouteLabel(k)),
        datasets: [
          {
            data: routeEntries.map(([, v]) => v),
            backgroundColor: ['#2563eb', '#0891b2', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899'],
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '62%',
        plugins: {
          legend: {
            position: 'bottom',
            labels: { color: textColor, boxWidth: 11, font: { size: 11 } },
          },
        },
      },
    });
  }

  // 2. Recent Requests Latency Comparison Bar Chart (Cache Hit vs Cold Path)
  const recent = [...(summary.value.recent_requests || [])].slice(0, 12).reverse();
  if (latencyCanvasRef.value && recent.length > 0) {
    latencyChart = new Chart(latencyCanvasRef.value, {
      type: 'bar',
      data: {
        labels: recent.map((r, i) => `#${i + 1} ${r.cache_hit ? '⚡' : ''}`),
        datasets: [
          {
            label: '端到端延迟 (ms)',
            data: recent.map((r) => Math.round(r.total_latency_ms || 0)),
            backgroundColor: recent.map((r) => (r.cache_hit ? '#10b981' : '#3b82f6')),
            borderRadius: 6,
            maxBarThickness: 44,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              afterLabel(ctx) {
                const row = recent[ctx.dataIndex];
                return row
                  ? `${row.cache_hit ? '语义缓存命中' : formatRouteLabel(row.route)} · ${row.total_tokens} tokens`
                  : '';
              },
            },
          },
        },
        scales: {
          x: {
            ticks: { color: textColor, font: { size: 11 } },
            grid: { display: false },
          },
          y: {
            ticks: { color: textColor, font: { size: 11 } },
            grid: { color: gridColor },
          },
        },
      },
    });
  }
}

async function loadMetrics() {
  loading.value = true;
  try {
    summary.value = await api.getMetricsSummary(20);
    await nextTick();
    renderCharts();
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '加载监控指标失败');
  } finally {
    loading.value = false;
  }
}

async function clearCache() {
  const ok = await confirm.ask({
    title: '清空 Redis 语义缓存',
    message: '确定清空全部知识库的 L1 精确与 L2 语义缓存吗？后续请求将重新执行完整 RAG 检索。',
    confirmText: '清空缓存',
    danger: true,
  });
  if (!ok) return;
  try {
    const res = await api.clearSemanticCache('all');
    toast.success(res.message);
    await loadMetrics();
  } catch (err) {
    toast.error(err instanceof Error ? err.message : '清空失败');
  }
}

watch(theme, () => {
  if (summary.value) renderCharts();
});

onMounted(loadMetrics);
onUnmounted(destroyCharts);
</script>

<template>
  <div class="main-workspace">
    <header class="workspace-header">
      <div class="header-left">
        <button type="button" class="icon-btn mobile-menu-btn" @click="emit('open-mobile-menu')">
          <Menu :size="18" />
        </button>
        <div class="status-pill">
          <Activity :size="16" style="color: var(--accent)" />
          <span>全链路可观测性与语义缓存监控</span>
        </div>
      </div>
      <div class="header-controls">
        <button type="button" class="btn btn-secondary btn-sm" :disabled="loading" @click="loadMetrics">
          <RefreshCw :size="14" /> {{ loading ? '刷新中...' : '刷新指标' }}
        </button>
        <button v-if="isAdmin" type="button" class="btn btn-danger btn-sm" @click="clearCache">
          <Eraser :size="14" /> 清空语义缓存
        </button>
      </div>
    </header>

    <div class="page-scroll">
      <div class="page-container">
        <div v-if="summary" class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">总请求数</div>
            <div class="kpi-value">{{ summary.total_requests }}</div>
            <div class="kpi-sub">MCP 调用 {{ summary.mcp_calls }} · HITL 审批 {{ summary.hitl_triggers }}</div>
          </div>

          <div class="kpi-card highlight">
            <div class="kpi-label">Redis 语义缓存命中率</div>
            <div class="kpi-value">{{ (summary.cache_hit_rate * 100).toFixed(1) }}%</div>
            <div class="kpi-sub">
              L1 精确 {{ summary.exact_hits }} · L2 语义 {{ summary.semantic_hits }}（总命中 {{ summary.cache_hits }}）
            </div>
          </div>

          <div class="kpi-card">
            <div class="kpi-label">P50 / P95 端到端延迟</div>
            <div class="kpi-value">{{ formatLatency(summary.p50_latency_ms) }}</div>
            <div class="kpi-sub">
              P95 {{ formatLatency(summary.p95_latency_ms) }} · 均 TTFT {{ formatLatency(summary.avg_ttft_ms) }}
            </div>
          </div>

          <div class="kpi-card">
            <div class="kpi-label">缓存命中 vs 冷路径均耗时</div>
            <div class="kpi-value">{{ formatLatency(summary.avg_cache_hit_latency_ms) }}</div>
            <div class="kpi-sub">冷路径均值 {{ formatLatency(summary.avg_cache_miss_latency_ms) }}</div>
          </div>

          <div class="kpi-card">
            <div class="kpi-label">Self-RAG 忠实度 & 用户满意度</div>
            <div class="kpi-value">
              {{
                summary.avg_groundedness_score !== null && summary.avg_groundedness_score !== undefined
                  ? `${(summary.avg_groundedness_score * 100).toFixed(1)}%`
                  : '-'
              }}
            </div>
            <div class="kpi-sub">
              👍 {{ summary.feedback_up }} / 👎 {{ summary.feedback_down }}
              <template v-if="summary.satisfaction_rate !== null && summary.satisfaction_rate !== undefined">
                · 满意率 {{ (summary.satisfaction_rate * 100).toFixed(0) }}%
              </template>
            </div>
          </div>

          <div class="kpi-card">
            <div class="kpi-label">累计 Token & 估算成本</div>
            <div class="kpi-value">{{ summary.total_tokens.toLocaleString() }}</div>
            <div class="kpi-sub">
              入 {{ summary.total_input_tokens }} / 出 {{ summary.total_output_tokens }} · ¥{{
                Number(summary.total_estimated_cost_cny || 0).toFixed(4)
              }}
            </div>
          </div>
        </div>

        <!-- Visual Charts -->
        <div v-if="summary && summary.total_requests > 0" class="charts-grid">
          <section class="panel-card">
            <div class="panel-card-title"><span>Multi-Agent 路由分布</span></div>
            <div class="chart-canvas-wrap">
              <canvas ref="routeCanvasRef" />
            </div>
          </section>

          <section class="panel-card">
            <div class="panel-card-title">
              <span>近期请求延迟对比（绿=语义缓存命中 · 蓝=冷路径）</span>
            </div>
            <div class="chart-canvas-wrap">
              <canvas ref="latencyCanvasRef" />
            </div>
          </section>
        </div>

        <!-- Recent Request Waterfalls -->
        <section v-if="summary" class="panel-card">
          <div class="panel-card-title">
            <span>最近请求耗时瀑布追踪 ({{ summary.recent_requests.length }})</span>
          </div>

          <div v-if="summary.recent_requests.length === 0" style="font-size: 0.85rem; color: var(--text-muted)">
            暂无请求遥测数据，发送对话后将在此实时呈现各阶段耗时瀑布。
          </div>

          <div v-else class="list-stack">
            <div
              v-for="req in summary.recent_requests"
              :key="req.request_id"
              class="list-item"
              style="flex-direction: column; align-items: stretch; gap: 8px"
            >
              <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap">
                <strong style="font-size: 0.87rem">{{ req.query_preview || '(空查询)' }}</strong>
                <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap">
                  <span :class="['badge', req.cache_hit ? 'success' : '']">
                    <Zap v-if="req.cache_hit" :size="11" />
                    {{
                      req.cache_hit
                        ? `${req.cache_match_type} (${req.cache_similarity ?? 1})`
                        : formatRouteLabel(req.route)
                    }}
                  </span>
                  <span class="badge">KB: {{ req.kb_id }}</span>
                  <span v-if="req.user_rating === 1" class="badge success">
                    <ThumbsUp :size="11" /> 已赞
                  </span>
                  <span v-else-if="req.user_rating === -1" class="badge danger">
                    <ThumbsDown :size="11" /> 待改进
                  </span>
                </div>
              </div>

              <div style="display: flex; gap: 12px; flex-wrap: wrap; font-size: 0.76rem; color: var(--text-muted)">
                <span>总耗时 {{ formatLatency(req.total_latency_ms) }}</span>
                <span v-if="req.ttft_ms">TTFT {{ formatLatency(req.ttft_ms) }}</span>
                <span>
                  {{ req.total_tokens }} tokens (¥{{ Number(req.estimated_cost_cny || 0).toFixed(5) }})
                </span>
                <span v-if="req.groundedness_score !== null && req.groundedness_score !== undefined">
                  Self-RAG 忠实度 {{ Math.round(req.groundedness_score * 100) }}%
                </span>
              </div>

              <div
                v-if="buildWaterfallSegments(req.stage_timings_ms, req.total_latency_ms).length"
                class="waterfall-bars"
              >
                <div
                  v-for="seg in buildWaterfallSegments(req.stage_timings_ms, req.total_latency_ms)"
                  :key="seg.key"
                  :class="['waterfall-seg', `wf-${seg.key}`]"
                  :style="{ width: `${seg.pct}%` }"
                  :title="`${seg.label}: ${seg.ms} ms`"
                >
                  <span>{{ seg.label }} {{ seg.ms }}ms</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>
