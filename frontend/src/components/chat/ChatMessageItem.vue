<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue';
import {
  AlertTriangle,
  Ban,
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  Gauge,
  GitBranch,
  Paperclip,
  Pencil,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Zap,
} from 'lucide-vue-next';
import { useTheme } from '../../composables/useTheme';
import { useToast } from '../../composables/useToast';
import { buildWaterfallSegments, formatLatency } from '../../utils/format';
import { hydrateMermaidDiagrams, renderMarkdownWithCitations } from '../../utils/markdown';
import type { ChatMessageItem as ChatMessageModel } from '../../types/api';

const props = defineProps<{
  message: ChatMessageModel;
  index: number;
  isLastBot: boolean;
  isLoading: boolean;
}>();

const emit = defineEmits<{
  'open-citation': [msgIndex: number, citeId: number | null];
  'hitl-decision': [msgIndex: number, approved: boolean];
  regenerate: [];
  'edit-resend': [msgIndex: number, newText: string];
  feedback: [msgIndex: number, rating: -1 | 1];
}>();

const { theme } = useTheme();
const toast = useToast();

const markdownRef = ref<HTMLElement | null>(null);
const copied = ref(false);
const editing = ref(false);
const editDraft = ref('');

const renderedHtml = computed(() =>
  props.message.isUser
    ? ''
    : renderMarkdownWithCitations(props.message.text, props.message.ragTrace?.citations)
);

const waterfallSegments = computed(() =>
  buildWaterfallSegments(
    props.message.ragTrace?.telemetry?.stage_timings_ms,
    props.message.ragTrace?.telemetry?.total_latency_ms
  )
);

const citationCount = computed(() => props.message.ragTrace?.citations?.length || 0);

async function runMermaid() {
  if (props.message.isUser || props.message.isThinking) return;
  if (props.isLoading && props.isLastBot) return;
  await nextTick();
  await hydrateMermaidDiagrams(markdownRef.value, theme.value);
}

onMounted(runMermaid);
watch(() => [renderedHtml.value, props.message.isThinking, props.isLoading, theme.value], runMermaid);

async function copyWholeMessage() {
  try {
    await navigator.clipboard.writeText(props.message.text || '');
    copied.value = true;
    toast.success('已复制 Markdown 内容', 1800);
    window.setTimeout(() => {
      copied.value = false;
    }, 1800);
  } catch {
    toast.error('剪贴板复制失败');
  }
}

async function handleContentClick(event: MouseEvent) {
  const target = event.target as HTMLElement | null;
  if (!target) return;

  // 1. Citation badge click -> open right Source Drawer
  const citeBtn = target.closest('.cite-badge') as HTMLElement | null;
  if (citeBtn) {
    const id = parseInt(citeBtn.getAttribute('data-cite-id') || '', 10);
    if (!Number.isNaN(id)) {
      emit('open-citation', props.index, id);
    }
    return;
  }

  // 2. Code block copy button click
  const copyBtn = target.closest('.code-copy-btn') as HTMLButtonElement | null;
  if (copyBtn) {
    const card = copyBtn.closest('.code-block-wrap, .aurora-mermaid-card');
    const codeEl = card?.querySelector('pre code');
    const raw = codeEl?.textContent || '';
    if (!raw) return;
    try {
      await navigator.clipboard.writeText(raw);
      const prev = copyBtn.textContent;
      copyBtn.textContent = '已复制 ✓';
      window.setTimeout(() => {
        copyBtn.textContent = prev || '复制代码';
      }, 1600);
    } catch {
      toast.error('复制代码失败');
    }
  }
}

function beginEdit() {
  editDraft.value = props.message.text;
  editing.value = true;
}

function submitEdit() {
  const clean = editDraft.value.trim();
  if (!clean) return;
  editing.value = false;
  emit('edit-resend', props.index, clean);
}
</script>

<template>
  <div :class="['msg-row', message.isUser ? 'is-user' : 'is-bot']">
    <!-- USER MESSAGE (never rendered with v-html) -->
    <template v-if="message.isUser">
      <div v-if="editing" style="width: 100%; max-width: 680px; display: flex; flex-direction: column; gap: 8px">
        <textarea v-model="editDraft" class="form-input" rows="3" style="width: 100%; resize: vertical" />
        <div style="display: flex; justify-content: flex-end; gap: 8px">
          <button type="button" class="btn btn-secondary btn-sm" @click="editing = false">取消</button>
          <button type="button" class="btn btn-primary btn-sm" :disabled="isLoading" @click="submitEdit">
            保存并重新发送
          </button>
        </div>
      </div>
      <div v-else class="msg-user-bubble">
        {{ message.text || (message.attachments?.length ? '已发送附件' : '') }}
      </div>

      <div v-if="message.attachments?.length" class="attachment-chips" style="justify-content: flex-end">
        <span v-for="(att, i) in message.attachments" :key="i" class="attachment-chip">
          <Paperclip :size="12" />
          <span>{{ att.filename }}</span>
          <small v-if="att.summary" style="opacity: 0.75">{{ att.summary }}</small>
        </span>
      </div>

      <div v-if="!editing && message.text" class="msg-actions">
        <button type="button" class="action-chip" title="编辑并重发" :disabled="isLoading" @click="beginEdit">
          <Pencil :size="12" /> 编辑重发
        </button>
        <button type="button" class="action-chip" title="复制提问" @click="copyWholeMessage">
          <Copy :size="12" /> 复制
        </button>
      </div>
    </template>

    <!-- ASSISTANT MESSAGE -->
    <template v-else>
      <div class="msg-bot-wrap">
        <div class="bot-avatar">
          <Sparkles :size="16" />
        </div>

        <div class="bot-body">
          <!-- Live Thinking Trace -->
          <div v-if="message.isThinking && !message.text" class="thinking-card">
            <div class="thinking-head">
              <div class="pulse-dots">
                <span /><span /><span />
              </div>
              <span>
                {{
                  message.ragSteps?.length
                    ? message.ragSteps[message.ragSteps.length - 1].label
                    : 'Multi-Agent 正在思考与调度...'
                }}
              </span>
            </div>
            <div v-if="message.ragSteps?.length" class="thinking-steps">
              <div v-for="(step, sIdx) in message.ragSteps" :key="sIdx" class="thinking-step-line">
                <span>{{ step.icon || '▶' }}</span>
                <strong>{{ step.label }}</strong>
                <span v-if="step.detail" class="thinking-step-detail">{{ step.detail }}</span>
              </div>
            </div>
          </div>

          <!-- Sanitized Markdown + KaTeX + Mermaid + Clickable Citations -->
          <div
            v-if="message.text"
            ref="markdownRef"
            class="msg-bot-bubble markdown-body"
            @click="handleContentClick"
            v-html="renderedHtml"
          />

          <!-- HITL Approval Card -->
          <div v-if="message.hitlInterrupt" class="hitl-card">
            <div class="hitl-head">
              <ShieldAlert :size="18" />
              <span>{{ message.hitlInterrupt.title || '需要人工审批确认（LangGraph HITL）' }}</span>
              <span class="hitl-badge">{{ message.hitlInterrupt.action }}</span>
            </div>
            <p class="hitl-summary">{{ message.hitlInterrupt.summary }}</p>
            <div v-if="message.hitlInterrupt.target_url" class="hitl-meta">
              目标链接：<code>{{ message.hitlInterrupt.target_url }}</code>
            </div>
            <div v-if="message.hitlInterrupt.mcp_server" class="hitl-meta">
              MCP 服务：<code>{{ message.hitlInterrupt.mcp_server }}</code>
            </div>
            <div class="hitl-actions">
              <button
                type="button"
                class="btn btn-primary btn-sm"
                :disabled="isLoading || message.hitlResolved"
                @click="emit('hitl-decision', index, true)"
              >
                <Check :size="14" /> 批准并继续执行
              </button>
              <button
                type="button"
                class="btn btn-danger btn-sm"
                :disabled="isLoading || message.hitlResolved"
                @click="emit('hitl-decision', index, false)"
              >
                <Ban :size="14" /> 拒绝并直接回答
              </button>
            </div>
          </div>

          <!-- Action Toolbar -->
          <div v-if="message.text && !message.isThinking" class="msg-actions">
            <button type="button" class="action-chip" @click="copyWholeMessage">
              <Check v-if="copied" :size="13" style="color: var(--success)" />
              <Copy v-else :size="13" />
              <span>{{ copied ? '已复制' : '复制' }}</span>
            </button>

            <button
              v-if="isLastBot"
              type="button"
              class="action-chip"
              :disabled="isLoading"
              @click="emit('regenerate')"
            >
              <RefreshCw :size="13" />
              <span>重新生成</span>
            </button>

            <button
              v-if="citationCount > 0"
              type="button"
              class="action-chip"
              @click="emit('open-citation', index, null)"
            >
              <BookOpen :size="13" />
              <span>查看来源 ({{ citationCount }})</span>
            </button>

            <template v-if="message.ragTrace?.telemetry?.request_id">
              <button
                type="button"
                :class="['action-chip', { 'active-up': message.userRating === 1 }]"
                title="回答有帮助"
                @click="emit('feedback', index, 1)"
              >
                <ThumbsUp :size="13" />
              </button>
              <button
                type="button"
                :class="['action-chip', { 'active-down': message.userRating === -1 }]"
                title="回答待改进（沉淀 Bad-Case）"
                @click="emit('feedback', index, -1)"
              >
                <ThumbsDown :size="13" />
              </button>
            </template>
          </div>

          <!-- Telemetry Waterfall & Self-RAG Badges -->
          <div v-if="message.ragTrace?.telemetry || message.ragTrace?.verification" class="meta-pills-row">
            <div
              v-if="message.ragTrace?.telemetry"
              :class="['telemetry-strip', { 'cache-hit': message.ragTrace.telemetry.cache_hit }]"
            >
              <div class="telemetry-strip-head">
                <Zap v-if="message.ragTrace.telemetry.cache_hit" :size="14" />
                <Gauge v-else :size="14" />
                <template v-if="message.ragTrace.telemetry.cache_hit">
                  <span>
                    Redis 语义缓存命中（{{
                      message.ragTrace.telemetry.cache_match_type === 'exact'
                        ? 'L1 精确'
                        : `L2 相似度 ${message.ragTrace.telemetry.cache_similarity}`
                    }}）· {{ formatLatency(message.ragTrace.telemetry.total_latency_ms) }} · 0 Tokens
                  </span>
                </template>
                <template v-else>
                  <span>
                    总耗时 {{ formatLatency(message.ragTrace.telemetry.total_latency_ms) }}
                    <template v-if="message.ragTrace.telemetry.ttft_ms">
                      · TTFT {{ formatLatency(message.ragTrace.telemetry.ttft_ms) }}
                    </template>
                    · {{ message.ragTrace.telemetry.total_tokens || 0 }} tokens (¥{{
                      Number(message.ragTrace.telemetry.estimated_cost_cny || 0).toFixed(5)
                    }}) · KB: {{ message.ragTrace.telemetry.kb_id || 'default' }}
                  </span>
                </template>
              </div>
              <div v-if="waterfallSegments.length" class="waterfall-bars">
                <div
                  v-for="seg in waterfallSegments"
                  :key="seg.key"
                  :class="['waterfall-seg', `wf-${seg.key}`]"
                  :style="{ width: `${seg.pct}%` }"
                  :title="`${seg.label}: ${seg.ms} ms`"
                >
                  <span>{{ seg.label }} {{ seg.ms }}ms</span>
                </div>
              </div>
            </div>

            <div
              v-if="message.ragTrace?.deep_research"
              class="deep-research-strip"
            >
              <GitBranch :size="14" />
              <span>
                并行 Deep Research · {{ message.ragTrace.parallel_task_count || 0 }} 路子任务 ·
                {{ message.ragTrace.research_rounds || 1 }} 轮反思 · 本地知识库
                {{ message.ragTrace.kb_sources_count || 0 }} 条 + 公网
                {{ message.ragTrace.web_sources_count || 0 }} 条
              </span>
            </div>

            <div
              v-if="message.ragTrace?.verification"
              :class="['verification-strip', message.ragTrace.verification.supported ? 'ok' : 'warn']"
            >
              <CheckCircle2 v-if="message.ragTrace.verification.supported" :size="14" />
              <AlertTriangle v-else :size="14" />
              <span>
                Self-RAG 核验{{ message.ragTrace.verification.supported ? '通过' : '提示' }} · 忠实度
                {{ Math.round((message.ragTrace.verification.groundedness_score || 0) * 100) }}% · 有效引用
                {{ message.ragTrace.verification.citation_count || 0 }}/{{
                  message.ragTrace.verification.total_sources || 0
                }}
              </span>
              <span v-if="message.ragTrace.verification.verdict" style="font-weight: 400; opacity: 0.9">
                {{ message.ragTrace.verification.verdict }}
              </span>
            </div>
          </div>

          <!-- Collapsible Tool Steps & Full Technical Trace -->
          <div v-if="!message.isThinking && (message.ragSteps?.length || message.ragTrace)" class="trace-details-group">
            <details v-if="message.ragSteps?.length" class="trace-details">
              <summary>执行轨迹（{{ message.ragSteps.length }} 步）</summary>
              <div class="trace-details-body">
                <div v-for="(step, sIdx) in message.ragSteps" :key="sIdx" class="thinking-step-line">
                  <span>{{ step.icon || '▶' }}</span>
                  <strong>{{ step.label }}</strong>
                  <span v-if="step.detail" class="thinking-step-detail">{{ step.detail }}</span>
                </div>
              </div>
            </details>

            <details v-if="message.ragTrace" class="trace-details">
              <summary>检索与多智能体诊断详情</summary>
              <div class="trace-details-body">
                <div v-if="message.ragTrace.route">
                  Multi-Agent 路由：<strong>{{ message.ragTrace.route }}</strong>
                  <span v-if="message.ragTrace.route_reason">（{{ message.ragTrace.route_reason }}）</span>
                </div>
                <div v-if="message.ragTrace.mcp_used">
                  MCP 2.4 调用：<code>{{ message.ragTrace.mcp_server }}.{{ message.ragTrace.mcp_tool }}</code>
                  <span v-if="message.ragTrace.mcp_latency_ms">（{{ message.ragTrace.mcp_latency_ms }} ms）</span>
                </div>
                <div v-if="message.ragTrace.hitl_triggered">
                  HITL 审批：{{ message.ragTrace.hitl_approved ? '已批准执行' : '已拒绝外部调用' }}
                </div>
                <div v-if="message.ragTrace.retrieval_mode">
                  检索模式：{{ message.ragTrace.retrieval_mode }}
                  <span v-if="message.ragTrace.native_bm25">（Milvus 2.5 原生中文 BM25）</span>
                  <span v-if="message.ragTrace.retrieval_latency_ms">
                    · {{ message.ragTrace.retrieval_latency_ms }} ms
                  </span>
                </div>
                <div v-if="message.ragTrace.rerank_provider">
                  精排引擎：{{ message.ragTrace.rerank_provider }}
                  <span v-if="message.ragTrace.rerank_model">（{{ message.ragTrace.rerank_model }}）</span>
                  <span v-if="message.ragTrace.rerank_latency_ms">
                    · {{ message.ragTrace.rerank_latency_ms }} ms
                  </span>
                </div>
                <div v-if="message.ragTrace.auto_merge_applied">
                  Auto-merging 合并替换：{{ message.ragTrace.auto_merge_replaced_chunks || 0 }} 个子块（{{
                    message.ragTrace.auto_merge_steps || 0
                  }}
                  轮）
                </div>
                <div v-if="message.ragTrace.grade_score">
                  相关性评分：{{ message.ragTrace.grade_score }}
                  <span v-if="message.ragTrace.rewrite_strategy"> · 查询重写：{{ message.ragTrace.rewrite_strategy }}</span>
                </div>
                <div v-if="message.ragTrace.web_search_query">联网搜索：{{ message.ragTrace.web_search_query }}</div>
                <div v-if="message.ragTrace.news_query">新闻主题：{{ message.ragTrace.news_query }}</div>
                <div v-if="message.ragTrace.webpage_url">读取网页：{{ message.ragTrace.webpage_url }}</div>
                <div v-if="message.ragTrace.research_plan?.length" style="margin-top: 4px">
                  <strong>并行子任务规划（LangGraph Send）：</strong>
                  <ul style="margin: 4px 0 0 18px">
                    <li v-for="(task, tIdx) in message.ragTrace.research_plan" :key="tIdx">
                      <code>[{{ task.task_id }} · {{ task.source === 'web' ? 'MCP公网' : '本地KB' }} · R{{ task.round || 1 }}]</code>
                      {{ task.query }}
                    </li>
                  </ul>
                </div>
                <div v-if="message.ragTrace.reflection_notes?.length" style="margin-top: 4px">
                  <strong>证据反思循环（Reflection）：</strong>
                  <ul style="margin: 4px 0 0 18px">
                    <li v-for="(note, nIdx) in message.ragTrace.reflection_notes" :key="nIdx">{{ note }}</li>
                  </ul>
                </div>
              </div>
            </details>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>
