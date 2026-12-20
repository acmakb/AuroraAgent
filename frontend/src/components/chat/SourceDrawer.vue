<script setup lang="ts">
import { nextTick, watch } from 'vue';
import { BookOpen, ExternalLink, Layers, X } from 'lucide-vue-next';
import { formatCitationType, isSafeHttpUrl } from '../../utils/format';
import type { CitationSource, RetrievedChunk } from '../../types/api';

const props = defineProps<{
  open: boolean;
  citations: CitationSource[];
  retrievedChunks?: RetrievedChunk[] | null;
  highlightedId: number | null;
}>();

const emit = defineEmits<{
  close: [];
}>();

function resolveFullText(cite: CitationSource): string {
  if (cite.chunk_id && Array.isArray(props.retrievedChunks)) {
    const matched = props.retrievedChunks.find((c) => c.chunk_id && c.chunk_id === cite.chunk_id);
    if (matched?.text) return matched.text;
  }
  return cite.excerpt || '';
}

watch(
  () => [props.open, props.highlightedId] as const,
  async ([isOpen, id]) => {
    if (isOpen && id != null) {
      await nextTick();
      const el = document.getElementById(`drawer-cite-${id}`);
      el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }
);
</script>

<template>
  <aside v-if="open" class="source-drawer">
    <div class="drawer-header">
      <h3>
        <BookOpen :size="16" style="color: var(--accent)" />
        <span>原文溯源与证据 ({{ citations.length }})</span>
      </h3>
      <button type="button" class="icon-btn" title="关闭来源面板" @click="emit('close')">
        <X :size="16" />
      </button>
    </div>

    <div class="drawer-body">
      <div
        v-if="citations.length === 0"
        style="text-align: center; padding: 36px 16px; color: var(--text-muted); font-size: 0.85rem"
      >
        当前消息暂无可展示的参考来源
      </div>

      <article
        v-for="cite in citations"
        :id="`drawer-cite-${cite.id}`"
        :key="cite.id"
        :class="['source-card', { highlighted: highlightedId === cite.id }]"
      >
        <div class="source-card-head">
          <span class="source-idx">[{{ cite.id }}]</span>
          <span class="source-type-pill">{{ formatCitationType(cite.source_type) }}</span>
          <span v-if="cite.page_number !== null && cite.page_number !== undefined" class="badge">
            第 {{ Number(cite.page_number) + 1 }} 页
          </span>
          <span v-if="cite.rerank_score !== null && cite.rerank_score !== undefined" class="badge success">
            Rerank {{ Number(cite.rerank_score).toFixed(3) }}
          </span>
          <span v-if="cite.merged_from_children" class="badge">
            <Layers :size="11" /> Auto-merged 父块
          </span>
        </div>

        <div class="source-title">
          <a
            v-if="isSafeHttpUrl(cite.url)"
            :href="cite.url"
            target="_blank"
            rel="noopener noreferrer nofollow"
            style="display: inline-flex; align-items: center; gap: 5px; color: var(--accent); text-decoration: none"
          >
            <span>{{ cite.title || cite.url }}</span>
            <ExternalLink :size="13" />
          </a>
          <span v-else>{{ cite.title || cite.filename || '未命名来源' }}</span>
        </div>

        <div v-if="cite.context_prefix" class="source-prefix">
          {{ cite.context_prefix }}
        </div>

        <div v-if="resolveFullText(cite)" class="source-text">
          {{ resolveFullText(cite) }}
        </div>
      </article>
    </div>
  </aside>
</template>
