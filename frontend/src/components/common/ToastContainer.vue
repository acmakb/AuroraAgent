<script setup lang="ts">
import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from 'lucide-vue-next';
import { useToast } from '../../composables/useToast';

const { toasts, remove } = useToast();
</script>

<template>
  <div class="toast-stack" aria-live="polite">
    <div v-for="item in toasts" :key="item.id" :class="['toast-item', item.type]">
      <CheckCircle2 v-if="item.type === 'success'" :size="17" style="color: var(--success); flex-shrink: 0" />
      <AlertCircle v-else-if="item.type === 'error'" :size="17" style="color: var(--danger); flex-shrink: 0" />
      <AlertTriangle v-else-if="item.type === 'warning'" :size="17" style="color: var(--warning); flex-shrink: 0" />
      <Info v-else :size="17" style="color: var(--accent); flex-shrink: 0" />
      <span style="flex: 1">{{ item.message }}</span>
      <button type="button" class="icon-btn" style="width: 24px; height: 24px" @click="remove(item.id)">
        <X :size="14" />
      </button>
    </div>
  </div>
</template>
