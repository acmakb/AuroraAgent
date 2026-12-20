<script setup lang="ts">
import { useConfirm } from '../../composables/useConfirm';

const { visible, options, decide } = useConfirm();
</script>

<template>
  <div v-if="visible" class="modal-backdrop" @click.self="decide(false)">
    <div class="modal-card" role="dialog" aria-modal="true">
      <h3 style="font-size: 1.02rem; font-weight: 700">{{ options.title }}</h3>
      <p style="font-size: 0.88rem; color: var(--text-secondary); line-height: 1.55">{{ options.message }}</p>
      <div class="modal-actions">
        <button type="button" class="btn btn-secondary" @click="decide(false)">
          {{ options.cancelText }}
        </button>
        <button
          type="button"
          :class="['btn', options.danger ? 'btn-danger' : 'btn-primary']"
          @click="decide(true)"
        >
          {{ options.confirmText }}
        </button>
      </div>
    </div>
  </div>
</template>
