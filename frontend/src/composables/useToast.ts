import { ref } from 'vue';

export type ToastType = 'success' | 'error' | 'warning' | 'info';

export interface ToastItem {
  id: number;
  message: string;
  type: ToastType;
}

const toasts = ref<ToastItem[]>([]);
let seed = 1;

export function useToast() {
  const push = (message: string, type: ToastType = 'info', durationMs = 3400) => {
    const id = seed++;
    toasts.value.push({ id, message, type });
    if (durationMs > 0) {
      window.setTimeout(() => remove(id), durationMs);
    }
  };

  const remove = (id: number) => {
    toasts.value = toasts.value.filter((t) => t.id !== id);
  };

  return {
    toasts,
    remove,
    success: (msg: string, ms?: number) => push(msg, 'success', ms),
    error: (msg: string, ms?: number) => push(msg, 'error', ms ?? 4600),
    warning: (msg: string, ms?: number) => push(msg, 'warning', ms),
    info: (msg: string, ms?: number) => push(msg, 'info', ms),
  };
}
