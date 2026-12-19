import { ref } from 'vue';

export interface ConfirmOptions {
  title: string;
  message: string;
  confirmText?: string;
  cancelText?: string;
  danger?: boolean;
}

const visible = ref(false);
const options = ref<ConfirmOptions>({
  title: '确认操作',
  message: '',
  confirmText: '确认',
  cancelText: '取消',
  danger: false,
});

let resolver: ((accepted: boolean) => void) | null = null;

export function useConfirm() {
  const ask = (opts: ConfirmOptions): Promise<boolean> => {
    options.value = {
      confirmText: '确认',
      cancelText: '取消',
      danger: false,
      ...opts,
    };
    visible.value = true;
    return new Promise<boolean>((resolve) => {
      resolver = resolve;
    });
  };

  const decide = (accepted: boolean) => {
    visible.value = false;
    if (resolver) {
      resolver(accepted);
      resolver = null;
    }
  };

  return { visible, options, ask, decide };
}
