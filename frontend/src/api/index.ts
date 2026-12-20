import { authApi } from './auth';
import { chatApi } from './chat';
import { kbApi } from './kb';
import { metricsApi } from './metrics';

export { authFetch, getStoredToken, parseJsonOrThrow, setStoredToken, setUnauthorizedHandler } from './client';
export { consumeSseStream, type SseEventHandlers } from './sse';
export { authApi } from './auth';
export { chatApi } from './chat';
export { kbApi } from './kb';
export { metricsApi } from './metrics';

export const api = {
  ...authApi,
  ...chatApi,
  ...kbApi,
  ...metricsApi,
};
