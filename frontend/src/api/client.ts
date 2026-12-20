let onUnauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(fn: () => void): void {
  onUnauthorizedHandler = fn;
}

export function getStoredToken(): string {
  return typeof window !== 'undefined' ? window.localStorage.getItem('accessToken') || '' : '';
}

export function setStoredToken(token: string): void {
  if (typeof window === 'undefined') return;
  if (token) {
    window.localStorage.setItem('accessToken', token);
  } else {
    window.localStorage.removeItem('accessToken');
  }
}

export async function authFetch(url: string, options: RequestInit = {}): Promise<Response> {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  let response: Response;
  try {
    response = await fetch(url, { ...options, headers });
  } catch (error) {
    if (error instanceof TypeError) {
      throw new Error('无法连接到后端服务，请确认后端正在运行');
    }
    throw error;
  }

  if (response.status === 401) {
    onUnauthorizedHandler?.();
    throw new Error('登录已过期，请重新登录');
  }
  return response;
}

export async function parseJsonOrThrow<T>(response: Response, fallbackMsg: string): Promise<T> {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error((data as { detail?: string }).detail || fallbackMsg || `HTTP ${response.status}`);
  }
  return data as T;
}
