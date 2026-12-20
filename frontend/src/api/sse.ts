import type { HitlInterruptPayload, RagStep, RagTrace } from '../types/api';

export interface SseEventHandlers {
  onContent: (chunk: string) => void;
  onTrace: (trace: RagTrace) => void;
  onStep: (step: RagStep) => void;
  onHitlInterrupt: (payload: HitlInterruptPayload) => void;
  onError: (message: string) => void;
}

export async function consumeSseStream(response: Response, handlers: SseEventHandlers): Promise<void> {
  const reader = response.body?.getReader();
  if (!reader) return;

  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const eventStr = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 2);
      if (!eventStr.startsWith('data: ')) continue;

      const payload = eventStr.slice(6);
      if (payload === '[DONE]') continue;

      try {
        const parsed = JSON.parse(payload);
        if (parsed.type === 'content' && typeof parsed.content === 'string') {
          handlers.onContent(parsed.content);
        } else if (parsed.type === 'trace' && parsed.rag_trace) {
          handlers.onTrace(parsed.rag_trace as RagTrace);
        } else if (parsed.type === 'rag_step' && parsed.step) {
          handlers.onStep(parsed.step as RagStep);
        } else if (parsed.type === 'hitl_interrupt') {
          handlers.onHitlInterrupt(
            (parsed.interrupt as HitlInterruptPayload) || {
              action: 'external_tool',
              summary: '需要人工审批确认',
            }
          );
        } else if (parsed.type === 'error') {
          handlers.onError(String(parsed.content || '未知流式错误'));
        }
      } catch (err) {
        console.warn('SSE JSON parse error:', err);
      }
    }
  }
}
