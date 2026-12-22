/**
 * Native variant (speed): opens the connection to the translation service while the page is still being read, so the
 * translation request does not wait for DNS, TCP and TLS (0.2 to 0.6 s on a cold connection).
 *
 * The request carries nothing: no key, no text, no cookies.
 */
import type { PopupState } from '../../../shared/types';
import { deeplApiRoot } from './DeepLEngine';

/** Chrome keeps an idle connection for minutes; a page now and then is enough to keep one open. */
const KEEP_MS = 45_000;
const opened = new Map<string, number>();

function originOf(state: PopupState | undefined): string | null {
  const id = state?.activeEngineId;
  if (!id || id === 'gg-translate' || id === 'google-translate') return 'https://translate.googleapis.com';
  const custom = state?.customApis?.find((api) => api.id === id) as { provider?: string; apiKey?: string } | undefined;
  if (custom?.provider?.toLowerCase() === 'deepl' && custom.apiKey) return deeplApiRoot(custom.apiKey);
  return null;
}

let sentWaiters: (() => void)[] = [];

/** Called by the network engines right after their request has been handed to the browser. */
export function translationRequestSent(): void {
  const waiting = sentWaiters;
  sentWaiters = [];
  for (const resolve of waiting) resolve();
}

/** Resolves when the next translation request has left, so CPU work can wait for it instead of holding it back. */
export function nextTranslationRequest(): Promise<void> {
  return new Promise((resolve) => sentWaiters.push(resolve));
}

/** Fire and forget: failures only mean the translation request opens the connection itself. */
export function preconnectTranslation(state: PopupState | undefined): void {
  const origin = originOf(state);
  if (!origin) return;
  const now = performance.now();
  if (now - (opened.get(origin) ?? -Infinity) < KEEP_MS) return;
  opened.set(origin, now);
  void fetch(`${origin}/`, { method: 'HEAD', mode: 'no-cors', credentials: 'omit', cache: 'no-store' }).catch(() => {});
}
