/// <reference lib="webworker" />
/**
 * Koharu surgery (speed): the Koharu ORT worker. Both Koharu models (layout and LaMa) live here, in
 * one onnxruntime instance and one WebGPU device as before, so the offscreen document's main thread
 * keeps typesetting and preparing tiles while sessions are created and models run.
 */
import { setAssetBase } from './koharuOrtCore';
import { OrtHost, type HostRequest } from './koharuOrtHost';

declare const self: DedicatedWorkerGlobalScope;

/** Formats console arguments the way the offscreen console would show them. */
function formatArgs(args: unknown[]): string {
  return args.map((arg) => {
    if (typeof arg === 'string') return arg;
    if (arg instanceof Error) return `${arg.name}: ${arg.message}`;
    try {
      return typeof arg === 'object' ? JSON.stringify(arg).slice(0, 2000) : String(arg);
    } catch {
      return String(arg);
    }
  }).join(' ');
}

// The worker's log lines (and onnxruntime's) go to the offscreen document's console.
for (const level of ['log', 'info', 'warn', 'error'] as const) {
  console[level] = (...args: unknown[]) => self.postMessage({ type: 'log', level, text: formatArgs(args) });
}

setAssetBase(`${self.location.origin}/`);

const host = new OrtHost((path, state) => self.postMessage({ type: 'state', path, state }));

self.onmessage = (event: MessageEvent<HostRequest>) => {
  const { id } = event.data;
  void host.handle(event.data, () => self.postMessage({ type: 'progress', id })).then(({ reply, transfer }) => {
    self.postMessage({ type: 'reply', ...reply }, transfer);
  });
};

self.postMessage({ type: 'ready' });
