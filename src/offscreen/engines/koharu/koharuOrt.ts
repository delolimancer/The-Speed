/**
 * The bundled Koharu models, as the offscreen document's main thread sees them.
 *
 * Koharu surgery (speed): onnxruntime runs in the Koharu ORT worker (koharuOrt.worker.ts). Session
 * creation (2-4 s per model) and model runs used to hold this thread, so LaMa, the layout model and
 * the typesetting of a page took turns on it; now the page is laid out while the worker erases text.
 * `KoharuModel` keeps the interface the engines used, sends each request to the worker and mirrors
 * the state the worker reports. The GPU handling itself (WebGPU, falling back to WASM, idle release)
 * is unchanged and lives in koharuOrtCore.ts.
 *
 * When the worker cannot start, the same code runs on this thread as before. A worker that stops
 * answering is restarted. Once both models have been released for being idle, the worker is
 * stopped, which also gives back onnxruntime's WebAssembly memory.
 */
import type { HostOp, HostReply, HostRequest, ModelState, TensorData } from './koharuOrtHost';
import type { OrtHost } from './koharuOrtHost';
import type { LamaTileJob } from './lamaTiles';

export type KoharuProvider = 'webgpu' | 'wasm';

/** A tensor for a Koharu model run: plain data, since the runtime lives in the worker. */
export class KoharuTensor {
  readonly type: string;
  readonly data: TensorData['data'];
  readonly dims: readonly number[];

  constructor(type: string, data: TensorData['data'], dims: readonly number[]) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }

  /** Nothing to free: the data is an ordinary typed array. */
  dispose(): void {}
}

/**
 * Longest the worker may go without answering a request (or, for the LaMa tiles of a page, without
 * finishing a tile) before it is treated as stuck and restarted. Its own bounds are lower (session
 * creation 60 s on WebGPU and 120 s on WASM, a run 30 s), so this only fires when the worker thread
 * itself is blocked.
 */
const WORKER_REPLY_TIMEOUT_MS = 300_000;

interface Pending {
  request: HostRequest;
  resolve: (reply: HostReply) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

let worker: Worker | null = null;
/** The current worker has started (it posts 'ready' once its module loaded). */
let workerStarted = false;
/** The worker could not start: requests are served on this thread. */
let workerUnavailable = false;
let localHost: Promise<OrtHost> | null = null;
let nextId = 1;
let deviceLost = false;
const pending = new Map<number, Pending>();
const proxies = new Map<string, KoharuModel>();

function startWorker(): Worker | null {
  if (workerUnavailable) return null;
  if (worker) return worker;
  try {
    worker = new Worker(new URL('./koharuOrt.worker.ts', import.meta.url), { type: 'module', name: 'koharu-ort' });
  } catch (error) {
    useMainThread(`it could not be created (${String(error).slice(0, 160)})`);
    return null;
  }
  workerStarted = false;
  const current = worker;
  current.onmessage = (event: MessageEvent) => onWorkerMessage(current, event.data);
  current.onerror = (event: ErrorEvent) => {
    event.preventDefault();
    if (current !== worker) return;
    if (!workerStarted) useMainThread(`it did not start (${event.message || 'module failed to load'})`);
    else console.warn('[Koharu] ORT worker error:', event.message);
  };
  return current;
}

/** Serves every request on this thread from now on, including the ones the worker never answered. */
function useMainThread(reason: string): void {
  console.warn(`[Koharu] ORT worker unavailable: ${reason}; running the Koharu models on the main thread.`);
  workerUnavailable = true;
  worker?.terminate();
  worker = null;
  const waiting = [...pending.values()];
  pending.clear();
  for (const entry of waiting) {
    clearTimeout(entry.timer);
    sendLocal(entry.request).then(entry.resolve, entry.reject);
  }
}

function onWorkerMessage(source: Worker, message: any): void {
  if (source !== worker || !message) return;
  if (message.type === 'ready') {
    workerStarted = true;
  } else if (message.type === 'log') {
    const level = message.level as 'log' | 'info' | 'warn' | 'error';
    (console[level] ?? console.log)(message.text);
  } else if (message.type === 'progress') {
    const entry = pending.get(message.id);
    if (entry) {
      clearTimeout(entry.timer);
      entry.timer = setTimeout(() => onStuck(message.id), WORKER_REPLY_TIMEOUT_MS);
    }
  } else if (message.type === 'state') {
    proxies.get(message.path)?.applyState(message.state);
    stopWorkerIfUnused();
  } else if (message.type === 'reply') {
    workerStarted = true;
    const entry = pending.get(message.id);
    if (!entry) return;
    pending.delete(message.id);
    clearTimeout(entry.timer);
    settle(message as HostReply, entry.resolve, entry.reject);
  }
}

function settle(reply: HostReply, resolve: (reply: HostReply) => void, reject: (error: Error) => void): void {
  proxies.get(reply.path)?.applyState(reply.state);
  if (reply.error !== undefined) reject(new Error(reply.error));
  else resolve(reply);
}

/** A request the worker never answered: restart it, and keep that model off WebGPU (as for a hung run). */
function onStuck(id: number): void {
  const entry = pending.get(id);
  if (!entry || !worker) return;
  console.warn(`[Koharu] ORT worker gave no answer to ${entry.request.tag} ${entry.request.op} within ${WORKER_REPLY_TIMEOUT_MS / 1000} s; restarting it.`);
  worker.terminate();
  worker = null;
  const failed = [...pending.values()];
  pending.clear();
  for (const proxy of proxies.values()) proxy.applyState({ ...proxy.state, loadedProvider: null, holdsBytes: false, outputNames: [] });
  const stuck = proxies.get(entry.request.path);
  if (stuck && entry.request.requested !== 'wasm') stuck.applyState({ ...stuck.state, gpuDisabled: true });
  for (const other of failed) {
    clearTimeout(other.timer);
    other.reject(new Error('the Koharu ORT worker stopped answering and was restarted'));
  }
}

/** Stops the worker once nothing is loaded and nothing is asked: frees onnxruntime's memory. */
function stopWorkerIfUnused(): void {
  if (!worker || pending.size > 0) return;
  for (const proxy of proxies.values()) {
    if (proxy.state.loadedProvider || proxy.state.holdsBytes) return;
  }
  console.log('[Koharu] Models released; ORT worker stopped.');
  worker.terminate();
  worker = null;
}

function localHostInstance(): Promise<OrtHost> {
  localHost ??= (async () => {
    const [{ setAssetBase }, { OrtHost: Host }] = await Promise.all([import('./koharuOrtCore'), import('./koharuOrtHost')]);
    setAssetBase(chrome.runtime.getURL('/'));
    return new Host((path, state) => proxies.get(path)?.applyState(state));
  })();
  return localHost;
}

async function sendLocal(request: HostRequest): Promise<HostReply> {
  const host = await localHostInstance();
  const { reply } = await host.handle(request);
  return new Promise<HostReply>((resolve, reject) => settle(reply, resolve, reject));
}

function send(model: KoharuModel, op: HostOp, extra: Partial<HostRequest> = {}): Promise<HostReply> {
  const request: HostRequest = {
    id: nextId++, op, path: model.path, tag: model.tag,
    gpuDisabled: model.state.gpuDisabled, gpuDeviceLost: deviceLost, ...extra,
  };
  const target = startWorker();
  if (!target) return sendLocal(request);
  return new Promise<HostReply>((resolve, reject) => {
    const timer = setTimeout(() => onStuck(request.id), WORKER_REPLY_TIMEOUT_MS);
    pending.set(request.id, { request, resolve, reject, timer });
    // Inputs are copied, not transferred: a request may have to be served again on this thread.
    target.postMessage(request);
  });
}

/**
 * One bundled model (its sessions live in the Koharu ORT worker).
 */
export class KoharuModel {
  readonly path: string;
  readonly tag: string;
  state: ModelState = { loadedProvider: null, gpuDisabled: false, gpuDeviceLost: false, outputNames: [], holdsBytes: false };

  constructor(path: string, tag: string) {
    this.path = path;
    this.tag = tag;
    proxies.set(path, this);
  }

  /** Records the state the worker reported. */
  applyState(state: ModelState): void {
    this.state = state;
    if (state.gpuDeviceLost) deviceLost = true;
  }

  /** Provider the next run would use for this request. */
  effectiveProvider(requested: KoharuProvider): KoharuProvider {
    return requested === 'webgpu' && !this.state.gpuDisabled && !deviceLost ? 'webgpu' : 'wasm';
  }

  /** Provider of the session loaded most recently, or null before the first load. */
  get loadedProvider(): KoharuProvider | null {
    return this.state.loadedProvider;
  }

  get outputNames(): string[] {
    return this.state.outputNames;
  }

  /** Reads the model file into memory ahead of the first session, without creating it. */
  prefetch(): void {
    if (this.state.loadedProvider || this.state.holdsBytes) return;
    void send(this, 'prefetch').catch(() => undefined);
  }

  /** Loads the session the next run would use. */
  async ensure(requested: KoharuProvider): Promise<void> {
    await send(this, 'ensure', { requested });
  }

  /**
   * Runs the model. A WebGPU run that fails is repeated on WASM (in the worker, as before).
   *
   * @returns The outputs (plain tensors) and the provider that produced them.
   */
  async run(feeds: Record<string, KoharuTensor>, requested: KoharuProvider): Promise<{ out: Record<string, KoharuTensor>; provider: KoharuProvider }> {
    const plain: Record<string, TensorData> = {};
    for (const [name, tensor] of Object.entries(feeds)) plain[name] = { type: tensor.type, data: tensor.data, dims: [...tensor.dims] };
    const reply = await send(this, 'run', { requested, feeds: plain });
    const out: Record<string, KoharuTensor> = {};
    for (const [name, tensor] of Object.entries(reply.result?.out ?? {})) out[name] = new KoharuTensor(tensor.type, tensor.data, tensor.dims);
    return { out, provider: reply.result?.provider ?? this.effectiveProvider(requested) };
  }

  /**
   * Inpaints every LaMa tile of a page in the worker (lamaTiles.ts), in order.
   *
   * @returns The page with the tiles written back (the same array when served on this thread).
   */
  async runLamaTiles(job: LamaTileJob, requested: KoharuProvider, alt?: KoharuModel | null): Promise<{ rgba: Uint8ClampedArray; modelMs: number; providers: string[]; altTiles: number; stats: string[] }> {
    const reply = await send(this, 'lamaTiles', {
      requested, lama: job,
      alt: alt ? { path: alt.path, tag: alt.tag, gpuDisabled: alt.state.gpuDisabled } : undefined,
    });
    const done = reply.result?.lama;
    if (!done) throw new Error(`${this.tag} the worker returned no inpainted page`);
    return done;
  }

  async release(): Promise<void> {
    if (!worker && !localHost) {
      this.applyState({ ...this.state, loadedProvider: null, holdsBytes: false, outputNames: [] });
      return;
    }
    await send(this, 'release');
    stopWorkerIfUnused();
  }
}

let webgpuAdapter: Promise<boolean> | null = null;

/** Whether this document can get a WebGPU adapter (probed once). */
function webgpuAdapterAvailable(): Promise<boolean> {
  if (!webgpuAdapter) {
    webgpuAdapter = (async () => {
      try {
        return Boolean(await (navigator as any).gpu?.requestAdapter());
      } catch {
        return false;
      }
    })();
  }
  return webgpuAdapter;
}

/**
 * Provider for a Koharu model: WebGPU whenever the document has an adapter, unless the user turned
 * WebGPU off globally or for this stage. Lat' own `webgpuSupported` flag is not consulted: it
 * stays null until the popup has run its probe, which would pin first runs to WASM.
 */
export async function requestedKoharuProvider(stage: 'bubble' | 'inpaint' | 'ocr'): Promise<KoharuProvider> {
  if (typeof navigator === 'undefined' || !(await webgpuAdapterAvailable())) return 'wasm';
  const state = await new Promise<any>((resolve) => {
    try {
      chrome.runtime.sendMessage({ type: 'GET_POPUP_STATE' }, (response) => resolve(response || {}));
    } catch {
      resolve({});
    }
  });
  const enabled = state.webgpuMaster !== false && state.webgpuOverrides?.[stage] !== false;
  return enabled ? 'webgpu' : 'wasm';
}
