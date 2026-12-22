/**
 * ONNX Runtime loader and model wrapper for the bundled Koharu models. Koharu surgery (speed): this
 * runs inside the Koharu ORT worker (koharuOrt.worker.ts), so session creation and runs no longer
 * hold the offscreen document's main thread; the main thread talks to it through `KoharuModel` in
 * koharuOrt.ts. It also runs on the main thread when the worker cannot start.
 *
 * The Koharu models ship inside the extension (`public/koharu/*.onnx`), so there is no download,
 * cache check or registry entry: the model URL is an extension URL and is always present.
 *
 * GPU failures: when the GPU runs out of memory mid-run (Chrome logs
 * `WebGPU device error(3): ID3D12Device::CreateCommittedResource`), onnxruntime's run() can hang
 * forever, which used to stall the whole Lat job. A WebGPU run is therefore abandoned as soon as
 * the device reports an error, or after RUN_TIMEOUT_MS; that run is repeated on WASM and the model
 * stays on WASM for the rest of the document (a session whose run hung cannot be reused).
 *
 * Loading is bounded too: a model fetch or a session creation that never finishes (seen once while
 * testing, on LaMa's WebGPU session) is given up after a timeout. A WebGPU session that times out
 * sends the model to WASM; a fetch or WASM session that times out fails the job with an error
 * instead of leaving it queued forever. WASM sessions live in a separate onnxruntime instance
 * (loadKoharuWasmOrt), so a WebGPU operation given up on cannot block them.
 */

export type KoharuProvider = 'webgpu' | 'wasm';
type StorageBufferCacheMode = 'disabled' | 'lazyRelease' | 'simple' | 'bucket';

/**
 * onnxruntime WebGPU storage-buffer cache. 'lazyRelease' must not be used: it keeps every buffer of
 * a run alive until the run ends, and the layout graph then runs out of memory on its first page.
 */
const STORAGE_BUFFER_CACHE_MODE: StorageBufferCacheMode =
  ((import.meta as any).env?.VITE_KOHARU_CACHE_MODE as StorageBufferCacheMode | undefined) || 'bucket';
/** Longest a single WebGPU run may take before it is treated as hung (first runs compile shaders). */
const RUN_TIMEOUT_MS = 30_000;
/**
 * A model unused this long gives its sessions back (VRAM and RAM for games and other apps). The next
 * page pays the session creation again (about 3 s for the layout, 2.5 s for LaMa).
 */
const IDLE_RELEASE_MS = 300_000;
/** Longest a model fetch from the extension package may take. */
const FETCH_TIMEOUT_MS = 60_000;
/** Longest a WebGPU session creation may take before the model goes to WASM. */
const GPU_SESSION_TIMEOUT_MS = Number((import.meta as any).env?.VITE_KOHARU_GPU_SESSION_TIMEOUT_MS) || 60_000;
/** Longest a WASM session creation may take before the job fails. */
const CPU_SESSION_TIMEOUT_MS = 120_000;
/** onnxruntime log level: errors only (its warnings reach Chrome's extension error page). */
const ORT_LOG_SEVERITY_ERROR = 3;

/** Extension root URL (`chrome-extension://<id>/`); set by the host before anything loads. */
let assetBase = '';

/** Sets the extension root the runtime and model files are fetched from. */
export function setAssetBase(base: string): void {
  assetBase = base.endsWith('/') ? base : `${base}/`;
}

function assetUrl(path: string): string {
  if (!assetBase) throw new Error('[Koharu] ORT asset base is not set.');
  return new URL(path.replace(/^\/+/, ''), assetBase).href;
}

let ortPromise: Promise<any> | null = null;
let ortWasmPromise: Promise<any> | null = null;
/** Set once the separate WASM runtime failed to start; onnxruntime does not retry a failed backend. */
let separateWasmRuntimeFailed = false;
let gpuErrorCount = 0;
let gpuDeviceLost = false;
let watchedDevice: any = null;
const gpuErrorWaiters = new Set<() => void>();

/** Whether this runtime's WebGPU device was lost unexpectedly (WebGPU is then ruled out). */
export function gpuDeviceWasLost(): boolean {
  return gpuDeviceLost;
}

/** Carries a device loss seen by an earlier host (a restarted worker) over to this one. */
export function markGpuDeviceLost(): void {
  gpuDeviceLost = true;
}

function notifyGpuError(): void {
  for (const wake of [...gpuErrorWaiters]) wake();
}

/**
 * Loads the WebGPU build of onnxruntime-web shipped in `public/ort-wasm` (same build the inpaint
 * runtime uses), configured once.
 *
 * @returns The ORT module.
 */
/** The WebGPU runtime module once loaded (to tell which runtime a WASM session lives in). */
let gpuRuntime: any = null;

export function loadKoharuOrt(): Promise<any> {
  if (!ortPromise) {
    ortPromise = (async () => {
      const ortUrl = assetUrl('/ort-wasm/ort.webgpu.mjs');
      const ort = await import(/* @vite-ignore */ ortUrl);
      ort.env.wasm.wasmPaths = assetUrl('/ort-wasm/');
      ort.env.logLevel = 'error';
      gpuRuntime = ort;
      return ort;
    })().catch((error) => {
      ortPromise = null;
      throw error;
    });
  }
  return ortPromise;
}

/**
 * onnxruntime for the WASM sessions: `ort.wasm.mjs`, a second runtime instance with the plain
 * (non-asyncify) WebAssembly build. Nothing else in Lat loads this file, so its module, threads and
 * locks are its own: a WebGPU session creation or run that was given up on, and may still be
 * suspended inside the WebGPU runtime, cannot block it (sharing one runtime deadlocked in testing).
 * The plain build is also faster on the CPU than the asyncify build.
 *
 * Its WebAssembly memory is a new allocation; when the machine is short of memory (seen together with
 * GPU out-of-memory), it cannot start, and the WASM sessions then use the WebGPU runtime's own WASM
 * backend, which already has its memory.
 */
function loadKoharuWasmOrt(): Promise<any> {
  if (!ortWasmPromise) {
    ortWasmPromise = (async () => {
      const ort = await import(/* @vite-ignore */ assetUrl('/ort-wasm/ort.wasm.mjs'));
      ort.env.wasm.wasmPaths = assetUrl('/ort-wasm/');
      ort.env.logLevel = 'error';
      return ort;
    })().catch((error) => {
      ortWasmPromise = null;
      throw error;
    });
  }
  return ortWasmPromise;
}

/** Counts GPU errors and device loss on the device ORT created (once per device). */
async function watchGpuDevice(ort: any): Promise<void> {
  const device = await ort.env.webgpu?.device;
  if (!device || device === watchedDevice || typeof device.addEventListener !== 'function') return;
  watchedDevice = device;
  device.addEventListener('uncapturederror', (event: any) => {
    gpuErrorCount++;
    notifyGpuError();
    console.warn('[Koharu] WebGPU reported an error:', event?.error?.message ?? event);
  });
  device.lost?.then?.((info: any) => {
    if (watchedDevice === device) watchedDevice = null;
    // onnxruntime destroys its device itself once no WebGPU session is left; the next session
    // creates a new one. Only an unexpected loss rules WebGPU out.
    if (info?.reason === 'destroyed') return;
    gpuDeviceLost = true;
    gpuErrorCount++;
    notifyGpuError();
    console.warn('[Koharu] WebGPU device lost:', info?.message ?? info);
  });
}

/** Waits until the GPU work submitted so far has finished and its errors have been dispatched. */
async function settleGpu(ort: any): Promise<void> {
  const device = await ort.env.webgpu?.device;
  try {
    await device?.queue?.onSubmittedWorkDone?.();
  } catch {
    // A lost device rejects; the lost handler records it.
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Fetches a bundled model file from the extension package.
 *
 * @param path - Path under the extension root, e.g. `koharu/lama-manga.onnx`.
 * @returns The model bytes.
 */
/** Rejects with `message` when `promise` has not settled after `ms`. */
function withTimeout<T>(promise: Promise<T>, ms: number, message: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(message)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

/**
 * One operation at a time on the WebGPU runtime. Its asyncify build cannot interleave two
 * suspended calls, and the pipeline used to be the only caller; the warm-up now runs beside it.
 * A run given up on by its timeout releases the lock (the model then moves to WASM).
 */
let gpuQueue: Promise<void> = Promise.resolve();
async function acquireGpu(): Promise<() => void> {
  let release!: () => void;
  const mine = new Promise<void>((resolve) => { release = resolve; });
  const before = gpuQueue;
  gpuQueue = before.then(() => mine);
  await before;
  return release;
}

export async function fetchBundledModel(path: string): Promise<ArrayBuffer> {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), FETCH_TIMEOUT_MS);
  try {
    const response = await fetch(assetUrl(path), { signal: abort.signal });
    if (!response.ok) throw new Error(`[Koharu] Bundled model ${path} is missing (HTTP ${response.status}).`);
    return await response.arrayBuffer();
  } catch (error) {
    if (abort.signal.aborted) throw new Error(`[Koharu] Loading the bundled model ${path} took over ${FETCH_TIMEOUT_MS / 1000} s.`);
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

/** Releases a session that finished creating after its caller gave up on it. */
function releaseLate(creating: Promise<any>): void {
  creating.then((session) => session?.release?.().catch(() => undefined), () => undefined);
}

function disposeOutputs(out: Record<string, any> | null | undefined): void {
  if (!out) return;
  for (const tensor of Object.values(out)) tensor?.dispose?.();
}

/**
 * One bundled model with a WebGPU session and, when needed, a WASM session.
 */
export class OrtModel {
  private model: ArrayBuffer | null = null;
  private fetching: Promise<ArrayBuffer> | null = null;
  private gpu: any = null;
  private cpu: any = null;
  /** The onnxruntime instance `cpu` was created with (its Tensor class is used for the feeds). */
  private cpuOrt: any = null;
  private gpuDisabled = false;
  private loadingGpu: Promise<void> | null = null;
  private loadingCpu: Promise<void> | null = null;
  private activeRuns = 0;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;

  private readonly path: string;
  private readonly tag: string;
  private readonly onReleased: (() => void) | undefined;

  /**
   * @param onReleased - Called after the sessions and bytes were given back (idle timeout or
   *   explicit release), so the host can report it.
   */
  constructor(path: string, tag: string, onReleased?: () => void) {
    this.path = path;
    this.tag = tag;
    this.onReleased = onReleased;
  }

  /** Whether WebGPU was ruled out for this model. */
  get webgpuDisabled(): boolean {
    return this.gpuDisabled;
  }

  /** Whether the model file is held in memory (read ahead or kept for a WASM session). */
  get holdsBytes(): boolean {
    return Boolean(this.model || this.fetching);
  }

  /** Keeps this model on WASM (WebGPU was ruled out for it by an earlier host). */
  keepOnWasm(): void {
    this.gpuDisabled = true;
  }

  /** Provider the next run would use for this request. */
  effectiveProvider(requested: KoharuProvider): KoharuProvider {
    return requested === 'webgpu' && !this.gpuDisabled && !gpuDeviceLost ? 'webgpu' : 'wasm';
  }

  /** Provider of the session loaded most recently, or null before the first load. */
  get loadedProvider(): KoharuProvider | null {
    if (this.gpu && !this.gpuDisabled) return 'webgpu';
    return this.cpu ? 'wasm' : null;
  }

  get outputNames(): string[] {
    return (this.gpu ?? this.cpu)?.outputNames ?? [];
  }

  private async bytes(): Promise<ArrayBuffer> {
    if (this.model) return this.model;
    if (!this.fetching) {
      const fetching = fetchBundledModel(this.path);
      this.fetching = fetching;
      try {
        const model = await fetching;
        // A release while fetching drops the bytes; only the current fetch keeps them.
        if (this.fetching === fetching) this.model = model;
        return model;
      } finally {
        if (this.fetching === fetching) this.fetching = null;
      }
    }
    return this.fetching;
  }

  /**
   * Reads the model file into memory ahead of the first session, without creating it
   * (Koharu surgery, speed: the read overlaps the other model's session creation).
   */
  prefetch(): void {
    if (this.gpu || this.cpu || this.model || this.fetching) return;
    this.touch(); // bytes no session ever uses are dropped after the idle timeout too
    void this.bytes().catch(() => undefined);
  }

  private async ensureGpu(): Promise<void> {
    if (this.gpu || this.gpuDisabled) return;
    if (!this.loadingGpu) {
      this.loadingGpu = (async () => {
        const ort = await loadKoharuOrt();
        const bytes = await this.bytes();
        const unlock = await acquireGpu();
        const t = performance.now();
        try {
          const creating = ort.InferenceSession.create(bytes, {
            executionProviders: [{ name: 'webgpu', storageBufferCacheMode: STORAGE_BUFFER_CACHE_MODE }],
            logSeverityLevel: ORT_LOG_SEVERITY_ERROR,
          });
          try {
            this.gpu = await withTimeout(creating, GPU_SESSION_TIMEOUT_MS, `WebGPU session creation took over ${GPU_SESSION_TIMEOUT_MS / 1000} s`);
          } catch (error) {
            releaseLate(creating);
            throw error;
          }
          await watchGpuDevice(ort);
          console.log(`${this.tag} Session ready on webgpu (buffer cache ${STORAGE_BUFFER_CACHE_MODE}) in ${(performance.now() - t).toFixed(0)} ms.`);
        } catch (error) {
          console.warn(`${this.tag} WebGPU session failed; using WASM:`, error);
          this.gpuDisabled = true;
        } finally {
          unlock();
        }
      })().finally(() => {
        this.loadingGpu = null;
      });
    }
    await this.loadingGpu;
  }

  private async ensureCpu(): Promise<void> {
    if (this.cpu) return;
    if (!this.loadingCpu) {
      this.loadingCpu = (async () => {
        if (!separateWasmRuntimeFailed) {
          try {
            await this.createCpuSession(await loadKoharuWasmOrt(), 'wasm');
            return;
          } catch (error) {
            separateWasmRuntimeFailed = true;
            console.warn(`${this.tag} The separate WASM runtime could not start (${String(error).slice(0, 160)}); using the WebGPU runtime's WASM backend.`);
          }
        }
        const ort = await loadKoharuOrt();
        const unlock = await acquireGpu();
        try {
          await this.createCpuSession(ort, 'wasm, shared runtime');
        } finally {
          unlock();
        }
      })().finally(() => {
        this.loadingCpu = null;
      });
    }
    await this.loadingCpu;
  }

  private async createCpuSession(ort: any, label: string): Promise<void> {
    const t = performance.now();
    const creating = ort.InferenceSession.create(await this.bytes(), {
      executionProviders: ['wasm'],
      logSeverityLevel: ORT_LOG_SEVERITY_ERROR,
    });
    try {
      this.cpu = await withTimeout(creating, CPU_SESSION_TIMEOUT_MS, `${this.tag} WASM session creation took over ${CPU_SESSION_TIMEOUT_MS / 1000} s.`);
    } catch (error) {
      releaseLate(creating);
      throw error;
    }
    this.cpuOrt = ort;
    console.log(`${this.tag} Session ready on ${label} in ${(performance.now() - t).toFixed(0)} ms.`);
  }

  private touch(): void {
    clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => void this.releaseIfIdle(), IDLE_RELEASE_MS);
  }

  private async releaseIfIdle(): Promise<void> {
    if (this.activeRuns > 0 || this.loadingGpu || this.loadingCpu || this.fetching) {
      this.touch();
      return;
    }
    if (!this.gpu && !this.cpu && !this.model) return;
    console.log(`${this.tag} Unused for ${IDLE_RELEASE_MS / 1000} s; sessions released.`);
    await this.release();
  }

  /** Loads the session the next run would use. */
  async ensure(requested: KoharuProvider): Promise<void> {
    this.touch();
    if (this.effectiveProvider(requested) === 'webgpu') await this.ensureGpu();
    if (this.effectiveProvider(requested) === 'wasm') await this.ensureCpu();
  }

  private disableGpu(reason: string): void {
    this.gpuDisabled = true;
    const session = this.gpu;
    this.gpu = null;
    console.warn(`${this.tag} ${reason}; this model stays on WASM until the extension's offscreen page restarts.`);
    // Not awaited: the session of a hung run may never finish releasing.
    session?.release?.().catch(() => undefined);
  }

  /**
   * Runs the model. A WebGPU run that throws, reports a GPU error (its outputs are then unreliable)
   * or does not finish within RUN_TIMEOUT_MS is repeated on WASM, and the model stays on WASM.
   *
   * @returns The outputs and the provider that produced them.
   */
  async run(feeds: Record<string, any>, requested: KoharuProvider): Promise<{ out: Record<string, any>; provider: KoharuProvider }> {
    this.activeRuns++;
    try {
      return await this.runGuarded(feeds, requested);
    } finally {
      this.activeRuns--;
      this.touch();
    }
  }

  private async runGuarded(feeds: Record<string, any>, requested: KoharuProvider): Promise<{ out: Record<string, any>; provider: KoharuProvider }> {
    if (this.effectiveProvider(requested) === 'webgpu') {
      await this.ensureGpu();
      const session = this.gpu;
      if (session && !this.gpuDisabled) {
        const ort = await loadKoharuOrt();
        const unlock = await acquireGpu();
        const errorsBefore = gpuErrorCount;
        let wake: (() => void) | null = null;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const gpuRun = (async () => {
          const out = await session.run(feeds);
          await settleGpu(ort);
          return out as Record<string, any>;
        })();
        const abandoned = new Promise<never>((_, reject) => {
          wake = () => reject(new Error('the GPU reported an error during the run (most likely out of GPU memory)'));
          gpuErrorWaiters.add(wake);
          timer = setTimeout(() => reject(new Error(`no result after ${RUN_TIMEOUT_MS} ms`)), RUN_TIMEOUT_MS);
        });
        try {
          const out = await Promise.race([gpuRun, abandoned]);
          if (gpuErrorCount === errorsBefore && !gpuDeviceLost) return { out, provider: 'webgpu' };
          disposeOutputs(out);
          throw new Error('the GPU reported an error during the run (most likely out of GPU memory)');
        } catch (error) {
          // A late result of the abandoned run is dropped.
          gpuRun.then(disposeOutputs, () => undefined);
          console.warn(`${this.tag} WebGPU run failed: ${error instanceof Error ? error.message : String(error)}; repeating it on WASM.`);
          this.disableGpu(gpuDeviceLost ? 'WebGPU device lost' : 'WebGPU run failed');
        } finally {
          if (wake) gpuErrorWaiters.delete(wake);
          clearTimeout(timer);
          unlock();
        }
      }
    }
    await this.ensureCpu();
    // The feeds were made with the WebGPU runtime's Tensor class; hand the session's runtime its own.
    const cpuFeeds: Record<string, any> = {};
    for (const [name, t] of Object.entries(feeds)) cpuFeeds[name] = new this.cpuOrt.Tensor(t.type, t.data, t.dims);
    // A WASM session on the WebGPU runtime (shared-runtime fallback) takes the same lock.
    const unlock = this.cpuOrt === gpuRuntime ? await acquireGpu() : () => undefined;
    try {
      return { out: await this.cpu.run(cpuFeeds), provider: 'wasm' };
    } finally {
      unlock();
    }
  }

  async release(): Promise<void> {
    clearTimeout(this.idleTimer);
    const sessions = [this.gpu, this.cpu];
    this.gpu = null;
    this.cpu = null;
    this.cpuOrt = null;
    this.fetching = null;
    this.model = null; // the model bytes (150-205 MB of RAM); refetched from the package when needed
    await Promise.all(sessions.map((s) => s?.release?.().catch(() => undefined)));
    this.onReleased?.();
  }
}
