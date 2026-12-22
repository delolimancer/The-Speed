/**
 * Koharu surgery (speed): serves model requests for the main thread's `KoharuModel` proxies, inside
 * the Koharu ORT worker, or on the main thread when the worker cannot start. Requests and replies
 * are plain data (structured-clone friendly); output buffers are handed over without copying.
 */
import { OrtModel, loadKoharuOrt, gpuDeviceWasLost, markGpuDeviceLost, type KoharuProvider } from './koharuOrtCore';
import { runLamaTiles, type LamaTileJob } from './lamaTiles';

/** A tensor as plain data. */
export interface TensorData {
  type: string;
  data: ArrayLike<number | bigint> & { buffer: ArrayBufferLike; byteOffset: number; byteLength: number; slice(): any };
  dims: readonly number[];
}

/** What the main thread mirrors of a model, sent with every reply. */
export interface ModelState {
  loadedProvider: KoharuProvider | null;
  gpuDisabled: boolean;
  gpuDeviceLost: boolean;
  outputNames: string[];
  holdsBytes: boolean;
}

export type HostOp = 'ensure' | 'run' | 'prefetch' | 'release' | 'lamaTiles';

export interface HostRequest {
  id: number;
  op: HostOp;
  path: string;
  tag: string;
  requested?: KoharuProvider;
  feeds?: Record<string, TensorData>;
  /** For 'lamaTiles': the page, its mask and the tiles (lamaTiles.ts). */
  lama?: LamaTileJob;
  /** For 'lamaTiles' (hybrid): the model the tiles marked for it run on. */
  alt?: { path: string; tag: string; gpuDisabled: boolean };
  /** The main thread's record that WebGPU was ruled out for this model (survives a worker restart). */
  gpuDisabled?: boolean;
  /** The main thread's record that a WebGPU device was lost. */
  gpuDeviceLost?: boolean;
}

export interface HostReply {
  id: number;
  path: string;
  state: ModelState;
  result?: {
    out?: Record<string, TensorData>;
    provider?: KoharuProvider;
    /** For 'lamaTiles': the page with every tile written back. */
    lama?: { rgba: Uint8ClampedArray; modelMs: number; providers: string[]; altTiles: number; stats: string[] };
  };
  error?: string;
}

/** A model's state as the main thread mirrors it. */
export function stateOf(model: OrtModel): ModelState {
  return {
    loadedProvider: model.loadedProvider,
    gpuDisabled: model.webgpuDisabled,
    gpuDeviceLost: gpuDeviceWasLost(),
    outputNames: model.outputNames,
    holdsBytes: model.holdsBytes,
  };
}

/** A typed array that owns its whole (non-shared) buffer, so the buffer can be transferred. */
function owned<T extends TensorData['data']>(data: T): T {
  const whole = data.byteOffset === 0 && data.byteLength === data.buffer.byteLength;
  const shared = typeof SharedArrayBuffer !== 'undefined' && data.buffer instanceof SharedArrayBuffer;
  return whole && !shared ? data : data.slice();
}

export class OrtHost {
  private readonly models = new Map<string, OrtModel>();
  private readonly onState: (path: string, state: ModelState) => void;

  /** @param onState - Receives a model's state when it changes outside a request (idle release). */
  constructor(onState: (path: string, state: ModelState) => void) {
    this.onState = onState;
  }

  private model(request: HostRequest): OrtModel {
    const model = this.modelAt(request.path, request.tag, !!request.gpuDisabled);
    if (request.gpuDeviceLost && !gpuDeviceWasLost()) markGpuDeviceLost();
    return model;
  }

  private modelAt(path: string, tag: string, gpuDisabled: boolean): OrtModel {
    let model = this.models.get(path);
    if (!model) {
      const created = new OrtModel(path, tag, () => this.onState(path, stateOf(created)));
      if (gpuDisabled) created.keepOnWasm();
      model = created;
      this.models.set(path, model);
    }
    return model;
  }

  /**
   * Serves one request. Never rejects: failures come back as `error`.
   *
   * @param onProgress - Called while a long request (the LaMa tiles of a page) advances.
   * @returns The reply and the buffers to transfer with it.
   */
  async handle(request: HostRequest, onProgress?: () => void): Promise<{ reply: HostReply; transfer: Transferable[] }> {
    const model = this.model(request);
    const transfer: Transferable[] = [];
    try {
      let result: HostReply['result'];
      if (request.op === 'ensure') {
        await model.ensure(request.requested ?? 'webgpu');
      } else if (request.op === 'prefetch') {
        model.prefetch();
      } else if (request.op === 'release') {
        await model.release();
      } else if (request.op === 'lamaTiles') {
        const job = request.lama!;
        const requested = request.requested ?? 'webgpu';
        const ort = await loadKoharuOrt();
        const alt = request.alt ? this.modelAt(request.alt.path, request.alt.tag, request.alt.gpuDisabled) : null;
        const { modelMs, providers, altTiles, stats } = await runLamaTiles(job, async (img, msk, pw, ph, useAlt) => {
          const m = useAlt && alt ? alt : model;
          const feeds = { image: new ort.Tensor('float32', img, [1, 3, ph, pw]), mask: new ort.Tensor('float32', msk, [1, 1, ph, pw]) };
          try {
            const { out, provider } = await m.run(feeds, requested);
            const tensor = out.output ?? out[m.outputNames[0]];
            const output = tensor.data as Float32Array;
            for (const t of Object.values(out) as any[]) if (t !== tensor) t?.dispose?.();
            return { output, provider };
          } finally {
            feeds.image.dispose?.();
            feeds.mask.dispose?.();
          }
        }, onProgress);
        if (job.rgba.buffer instanceof ArrayBuffer) transfer.push(job.rgba.buffer);
        if (alt) this.onState(request.alt!.path, stateOf(alt));
        result = { lama: { rgba: job.rgba, modelMs, providers, altTiles, stats } };
      } else {
        const ort = await loadKoharuOrt();
        const feeds: Record<string, any> = {};
        for (const [name, t] of Object.entries(request.feeds ?? {})) feeds[name] = new ort.Tensor(t.type, t.data, t.dims);
        let out: Record<string, any>;
        let provider: KoharuProvider;
        try {
          ({ out, provider } = await model.run(feeds, request.requested ?? 'webgpu'));
        } finally {
          for (const tensor of Object.values(feeds)) tensor?.dispose?.();
        }
        const plain: Record<string, TensorData> = {};
        for (const [name, tensor] of Object.entries(out)) {
          const data = owned(tensor.data);
          plain[name] = { type: tensor.type, data, dims: [...tensor.dims] };
          transfer.push(data.buffer as ArrayBuffer);
          tensor.dispose?.();
        }
        result = { out: plain, provider };
      }
      return { reply: { id: request.id, path: request.path, state: stateOf(model), result }, transfer };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return { reply: { id: request.id, path: request.path, state: stateOf(model), error: message }, transfer: [] };
    }
  }
}
