/**
 * Lat native variant: client of `thespeed_engine` (native/src/engine.cpp), the C++ process that decodes a page, reads
 * it with OneOCR, finds text and balloons (YOLO26s) and erases text (AOT / LaMa) on CUDA.
 *
 * - `page(file)` -> OneOCR's lines and the layout model's raw output; the engine keeps the decoded page under an id.
 * - `clean(id, polygons)` -> RGBA patches of the page with those lines erased (alpha 0: pixel not touched).
 *
 * Nothing here is required: when the engine is not running, answers with an error or takes too long, every caller
 * goes on with the in-browser engines. The page never leaves this computer (127.0.0.1).
 */
import { NATIVE_ENGINE } from '../../../shared/variant';

export const NATIVE_ENGINE_URL = 'http://127.0.0.1:8766';
const HEALTH_TIMEOUT_MS = 1500;
const PAGE_TIMEOUT_MS = 15_000;
const CLEAN_TIMEOUT_MS = 30_000;
/** While the engine is down it is looked for again at most this often, never holding a page up. */
const RETRY_MS = 5_000;

export interface NativeOcrResult { angle: number; lines: any[] }
export interface NativeLayout {
  maskW: number;
  maskH: number;
  /** [label, score, cx, cy, w, h, mask crop x, y, w, h] per detection, box normalised to the page. */
  dets: number[][];
  /** Logits, maskH x maskW per plane; the engine sends the balloons' masks only, inside their boxes. */
  masks: Float32Array;
  /** Plane of each detection's mask; every detection without a mask shares one empty plane. */
  planes: Int32Array;
}
export interface NativePage {
  id: number;
  width: number;
  height: number;
  ocr: NativeOcrResult;
  layout: NativeLayout | null;
  ms: Record<string, number>;
}
/** What is known of a page before its text: enough to work out the balloons. */
export type NativePagePart = Pick<NativePage, 'id' | 'width' | 'height' | 'layout' | 'ms'>;
export interface NativePatch { x: number; y: number; w: number; h: number; rgba: Uint8ClampedArray<ArrayBuffer> }
export interface NativeClean { patches: NativePatch[]; lines: number; flat: number; tiles: number; lama: number; perTile?: string; ms: Record<string, number> }

/** Puts the cropped balloon masks back into planes of maskH x maskW, the form the layout code reads. */
function expandMasks(crops: Float32Array, dets: number[][], maskW: number, maskH: number): Pick<NativeLayout, 'masks' | 'planes'> {
  const planes = new Int32Array(dets.length);
  let used = 1; // plane 0 stays empty
  dets.forEach((d, i) => { if (d[8] > 0 && d[9] > 0) planes[i] = used++; });
  const masks = new Float32Array(used * maskW * maskH);
  let from = 0;
  dets.forEach((d, i) => {
    const [x, y, w, h] = d.slice(6);
    for (let row = 0; row < h; row++) {
      masks.set(crops.subarray(from, from + w), (planes[i] * maskH + y + row) * maskW + x);
      from += w;
    }
  });
  return { masks, planes };
}

/** The layout of an answer's head, with the masks that follow it. */
function readLayout(head: any, masks: ArrayBuffer): NativeLayout | null {
  if (!head.layout) {
    console.warn('[NativeEngine] layout failed:', head.layoutError);
    return null;
  }
  return { ...head.layout, ...expandMasks(new Float32Array(masks), head.layout.dets, head.layout.maskW, head.layout.maskH) };
}

/** Reads a streamed answer part by part: [u32 json bytes][u32 mask bytes][json][masks], as often as the engine sends. */
export async function* readParts(stream: ReadableStream<Uint8Array>): AsyncGenerator<{ head: any; blob: ArrayBuffer }> {
  const reader = stream.getReader();
  let chunks: Uint8Array[] = [];
  let have = 0;
  const take = async (n: number): Promise<Uint8Array | null> => {
    while (have < n) {
      const { done, value } = await reader.read();
      if (done) {
        if (have) throw new Error('the engine stopped in the middle of an answer');
        return null;
      }
      chunks.push(value);
      have += value.length;
    }
    const out = new Uint8Array(n);
    let at = 0;
    while (at < n) {
      const chunk = chunks[0];
      const k = Math.min(chunk.length, n - at);
      out.set(k === chunk.length ? chunk : chunk.subarray(0, k), at);
      at += k;
      if (k === chunk.length) chunks.shift();
      else chunks[0] = chunk.subarray(k);
    }
    have -= n;
    return out;
  };
  for (;;) {
    const sizes = await take(8);
    if (!sizes) return;
    const view = new DataView(sizes.buffer);
    const json = await take(view.getUint32(0, true));
    const blob = await take(view.getUint32(4, true));
    if (!json || !blob) throw new Error('the engine stopped in the middle of an answer');
    yield { head: JSON.parse(new TextDecoder().decode(json)), blob: blob.buffer as ArrayBuffer };
  }
}

function unframe(buffer: ArrayBuffer): { head: any; body: number } {
  const n = new DataView(buffer).getUint32(0, true);
  return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n))), body: 4 + n };
}

/** An embedded colour profile is applied by the browser but not by the engine: such pages go in as decoded pixels. */
function hasColourProfile(bytes: Uint8Array): boolean {
  const limit = Math.min(bytes.length - 12, 65536);
  for (let i = 0; i < limit; i++) {
    const c = bytes[i];
    if (c === 0x69 && bytes[i + 1] === 0x43 && bytes[i + 2] === 0x43 && bytes[i + 3] === 0x50) return true; // iCCP
    if (c === 0x49 && bytes[i + 1] === 0x43 && bytes[i + 2] === 0x43 && bytes[i + 3] === 0x5f && bytes[i + 4] === 0x50) return true; // ICC_P
  }
  return false;
}

function engineDecodes(b: Uint8Array): boolean {
  const at = (...sig: number[]) => sig.every((v, k) => b[k] === v);
  return (at(0x89, 0x50, 0x4e, 0x47) || at(0xff, 0xd8, 0xff) || at(0x47, 0x49, 0x46, 0x38) || at(0x42, 0x4d)) && !hasColourProfile(b);
}

class NativeEngine {
  private up = false;
  private lastCheck = -Infinity;
  private checking: Promise<boolean> | null = null;
  private readonly pages = new WeakMap<ArrayBuffer, NativePage>();
  /** Pages asked for before the pipeline got to reading them, with the layout as soon as it is known. */
  private readonly early = new WeakMap<ArrayBuffer, { page: Promise<NativePage | null>; layout: Promise<NativePagePart> }>();

  /** Asks the engine whether it is there (also opens the connection the first page will use). */
  check(): Promise<boolean> {
    if (!NATIVE_ENGINE) return Promise.resolve(false);
    if (!this.checking) {
      this.lastCheck = performance.now();
      this.checking = (async () => {
        try {
          const r = await fetch(`${NATIVE_ENGINE_URL}/v1/health`, { signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS), cache: 'no-store' });
          const j = r.ok ? await r.json() : null;
          const up = j?.engine === 'lat-engine';
          if (up !== this.up) console.log(`[NativeEngine] ${up ? `connected (${j.version}, ${j.cuda ? 'CUDA' : 'CPU'})` : 'not available; using the in-browser engines'}`);
          this.up = up;
        } catch {
          if (this.up || this.lastCheck < 0) console.log('[NativeEngine] not available; using the in-browser engines');
          this.up = false;
        }
        return this.up;
      })().finally(() => { this.checking = null; });
    }
    return this.checking;
  }

  /** True when the engine answered last time; an engine started later is found by a check in the background. */
  get available(): boolean {
    if (!NATIVE_ENGINE) return false;
    if (!this.up && performance.now() - this.lastCheck > RETRY_MS) void this.check();
    return this.up;
  }

  /** The reader is about to need a page: lets the engine raise the graphics card's clock (0.3 s on a sleeping card). */
  wake(): void {
    if (!this.available) return;
    void fetch(`${NATIVE_ENGINE_URL}/v1/wake`, {
      method: 'POST', cache: 'no-store', signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS), headers: { 'X-Lat': '1' },
    }).catch(() => { this.up = false; });
  }

  private async send(path: string, body: BodyInit, headers: Record<string, string>, timeout: number): Promise<Response> {
    const r = await fetch(NATIVE_ENGINE_URL + path, {
      method: 'POST', body, cache: 'no-store', signal: AbortSignal.timeout(timeout), headers: { 'X-Lat': '1', ...headers },
    });
    if (!r.ok) throw new Error(`HTTP ${r.status} ${(await r.text().catch(() => '')).slice(0, 200)}`);
    return r;
  }

  private async post(path: string, body: BodyInit, headers: Record<string, string>, timeout: number): Promise<ArrayBuffer> {
    return (await this.send(path, body, headers, timeout)).arrayBuffer();
  }

  private failed(what: string, error: unknown): null {
    console.warn(`[NativeEngine] ${what} failed; using the in-browser engine:`, error);
    // No answer at all (not an HTTP error): the engine is gone until a check finds it again.
    if (!/^HTTP /.test((error as Error)?.message ?? '')) this.up = false;
    return null;
  }

  /**
   * Reads a page.
   *
   * @param file - Page image file.
   * @param decoded - The page's pixels as the browser decodes them, for files the engine does not decode itself.
   * @param onLayout - Called with the layout as soon as it is known, about 70 ms before the text.
   */
  async page(file: ArrayBuffer, decoded: () => Promise<ImageData>, onLayout?: (part: NativePagePart) => void): Promise<NativePage | null> {
    if (!this.available) return null;
    const begun = this.early.get(file);
    if (begun) {
      if (onLayout) void begun.layout.then(onLayout);
      return begun.page;
    }
    try {
      let body: BodyInit = file;
      const headers: Record<string, string> = { 'Content-Type': 'application/octet-stream', 'X-Stream': '1' };
      if (!engineDecodes(new Uint8Array(file))) {
        const image = await decoded();
        body = image.data as unknown as BodyInit;
        headers['X-Raw'] = `${image.width}x${image.height}`;
      }
      const answer = await this.send('/v1/page', body, headers, PAGE_TIMEOUT_MS);
      let layout: NativeLayout | null = null;
      let head: any = null;
      for await (const part of readParts(answer.body!)) {
        head = part.head;
        if (head.error) throw new Error(`HTTP 422 ${head.error}`);
        if (head.ocr) break;
        layout = readLayout(head, part.blob);
        onLayout?.({ id: head.page, width: head.width, height: head.height, layout, ms: head.ms });
      }
      if (!head?.ocr) throw new Error('the engine sent no text');
      const page: NativePage = { id: head.page, width: head.width, height: head.height, ocr: head.ocr, ms: head.ms, layout };
      this.pages.set(file, page);
      console.log(`[NativeEngine] page ${page.width}x${page.height} read: ${JSON.stringify(page.ms)}.`);
      return page;
    } catch (error) {
      return this.failed('page', error);
    }
  }

  /** Sends a page to the engine at once, before anything else is prepared; `page` then waits for that answer. */
  begin(file: ArrayBuffer): void {
    if (!this.available || !engineDecodes(new Uint8Array(file)) || this.early.has(file)) return;
    let tell!: (part: NativePagePart) => void;
    const layout = new Promise<NativePagePart>((resolve) => { tell = resolve; });
    const page = this.page(file, () => Promise.reject(new Error('the engine decodes this file')), tell);
    this.early.set(file, { page, layout });
  }

  /** Reads the text of a cut-out of a page; nothing else is worked out or kept. */
  async text(image: ImageData): Promise<NativeOcrResult | null> {
    if (!this.available) return null;
    try {
      const buffer = await this.post('/v1/page', image.data as unknown as BodyInit,
        { 'Content-Type': 'application/octet-stream', 'X-Raw': `${image.width}x${image.height}`, 'X-Ocr-Only': '1' }, PAGE_TIMEOUT_MS);
      return unframe(buffer).head.ocr;
    } catch (error) {
      return this.failed('text of a part', error);
    }
  }

  /** The engine's result for this very file buffer, when it read it. */
  pageOf(file: ArrayBuffer): NativePage | null {
    return this.pages.get(file) ?? null;
  }

  /** Erases lines from a page the engine has read. */
  async clean(page: NativePage, polygons: { x: number; y: number }[][]): Promise<NativeClean | null> {
    try {
      const floats = polygons.reduce((n, p) => n + 1 + 2 * p.length, 2);
      const body = new DataView(new ArrayBuffer(4 * floats));
      let at = 0;
      const u32 = (v: number) => { body.setUint32(at, v, true); at += 4; };
      u32(page.id);
      u32(polygons.length);
      for (const polygon of polygons) {
        u32(polygon.length);
        for (const p of polygon) {
          body.setFloat32(at, p.x, true);
          body.setFloat32(at + 4, p.y, true);
          at += 8;
        }
      }
      const buffer = await this.post('/v1/clean', body.buffer as ArrayBuffer, { 'Content-Type': 'application/octet-stream' }, CLEAN_TIMEOUT_MS);
      const { head, body: start } = unframe(buffer);
      let offset = start;
      const patches = (head.patches as number[][]).map(([x, y, w, h]) => {
        const rgba = new Uint8ClampedArray(buffer, offset, w * h * 4);
        offset += w * h * 4;
        return { x, y, w, h, rgba };
      });
      return { ...head, patches };
    } catch (error) {
      return this.failed('text removal', error);
    }
  }
}

export const nativeEngine = new NativeEngine();

/** Draws the engine's patches over the page: only the pixels it changed. */
export function applyPatches(ctx: OffscreenCanvasRenderingContext2D, patches: NativePatch[]): void {
  for (const { x, y, w, h, rgba } of patches) {
    if (w <= 0 || h <= 0) continue;
    const image = ctx.getImageData(x, y, w, h);
    const dst = new Uint32Array(image.data.buffer);
    const src = new Uint32Array(rgba.buffer, rgba.byteOffset, w * h);
    for (let i = 0; i < src.length; i++) if (src[i] >>> 24) dst[i] = src[i];
    ctx.putImageData(image, x, y);
  }
}
