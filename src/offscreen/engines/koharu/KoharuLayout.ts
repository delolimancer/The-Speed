/**
 * Koharu page layout: mayocream/koharu-layout-rfdetr-seg-2xl-1152 (RF-DETR Seg 2XL, 4 classes) or, in the fast
 * variant, mayocream/comic-layout-yolo26s (see KOHARU_LAYOUT_KIND), run with onnxruntime-web.
 *
 * The ONNX graph (tools/koharu-convert/export_layout.py) contains Koharu's whole
 * `KoharuLayoutRFDetrImageProcessor`: RGBA page in, /255, bilinear (half-pixel, no antialias) resize to
 * 1152, ImageNet normalisation, top-160 ranking over the 300x5 query/class pairs and the per-class
 * thresholds. (A variant with the resize on the CPU and a static 1152 input ran 0.2 s faster per page
 * on an RTX 3070 but needed about 0.5 GB more GPU memory, so it was dropped.) It returns only the kept detections: scores, labels, normalised cxcywh boxes and their
 * 288x288 mask logits. Page-space masks follow Koharu: bilinear projection of the logits to the page
 * (align_corners = false) thresholded at zero.
 */
import type { NativePagePart } from '../native/nativeEngine';
import { sharedPixelsOfCanvas } from '../../utils/pagePixels';
import { KoharuModel, KoharuTensor, type KoharuProvider } from './koharuOrt';

/**
 * the layout model is chosen at build time.
 * - `rfdetr`: mayocream/koharu-layout-rfdetr-seg-2xl-1152 (the 1.5.6.7 default).
 * - `yolo26s`: mayocream/comic-layout-yolo26s (YOLO26s-seg, classes frame / text / balloon; no onomatopoeia
 *   class), exported by tools/koharu-convert/export_yolo26s.py with the same outputs. It runs at
 *   VITE_KOHARU_LAYOUT_SIZE (Ultralytics letterbox, computed here and passed as `lb`).
 */
const env = ((import.meta as any).env ?? {}) as Record<string, string | undefined>;
export const KOHARU_LAYOUT_KIND: 'rfdetr' | 'yolo26s' = env.VITE_KOHARU_LAYOUT === 'rfdetr' ? 'rfdetr' : 'yolo26s';
export const KOHARU_LAYOUT_SIZE = Number(env.VITE_KOHARU_LAYOUT_SIZE) > 0 ? Number(env.VITE_KOHARU_LAYOUT_SIZE) : 1024;
export const KOHARU_LAYOUT_MODEL_PATH = KOHARU_LAYOUT_KIND === 'rfdetr'
  ? 'koharu/layout-rfdetr-seg-2xl-1152.onnx'
  : env.VITE_KOHARU_LAYOUT_FP16 === '1' ? 'koharu/layout-yolo26s-fp16.onnx' : 'koharu/layout-yolo26s.onnx';
export const KOHARU_LAYOUT_LABELS = ['text', 'onomatopoeia', 'bubble', 'panel'] as const;
export type KoharuLayoutLabel = (typeof KOHARU_LAYOUT_LABELS)[number];
/**
 * RF-DETR: inference_config.json recommended_thresholds, plus the checkpoint's background slot.
 * YOLO26s: Koharu's single confidence threshold (0.25) for every class.
 */
export const KOHARU_LAYOUT_THRESHOLDS = KOHARU_LAYOUT_KIND === 'rfdetr' ? [0.25, 0.2, 0.5, 0.5, Infinity] : [0.25, 0.25, 0.25, 0.25, Infinity];
/** True when the model has no onomatopoeia class and misses some text regions inside balloons (YOLO26s). */
export const KOHARU_LAYOUT_BUBBLES_HOLD_TEXT = KOHARU_LAYOUT_KIND === 'yolo26s';
/**
 * True when the text instance masks follow the glyphs (RF-DETR). YOLO26s text masks are filled rectangles around
 * the whole block: used as the erase mask they swallow the balloon's background, so the flat fill finds no clean
 * interior and every balloon goes to the model. With YOLO26s only the OCR line polygons (dilated) are erased.
 */
export const KOHARU_LAYOUT_TEXT_MASKS = KOHARU_LAYOUT_KIND === 'rfdetr';
const RFDETR_MASK_SIZE = 288;

function pyRound(v: number): number {
  const f = Math.floor(v);
  const frac = v - f;
  if (Math.abs(frac - 0.5) < 1e-12) return f % 2 === 0 ? f : f + 1;
  return Math.round(v);
}

/**
 * Ultralytics predict letterbox (auto, stride 32) and Koharu's mask crop, as the graph's `lb` input:
 * resized h / w, padded h / w, pad top / left, prototype rows [mt, mb) and columns [ml, mr) over the page.
 */
export function yoloLetterbox(h: number, w: number, size: number): number[] {
  const g = Math.min(size / h, size / w);
  const rw = Math.min(Math.max(pyRound(w * g), 1), size);
  const rh = Math.min(Math.max(pyRound(h * g), 1), size);
  const ow = rw + ((size - rw) % 32);
  const oh = rh + ((size - rh) % 32);
  const px = pyRound((ow - rw) / 2 - 0.1);
  const py = pyRound((oh - rh) / 2 - 0.1);
  const mh = oh / 4;
  const mw = ow / 4;
  const mg = Math.min(mh / h, mw / w);
  const pw = (mw - pyRound(w * mg)) / 2;
  const ph = (mh - pyRound(h * mg)) / 2;
  const mt = Math.min(Math.max(pyRound(ph - 0.1), 0), mh);
  const ml = Math.min(Math.max(pyRound(pw - 0.1), 0), mw);
  const mb = Math.min(Math.max(mh - pyRound(ph + 0.1), mt + 1), mh);
  const mr = Math.min(Math.max(mw - pyRound(pw + 0.1), ml + 1), mw);
  return [rh, rw, oh, ow, py, px, mt, mb, ml, mr];
}

export interface KoharuLayoutDetection {
  label: KoharuLayoutLabel;
  score: number;
  /** Box in page pixels (model box, not the mask extent). */
  box: { x: number; y: number; w: number; h: number };
  /** Index of this detection's mask in `KoharuLayoutResult.masks`. */
  maskIndex: number;
}

export interface KoharuLayoutResult {
  width: number;
  height: number;
  detections: KoharuLayoutDetection[];
  /** n x maskH x maskW mask logits covering the page. */
  masks: Float32Array;
  maskW: number;
  maskH: number;
  /** Pixels a mask may spill past its box (RF-DETR: 6; YOLO masks are cropped to the box, as Ultralytics does). */
  maskMargin: number;
  /**
   * YOLO only: per mask index, the integer box [x1, y1, x2) / [y1, y2) its mask is cropped to (Koharu's
   * `masks.i((index, 0, y1..y2, x1..x2))`); prototype masks are not zero outside the object.
   */
  maskBoxes?: Int32Array;
  /** Native engine only: plane of `masks` per mask index (balloons only have one); without it, the mask index itself. */
  maskPlanes?: Int32Array;
  provider: KoharuProvider | 'native';
  ms: number;
}

/**
 * Samples one detection's mask at a page pixel centre with PyTorch's bilinear, align_corners=false
 * mapping (the projection Koharu uses before thresholding at zero).
 */
export function sampleMaskLogit(result: KoharuLayoutResult, maskIndex: number, px: number, py: number): number {
  const cb = result.maskBoxes;
  if (cb) {
    const o = maskIndex * 4;
    if (px < cb[o] || py < cb[o + 1] || px >= cb[o + 2] || py >= cb[o + 3]) return -1;
  }
  const MW = result.maskW;
  const MH = result.maskH;
  const base = (result.maskPlanes ? result.maskPlanes[maskIndex] : maskIndex) * MW * MH;
  let sx = ((px + 0.5) * MW) / result.width - 0.5;
  let sy = ((py + 0.5) * MH) / result.height - 0.5;
  if (sx < 0) sx = 0;
  if (sy < 0) sy = 0;
  const x0 = Math.min(Math.floor(sx), MW - 1);
  const y0 = Math.min(Math.floor(sy), MH - 1);
  const x1 = Math.min(x0 + 1, MW - 1);
  const y1 = Math.min(y0 + 1, MH - 1);
  const lx = sx - x0;
  const ly = sy - y0;
  const m = result.masks;
  const top = m[base + y0 * MW + x0] * (1 - lx) + m[base + y0 * MW + x1] * lx;
  const bottom = m[base + y1 * MW + x0] * (1 - lx) + m[base + y1 * MW + x1] * lx;
  return top * (1 - ly) + bottom * ly;
}

/**
 * Page-space binary mask of one detection inside a window, at full resolution.
 *
 * @returns 1 where the projected logit is positive, else 0; row-major `w x h`.
 */
export function rasterizeMask(
  result: KoharuLayoutResult,
  maskIndex: number,
  x0: number,
  y0: number,
  w: number,
  h: number,
): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (sampleMaskLogit(result, maskIndex, x0 + x, y0 + y) > 0) out[y * w + x] = 1;
    }
  }
  return out;
}

/**
 * Binary mask of one detection resampled into a smaller raster (`pw x ph` cells covering the page
 * window `x0, y0, origW, origH`); each cell takes the page pixel nearest its centre.
 */
export function rasterizeMaskScaled(
  result: KoharuLayoutResult,
  maskIndex: number,
  x0: number,
  y0: number,
  origW: number,
  origH: number,
  pw: number,
  ph: number,
): Uint8Array {
  const out = new Uint8Array(pw * ph);
  // sampleMaskLogit with the column part worked out once (native variant, speed); same arithmetic.
  const { maskW: MW, maskH: MH, masks: m, maskBoxes: cb } = result;
  const base = (result.maskPlanes ? result.maskPlanes[maskIndex] : maskIndex) * MW * MH;
  const o = maskIndex * 4;
  const columnA = new Int32Array(pw).fill(-1);
  const columnB = new Int32Array(pw);
  const weight = new Float64Array(pw);
  for (let x = 0; x < pw; x++) {
    const px = Math.min(origW - 1, Math.floor(((x + 0.5) * origW) / pw)) + x0;
    if (cb && (px < cb[o] || px >= cb[o + 2])) continue;
    let sx = ((px + 0.5) * MW) / result.width - 0.5;
    if (sx < 0) sx = 0;
    const a = Math.min(Math.floor(sx), MW - 1);
    columnA[x] = a;
    columnB[x] = Math.min(a + 1, MW - 1);
    weight[x] = sx - a;
  }
  for (let y = 0; y < ph; y++) {
    const py = Math.min(origH - 1, Math.floor(((y + 0.5) * origH) / ph)) + y0;
    if (cb && (py < cb[o + 1] || py >= cb[o + 3])) continue;
    let sy = ((py + 0.5) * MH) / result.height - 0.5;
    if (sy < 0) sy = 0;
    const ya = Math.min(Math.floor(sy), MH - 1);
    const rowA = base + ya * MW;
    const rowB = base + Math.min(ya + 1, MH - 1) * MW;
    const ly = sy - ya;
    for (let x = 0; x < pw; x++) {
      const a = columnA[x];
      if (a < 0) continue;
      const b = columnB[x];
      const lx = weight[x];
      const top = m[rowA + a] * (1 - lx) + m[rowA + b] * lx;
      const bottom = m[rowB + a] * (1 - lx) + m[rowB + b] * lx;
      if (top * (1 - ly) + bottom * ly > 0) out[y * pw + x] = 1;
    }
  }
  return out;
}

/**
 * Page window that holds a detection's mask: its box grown by a margin (masks can spill a few pixels
 * past the regressed box), clamped to the page.
 */
export function detectionWindow(result: KoharuLayoutResult, det: KoharuLayoutDetection, margin = result.maskMargin) {
  const x0 = Math.max(0, Math.floor(det.box.x - margin));
  const y0 = Math.max(0, Math.floor(det.box.y - margin));
  const x1 = Math.min(result.width, Math.ceil(det.box.x + det.box.w + margin));
  const y1 = Math.min(result.height, Math.ceil(det.box.y + det.box.h + margin));
  return { x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0) };
}

function pageKey(image: ImageData): string {
  const d = image.data;
  let h = 2166136261 >>> 0;
  const step = Math.max(4, Math.floor(d.length / 4096) & ~3);
  for (let i = 0; i < d.length; i += step) {
    h ^= d[i] | (d[i + 1] << 8) | (d[i + 2] << 16);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return `${image.width}x${image.height}:${h.toString(16)}`;
}

class KoharuLayoutService {
  private readonly model = new KoharuModel(KOHARU_LAYOUT_MODEL_PATH, '[KoharuLayout]');
  private last: { key: string; result: KoharuLayoutResult } | null = null;
  private queue: Promise<unknown> = Promise.resolve();

  get activeProvider(): KoharuProvider | null {
    return this.model.loadedProvider;
  }

  /** Loads the session the next detection would use. */
  async ensure(provider: KoharuProvider): Promise<void> {
    await this.model.ensure(provider);
  }

  /**
   * Runs the layout model on a page (memoised for the most recent page, so the bubble, OCR and
   * inpaint stages of one job share a single inference).
   */
  async detect(image: ImageData, provider: KoharuProvider): Promise<KoharuLayoutResult> {
    const key = pageKey(image);
    if (this.last && this.last.key === key) return this.last.result;
    const run = this.queue.then(async () => {
      if (this.last && this.last.key === key) return this.last.result;
      const t = performance.now();
      const rgba = new KoharuTensor('uint8', new Uint8Array(image.data.buffer, image.data.byteOffset, image.data.byteLength), [image.height, image.width, 4]);
      const thresholds = new KoharuTensor('float32', new Float32Array(KOHARU_LAYOUT_THRESHOLDS), [5]);
      const feeds: Record<string, KoharuTensor> = { rgba, thresholds };
      if (KOHARU_LAYOUT_KIND === 'yolo26s') {
        feeds.lb = new KoharuTensor('int64', BigInt64Array.from(yoloLetterbox(image.height, image.width, KOHARU_LAYOUT_SIZE).map(BigInt)), [10]);
      }
      const { out, provider: ranOn } = await this.model.run(feeds, provider);
      const n = out.scores.dims[0] as number;
      const scores = out.scores.data as Float32Array;
      const labels = out.labels.data as BigInt64Array;
      const boxes = out.boxes.data as Float32Array;
      const masks = new Float32Array(out.masks.data as Float32Array);
      const maskDims = out.masks.dims as number[];
      const result = this.fromRaw(image, n, scores, Array.from(labels, Number), boxes, masks,
        KOHARU_LAYOUT_KIND === 'rfdetr' ? RFDETR_MASK_SIZE : maskDims[2], KOHARU_LAYOUT_KIND === 'rfdetr' ? RFDETR_MASK_SIZE : maskDims[1],
        ranOn, performance.now() - t);
      for (const tensor of Object.values(out) as any[]) tensor?.dispose?.();
      rgba.dispose?.();
      thresholds.dispose?.();
      this.last = { key, result };
      return result;
    });
    this.queue = run.catch(() => undefined);
    return run;
  }

  /**
   * Loads the session and runs it once on a small blank image, so the first page does not pay
   * for session creation and shader compilation (everything after the graph's resize to 1152 px
   * has fixed shapes). The result is not memoised.
   */
  async warm(provider: KoharuProvider): Promise<void> {
    if (this.model.loadedProvider) return;
    await this.model.ensure(provider);
    const run = this.queue.then(async () => {
      // RF-DETR resizes to 1152 inside the graph, so any size warms it; YOLO's shapes follow the page, so it
      // warms on a typical portrait page (784 x 1145).
      const [wh, ww] = KOHARU_LAYOUT_KIND === 'rfdetr' ? [64, 64] : [1145, 784];
      const rgba = new KoharuTensor('uint8', new Uint8Array(wh * ww * 4).fill(255), [wh, ww, 4]);
      const thresholds = new KoharuTensor('float32', new Float32Array(KOHARU_LAYOUT_THRESHOLDS), [5]);
      const feeds: Record<string, KoharuTensor> = { rgba, thresholds };
      if (KOHARU_LAYOUT_KIND === 'yolo26s') {
        feeds.lb = new KoharuTensor('int64', BigInt64Array.from(yoloLetterbox(wh, ww, KOHARU_LAYOUT_SIZE).map(BigInt)), [10]);
      }
      const { out } = await this.model.run(feeds, provider);
      for (const tensor of Object.values(out) as any[]) tensor?.dispose?.();
    });
    this.queue = run.catch(() => undefined);
    await run;
  }

  /** Page-space detections from the graph's outputs (normalised cxcywh boxes). */
  private fromRaw(image: ImageData, n: number, scores: Float32Array, labels: number[], boxes: Float32Array, masks: Float32Array,
    maskW: number, maskH: number, provider: KoharuLayoutResult['provider'], ms: number): KoharuLayoutResult {
    const detections: KoharuLayoutDetection[] = [];
    const maskBoxes = KOHARU_LAYOUT_KIND === 'yolo26s' ? new Int32Array(n * 4) : undefined;
    for (let i = 0; i < n; i++) {
      const cx = boxes[i * 4] * image.width;
      const cy = boxes[i * 4 + 1] * image.height;
      const bw = boxes[i * 4 + 2] * image.width;
      const bh = boxes[i * 4 + 3] * image.height;
      if (maskBoxes) {
        maskBoxes[i * 4] = Math.min(image.width, Math.max(0, pyRound(cx - bw / 2)));
        maskBoxes[i * 4 + 1] = Math.min(image.height, Math.max(0, pyRound(cy - bh / 2)));
        maskBoxes[i * 4 + 2] = Math.min(image.width, Math.max(0, pyRound(cx + bw / 2)));
        maskBoxes[i * 4 + 3] = Math.min(image.height, Math.max(0, pyRound(cy + bh / 2)));
      }
      const label = KOHARU_LAYOUT_LABELS[labels[i]];
      if (label) detections.push({ label, score: scores[i], box: { x: cx - bw / 2, y: cy - bh / 2, w: bw, h: bh }, maskIndex: i });
    }
    const counts = KOHARU_LAYOUT_LABELS.map((l) => `${l}=${detections.filter((d) => d.label === l).length}`).join(' ');
    console.log(`[KoharuLayout] ${KOHARU_LAYOUT_KIND}${KOHARU_LAYOUT_KIND === 'yolo26s' ? `@${KOHARU_LAYOUT_SIZE}` : ''} ${image.width}x${image.height} on ${provider}: ${counts} in ${ms.toFixed(0)} ms.`);
    return { width: image.width, height: image.height, detections, masks, maskH, maskW, maskMargin: KOHARU_LAYOUT_KIND === 'rfdetr' ? 6 : 0, maskBoxes, provider, ms };
  }

  /**
   * Native variant: takes the layout the native engine computed for this page (same YOLO26s graph and letterbox), so
   * every later `detect` / `peek` of the page finds it.
   */
  adopt(image: ImageData, page: NativePagePart): KoharuLayoutResult | null {
    if (!page.layout || KOHARU_LAYOUT_KIND !== 'yolo26s' || page.width !== image.width || page.height !== image.height) return null;
    const { dets, masks, planes, maskW, maskH } = page.layout;
    const n = dets.length;
    const result = this.fromRaw(image, n, Float32Array.from(dets, (d) => d[1]), dets.map((d) => d[0]),
      Float32Array.from(dets.flatMap((d) => d.slice(2, 6))), masks, maskW, maskH, 'native', page.ms.layout ?? 0);
    result.maskPlanes = planes;
    this.last = { key: pageKey(image), result };
    return result;
  }

  /** Resolves once every layout run queued so far has finished. */
  idle(): Promise<void> {
    return this.queue.then(() => undefined);
  }

  /** Returns the memoised result for this page, if the layout already ran on it. */
  peek(image: ImageData): KoharuLayoutResult | null {
    return this.last && this.last.key === pageKey(image) ? this.last.result : null;
  }

  async release(): Promise<void> {
    await this.model.release();
  }
}

export const koharuLayout = new KoharuLayoutService();

/**
 * Reads a canvas into ImageData (the layout graph takes raw RGBA).
 */
export function canvasImageData(canvas: OffscreenCanvas | HTMLCanvasElement): ImageData {
  const shared = sharedPixelsOfCanvas(canvas);
  if (shared) return shared;
  const ctx = (canvas as any).getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}
