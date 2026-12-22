/**
 * Koharu surgery: text removal with mayocream/lama-manga (Big-LaMa, FFC ResNet) following Koharu's
 * pipeline (crates/koharu-pipeline/src/stages/inpainting.rs, detection.rs; koharu-ml/src/lama):
 *
 * 1. Text mask = the Koharu layout model's "text" instance masks (onomatopoeia excluded), each
 *    projected to the page, then dilated by r and closed by r (L2), r = round(max(W, H) / 1024 * 6).
 *    Only text regions that hold a line Lat is going to repaint are used, and every such line's
 *    own polygon is added to the mask (lines outside every region rely on it alone).
 * 2. Bubbles whose non-text interior is uniform are filled with its median colour, no model run
 *    (BallonsTranslator / Koharu flat fill: >= 16 samples 3 px inside the edge, every channel's
 *    deviation around the median < 10, or < 7 when the channels disagree).
 * 3. The remaining mask is split into connected components grouped into tiles of at most 512 px
 *    (larger components are cut into 512 px cores), each run with 128 px of context, padded to a
 *    multiple of 8 by symmetric reflection; only the tile's own component pixels are written back.
 *
 * The ONNX model (tools/koharu-convert/export_lama.py) replaces torch.fft with exact real-DFT matrix
 * products so it runs on the WebGPU execution provider; it matches torch.fft to 5e-6.
 */
import type { IInpaintEngine, Point2D } from './BaseInpaintEngine';
import { encodeCanvasPng } from '../../utils/pngEncoder';
import type { Box4, LamaTile } from '../koharu/lamaTiles';
import { koharuLayout, detectionWindow, rasterizeMask, KOHARU_LAYOUT_TEXT_MASKS, type KoharuLayoutResult } from '../koharu/KoharuLayout';
import { KoharuModel, KoharuTensor, requestedKoharuProvider, type KoharuProvider } from '../koharu/koharuOrt';

/**
 * VITE_KOHARU_INPAINT=aot (the default) swaps mayocream/lama-manga for mayocream/aot-inpainting
 * (manga-image-translator AOT, 23 MB; tools/koharu-convert/export_aot.py), same tile loop and graph contract.
 */
const INPAINT_ENV = ((import.meta as any).env ?? {}).VITE_KOHARU_INPAINT as string | undefined;
const KOHARU_INPAINT_KIND = INPAINT_ENV === 'lama' ? 'lama' : 'aot';
/** VITE_KOHARU_INPAINT=aot32 keeps the fp32 AOT graph; the default AOT graph is fp16 (export_aot.py --fp16). */
export const KOHARU_LAMA_MODEL_PATH = KOHARU_INPAINT_KIND === 'lama'
  ? 'koharu/lama-manga.onnx'
  : INPAINT_ENV === 'aot32' ? 'koharu/aot-inpainting.onnx' : 'koharu/aot-inpainting-fp16.onnx';
const TILE_SIZE = 512;
const TILE_CONTEXT = 128;
const UNIFORM_BACKGROUND_MIN_PIXELS = 16;
const FLAT_FILL_EDGE_MARGIN = 3;
/** Share of a line's box that must fall inside a text region box for the region's mask to stand for it. */
const LINE_IN_REGION_COVERAGE = 0.5;


// ---------- binary morphology with exact Euclidean distances ----------

const INF = 1e20;

/** 1-D squared distance transform (Felzenszwalb & Huttenlocher). */
function dt1d(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dq = q - v[k];
    d[q] = dq * dq + f[v[k]];
  }
}

/** Squared Euclidean distance from every pixel to the nearest pixel where `isTarget` holds. */
function squaredDistanceTo(mask: Uint8Array, w: number, h: number, targetValue: 0 | 1): Float64Array {
  const out = new Float64Array(w * h);
  const n = Math.max(w, h);
  const f = new Float64Array(n);
  const d = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = mask[y * w + x] === targetValue ? 0 : INF;
    dt1d(f, h, d, v, z);
    for (let y = 0; y < h; y++) out[y * w + x] = d[y];
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = out[y * w + x];
    dt1d(f, w, d, v, z);
    for (let x = 0; x < w; x++) out[y * w + x] = d[x];
  }
  return out;
}

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const dist = squaredDistanceTo(mask, w, h, 1);
  const out = new Uint8Array(w * h);
  const r2 = r * r;
  for (let i = 0; i < out.length; i++) out[i] = dist[i] <= r2 ? 1 : 0;
  return out;
}

function erode(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const dist = squaredDistanceTo(mask, w, h, 0);
  const out = new Uint8Array(w * h);
  const r2 = r * r;
  // Outside the raster counts as unset, like a full-page erosion at the page edge.
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const edge = Math.min(x + 1, y + 1, w - x, h - y);
      out[i] = mask[i] && dist[i] > r2 && edge * edge > r2 ? 1 : 0;
    }
  }
  return out;
}

// ---------- geometry helpers ----------

function polygonBox(poly: Point2D[]) {
  const xs = poly.map((p) => p.x);
  const ys = poly.map((p) => p.y);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function coverage(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }): number {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return (ix * iy) / Math.max(1e-6, a.w * a.h);
}

function fillPolygon(target: Uint8Array, w: number, h: number, poly: Point2D[]): void {
  if (poly.length < 3) return;
  const box = polygonBox(poly);
  const y0 = Math.max(0, Math.floor(box.y));
  const y1 = Math.min(h - 1, Math.ceil(box.y + box.h));
  for (let y = y0; y <= y1; y++) {
    const py = y + 0.5;
    const xs: number[] = [];
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const a = poly[i];
      const b = poly[j];
      if ((a.y > py) !== (b.y > py)) xs.push(((b.x - a.x) * (py - a.y)) / (b.y - a.y) + a.x);
    }
    xs.sort((p, q) => p - q);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xa = Math.max(0, Math.ceil(xs[k] - 0.5));
      const xb = Math.min(w - 1, Math.floor(xs[k + 1] - 0.5));
      for (let x = xa; x <= xb; x++) target[y * w + x] = 1;
    }
  }
}

function expandBounds([l, t, r, b]: Box4, radius: number, w: number, h: number): Box4 {
  return [Math.max(0, l - radius), Math.max(0, t - radius), Math.min(w, r + radius), Math.min(h, b + radius)];
}

function rectanglesTouch(a: Box4, b: Box4): boolean {
  return a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
}

// ---------- Koharu text mask ----------

interface StampedMask { bounds: Box4; pixels: Uint8Array<ArrayBufferLike> } // pixels cover `bounds`

/** detection.rs closed_mask_for: per interaction group, stamp, dilate(r), close(r). */
function closedTextMask(stamps: StampedMask[], w: number, h: number, radius: number): Uint8Array {
  const out = new Uint8Array(w * h);
  if (stamps.length === 0) return out;
  const parents = stamps.map((_, i) => i);
  const find = (i: number): number => (parents[i] === i ? i : (parents[i] = find(parents[i])));
  const interaction = radius * 2;
  for (let i = 0; i < stamps.length; i++) {
    for (let j = i + 1; j < stamps.length; j++) {
      if (rectanglesTouch(expandBounds(stamps[i].bounds, interaction, w, h), expandBounds(stamps[j].bounds, interaction, w, h))) {
        parents[find(i)] = find(j);
      }
    }
  }
  const groups = new Map<number, number[]>();
  stamps.forEach((_, i) => {
    const root = find(i);
    groups.set(root, [...(groups.get(root) ?? []), i]);
  });
  for (const members of groups.values()) {
    let bounds = stamps[members[0]].bounds;
    for (const m of members.slice(1)) {
      const b = stamps[m].bounds;
      bounds = [Math.min(bounds[0], b[0]), Math.min(bounds[1], b[1]), Math.max(bounds[2], b[2]), Math.max(bounds[3], b[3])];
    }
    const [l, t, r, b] = expandBounds(bounds, radius * 3, w, h);
    const lw = r - l;
    const lh = b - t;
    if (lw <= 0 || lh <= 0) continue;
    let local: Uint8Array = new Uint8Array(lw * lh);
    for (const m of members) {
      const s = stamps[m];
      const sw = s.bounds[2] - s.bounds[0];
      for (let y = s.bounds[1]; y < s.bounds[3]; y++) {
        for (let x = s.bounds[0]; x < s.bounds[2]; x++) {
          if (s.pixels[(y - s.bounds[1]) * sw + (x - s.bounds[0])]) local[(y - t) * lw + (x - l)] = 1;
        }
      }
    }
    local = dilate(local, lw, lh, radius);
    local = erode(dilate(local, lw, lh, radius), lw, lh, radius);
    for (let y = 0; y < lh; y++) {
      for (let x = 0; x < lw; x++) if (local[y * lw + x]) out[(y + t) * w + (x + l)] = 1;
    }
  }
  return out;
}

// ---------- tiles (inpainting.rs inpaint_tiles) ----------

type Tile = LamaTile;

function connectedComponents(mask: Uint8Array, w: number, h: number): { labels: Int32Array; bounds: Box4[] } {
  const labels = new Int32Array(w * h);
  const bounds: Box4[] = [[0, 0, 0, 0]];
  const stack: number[] = [];
  let next = 0;
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start]) continue;
    next++;
    labels[start] = next;
    stack.push(start);
    let [l, t, r, b] = [w, h, 0, 0];
    while (stack.length) {
      const i = stack.pop()!;
      const x = i % w;
      const y = (i - x) / w;
      if (x < l) l = x;
      if (y < t) t = y;
      if (x + 1 > r) r = x + 1;
      if (y + 1 > b) b = y + 1;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const j = ny * w + nx;
          if (mask[j] && !labels[j]) {
            labels[j] = next;
            stack.push(j);
          }
        }
      }
    }
    bounds.push([l, t, r, b]);
  }
  return { labels, bounds };
}

function area([l, t, r, b]: Box4): number {
  return (r - l) * (b - t);
}

function inpaintTiles(mask: Uint8Array, w: number, h: number): { labels: Int32Array; tiles: Tile[] } {
  const { labels, bounds } = connectedComponents(mask, w, h);
  const bounded: Tile[] = [];
  const split: Tile[] = [];
  for (let label = 1; label < bounds.length; label++) {
    const cb = bounds[label];
    const [left, top, right, bottom] = cb;
    if (right - left <= TILE_SIZE && bottom - top <= TILE_SIZE) {
      let best: { growth: number; index: number; box: Box4 } | null = null;
      bounded.forEach((tile, index) => {
        const u: Box4 = [Math.min(tile.core[0], cb[0]), Math.min(tile.core[1], cb[1]), Math.max(tile.core[2], cb[2]), Math.max(tile.core[3], cb[3])];
        if (u[2] - u[0] <= TILE_SIZE && u[3] - u[1] <= TILE_SIZE) {
          const growth = area(u) - area(tile.core);
          if (!best || growth < best.growth) best = { growth, index, box: u };
        }
      });
      if (best) {
        const b = best as { growth: number; index: number; box: Box4 };
        const tile = bounded[b.index];
        tile.components.push(label);
        tile.core = b.box;
        tile.crop = expandBounds(b.box, TILE_CONTEXT, w, h);
      } else {
        bounded.push({ components: [label], core: cb, crop: expandBounds(cb, TILE_CONTEXT, w, h) });
      }
      continue;
    }
    for (let ct = top; ct < bottom; ct = Math.min(ct + TILE_SIZE, bottom)) {
      const cbm = Math.min(ct + TILE_SIZE, bottom);
      for (let cl = left; cl < right; cl = Math.min(cl + TILE_SIZE, right)) {
        const cr = Math.min(cl + TILE_SIZE, right);
        let [ol, ot, or, ob] = [cr, cbm, 0, 0];
        for (let y = ct; y < cbm; y++) {
          for (let x = cl; x < cr; x++) {
            if (labels[y * w + x] === label) {
              if (x < ol) ol = x;
              if (y < ot) ot = y;
              if (x + 1 > or) or = x + 1;
              if (y + 1 > ob) ob = y + 1;
            }
          }
        }
        if (or > ol && ob > ot) split.push({ components: [label], core: [cl, ct, cr, cbm], crop: expandBounds([ol, ot, or, ob], TILE_CONTEXT, w, h) });
      }
    }
  }
  const tiles = [...bounded, ...split];
  for (const t of tiles) t.components.sort((a, b) => a - b);
  tiles.sort((a, b) => a.core[1] - b.core[1] || a.core[0] - b.core[0] || a.core[3] - b.core[3] || a.core[2] - b.core[2]);
  return { labels, tiles };
}

// ---------- flat fill (inpainting.rs fill_uniform_regions / uniform_region_color) ----------

function median(values: number[]): number {
  values.sort((a, b) => a - b);
  const m = values.length >> 1;
  return values.length % 2 === 0 ? Math.floor((values[m - 1] + values[m]) / 2) : values[m];
}

function stdAround(values: number[], center: number): number {
  let s = 0;
  for (const v of values) s += (v - center) * (v - center);
  return Math.sqrt(s / values.length);
}

function fillUniformBubbles(rgba: Uint8ClampedArray, w: number, _h: number, pending: Uint8Array, textMask: Uint8Array, layout: KoharuLayoutResult): number {
  let filled = 0;
  for (const det of layout.detections) {
    if (det.label !== 'bubble') continue;
    const win = detectionWindow(layout, det, 2);
    if (win.w <= 0 || win.h <= 0) continue;
    const inside = rasterizeMask(layout, det.maskIndex, win.x, win.y, win.w, win.h);
    // Pixels at least FLAT_FILL_EDGE_MARGIN inside the bubble outline.
    const edgeDist = squaredDistanceTo(inside, win.w, win.h, 0);
    const targets: number[] = [];
    const ch: number[][] = [[], [], []];
    for (let y = 0; y < win.h; y++) {
      for (let x = 0; x < win.w; x++) {
        const li = y * win.w + x;
        if (!inside[li]) continue;
        const pi = (y + win.y) * w + (x + win.x);
        if (pending[pi]) {
          if (textMask[pi]) targets.push(pi);
          continue;
        }
        if (edgeDist[li] < FLAT_FILL_EDGE_MARGIN * FLAT_FILL_EDGE_MARGIN) continue;
        ch[0].push(rgba[pi * 4]);
        ch[1].push(rgba[pi * 4 + 1]);
        ch[2].push(rgba[pi * 4 + 2]);
      }
    }
    if (targets.length === 0 || ch[0].length < UNIFORM_BACKGROUND_MIN_PIXELS) continue;
    const med = ch.map((c) => median(c.slice()));
    const dev = ch.map((c, i) => stdAround(c, med[i]));
    const mean = (dev[0] + dev[1] + dev[2]) / 3;
    const spread = Math.sqrt(dev.reduce((s, d) => s + (d - mean) * (d - mean), 0) / 3);
    const threshold = spread > 1 ? 7 : 10;
    if (Math.max(...dev) >= threshold) continue;
    for (const pi of targets) {
      rgba[pi * 4] = med[0];
      rgba[pi * 4 + 1] = med[1];
      rgba[pi * 4 + 2] = med[2];
      pending[pi] = 0;
    }
    filled++;
  }
  return filled;
}

// ---------- engine ----------

/** One LaMa session for every engine instance and for the warm-up. */
const koharuLamaModel = new KoharuModel(KOHARU_LAMA_MODEL_PATH, KOHARU_INPAINT_KIND === 'lama' ? '[KoharuLama]' : '[KoharuAot]');

/**
 * Fast variant, hybrid inpainting (default with AOT; VITE_KOHARU_INPAINT_HYBRID=0 turns it off):
 * AOT fills thin holes and plain backgrounds well, but a thick hole on screentone or drawn
 * background comes out as a grey (sometimes tinted) smear, where LaMa rebuilds the pattern. Those
 * tiles run on LaMa (lamaTiles.ts tileStats).
 */
const HYBRID_ENV = (import.meta as any).env ?? {};
const KOHARU_HYBRID = KOHARU_INPAINT_KIND === 'aot' && HYBRID_ENV.VITE_KOHARU_INPAINT_HYBRID !== '0';
const KOHARU_HYBRID_RULE = {
  minTexture: Number(HYBRID_ENV.VITE_KOHARU_HYBRID_TEX ?? 21),
  minThickness: Number(HYBRID_ENV.VITE_KOHARU_HYBRID_THICK ?? 20),
};
const koharuLamaAltModel = KOHARU_HYBRID ? new KoharuModel('koharu/lama-manga.onnx', '[KoharuLama]') : null;

/** Reads the LaMa model file into memory, so its session can start as soon as the GPU is free. */
export function prefetchKoharuLama(): void {
  koharuLamaModel.prefetch();
  koharuLamaAltModel?.prefetch();
}

/**
 * Loads LaMa and runs it once on a blank 512 px tile (the usual tile size), so the first page
 * does not pay for session creation and shader compilation.
 */
export async function warmKoharuLama(provider: KoharuProvider): Promise<void> {
  for (const model of [koharuLamaModel, koharuLamaAltModel]) {
    if (!model || model.loadedProvider) continue;
    await model.ensure(provider);
    const n = 512;
    const feeds = {
      image: new KoharuTensor('float32', new Float32Array(3 * n * n), [1, 3, n, n]),
      mask: new KoharuTensor('float32', new Float32Array(n * n), [1, 1, n, n]),
    };
    const { out } = await model.run(feeds, provider);
    for (const tensor of Object.values(out) as any[]) tensor?.dispose?.();
  }
}

export class KoharuLamaInpaintEngine implements IInpaintEngine {
  private readonly model = koharuLamaModel;

  async init(): Promise<void> {
    const provider = await requestedKoharuProvider('inpaint');
    await this.model.ensure(provider);
    await koharuLamaAltModel?.ensure(provider);
  }

  async isProviderCurrent(): Promise<boolean> {
    // The model picks WebGPU or WASM on every run from the current toggles.
    return true;
  }

  async inpaint(imageBuffer: ArrayBuffer, maskPolygons: Point2D[][]): Promise<ArrayBuffer> {
    if (!maskPolygons || maskPolygons.length === 0) return imageBuffer;
    const requested = await requestedKoharuProvider('inpaint');
    const t0 = performance.now();
    const bitmap = await createImageBitmap(new Blob([imageBuffer]));
    const w = bitmap.width;
    const h = bitmap.height;
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const image = ctx.getImageData(0, 0, w, h);
    const rgba = image.data;

    const layout = await koharuLayout.detect(image, await requestedKoharuProvider('bubble'));
    const radius = Math.min(255, Math.max(1, Math.round((Math.max(w, h) / 1024) * 6)));

    // 1. Text mask from the layout text instances that hold a line to repaint.
    const textDets = KOHARU_LAYOUT_TEXT_MASKS ? layout.detections.filter((d) => d.label === 'text') : [];
    const used = new Set<number>();
    const orphanPolygons: Point2D[][] = [];
    for (const poly of maskPolygons) {
      if (!poly || poly.length < 3) continue;
      const box = polygonBox(poly);
      let hit = false;
      textDets.forEach((d, i) => {
        if (coverage(box, { x: d.box.x - 4, y: d.box.y - 4, w: d.box.w + 8, h: d.box.h + 8 }) >= LINE_IN_REGION_COVERAGE) {
          used.add(i);
          hit = true;
        }
      });
      if (!hit) orphanPolygons.push(poly);
    }
    const stamps: StampedMask[] = [];
    for (const i of used) {
      const det = textDets[i];
      const win = detectionWindow(layout, det);
      if (win.w <= 0 || win.h <= 0) continue;
      stamps.push({ bounds: [win.x, win.y, win.x + win.w, win.y + win.h], pixels: rasterizeMask(layout, det.maskIndex, win.x, win.y, win.w, win.h) });
    }
    // Every line Lat repaints is erased: its own polygon joins the region masks, so a line that
    // runs past its layout region (long credits, ruby) leaves no remnant.
    for (const poly of maskPolygons) {
      if (!poly || poly.length < 3) continue;
      const b = polygonBox(poly);
      const bounds: Box4 = [Math.max(0, Math.floor(b.x)), Math.max(0, Math.floor(b.y)), Math.min(w, Math.ceil(b.x + b.w) + 1), Math.min(h, Math.ceil(b.y + b.h) + 1)];
      const bw = bounds[2] - bounds[0];
      const bh = bounds[3] - bounds[1];
      if (bw <= 0 || bh <= 0) continue;
      const local = new Uint8Array(bw * bh);
      fillPolygon(local, bw, bh, poly.map((p) => ({ x: p.x - bounds[0], y: p.y - bounds[1] })));
      stamps.push({ bounds, pixels: local });
    }
    const textMask = closedTextMask(stamps, w, h, radius);
    const pending = textMask.slice();

    // 2. Uniform bubbles: flat colour, no model.
    const flat = fillUniformBubbles(rgba, w, h, pending, textMask, layout);

    // 3. Model tiles over what is left.
    const { labels, tiles } = inpaintTiles(pending, w, h);
    // The tile loop runs in the Koharu ORT worker (lamaTiles.ts), so this thread stays free.
    let modelMs = 0;
    let altTiles = 0;
    const ranOn = new Set<string>();
    if (tiles.length > 0) {
      const job = { rgba, w, h, pending, labels, tiles, alt: koharuLamaAltModel ? KOHARU_HYBRID_RULE : undefined };
      const done = await this.model.runLamaTiles(job, requested, koharuLamaAltModel);
      if (done.rgba !== rgba) rgba.set(done.rgba);
      modelMs = done.modelMs;
      altTiles = done.altTiles ?? 0;
      for (const provider of done.providers) ranOn.add(provider);
      if (done.stats?.length) console.log(`[KoharuLama] tiles: ${done.stats.join(' | ')}`);
    }

    ctx.putImageData(image, 0, 0);
    const blob = await encodeCanvasPng(canvas);
    console.log(`[KoharuLama] ${maskPolygons.length} line(s) -> ${used.size} text region(s) + ${orphanPolygons.length} line(s) outside regions, r=${radius}; ` +
      `${flat} flat bubble(s), ${tiles.length} model tile(s)${koharuLamaAltModel ? `, ${altTiles} on LaMa` : ''} (${modelMs.toFixed(0)} ms model, ${[...ranOn].join('+') || 'no model run'}); total ${(performance.now() - t0).toFixed(0)} ms.`);
    return blob.arrayBuffer();
  }

  async destroy(): Promise<void> {
    await this.model.release();
    await koharuLamaAltModel?.release();
  }
}

