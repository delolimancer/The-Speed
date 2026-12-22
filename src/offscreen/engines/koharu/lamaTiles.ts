/**
 * Koharu surgery (speed): the LaMa tile loop of KoharuLamaInpaintEngine, moved here unchanged so
 * the Koharu ORT worker runs it next to the model. The offscreen main thread then sends the page
 * once and keeps typesetting while every tile is prepared, inferred and written back.
 *
 * Tiles run in order and each reads the pixels earlier tiles wrote (their context can overlap),
 * exactly as before.
 */

export type Box4 = [number, number, number, number]; // left, top, right, bottom (exclusive)
export interface LamaTile { components: number[]; core: Box4; crop: Box4 }

/** The page and the tiles to inpaint. `rgba` is written in place. */
export interface LamaTileJob {
  rgba: Uint8ClampedArray;
  w: number;
  h: number;
  pending: Uint8Array;
  labels: Int32Array;
  tiles: LamaTile[];
  /**
   * Fast variant, hybrid inpainting: a tile whose hole is at least `minThickness` px thick on a
   * background whose mean neighbour difference is at least `minTexture` (0..255 luma) runs on the
   * alternate model (LaMa); every other tile runs on the main one (AOT).
   */
  alt?: { minTexture: number; minThickness: number };
}

/**
 * What decides a tile's model: hole share of the crop, texture of the background ring the model has
 * to continue (mean neighbour luma difference, 0..255, over unmasked pixels within RING px of the
 * hole) and hole thickness (px).
 */
export interface TileStats { hole: number; texture: number; thickness: number }

const RING = 12;

/** Chamfer 3-4 distance (in thirds of a px) from every pixel where `inside` holds to the nearest one where it does not. */
function chamfer(inside: Uint8Array, cw: number, chh: number): Uint16Array {
  const BIG = 60000;
  const d = new Uint16Array(cw * chh);
  for (let y = 0; y < chh; y++) {
    for (let x = 0; x < cw; x++) {
      const o = y * cw + x;
      if (!inside[o]) continue;
      let v = BIG;
      if (x > 0) v = Math.min(v, d[o - 1] + 3);
      if (y > 0) {
        v = Math.min(v, d[o - cw] + 3);
        if (x > 0) v = Math.min(v, d[o - cw - 1] + 4);
        if (x + 1 < cw) v = Math.min(v, d[o - cw + 1] + 4);
      }
      d[o] = v;
    }
  }
  for (let y = chh - 1; y >= 0; y--) {
    for (let x = cw - 1; x >= 0; x--) {
      const o = y * cw + x;
      if (!inside[o]) continue;
      let v = d[o];
      if (x + 1 < cw) v = Math.min(v, d[o + 1] + 3);
      if (y + 1 < chh) {
        v = Math.min(v, d[o + cw] + 3);
        if (x + 1 < cw) v = Math.min(v, d[o + cw + 1] + 4);
        if (x > 0) v = Math.min(v, d[o + cw - 1] + 4);
      }
      d[o] = v;
    }
  }
  return d;
}

/** Measures a tile's crop before it is inpainted. */
export function tileStats(job: LamaTileJob, tile: LamaTile): TileStats {
  const { rgba, w, pending } = job;
  const [cl, ct, cr, cb] = tile.crop;
  const cw = cr - cl;
  const chh = cb - ct;
  const hole = new Uint8Array(cw * chh);
  const open = new Uint8Array(cw * chh);
  let holes = 0;
  for (let y = 0; y < chh; y++) {
    for (let x = 0; x < cw; x++) {
      const o = y * cw + x;
      if (pending[(y + ct) * w + (x + cl)]) {
        hole[o] = 1;
        holes++;
      } else open[o] = 1;
    }
  }
  const inHole = chamfer(hole, cw, chh);
  const toHole = chamfer(open, cw, chh);
  let thick = 0;
  for (let o = 0; o < inHole.length; o++) if (hole[o] && inHole[o] < 60000 && inHole[o] > thick) thick = inHole[o];
  const luma = (x: number, y: number) => {
    const pi = ((y + ct) * w + (x + cl)) * 4;
    return (rgba[pi] * 299 + rgba[pi + 1] * 587 + rgba[pi + 2] * 114) / 1000;
  };
  const ring = (o: number) => open[o] && toHole[o] <= 3 * RING;
  let diff = 0;
  let pairs = 0;
  for (let y = 0; y < chh; y++) {
    for (let x = 0; x < cw; x++) {
      const o = y * cw + x;
      if (!open[o]) continue;
      if (x + 1 < cw && open[o + 1] && (ring(o) || ring(o + 1))) {
        diff += Math.abs(luma(x, y) - luma(x + 1, y));
        pairs++;
      }
      if (y + 1 < chh && open[o + cw] && (ring(o) || ring(o + cw))) {
        diff += Math.abs(luma(x, y) - luma(x, y + 1));
        pairs++;
      }
    }
  }
  return { hole: holes / (cw * chh), texture: pairs ? diff / pairs : 0, thickness: thick / 3 };
}

/** Runs one tile through LaMa: image [1,3,ph,pw] and mask [1,1,ph,pw] in, image planes out. */
export type LamaTileRunner = (img: Float32Array, msk: Float32Array, pw: number, ph: number, useAlt: boolean) =>
  Promise<{ output: Float32Array; provider: string }>;

export function binaryHas(sorted: number[], value: number): boolean {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] === value) return true;
    if (sorted[mid] < value) lo = mid + 1;
    else hi = mid - 1;
  }
  return false;
}

/**
 * Inpaints every tile in order, writing each tile's component pixels into `job.rgba`.
 *
 * @param onTileDone - Called after each tile (the worker reports progress, so a long page on WASM
 *   is not mistaken for a stuck worker).
 * @returns Time spent in model runs and the providers that ran them.
 */
export async function runLamaTiles(job: LamaTileJob, runTile: LamaTileRunner, onTileDone?: () => void): Promise<{ modelMs: number; providers: string[]; altTiles: number; stats: string[] }> {
  const { rgba, w, pending, labels, tiles } = job;
  let modelMs = 0;
  let altTiles = 0;
  const stats: string[] = [];
  const ranOn = new Set<string>();
  for (const tile of tiles) {
    let useAlt = false;
    if (job.alt) {
      const s = tileStats(job, tile);
      useAlt = s.texture >= job.alt.minTexture && s.thickness >= job.alt.minThickness;
      if (useAlt) altTiles++;
      stats.push(`${tile.crop.join(',')} hole ${(100 * s.hole).toFixed(0)}% tex ${s.texture.toFixed(1)} thick ${s.thickness.toFixed(0)}${useAlt ? ' LaMa' : ''}`);
    }
    const [cl, ct, cr, cb] = tile.crop;
    const cw = cr - cl;
    const chh = cb - ct;
    const pw = Math.ceil(cw / 8) * 8;
    const ph = Math.ceil(chh / 8) * 8;
    const plane = pw * ph;
    const img = new Float32Array(3 * plane);
    const msk = new Float32Array(plane);
    const sym = (i: number, n: number) => {
      const p = 2 * n;
      const m = i % p;
      return m < n ? m : p - m - 1;
    };
    for (let y = 0; y < ph; y++) {
      const sy = sym(y, chh) + ct;
      for (let x = 0; x < pw; x++) {
        const sx = sym(x, cw) + cl;
        const pi = sy * w + sx;
        const o = y * pw + x;
        img[o] = rgba[pi * 4] / 255;
        img[plane + o] = rgba[pi * 4 + 1] / 255;
        img[2 * plane + o] = rgba[pi * 4 + 2] / 255;
        msk[o] = pending[pi] ? 1 : 0;
      }
    }
    const tm = performance.now();
    const { output: o, provider } = await runTile(img, msk, pw, ph, useAlt);
    ranOn.add(provider);
    modelMs += performance.now() - tm;
    // Keep-unmasked blend happens implicitly: only this tile's component pixels are written.
    const [kl, kt, kr, kb] = tile.core;
    for (let y = kt; y < kb; y++) {
      for (let x = kl; x < kr; x++) {
        const pi = y * w + x;
        if (!pending[pi]) continue;
        const lab = labels[pi];
        if (!binaryHas(tile.components, lab)) continue;
        const lo = (y - ct) * pw + (x - cl);
        rgba[pi * 4] = Math.trunc(Math.min(1, Math.max(0, o[lo])) * 255);
        rgba[pi * 4 + 1] = Math.trunc(Math.min(1, Math.max(0, o[plane + lo])) * 255);
        rgba[pi * 4 + 2] = Math.trunc(Math.min(1, Math.max(0, o[2 * plane + lo])) * 255);
      }
    }
    onTileDone?.();
  }
  return { modelMs, providers: [...ranOn], altTiles, stats };
}
