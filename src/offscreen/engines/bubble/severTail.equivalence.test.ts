import { describe, expect, it } from 'vitest';
import { HeuristicBubbleExtractor } from './HeuristicBubbleExtractor';

type NaiveResult = { carrier: { x: number; y: number; w: number; h: number }; eroded: Uint8Array; reconstructed: Uint8Array };

/** The original brute-force implementation, kept as the reference. */
function naiveSever(
    mask: Uint8Array,
    patchW: number,
    patchH: number,
    textCenterX: number,
    textCenterY: number,
    rErode: number,
    origPatchW: number,
    origPatchH: number,
    minX: number,
    minY: number,
    scaleX: number,
    scaleY: number,
    leakGuard: boolean = true
  ): NaiveResult | null {
    if (patchW <= 0 || patchH <= 0 || rErode <= 0) return null;

    const rSq = rErode * rErode;
    const eroded = new Uint8Array(patchW * patchH);

    // 1. Disk erosion
    for (let py = rErode; py < patchH - rErode; py++) {
      for (let px = rErode; px < patchW - rErode; px++) {
        if (mask[py * patchW + px] === 0) continue;

        let fits = true;
        for (let dy = -rErode; dy <= rErode; dy++) {
          const dySq = dy * dy;
          for (let dx = -rErode; dx <= rErode; dx++) {
            if (dx * dx + dySq <= rSq) {
              const nx = px + dx;
              const ny = py + dy;
              if (mask[ny * patchW + nx] === 0) {
                fits = false;
                break;
              }
            }
          }
          if (!fits) break;
        }

        if (fits) {
          eroded[py * patchW + px] = 1;
        }
      }
    }

    // 2. Find seed point near text center in eroded mask
    let seedX = -1;
    let seedY = -1;

    if (eroded[textCenterY * patchW + textCenterX] === 1) {
      seedX = textCenterX;
      seedY = textCenterY;
    } else {
      let minDist = Infinity;
      for (let py = 0; py < patchH; py++) {
        for (let px = 0; px < patchW; px++) {
          if (eroded[py * patchW + px] === 1) {
            const dist = (px - textCenterX) ** 2 + (py - textCenterY) ** 2;
            if (dist < minDist) {
              minDist = dist;
              seedX = px;
              seedY = py;
            }
          }
        }
      }
    }

    if (seedX === -1 || seedY === -1) {
      return null;
    }

    // 3. BFS flood fill on connected component of eroded mask
    const visited = new Uint8Array(patchW * patchH);
    const queueX: number[] = [seedX];
    const queueY: number[] = [seedY];
    let qHead = 0;
    visited[seedY * patchW + seedX] = 1;

    const componentX: number[] = [];
    const componentY: number[] = [];

    while (qHead < queueX.length) {
      const cx = queueX[qHead];
      const cy = queueY[qHead];
      qHead++;
      componentX.push(cx);
      componentY.push(cy);

      const neighbors = [
        [cx - 1, cy],
        [cx + 1, cy],
        [cx, cy - 1],
        [cx, cy + 1]
      ];

      for (const [nx, ny] of neighbors) {
        if (nx >= 0 && nx < patchW && ny >= 0 && ny < patchH) {
          const idx = ny * patchW + nx;
          if (eroded[idx] === 1 && visited[idx] === 0) {
            visited[idx] = 1;
            queueX.push(nx);
            queueY.push(ny);
          }
        }
      }
    }

    if (componentX.length === 0) {
      return null;
    }

    // 4. Dilate connected component by rErode bounded by original mask
    const reconstructed = new Uint8Array(patchW * patchH);
    for (let i = 0; i < componentX.length; i++) {
      const cx = componentX[i];
      const cy = componentY[i];

      for (let dy = -rErode; dy <= rErode; dy++) {
        const dySq = dy * dy;
        for (let dx = -rErode; dx <= rErode; dx++) {
          if (dx * dx + dySq <= rSq) {
            const nx = cx + dx;
            const ny = cy + dy;
            if (nx >= 0 && nx < patchW && ny >= 0 && ny < patchH) {
              const idx = ny * patchW + nx;
              if (mask[idx] === 1) {
                reconstructed[idx] = 1;
              }
            }
          }
        }
      }
    }

    // 5. Extract bounding box of reconstructed carrier
    let minPx = patchW;
    let maxPx = 0;
    let minPy = patchH;
    let maxPy = 0;

    for (let py = 0; py < patchH; py++) {
      for (let px = 0; px < patchW; px++) {
        if (reconstructed[py * patchW + px] === 1) {
          if (px < minPx) minPx = px;
          if (px > maxPx) maxPx = px;
          if (py < minPy) minPy = py;
          if (py > maxPy) maxPy = py;
        }
      }
    }

    if (minPx > maxPx || minPy > maxPy) {
      return null;
    }

    // Scale coordinates back to original image space
    const carrierX = Math.round(minX + minPx / scaleX);
    const carrierY = Math.round(minY + minPy / scaleY);
    const carrierW = Math.round((maxPx - minPx + 1) / scaleX);
    const carrierH = Math.round((maxPy - minPy + 1) / scaleY);

    if (leakGuard && carrierW >= origPatchW * 0.96 && carrierH >= origPatchH * 0.96) {
      return null;
    }

    return {
      carrier: { x: carrierX, y: carrierY, w: carrierW, h: carrierH },
      eroded,
      reconstructed,
    };
  }


/** Deterministic PRNG (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Random balloons: a few ellipses (some joined by thin tails), holes and speckle noise. */
function randomMask(rand: () => number, w: number, h: number): Uint8Array {
  const m = new Uint8Array(w * h);
  const blobs = 1 + Math.floor(rand() * 3);
  const centers: [number, number][] = [];
  for (let b = 0; b < blobs; b++) {
    const cx = rand() * w, cy = rand() * h, rx = 4 + rand() * w * 0.4, ry = 4 + rand() * h * 0.4;
    centers.push([cx, cy]);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1) m[y * w + x] = 1;
    }
  }
  for (let i = 1; i < centers.length; i++) {
    const [x0, y0] = centers[i - 1], [x1, y1] = centers[i];
    const thick = 1 + Math.floor(rand() * 6);
    for (let t = 0; t <= 200; t++) {
      const x = Math.round(x0 + (x1 - x0) * t / 200), y = Math.round(y0 + (y1 - y0) * t / 200);
      for (let dy = -thick; dy <= thick; dy++) for (let dx = -thick; dx <= thick; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx >= 0 && xx < w && yy >= 0 && yy < h) m[yy * w + xx] = 1;
      }
    }
  }
  const noise = rand() * 0.02;
  for (let i = 0; i < m.length; i++) if (rand() < noise) m[i] ^= 1;
  return m;
}

describe('severTailOnBinaryMask (fast) matches the brute-force original bit for bit', () => {
  it('on random balloons, radii and text centers, including a reused severer', () => {
    const rand = rng(20261221);
    let compared = 0;
    let carriers = 0;
    for (let trial = 0; trial < 120; trial++) {
      const w = 8 + Math.floor(rand() * 120);
      const h = 8 + Math.floor(rand() * 120);
      const mask = randomMask(rand, w, h);
      const r = 1 + Math.floor(rand() * 16);
      const leakGuard = rand() < 0.5;
      const origW = Math.round(w * (1 + rand() * 3));
      const origH = Math.round(h * (1 + rand() * 3));
      const minX = Math.floor(rand() * 500), minY = Math.floor(rand() * 500);
      const sx = w / origW, sy = h / origH;
      const sever = HeuristicBubbleExtractor.createTailSeverer(mask, w, h, r, origW, origH, minX, minY, sx, sy, leakGuard);
      for (let k = 0; k < 6; k++) {
        const cx = Math.floor(rand() * w), cy = Math.floor(rand() * h);
        const want = naiveSever(mask, w, h, cx, cy, r, origW, origH, minX, minY, sx, sy, leakGuard);
        const fresh = HeuristicBubbleExtractor.severTailOnBinaryMask(mask, w, h, cx, cy, r, origW, origH, minX, minY, sx, sy, leakGuard);
        const reused = sever(cx, cy);
        for (const got of [fresh, reused]) {
          if (want === null) {
            expect(got).toBeNull();
          } else {
            expect(got).not.toBeNull();
            expect(got!.carrier).toEqual(want.carrier);
            expect(Buffer.from(got!.eroded).equals(Buffer.from(want.eroded))).toBe(true);
            expect(Buffer.from(got!.reconstructed).equals(Buffer.from(want.reconstructed))).toBe(true);
          }
        }
        compared++;
        if (want) carriers++;
      }
    }
    expect(compared).toBe(720);
    // Most cases must produce a carrier, or the comparison proves little.
    expect(carriers).toBeGreaterThan(300);
  });
});
