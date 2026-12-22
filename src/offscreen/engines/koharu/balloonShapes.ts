/**
 * The shape of every balloon the layout model found: its mask on a small raster, cut free of the tail.
 *
 * Kept apart from the balloon engine so that it can be worked out as soon as the layout is known. The native engine
 * sends the layout about 70 ms before the text; the balloons are then ready when the first line arrives.
 */
import { HeuristicBubbleExtractor } from '../bubble/HeuristicBubbleExtractor';
import { detectionWindow, rasterizeMaskScaled, type KoharuLayoutDetection, type KoharuLayoutResult } from './KoharuLayout';

/** Largest side of the raster a bubble mask is resampled into for tail severing and contours. */
const KOHARU_SHAPE_MAX_DIM = 256;

export interface BalloonPatch {
  /** 1 inside the balloon; shared by every line of the balloon, never modified. */
  mask: Uint8Array;
  pw: number;
  ph: number;
  minX: number;
  minY: number;
  scaleX: number;
  scaleY: number;
  /** The balloon's part around a point of the page, without its tail (memoised per connected part). */
  severAt(pageX: number, pageY: number): ReturnType<typeof HeuristicBubbleExtractor.severTailOnBinaryMask>;
}

const patches = new WeakMap<KoharuLayoutResult, Map<number, BalloonPatch | null>>();

/** The patch of one balloon, worked out once per page; null when the balloon lies outside the page. */
export function balloonPatch(layout: KoharuLayoutResult, det: KoharuLayoutDetection): BalloonPatch | null {
  let page = patches.get(layout);
  if (!page) patches.set(layout, page = new Map());
  const known = page.get(det.maskIndex);
  if (known !== undefined) return known;
  const win = detectionWindow(layout, det);
  let patch: BalloonPatch | null = null;
  if (win.w > 0 && win.h > 0) {
    const s = Math.min(1, KOHARU_SHAPE_MAX_DIM / Math.max(win.w, win.h));
    const pw = Math.max(1, Math.round(win.w * s));
    const ph = Math.max(1, Math.round(win.h * s));
    const scaleX = pw / win.w;
    const scaleY = ph / win.h;
    const mask = rasterizeMaskScaled(layout, det.maskIndex, win.x, win.y, win.w, win.h, pw, ph);
    // One severer per balloon: the erosion does not depend on the line, and the lines of a balloon usually share its
    // eroded component (same result as calling severTailOnBinaryMask per line).
    const sever = HeuristicBubbleExtractor.createTailSeverer(
      mask, pw, ph, Math.max(3, Math.round(14 * ((scaleX + scaleY) / 2))), win.w, win.h, win.x, win.y, scaleX, scaleY, false,
    );
    const cell = (v: number, n: number) => Math.max(0, Math.min(n - 1, Math.round(v)));
    patch = {
      mask, pw, ph, minX: win.x, minY: win.y, scaleX, scaleY,
      severAt: (x, y) => sever(cell((x - win.x) * scaleX, pw), cell((y - win.y) * scaleY, ph)),
    };
  }
  page.set(det.maskIndex, patch);
  return patch;
}

/** Works out every balloon of a page ahead of its text, around the text regions the layout found in them. */
export function prepareBalloons(layout: KoharuLayoutResult): void {
  const centre = (d: KoharuLayoutDetection) => ({ x: d.box.x + d.box.w / 2, y: d.box.y + d.box.h / 2 });
  const texts = layout.detections.filter((d) => d.label === 'text').map(centre);
  for (const det of layout.detections) {
    if (det.label !== 'bubble') continue;
    const patch = balloonPatch(layout, det);
    if (!patch) continue;
    const { x, y, w, h } = det.box;
    const inside = texts.filter((p) => p.x >= x && p.x <= x + w && p.y >= y && p.y <= y + h);
    for (const p of inside.length ? inside : [centre(det)]) patch.severAt(p.x, p.y);
  }
}
