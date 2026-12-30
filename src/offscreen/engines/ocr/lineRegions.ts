import type { OcrBox } from './BaseOcrEngine';

/** A recognised line as the region rules see it: its box and the boxes of its words, left to right. */
export interface LineShape { box: OcrBox; words: OcrBox[]; letters: number }

/** Share of a line that must lie in a region for the line to belong to it (as in OneOcrEngine). */
const REGION_COVERAGE = 0.5;
/** Lines may reach over the border between two columns by this many line heights. */
const COLUMN_TOLERANCE = 0.6;
/** Lines side by side whose centres differ by this many line heights belong to different columns, not to one row. */
const STAGGERED_ROWS = 0.2;

const median = (values: number[]): number => values.slice().sort((a, b) => a - b)[values.length >> 1] ?? 0;

function coverage(box: OcrBox, region: OcrBox): number {
  const ix = Math.min(box.x + box.w, region.x + region.w) - Math.max(box.x, region.x);
  const iy = Math.min(box.y + box.h, region.y + region.h) - Math.max(box.y, region.y);
  return ix > 0 && iy > 0 ? (ix * iy) / Math.max(1e-6, box.w * box.h) : 0;
}

/**
 * Finds the border between two columns of horizontal text in one region.
 *
 * Captions with a stepped frame hold two texts so close to each other that OneOCR reads one line across both, with an
 * ordinary word gap between them ('WEALTH, | "KING OF'). The gap says nothing then; the other lines do: in one column
 * no two lines are side by side, in two columns they are, and their rows do not line up.
 *
 * @returns The x of the border, or null when the region is one column.
 */
export function columnBorder(region: OcrBox, lines: LineShape[]): number | null {
  const inside = lines.filter((line) => coverage(line.box, region) >= REGION_COVERAGE);
  const rows = inside.filter(({ box }) => box.w >= box.h);
  if (rows.length < 5 || rows.length < 0.8 * inside.length) return null; // vertical text is made of columns anyway
  const height = median(rows.map(({ box }) => box.h));
  const tolerance = COLUMN_TOLERANCE * height;
  const borders = rows.flatMap(({ box, words }) => [
    box.x + box.w + 1,
    ...words.slice(1).map((word, i) => (words[i].x + words[i].w + word.x) / 2),
  ]);

  let best: { x: number; cost: number } | null = null;
  for (const x of borders) {
    const left: OcrBox[] = [];
    const right: OcrBox[] = [];
    const across: LineShape[] = [];
    for (const row of rows) {
      const { box } = row;
      const centre = box.x + box.w / 2;
      if (centre < x && box.x + box.w <= x + tolerance) left.push(box);
      else if (centre > x && box.x >= x - tolerance) right.push(box);
      else across.push(row);
    }
    if (left.length < 2 || right.length < 2 || across.length > 1) continue;
    // A line across both columns must have a space at the border, so that it can be cut there.
    if (across.some(({ words }) => !words.some((word, i) => i > 0 && words[i - 1].x + words[i - 1].w <= x && word.x >= x))) continue;
    let staggered = 0;
    for (const a of left) {
      for (const b of right) {
        const overlap = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        if (overlap < 0.4 * Math.min(a.h, b.h)) continue;
        if (Math.abs(a.y + a.h / 2 - (b.y + b.h / 2)) >= STAGGERED_ROWS * height) staggered++;
      }
    }
    if (staggered < 2) continue;
    // Prefer the border that the fewest lines reach over, and by the least.
    const reach = left.reduce((sum, b) => sum + Math.max(0, b.x + b.w - x), 0) + right.reduce((sum, b) => sum + Math.max(0, x - b.x), 0);
    const cost = across.length * height + reach;
    if (!best || cost < best.cost) best = { x, cost };
  }
  return best?.x ?? null;
}

/**
 * Cuts regions that hold two columns.
 *
 * @returns The regions, a cut one replaced by its two columns, and how many were cut.
 */
export function cutColumns(regions: OcrBox[], lines: LineShape[]): { regions: OcrBox[]; cuts: number } {
  let cuts = 0;
  const out = regions.flatMap((region) => {
    const x = columnBorder(region, lines);
    if (x === null) return [region];
    cuts++;
    return [{ ...region, w: x - region.x }, { ...region, x, w: region.x + region.w - x }];
  });
  return { regions: out, cuts };
}

/**
 * Takes a line that directly continues a block of text into the block's region.
 *
 * The last line of a caption is often set larger or slanted ("A GREAT ERA OF / PIRACY!"), so it neither falls into the
 * region the layout model drew nor stacks with the lines above it, and would stay untranslated.
 *
 * @param regions - Regions of the page; grown in place of the returned copies.
 * @param lines - Every line of the page.
 * @param balloons - Balloon boxes: a block inside one takes only lines inside the same balloon.
 * @returns The regions, grown where a line was taken in, and how many lines were.
 */
export function adoptAdjoiningLines(regions: OcrBox[], lines: LineShape[], balloons: OcrBox[]): { regions: OcrBox[]; adopted: number } {
  const out = regions.map((region) => ({ ...region }));
  let adopted = 0;
  for (const line of lines) {
    const { box } = line;
    if (line.letters < 2 || box.w < box.h) continue;
    if (out.some((region) => coverage(box, region) >= REGION_COVERAGE)) continue;
    for (const region of out) {
      const block = lines.filter((other) => other !== line && coverage(other.box, region) >= REGION_COVERAGE).map((other) => other.box);
      if (block.length < 2 || block.some((b) => b.h > 1.5 * b.w)) continue;
      const height = median(block.map((b) => b.h));
      if (box.h < 0.85 * height || box.h > 2.1 * height) continue; // smaller lettering beside a caption is a sound effect
      const x0 = Math.min(...block.map((b) => b.x));
      const x1 = Math.max(...block.map((b) => b.x + b.w));
      const centre = box.x + box.w / 2;
      if (centre < x0 || centre > x1 || box.w > 1.25 * (x1 - x0)) continue;
      const below = box.y - Math.max(...block.map((b) => b.y + b.h));
      const above = Math.min(...block.map((b) => b.y)) - (box.y + box.h);
      const gap = Math.max(below, above);
      if (gap < -0.6 * height || gap > 0.6 * height) continue;
      const balloon = balloons.find((b) => coverage(region, b) >= REGION_COVERAGE);
      if (balloon && coverage(box, balloon) < 0.8) continue;
      const right = Math.max(region.x + region.w, box.x + box.w);
      const bottom = Math.max(region.y + region.h, box.y + box.h);
      region.x = Math.min(region.x, box.x);
      region.y = Math.min(region.y, box.y);
      region.w = right - region.x;
      region.h = bottom - region.y;
      adopted++;
      break;
    }
  }
  return { regions: out, adopted };
}

/**
 * Takes in the lines a balloon's text region left out.
 *
 * The layout model sometimes draws the region around part of a speech only (one column of two, or the last letters).
 * What else was read inside that balloon is speech as well and would stay untranslated beside the translation.
 *
 * @param regions - Text regions of the page.
 * @param lines - Every line of the page.
 * @param balloons - Balloon boxes.
 * @returns The regions, grown over the lines next to them; the lines too far from any (another speech); how many of both.
 */
export function takeInBalloonLines(regions: OcrBox[], lines: LineShape[], balloons: OcrBox[]): { regions: OcrBox[]; apart: OcrBox[]; taken: number } {
  const out = regions.map((region) => ({ ...region }));
  const apart: OcrBox[] = [];
  let taken = 0;
  for (const balloon of balloons) {
    const own = out.filter((region) => coverage(region, balloon) >= REGION_COVERAGE);
    if (own.length === 0) continue; // the lines of such a balloon are kept anyway
    let left = lines.map(({ box }) => box).filter((box) => coverage(box, balloon) >= 0.8);
    for (let again = true; again;) {
      again = false;
      left = left.filter((box) => !out.some((region) => coverage(box, region) >= REGION_COVERAGE));
      for (const box of left) {
        const gap = (region: OcrBox): number => Math.max(
          region.x - (box.x + box.w), box.x - (region.x + region.w), region.y - (box.y + box.h), box.y - (region.y + region.h));
        const nearest = own.reduce((a, b) => (gap(b) < gap(a) ? b : a));
        if (gap(nearest) > Math.min(box.w, box.h)) continue;
        const right = Math.max(nearest.x + nearest.w, box.x + box.w);
        const bottom = Math.max(nearest.y + nearest.h, box.y + box.h);
        nearest.x = Math.min(nearest.x, box.x);
        nearest.y = Math.min(nearest.y, box.y);
        nearest.w = right - nearest.x;
        nearest.h = bottom - nearest.y;
        taken++;
        again = true; // the grown region may reach the next line
        break;
      }
    }
    apart.push(...left);
    taken += left.length;
  }
  return { regions: out, apart, taken };
}

/** Two lines of one block with room for another line between them. */
export interface RowGap { /** Both lines, the part of the page to read again. */ around: OcrBox; /** The room between them. */ gap: OcrBox }

/**
 * Finds places inside a block of horizontal text where a line seems to be missing.
 *
 * OneOCR rejects a line it is not sure of ("NOW / YOU'LL / HAVE TO" came without the middle one). The sentence then
 * lost a word and the page kept it untranslated. Read by itself, that part of the page is recognised.
 *
 * @param lines - Every line of the page.
 * @param regions - Text regions and balloons.
 * @returns The gaps, to be checked for ink and read again.
 */
export function findRowGaps(lines: LineShape[], regions: OcrBox[]): RowGap[] {
  return regions.flatMap((region) => {
    const rows = lines.map(({ box }) => box).filter((box) => coverage(box, region) >= REGION_COVERAGE && box.h > 0);
    if (rows.length < 2 || rows.some((box) => box.h > 1.5 * box.w)) return [];
    const height = median(rows.map((box) => box.h));
    const gaps: RowGap[] = [];
    for (const upper of rows) {
      const under = rows.filter((box) => box !== upper && box.y + box.h / 2 > upper.y + upper.h
        && Math.min(box.x + box.w, upper.x + upper.w) - Math.max(box.x, upper.x) >= 0.4 * Math.min(box.w, upper.w));
      if (under.length === 0) continue;
      const lower = under.reduce((a, b) => (b.y < a.y ? b : a));
      const room = lower.y - (upper.y + upper.h);
      if (room < 0.75 * height || room > 2.5 * height) continue;
      const x0 = Math.min(upper.x, lower.x);
      const x1 = Math.max(upper.x + upper.w, lower.x + lower.w);
      const gap = { x: x0, y: upper.y + upper.h, w: x1 - x0, h: room };
      // Also a line read across two columns fills the row it crosses.
      if (rows.some((box) => box !== upper && box !== lower && (coverage(box, gap) > 0.2 || coverage(gap, box) > 0.3))) continue;
      gaps.push({ gap, around: { x: x0, y: upper.y, w: x1 - x0, h: lower.y + lower.h - upper.y } });
    }
    return gaps;
  });
}

/**
 * Whether something is drawn in a part of the page: letters cover a few per cent of it, paper none, artwork most.
 *
 * @param image - Page pixels.
 * @param box - Part to look at; its outer tenth is ignored (tails of the letters above and below).
 */
export function hasInk(image: { width: number; height: number; data: Uint8ClampedArray }, box: OcrBox): boolean {
  const x0 = Math.max(0, Math.round(box.x));
  const x1 = Math.min(image.width, Math.round(box.x + box.w));
  const y0 = Math.max(0, Math.round(box.y + 0.1 * box.h));
  const y1 = Math.min(image.height, Math.round(box.y + 0.9 * box.h));
  const values: number[] = [];
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * image.width + x) * 4;
      values.push((image.data[i] * 77 + image.data[i + 1] * 150 + image.data[i + 2] * 29) >> 8);
    }
  }
  if (values.length === 0) return false;
  const paper = median(values);
  const ink = values.filter((v) => Math.abs(v - paper) > 80).length / values.length;
  return ink >= 0.02 && ink <= 0.5;
}
