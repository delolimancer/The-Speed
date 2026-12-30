/**
 * Speeches that lie across the cut between two pictures of a strip.
 *
 * Long strips are cut into pictures of equal height without regard to what is drawn there. Read picture by picture, a
 * speech on the cut is half a sentence or half a line of letters. The end of one picture and the start of the next are
 * therefore put together, only the speeches across the cut are translated there, and both pictures get their part of
 * the one result: the halves always fit, whichever page is translated first.
 */
import type { OcrBox } from '../engines/ocr/BaseOcrEngine';

export type Side = 'above' | 'below';

type Pixels = { width: number; height: number; data: Uint8ClampedArray };

/** Darkest and lightest pixel of a row this close: nothing crosses the cut there. */
const PLAIN_RANGE = 32;
/** A pixel this far from the paper of its row is drawn on. */
const DRAWN = 40;
/** Two rows show the same drawing when this share of what is drawn goes on in the other. */
const SAME_DRAWING = 0.5;
/** How far the joined picture reaches to both sides of the cut at first, in widths of the strip. */
const FIRST_REACH = 0.6;
/** A speech ending this close to the outer edge of the joined picture may go on beyond it. */
const OUTER_MARGIN = 0.05;
/** Boxes reach a little beyond their letters: this much across the cut is not yet a cut speech. */
const ACROSS_PX = 2;

function row(image: Pixels, y: number): Uint8Array {
  const out = new Uint8Array(image.width);
  for (let x = 0, i = y * image.width * 4; x < image.width; x++, i += 4) {
    out[x] = (image.data[i] * 77 + image.data[i + 1] * 150 + image.data[i + 2] * 29) >> 8;
  }
  return out;
}

/** The outermost row of a page on one side. */
export const edgeRow = (image: Pixels, side: Side): Uint8Array => row(image, side === 'above' ? 0 : image.height - 1);

/** Whether a row is blank paper or one flat colour: most strips are cut there on purpose. */
export function isPlain(values: Uint8Array): boolean {
  let low = 255;
  let high = 0;
  for (const value of values) {
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return high - low <= PLAIN_RANGE;
}

/** Whether the drawing goes on from the last row of one picture into the first row of the next. */
export function goesOn(upper: Uint8Array, lower: Uint8Array): boolean {
  if (upper.length !== lower.length) return false;
  const median = (values: Uint8Array): number => values.slice().sort()[values.length >> 1];
  let drawn = 0;
  let same = 0;
  const compare = (a: Uint8Array, b: Uint8Array): void => {
    const paper = median(a);
    for (let x = 0; x < a.length; x++) {
      if (Math.abs(a[x] - paper) <= DRAWN) continue;
      drawn++;
      // Slanted strokes move a little from one row to the next.
      const near = Math.min(Math.abs(a[x] - b[x]), Math.abs(a[x] - (b[x - 2] ?? b[x])), Math.abs(a[x] - (b[x + 2] ?? b[x])));
      if (near <= 1.5 * DRAWN) same++;
    }
  };
  compare(upper, lower);
  compare(lower, upper);
  return drawn > 0 && same >= SAME_DRAWING * drawn;
}

/** How much of both pictures to put together, one attempt after the other. */
export function reaches(width: number, upperHeight: number, lowerHeight: number): { up: number; down: number }[] {
  const out: { up: number; down: number }[] = [];
  for (let reach = Math.round(FIRST_REACH * width); out.length < 3; reach *= 2) {
    const next = { up: Math.min(reach, upperHeight), down: Math.min(reach, lowerHeight) };
    const last = out[out.length - 1];
    if (last && last.up === next.up && last.down === next.down) break;
    out.push(next);
  }
  return out;
}

export const isAcross = (box: OcrBox, cut: number): boolean => box.y < cut - ACROSS_PX && box.y + box.h > cut + ACROSS_PX;

/**
 * Whether a speech may go on outside the joined picture.
 *
 * @param more - Whether there is more of the upper and of the lower picture than was put together.
 */
export function reachesOut(box: OcrBox, width: number, height: number, more: { up: boolean; down: boolean }): boolean {
  const margin = OUTER_MARGIN * width;
  return box.y < (more.up ? margin : ACROSS_PX) || box.y + box.h > height - (more.down ? margin : ACROSS_PX);
}

/**
 * What was drawn in the joined picture: the pixels that differ from the original, everything else transparent.
 *
 * @returns The rows from the first to the last changed one, or null when nothing changed.
 */
export function changedPixels(before: Pixels, after: Pixels): { top: number; height: number; data: Uint8ClampedArray<ArrayBuffer> } | null {
  const out = new Uint8ClampedArray(before.data.length);
  const a = new Uint32Array(before.data.buffer, before.data.byteOffset, before.data.length >> 2);
  const b = new Uint32Array(after.data.buffer, after.data.byteOffset, after.data.length >> 2);
  const target = new Uint32Array(out.buffer);
  let first = -1;
  let last = -1;
  for (let i = 0; i < a.length; i++) {
    if (a[i] === b[i]) continue;
    target[i] = b[i] | 0xff000000;
    if (first < 0) first = i;
    last = i;
  }
  if (first < 0) return null;
  const top = Math.floor(first / before.width);
  const height = Math.floor(last / before.width) + 1 - top;
  return { top, height, data: out.slice(top * before.width * 4, (top + height) * before.width * 4) };
}

/** A cut being worked out or done. The picture may come later than the boxes, or not at all. */
export interface Seam {
  /** The speeches across the cut; y counts from the cut, so it is negative in the upper picture. */
  boxes: Promise<OcrBox[]>;
  /** Their translation, drawn; the cut is `cut` rows below its top. Null when there is none. */
  picture: Promise<{ canvas: OffscreenCanvas; cut: number } | null>;
}

export const NO_SEAM: Seam = { boxes: Promise.resolve([]), picture: Promise.resolve(null) };

/** The cuts seen lately. Both pictures ask for the same cut, so the second one gets what the first one got. */
export class SeamStore {
  private readonly seams = new Map<string, Promise<Seam>>();
  private readonly limit: number;

  constructor(limit = 24) {
    this.limit = limit;
  }

  get(key: string, make: () => Promise<Seam>): Promise<Seam> {
    const known = this.seams.get(key);
    if (known) return known;
    const seam = make().catch((error) => {
      console.warn('[PageSeams] A cut between two pictures stays as it is drawn:', error);
      return NO_SEAM;
    });
    this.seams.set(key, seam);
    if (this.seams.size > this.limit) this.seams.delete(this.seams.keys().next().value!);
    return seam;
  }
}
