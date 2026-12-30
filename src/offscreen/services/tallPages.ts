/**
 * Very tall pictures, taken apart into pieces of about a page.
 *
 * Some sites put a whole episode into a few pictures of 690 by 14 000 pixels. The models look at a page as a whole: such a
 * picture reached the layout model 50 pixels wide, so it saw no balloon, and the area to be erased, which grows with the
 * page, reached 80 pixels beyond the letters and took the balloons with it. A piece is a page like any other.
 */
type Pixels = { width: number; height: number; data: Uint8ClampedArray };
export interface Piece { top: number; height: number }
/** A row between two pieces; a loose one has so little room around it that a speech may lie across. */
export interface Cut { at: number; isLoose: boolean }

/** Pages are up to 1.6 times as high as wide, strips cut for reading up to three times. */
const TALL_ASPECT = 3;
/** Heights of a piece, in widths of the picture. */
const MIN_PIECE = 0.8;
const GOOD_PIECE = 1.6;
const MAX_PIECE = 2.4;
/** Blank rows, in widths, that no text of several lines has inside: pieces are cut there by preference. */
const SAFE_GAP = 0.07;
/** Blank rows left around a piece. */
const MARGIN = 0.05;
/** Darkest and lightest pixel of a row this close: the row is blank. */
const PLAIN_RANGE = 32;
const EDGE = 40;

export const isTallPicture = (width: number, height: number): boolean => width > 0 && height > TALL_ASPECT * width;

/** Per row: whether it is blank, and how often light and dark change along it. */
function rowsOf({ width, height, data }: Pixels): { isPlain: Uint8Array; changes: Uint16Array } {
  const isPlain = new Uint8Array(height);
  const changes = new Uint16Array(height);
  for (let y = 0; y < height; y++) {
    let low = 255;
    let high = 0;
    let last = -1;
    let count = 0;
    for (let x = 0, i = y * width * 4; x < width; x += 2, i += 8) {
      const light = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
      if (light < low) low = light;
      if (light > high) high = light;
      if (last >= 0 && Math.abs(light - last) > EDGE) count++;
      last = light;
    }
    isPlain[y] = high - low <= PLAIN_RANGE ? 1 : 0;
    changes[y] = count;
  }
  return { isPlain, changes };
}

/**
 * Takes a tall picture apart.
 *
 * @param image - The picture.
 * @returns Pieces from top to bottom, without the blank stretches between them, and the cuts where one ends in a drawing.
 */
export function takeApart(image: Pixels): { pieces: Piece[]; cuts: Cut[] } {
  const { width, height } = image;
  const { isPlain, changes } = rowsOf(image);
  const px = (widths: number): number => Math.round(widths * width);
  const margin = px(MARGIN);
  const pieces: Piece[] = [];
  const cuts: Cut[] = [];
  const nextDrawn = (from: number): number => { let y = from; while (y < height && isPlain[y]) y++; return y; };

  let start = nextDrawn(0);
  let isAttached = false; // the piece goes on from a loose cut: nothing may be left out before it
  while (start < height) {
    const top = isAttached ? start : Math.max(0, start - margin);
    // The best blank stretch: any long one, near the good height.
    let best: { from: number; to: number; cost: number } | null = null;
    let end = Math.min(height, start + px(MAX_PIECE));
    for (let y = start + 1; y < end; y++) {
      if (!isPlain[y]) continue;
      const from = y;
      while (y < height && isPlain[y]) y++;
      if (y - from < px(SAFE_GAP) && y < height) continue;
      const tall = from - start;
      if (y >= height) { best = { from, to: y, cost: 0 }; break; } // the picture ends in it
      const cost = Math.abs(tall - px(GOOD_PIECE)) + (tall < px(MIN_PIECE) ? width : 0);
      if (!best || cost < best.cost) best = { from, to: y, cost };
    }
    if (best && (best.to >= height || best.cost < width || height - start > px(MAX_PIECE))) {
      end = Math.min(height, best.from + margin);
      pieces.push({ top, height: end - top });
      start = nextDrawn(best.to);
      isAttached = false;
      continue;
    }
    if (height - start <= px(MAX_PIECE)) {
      pieces.push({ top, height: height - top });
      break;
    }
    // Drawing all the way: cut where the least is drawn.
    let at = start + px(GOOD_PIECE);
    for (let y = start + px(MIN_PIECE); y < start + px(MAX_PIECE); y++) if (changes[y] < changes[at]) at = y;
    pieces.push({ top, height: at - top });
    cuts.push({ at, isLoose: true });
    start = at;
    isAttached = true;
  }
  return { pieces, cuts };
}

/**
 * The size of a picture file, from its first bytes.
 *
 * @returns Width and height, or null for a file this does not know.
 */
export function pictureSize(file: ArrayBuffer): { width: number; height: number } | null {
  const b = new DataView(file);
  const is = (at: number, text: string): boolean => at + text.length <= b.byteLength && Array.from(text).every((c, i) => b.getUint8(at + i) === c.charCodeAt(0));
  if (b.byteLength < 30) return null;
  if (is(1, 'PNG')) return { width: b.getUint32(16), height: b.getUint32(20) };
  if (is(0, 'GIF8')) return { width: b.getUint16(6, true), height: b.getUint16(8, true) };
  if (is(0, 'BM')) return { width: b.getInt32(18, true), height: Math.abs(b.getInt32(22, true)) };
  if (is(0, 'RIFF') && is(8, 'WEBP')) {
    if (is(12, 'VP8X')) return { width: 1 + (b.getUint32(24, true) & 0xffffff), height: 1 + (b.getUint32(26, true) >>> 8) };
    if (is(12, 'VP8L')) { const v = b.getUint32(21, true); return { width: 1 + (v & 0x3fff), height: 1 + ((v >>> 14) & 0x3fff) }; }
    if (is(12, 'VP8 ')) return { width: b.getUint16(26, true) & 0x3fff, height: b.getUint16(28, true) & 0x3fff };
    return null;
  }
  if (b.getUint16(0) !== 0xffd8) return null;
  for (let at = 2; at + 9 < b.byteLength;) {
    if (b.getUint8(at) !== 0xff) return null;
    const kind = b.getUint8(at + 1);
    if (kind === 0xff) { at++; continue; }
    const isFrame = kind >= 0xc0 && kind <= 0xcf && kind !== 0xc4 && kind !== 0xc8 && kind !== 0xcc;
    if (isFrame) return { width: b.getUint16(at + 7), height: b.getUint16(at + 5) };
    at += 2 + b.getUint16(at + 2);
  }
  return null;
}
