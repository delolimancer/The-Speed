/**
 * Koharu surgery: OCR tier backed by OneOCR standalone (WebAssembly build shipped in
 * `public/oneocr`, model folder included).
 *
 * OneOCR does detection and recognition in one call and returns lines with their quadrilaterals.
 * Lines are kept the way Koharu keeps text: only inside the regions the Koharu layout model labels
 * "text" (dialogue, narration). Background lettering, credits and onomatopoeia regions are not
 * recognized as text to translate. When the layout model finds no text region on a page, every
 * line is kept. YOLO26s draws no regions around captions and narration outside balloons: such lines are told from
 * sound effects by what they say (looseText.ts).
 *
 * The text regions also tell the line merger which lines belong together (`OcrResult.textRegions`).
 * Two fixes make them usable for that:
 * - RF-DETR can return one region for a whole double balloon plus one region per speech inside it
 *   (Koharu's NMS at IoU 0.5 keeps all three). A region holding two or more separate regions that
 *   cover most of it is dropped for them; a region holding a single nested region keeps itself.
 * - OneOCR can read across two neighbouring columns as one line ("YEARS GET PERSPEC-"). A line
 *   whose words fall in two or more regions is split at the region border, word by word.
 */
import type { IOcrEngine, OcrBox, OcrResult } from './BaseOcrEngine';
import { koharuLayout, KOHARU_LAYOUT_BUBBLES_HOLD_TEXT, type KoharuLayoutResult } from '../koharu/KoharuLayout';
import { prepareBalloons } from '../koharu/balloonShapes';
import { nativeEngine } from '../native/nativeEngine';
import { sharedPixelsOfFile } from '../../utils/pagePixels';
import { adoptAdjoiningLines, cutColumns, findRowGaps, hasInk, takeInBalloonLines, type LineShape } from './lineRegions';
import { areColumnsOfOneText, isScrap, isSentence, isWorthReading, letterSize, squareLetters } from './looseText';
import { BLURRED, isBlurredFurigana, isFurigana } from '../../utils/furigana';
import { requestedKoharuProvider } from '../koharu/koharuOrt';

type Quad = [[number, number], [number, number], [number, number], [number, number]];
export interface OneOcrLine { text: string; box: Quad; words: { text: string; box: Quad | null; conf: number }[]; score?: number | null }

/** A line belongs to a text region when at least this share of its box lies inside the region box. */
const TEXT_REGION_COVERAGE = 0.5;
/** Region boxes are grown by this many pixels before the coverage test (glyph edges, ruby). */
const TEXT_REGION_MARGIN = 4;
/** A text region is nested in another when this share of its box lies inside the other. */
const NESTED_REGION_CONTAINMENT = 0.8;
/** Nested regions overlapping each other less than this (IoU) are separate speeches. */
const SEPARATE_PARTS_MAX_IOU = 0.2;
/** Separate nested regions replace their container when together they cover this share of it. */
const PARTS_MIN_COVER = 0.6;
/** The smallest side of a part of the page that is read again. */
const MIN_PART_PX = 52;
/** At most this many places of a page are read again for a missing row (about 30 to 150 ms each). */
const MAX_ROWS_READ_AGAIN = 4;
/** At most this many balloons of a page are read again because their text came in pieces (about 28 ms each). */
const MAX_BALLOONS_READ_AGAIN = 4;
/** OneOCR is less sure of a line than this when it read something else than what is there. */
const DOUBTFUL_SCORE = 0.75;
/** A letter by itself in a balloon is often half an answer ("\u3093" of "\u3046\u3093"); below this it is read again. */
const SURE_LETTER_SCORE = 0.9;
/** A second reading that lost more letters than this left something out. */
const MIN_LETTERS_KEPT = 0.7;

let shared: Promise<any> | null = null;

async function loadOneOcr(): Promise<any> {
  if (!shared) {
    shared = (async () => {
      const t = performance.now();
      const { OneOCR } = await import(/* @vite-ignore */ chrome.runtime.getURL('/oneocr/oneocr.js'));
      const base = chrome.runtime.getURL('/oneocr/model/');
      const manifest = await (await fetch(base + 'manifest.json')).json();
      const names: string[] = ['manifest.json', 'config.pb', ...manifest.resources.map((r: { file: string }) => 'resources/' + r.file)];
      const files = await Promise.all(names.map(async (rel) => ({ rel, data: await (await fetch(base + rel)).blob() })));
      const ocr = await OneOCR.create({ files, engine: 'auto', workerUrl: chrome.runtime.getURL('/oneocr/worker.js') });
      console.log(`[OneOcrEngine] OneOCR ${ocr.version} ready (build ${ocr.engine}, crossOriginIsolated=${(globalThis as any).crossOriginIsolated === true}) in ${(performance.now() - t).toFixed(0)} ms.`);
      return ocr;
    })().catch((error) => {
      shared = null;
      throw error;
    });
  }
  return shared;
}

/** Orders a quadrilateral clockwise in image space starting from its top-left corner. */
function imageFrameQuad(box: Quad): { x: number; y: number }[] {
  const pts = box.map(([x, y]) => ({ x, y }));
  const cx = pts.reduce((s, p) => s + p.x, 0) / 4;
  const cy = pts.reduce((s, p) => s + p.y, 0) / 4;
  pts.sort((a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx));
  let start = 0;
  for (let i = 1; i < 4; i++) if (pts[i].x + pts[i].y < pts[start].x + pts[start].y) start = i;
  return [0, 1, 2, 3].map((k) => pts[(start + k) % 4]);
}

function boundingBox(points: { x: number; y: number }[]): OcrBox {
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

function boxArea(box: OcrBox): number {
  return Math.max(0, box.w) * Math.max(0, box.h);
}

function intersectionArea(a: OcrBox, b: OcrBox): number {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return ix * iy;
}

/**
 * Drops nested duplicates among the page's text regions (see the file comment).
 *
 * @param regions - Text region boxes from the layout model.
 * @returns The regions to group lines by.
 */
export function resolveNestedTextRegions(regions: OcrBox[]): OcrBox[] {
  const order = regions.map((_, i) => i).sort((a, b) => boxArea(regions[b]) - boxArea(regions[a]));
  const dropped = new Set<number>();
  for (const c of order) {
    if (dropped.has(c)) continue;
    const container = regions[c];
    const parts = order.filter((p) => p !== c && !dropped.has(p)
      && boxArea(regions[p]) < boxArea(container)
      && intersectionArea(regions[p], container) >= NESTED_REGION_CONTAINMENT * Math.max(1e-6, boxArea(regions[p])));
    if (parts.length === 0) continue;
    const separate: number[] = [];
    for (const p of parts) {
      const apart = separate.every((q) => {
        const inter = intersectionArea(regions[p], regions[q]);
        return inter / Math.max(1e-6, boxArea(regions[p]) + boxArea(regions[q]) - inter) < SEPARATE_PARTS_MAX_IOU;
      });
      if (apart) separate.push(p);
    }
    const covered = separate.reduce((sum, p) => sum + intersectionArea(regions[p], container), 0);
    if (separate.length >= 2 && covered >= PARTS_MIN_COVER * boxArea(container)) dropped.add(c);
    else for (const p of parts) dropped.add(p);
  }
  return regions.filter((_, i) => !dropped.has(i));
}

/** Index of the region holding most of `box` (at least TEXT_REGION_COVERAGE of it), or -1. */
function regionOf(box: OcrBox, regions: OcrBox[]): number {
  let best = -1;
  let bestCover = 0;
  regions.forEach((region, i) => {
    const c = coverage(box, region);
    if (c >= TEXT_REGION_COVERAGE && c > bestCover) {
      best = i;
      bestCover = c;
    }
  });
  return best;
}

const CJK_CHAR = /[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]/;

/**
 * Splits a OneOCR line whose words fall in two or more text regions into one line per region.
 *
 * @param line - OneOCR line with word boxes.
 * @param regions - Resolved text regions.
 * @returns The line itself, or its per-region pieces in reading order.
 */
/**
 * Fast variant (YOLO26s layout): one YOLO text region can hold both speeches of a double balloon, where RF-DETR
 * returns one region per speech. OneOCR then reads a line across both lobes ("YEARS GET | PERSPEC-": a word gap
 * of 0.7 line heights where words sit 0.15 to 0.35 apart) and the merger interleaves the two speeches. A region is
 * cut vertically at such a gap when the gap separates two real columns: at least two other lines of the region lie
 * wholly on each side and at most one crosses the cut. The region split below then cuts the line itself.
 */
const COLUMN_GAP_MIN = 0.55;
function cutRegionsAtColumnGaps(lines: OneOcrLine[], regions: OcrBox[]): { regions: OcrBox[]; cuts: number } {
  const boxes = lines.map((l) => boundingBox(imageFrameQuad(l.box)));
  let out = regions.slice();
  let cuts = 0;
  lines.forEach((line, li) => {
    const words = (line.words ?? []).filter((w) => w.box && (w.text ?? '').trim());
    if (words.length < 2 || boxes[li].w < boxes[li].h) return;
    const wb = words.map((w) => boundingBox(imageFrameQuad(w.box as Quad)));
    for (let i = 1; i < wb.length; i++) {
      const gap = wb[i].x - (wb[i - 1].x + wb[i - 1].w);
      const h = Math.min(wb[i].h, wb[i - 1].h);
      if (gap < COLUMN_GAP_MIN * h) continue;
      const cut = wb[i - 1].x + wb[i - 1].w + gap / 2;
      const ri = out.findIndex((r) => coverage(boxes[li], r) >= TEXT_REGION_COVERAGE && r.x < cut && r.x + r.w > cut);
      if (ri < 0) continue;
      const r = out[ri];
      let left = 0;
      let right = 0;
      let across = 0;
      boxes.forEach((b, bi) => {
        if (bi === li || coverage(b, r) < TEXT_REGION_COVERAGE) return;
        if (b.x + b.w <= cut) left++;
        else if (b.x >= cut) right++;
        else across++;
      });
      if (left < 2 || right < 2 || across > 1) continue;
      out = [...out.slice(0, ri), { x: r.x, y: r.y, w: cut - r.x, h: r.h }, { x: cut, y: r.y, w: r.x + r.w - cut, h: r.h }, ...out.slice(ri + 1)];
      cuts++;
    }
  });
  return { regions: out, cuts };
}

/** Japanese and Chinese characters of one text stand closer together than this share of their size. */
const CHARACTER_GAP_MAX = 0.5;
const IDEOGRAPH = /[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]/;

/**
 * Puts regions together that the layout model drew around single characters of one line.
 *
 * Large, widely set lettering sometimes gets a region per character. The line was then split into fragments, which are
 * left as drawn, beside the translation of the rest. Characters in even distance belong to one text; between two
 * speeches there is always more room.
 *
 * @param lines - Lines with a box per character.
 * @param regions - Resolved text regions.
 * @returns The regions, those along one line replaced by one around all of them.
 */
export function joinRegionsAlongLines(lines: OneOcrLine[], regions: OcrBox[]): OcrBox[] {
  const parent = regions.map((_, i) => i);
  const find = (i: number): number => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  for (const line of lines) {
    const words = (line.words ?? []).filter((w) => w.box && (w.text ?? '').trim());
    const boxes = words.map((w) => boundingBox(imageFrameQuad(w.box as Quad)));
    let last = -1;
    boxes.forEach((box, i) => {
      if (i > 0) {
        const before = boxes[i - 1];
        const gap = Math.max(box.x - (before.x + before.w), before.x - (box.x + box.w), box.y - (before.y + before.h), before.y - (box.y + box.h));
        const size = Math.min(Math.max(box.w, box.h), Math.max(before.w, before.h));
        const isOneText = IDEOGRAPH.test(words[i - 1].text.trim().slice(-1)) && IDEOGRAPH.test(words[i].text.trim()[0]) && gap <= CHARACTER_GAP_MAX * size;
        if (!isOneText) last = -1;
      }
      const region = regionOf(box, regions);
      if (region < 0) return;
      if (last >= 0) parent[find(last)] = find(region);
      last = region;
    });
  }
  const groups = new Map<number, OcrBox[]>();
  regions.forEach((region, i) => groups.set(find(i), [...(groups.get(find(i)) ?? []), region]));
  return [...groups.values()].map((group) => {
    const x = Math.min(...group.map((b) => b.x));
    const y = Math.min(...group.map((b) => b.y));
    return { x, y, w: Math.max(...group.map((b) => b.x + b.w)) - x, h: Math.max(...group.map((b) => b.y + b.h)) - y };
  });
}

function splitAcrossRegions(line: OneOcrLine, regions: OcrBox[]): OneOcrLine[] {
  const words = (line.words ?? []).filter((w) => w.box && (w.text ?? '').trim());
  if (regions.length < 2 || words.length < 2) return [line];
  const owner = words.map((w) => regionOf(boundingBox(imageFrameQuad(w.box as Quad)), regions));
  const inside = owner.filter((r) => r >= 0);
  if (new Set(inside).size < 2) return [line];
  // A word outside every region stays with the word before it.
  for (let i = 0; i < owner.length; i++) if (owner[i] < 0) owner[i] = i > 0 ? owner[i - 1] : inside[0];
  const runs: { region: number; words: typeof words }[] = [];
  words.forEach((word, i) => {
    const last = runs[runs.length - 1];
    if (last && last.region === owner[i]) last.words.push(word);
    else runs.push({ region: owner[i], words: [word] });
  });
  return runs.map((run) => {
    const pts = run.words.flatMap((w) => w.box as Quad);
    const x0 = Math.min(...pts.map((p) => p[0]));
    const y0 = Math.min(...pts.map((p) => p[1]));
    const x1 = Math.max(...pts.map((p) => p[0]));
    const y1 = Math.max(...pts.map((p) => p[1]));
    let text = '';
    for (const w of run.words) {
      const t = w.text.trim();
      text += text && !CJK_CHAR.test(text.slice(-1)) && !CJK_CHAR.test(t[0]) ? ` ${t}` : t;
    }
    return { text, box: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] as Quad, words: run.words, score: null };
  });
}

/** Whether the page is written from top to bottom; short lines say nothing about it. */
function isUprightPage(lines: OneOcrLine[]): boolean {
  const long = lines.filter((line) => squareLetters(line.text ?? '') >= 3).map((line) => boundingBox(imageFrameQuad(line.box)));
  return long.filter((box) => box.h > box.w).length >= 0.6 * long.length;
}

/** A letter and the one under it stand closer than this share of their size, and in line within the other. */
const STACKED_GAP_MAX = 0.7;
const STACKED_SHIFT_MAX = 0.4;

/** Furigana squeezed into one sign beside a kanji ("\u4ffa\u4e66" for "\u4ffa" with "\u304a\u308c"): the sign goes, its place stays in the box. */
function withoutReadingBeside(line: OneOcrLine): OneOcrLine {
  const [kanji, beside, ...more] = (line.words ?? []).filter((w) => w.box && (w.text ?? '').trim());
  if (!beside || more.length > 0 || squareLetters(line.text) !== 2) return line;
  const [a, b] = [kanji, beside].map((word) => boundingBox(imageFrameQuad(word.box as Quad)));
  const isBeside = b.x > a.x + 0.6 * a.w && b.w <= 0.65 * a.w && Math.abs(b.y + b.h / 2 - (a.y + a.h / 2)) < 0.4 * a.h;
  return isBeside ? { ...line, text: kanji.text, words: [kanji] } : line;
}

/**
 * Puts the pieces of a short upright line together.
 *
 * OneOCR sometimes returns a column of two or three characters letter by letter ("\u4ffa" and "\u3082"). Each was then taken for a
 * scrap of the drawing, or translated by itself.
 *
 * @param lines - Lines of the page.
 * @param balloons - Balloon boxes: only pieces inside the same balloon belong together.
 * @returns The lines, joined ones in place of their pieces.
 */
export function joinStackedCharacters(lines: OneOcrLine[], balloons: OcrBox[]): OneOcrLine[] {
  if (!isUprightPage(lines)) return lines;
  const boxOf = (line: OneOcrLine): OcrBox => boundingBox(imageFrameQuad(line.box));
  const parts = lines.map((read) => {
    const line = withoutReadingBeside(read);
    const box = boxOf(line);
    return { line, box, letters: squareLetters(line.text ?? ''), balloon: balloons.findIndex((b) => coverage(box, b) >= 0.7) };
  });
  const isPiece = (p: typeof parts[number]): boolean => p.balloon >= 0 && p.letters > 0 && (p.letters === 1 || p.box.h > p.box.w)
    && !lines.some((other) => other !== p.line && isFurigana(p.line.text, p.box, other.text ?? '', boxOf(other)));
  const pieces = new Set(parts.filter(isPiece));
  for (let again = true; again;) {
    again = false;
    for (const upper of pieces) {
      const size = upper.box.w;
      const lower = [...pieces].find((p) => p !== upper && p.balloon === upper.balloon && Math.min(p.letters, upper.letters) <= 2
        && Math.max(p.box.w, size) <= (p.letters === 1 || upper.letters === 1 ? 2.7 : 1.8) * Math.min(p.box.w, size) // one letter may be narrow
        && Math.abs(p.box.x + p.box.w / 2 - (upper.box.x + size / 2)) <= STACKED_SHIFT_MAX * Math.max(p.box.w, size)
        && p.box.y - (upper.box.y + upper.box.h) > -0.3 * size && p.box.y - (upper.box.y + upper.box.h) < STACKED_GAP_MAX * Math.max(p.box.w, size));
      if (!lower) continue;
      const x0 = Math.min(upper.box.x, lower.box.x);
      const x1 = Math.max(upper.box.x + size, lower.box.x + lower.box.w);
      const y1 = lower.box.y + lower.box.h;
      const score = (scoreOf(upper.line) * upper.letters + scoreOf(lower.line) * lower.letters) / (upper.letters + lower.letters);
      const line: OneOcrLine = {
        text: upper.line.text.trim() + lower.line.text.trim(), score, words: [...(upper.line.words ?? []), ...(lower.line.words ?? [])],
        box: [[x0, upper.box.y], [x1, upper.box.y], [x1, y1], [x0, y1]],
      };
      pieces.delete(upper);
      pieces.delete(lower);
      parts.splice(parts.indexOf(lower), 1);
      const joined = { line, box: { x: x0, y: upper.box.y, w: x1 - x0, h: y1 - upper.box.y }, letters: upper.letters + lower.letters, balloon: upper.balloon };
      parts[parts.indexOf(upper)] = joined;
      pieces.add(joined);
      again = true;
      break;
    }
  }
  return parts.map(({ line }) => line);
}

/**
 * How much speaks against the reading of a balloon: letters standing alone, lines OneOCR is not sure of, and on a page of
 * upright text lines from left to right.
 *
 * On a whole page small upright text with furigana is sometimes taken apart, or read across its columns; the balloon by
 * itself is read right. `letters` counts what was read, furigana aside.
 */
export function troubleIn(lines: OneOcrLine[], isUpright: boolean): { trouble: number; letters: number } {
  const shapes = lines.map((line) => ({ line, text: line.text ?? '', box: boundingBox(imageFrameQuad(line.box)) }));
  const spoken = shapes.filter((a) => !shapes.some((b) => a !== b && isReadingOf(a.line, a.box, b.text, b.box)));
  let trouble = 0;
  let letters = 0;
  for (const { line, text, box } of spoken) {
    const own = squareLetters(text);
    letters += own;
    if (!/[\u3040-\u30ff\u3400-\u9fff]/.test(text)) continue;
    if (own === 1 ? (spoken.length > 1 || sureness(line) < SURE_LETTER_SCORE) && !/[^\p{L}\p{N}\s]/u.test(text) : sureness(line) < DOUBTFUL_SCORE || (isUpright && box.w > box.h)) trouble++;
  }
  return { trouble, letters };
}

/** Whether a line is the furigana of a word in another line, read or not. */
function isReadingOf(line: OneOcrLine, box: OcrBox, baseText: string, base: OcrBox): boolean {
  return isFurigana(line.text ?? '', box, baseText, base) || (sureness(line) < DOUBTFUL_SCORE && isBlurredFurigana(box, baseText, base));
}

/** How sure OneOCR is of the letters themselves. The score of a line can be 0.98 for one that is half wrong; this is 0.73 then. */
function sureness(line: OneOcrLine): number {
  const confs = (line.words ?? []).map((w) => w.conf).filter((c) => Number.isFinite(c));
  return Math.min(scoreOf(line), confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : 1);
}

/** OneOCR's score of a line. */
function scoreOf(line: OneOcrLine): number {
  if (typeof line.score === 'number') return line.score;
  const confs = (line.words ?? []).map((w) => w.conf).filter((c) => Number.isFinite(c));
  return confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : 1;
}

function lineShape(line: OneOcrLine): LineShape {
  const words = (line.words ?? []).filter((w) => w.box && (w.text ?? '').trim());
  return {
    box: boundingBox(imageFrameQuad(line.box)),
    words: words.map((w) => boundingBox(imageFrameQuad(w.box as Quad))).sort((a, b) => a.x - b.x),
    letters: (line.text ?? '').replace(/[^\p{L}\p{N}]/gu, '').length,
  };
}

function coverage(box: OcrBox, region: OcrBox): number {
  const ix = Math.max(0, Math.min(box.x + box.w, region.x + region.w) - Math.max(box.x, region.x));
  const iy = Math.max(0, Math.min(box.y + box.h, region.y + region.h) - Math.max(box.y, region.y));
  const area = Math.max(1e-6, box.w * box.h);
  return (ix * iy) / area;
}

/** Loads OneOCR and reads a small blank image once, so the first page starts warm. */
export async function warmOneOcr(): Promise<void> {
  const ocr = await loadOneOcr();
  const size = 64;
  await ocr.run(encodeBmp24({ width: size, height: size, data: new Uint8ClampedArray(size * size * 4).fill(255) }));
}

/** Decodes the page with the browser's decoder (EXIF orientation applied, as OneOCR's decoder does). */
async function decodePage(imageBuffer: ArrayBuffer): Promise<ImageData> {
  const shared = sharedPixelsOfFile(imageBuffer);
  if (shared) return shared;
  const bitmap = await createImageBitmap(new Blob([imageBuffer]));
  try {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(bitmap, 0, 0);
    return ctx.getImageData(0, 0, canvas.width, canvas.height);
  } finally {
    bitmap.close();
  }
}

/**
 * Whether OneOCR's own decoder reads this file: PNG, JPEG, GIF or BMP by their signature. Its other
 * formats (TGA, PNM, PSD) never come from web pages and take the browser-decoded path like WebP and AVIF.
 */
export function oneOcrReadsFormat(bytes: Uint8Array): boolean {
  const at = (i: number, ...sig: number[]) => sig.every((b, k) => bytes[i + k] === b);
  return at(0, 0x89, 0x50, 0x4e, 0x47) // PNG
    || at(0, 0xff, 0xd8, 0xff) // JPEG
    || at(0, 0x47, 0x49, 0x46, 0x38) // GIF8
    || at(0, 0x42, 0x4d); // BMP
}

/**
 * Encodes decoded pixels as a 24-bit BMP for OneOCR. Alpha is dropped, as OneOCR's decoder drops
 * the alpha of a PNG.
 *
 * @param image - Decoded RGBA pixels.
 * @returns The BMP file.
 */
export function encodeBmp24(image: { width: number; height: number; data: Uint8ClampedArray | Uint8Array }): ArrayBuffer {
  const { width, height, data } = image;
  const stride = (width * 3 + 3) & ~3;
  const size = 54 + stride * height;
  const out = new ArrayBuffer(size);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);
  view.setUint16(0, 0x4d42, true); // 'BM'
  view.setUint32(2, size, true);
  view.setUint32(10, 54, true); // pixel data offset
  view.setUint32(14, 40, true); // BITMAPINFOHEADER
  view.setInt32(18, width, true);
  view.setInt32(22, height, true); // positive: rows stored bottom-up
  view.setUint16(26, 1, true); // planes
  view.setUint16(28, 24, true); // bits per pixel
  view.setUint32(34, stride * height, true);
  for (let y = 0; y < height; y++) {
    let src = (height - 1 - y) * width * 4;
    let dst = 54 + y * stride;
    for (let x = 0; x < width; x++, src += 4, dst += 3) {
      bytes[dst] = data[src + 2];
      bytes[dst + 1] = data[src + 1];
      bytes[dst + 2] = data[src];
    }
  }
  return out;
}

/**
 * Fast variant (YOLO26s layout, which finds no narration boxes and no text outside balloons): lines outside every
 * region that stack into a block of two or more (similar height, overlapping columns, small vertical gap) become a
 * region of their own (narration, speech without a balloon). Lone lines stay out: they are mostly sound effects,
 * which the RF-DETR layout drops through its onomatopoeia class.
 */
function lineStackRegions(lines: OneOcrLine[], regions: OcrBox[]): OcrBox[] {
  const outside: OcrBox[] = [];
  const readings = new Map<OcrBox, OneOcrLine>();
  for (const line of lines) {
    if (!(line.text ?? '').trim()) continue;
    const box = boundingBox(imageFrameQuad(line.box));
    if (regionOf(box, regions) >= 0) continue;
    outside.push(box);
    readings.set(box, line);
  }
  const n = outside.length;
  if (n < 2) return [];
  const parent = outside.map((_, i) => i);
  const find = (i: number): number => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  const stacked = (a: OcrBox, b: OcrBox): boolean => {
    const [upper, lower] = a.y <= b.y ? [a, b] : [b, a];
    const h = Math.min(a.h, b.h);
    if (Math.max(a.h, b.h) > 1.6 * h) return false;
    const gap = lower.y - (upper.y + upper.h);
    if (gap < -0.3 * h || gap > 0.8 * h) return false;
    const overlap = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
    return overlap >= 0.4 * Math.min(a.w, b.w);
  };
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (stacked(outside[i], outside[j]) || areColumnsOfOneText(outside[i], outside[j])) parent[find(i)] = find(j);
    }
  }
  const groups = new Map<number, OcrBox[]>();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    groups.set(r, [...(groups.get(r) ?? []), outside[i]]);
  }
  const out: OcrBox[] = [];
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    if (group.every((b) => b.h >= 1.5 * b.w) && !isSentence(group.map((b) => ({ text: readings.get(b)!.text, score: sureness(readings.get(b)!) })))) continue; // sound effects side by side
    const x0 = Math.min(...group.map((b) => b.x));
    const y0 = Math.min(...group.map((b) => b.y));
    const x1 = Math.max(...group.map((b) => b.x + b.w));
    const y1 = Math.max(...group.map((b) => b.y + b.h));
    out.push({ x: x0 - TEXT_REGION_MARGIN, y: y0 - TEXT_REGION_MARGIN, w: x1 - x0 + 2 * TEXT_REGION_MARGIN, h: y1 - y0 + 2 * TEXT_REGION_MARGIN });
  }
  return out;
}

function isDecodeError(error: unknown): boolean {
  return /cannot decode image|not of any known type|corrupt/i.test(String((error as Error)?.message ?? error));
}

async function pageLayout(decoded: Promise<ImageData>): Promise<KoharuLayoutResult | null> {
  try {
    return await koharuLayout.detect(await decoded, await requestedKoharuProvider('bubble'));
  } catch (error) {
    console.warn('[OneOcrEngine] Koharu layout unavailable; keeping every OneOCR line:', error);
    return null;
  }
}

export class OneOcrEngine implements IOcrEngine {
  private ocr: any = null;

  async init(): Promise<void> {
    // The in-browser engine is loaded only when a page needs it: with the native engine it would sit in memory unused.
  }

  /**
   * Runs OneOCR on the page. PNG, JPEG, GIF and BMP go in as they are (OneOCR decodes them exactly
   * as the desktop engine does); other formats (WebP, AVIF, ...) and files OneOCR's decoder rejects
   * go in as a BMP of the browser-decoded pixels.
   */
  private async runOneOcr(imageBuffer: ArrayBuffer, decoded: Promise<ImageData>): Promise<{ angle: number; lines: OneOcrLine[] }> {
    if (oneOcrReadsFormat(new Uint8Array(imageBuffer, 0, Math.min(8, imageBuffer.byteLength)))) {
      try {
        return await this.ocr.run(imageBuffer.slice(0));
      } catch (error) {
        if (!isDecodeError(error)) throw error;
        console.warn('[OneOcrEngine] OneOCR could not decode this file; reading the browser-decoded pixels instead:', error);
      }
    }
    return await this.ocr.run(encodeBmp24(await decoded));
  }

  /** Reads one part of the page again, at its own size; the lines come back in page coordinates. */
  private async readPart(image: ImageData, part: OcrBox): Promise<OneOcrLine[]> {
    // OneOCR refuses pictures under 50 pixels a side: a small part is read with some of what is around it.
    const range = (from: number, length: number, limit: number): [number, number] => {
      const extra = Math.max(0, MIN_PART_PX - length) / 2;
      const start = Math.max(0, Math.min(Math.floor(from - extra), limit - MIN_PART_PX));
      return [start, Math.min(limit, Math.max(Math.ceil(from + length + extra), start + MIN_PART_PX)) - start];
    };
    const [x0, width] = range(part.x, part.w, image.width);
    const [y0, height] = range(part.y, part.h, image.height);
    const data = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) data.set(image.data.subarray(((y + y0) * image.width + x0) * 4, ((y + y0) * image.width + x0 + width) * 4), y * width * 4);
    const pixels = new ImageData(data, width, height);
    let read = await nativeEngine.text(pixels) as { lines: OneOcrLine[] } | null;
    if (!read) {
      this.ocr ??= await loadOneOcr();
      read = await this.ocr.run(encodeBmp24(pixels)) as { lines: OneOcrLine[] };
    }
    const move = (box: Quad): Quad => box.map(([x, y]) => [x + x0, y + y0]) as Quad;
    return read.lines.map((line) => ({ ...line, box: move(line.box), words: (line.words ?? []).map((w) => ({ ...w, box: w.box && move(w.box) })) }));
  }

  /** Lines OneOCR left out inside a block of text, read again one by one (see findRowGaps). */
  private async readSkippedRows(lines: OneOcrLine[], regions: OcrBox[], decoded: Promise<ImageData>): Promise<OneOcrLine[]> {
    const gaps = findRowGaps(lines.map(lineShape), regions);
    if (gaps.length === 0) return [];
    const image = await decoded;
    const found: OneOcrLine[] = [];
    for (const { gap, around } of gaps.filter(({ gap }) => hasInk(image, gap)).slice(0, MAX_ROWS_READ_AGAIN)) {
      const margin = 0.5 * gap.h;
      const part = { x: around.x - margin, y: around.y - margin / 2, w: around.w + 2 * margin, h: around.h + margin };
      const read = await this.readPart(image, part).catch((error) => {
        console.warn('[OneOcrEngine] A part of the page could not be read again:', error); // the page itself was read
        return [];
      });
      const again = read.filter((line) => {
        const box = boundingBox(imageFrameQuad(line.box));
        const centre = box.y + box.h / 2;
        return (line.text ?? '').trim() && centre > gap.y && centre < gap.y + gap.h && box.h < 1.4 * gap.h;
      });
      console.log(`[OneOcrEngine] A row seems to be missing at ${Math.round(gap.x)},${Math.round(gap.y)} ${Math.round(gap.w)}x${Math.round(gap.h)}; read again: ${again.map((line) => `"${line.text}"`).join(' ') || 'nothing'}.`);
      found.push(...again);
    }
    return found;
  }

  /** Balloons whose text came in pieces, read again one by one; the better reading stays (see troubleIn). */
  private async readBrokenBalloons(lines: OneOcrLine[], balloons: OcrBox[], decoded: Promise<ImageData>): Promise<OneOcrLine[]> {
    const boxes = new Map(lines.map((line) => [line, boundingBox(imageFrameQuad(line.box))]));
    const isUpright = isUprightPage(lines);
    const broken = balloons
      .map((balloon) => ({ balloon, own: lines.filter((line) => coverage(boxes.get(line)!, balloon) >= 0.7) }))
      .map((b) => ({ ...b, ...troubleIn(b.own, isUpright) }))
      .filter(({ trouble }) => trouble > 0)
      .sort((a, b) => b.trouble - a.trouble)
      .slice(0, MAX_BALLOONS_READ_AGAIN);
    if (broken.length === 0) return lines;
    const image = await decoded;
    let out = lines;
    for (const { balloon, own, trouble, letters } of broken) {
      const read = await this.readPart(image, balloon).catch((error) => {
        console.warn('[OneOcrEngine] A balloon could not be read again:', error); // the page itself was read
        return [];
      });
      const again = read.filter((line) => (line.text ?? '').trim() && coverage(boundingBox(imageFrameQuad(line.box)), balloon) >= 0.7);
      const now = troubleIn(again, isUpright);
      const isBetter = now.trouble < trouble && now.letters >= MIN_LETTERS_KEPT * letters && own.some((line) => out.includes(line));
      const say = (some: OneOcrLine[]): string => some.map((line) => `${line.text}(${sureness(line).toFixed(2)})`).join(' / ') || 'nothing';
      console.log(`[OneOcrEngine] A balloon came in pieces: "${say(own)}"; read again: "${say(again)}"${isBetter ? '' : ', not better'}.`);
      if (isBetter) out = [...out.filter((line) => !own.includes(line)), ...again];
    }
    return out;
  }

  async recognize(imageBuffer: ArrayBuffer, _sourceLang?: string, everyLine = false): Promise<OcrResult> {
    const t = performance.now();
    let layout: KoharuLayoutResult | null = null;
    // Native engine: the layout comes about 70 ms before the text; the balloons are worked out meanwhile.
    let balloons: Promise<void> | null = null;
    let pixels: Promise<ImageData> | null = null;
    const decode = () => (pixels ??= decodePage(imageBuffer));
    const native = nativeEngine.page(imageBuffer, decode, (part) => {
      balloons = decode().then((image) => {
        layout = koharuLayout.adopt(image, part);
        if (layout) prepareBalloons(layout);
      }).catch((error) => console.warn('[OneOcrEngine] The balloons are worked out later:', error));
    });
    const decoded = decode();
    decoded.catch(() => undefined); // awaited below; a page OneOCR reads itself does not need it
    // Layout and OCR are independent; run them together (GPU and WASM worker).
    let msOneOcr = 0;
    let msLayout = 0;
    const nativePage = await native;
    let raw: { angle: number; lines: OneOcrLine[] };
    if (nativePage) {
      raw = nativePage.ocr;
      msOneOcr = performance.now() - t;
      await balloons;
      layout ??= koharuLayout.adopt(await decoded, nativePage) ?? await pageLayout(decoded);
      msLayout = performance.now() - t;
    } else {
      this.ocr ??= await loadOneOcr();
      [raw, layout] = await Promise.all([
        this.runOneOcr(imageBuffer, decoded).then((r) => { msOneOcr = performance.now() - t; return r; }),
        pageLayout(decoded).then((r) => { msLayout = performance.now() - t; return r; }),
      ]);
    }
    const tOcr = performance.now() - t;

    const detectedRegions: OcrBox[] = (layout?.detections ?? [])
      .filter((d) => d.label === 'text')
      .map((d) => ({ x: d.box.x, y: d.box.y, w: d.box.w, h: d.box.h }));
    const grow = (b: OcrBox): OcrBox => ({ x: b.x - TEXT_REGION_MARGIN, y: b.y - TEXT_REGION_MARGIN, w: b.w + 2 * TEXT_REGION_MARGIN, h: b.h + 2 * TEXT_REGION_MARGIN });
    const textRegions: OcrBox[] = resolveNestedTextRegions(detectedRegions).map(grow);
    const nested = detectedRegions.length - textRegions.length;
    // Fast variant (YOLO26s layout): that model finds the balloon but sometimes not the text region inside it
    // (English lettering). The lines of a balloon that holds no text region are kept; the balloon is not a text
    // region for the line merger (a double balloon holds two speeches), so Lat groups those lines itself.
    const keepRegions: OcrBox[] = textRegions.slice();
    let bubbleRegions = 0;
    if (KOHARU_LAYOUT_BUBBLES_HOLD_TEXT && layout) {
      for (const d of layout.detections) {
        if (d.label !== 'bubble') continue;
        const b = { x: d.box.x, y: d.box.y, w: d.box.w, h: d.box.h };
        if (detectedRegions.some((r) => coverage(r, b) >= 0.5)) continue;
        keepRegions.push(grow(b));
        bubbleRegions++;
      }
    }

    const texts: string[] = [];
    const boxes: OcrBox[] = [];
    const scores: number[] = [];
    const polygons: { x: number; y: number }[][] = [];
    let dropped = 0;
    let split = 0;
    const droppedLines: string[] = [];
    let columnCuts = 0;
    if (KOHARU_LAYOUT_BUBBLES_HOLD_TEXT && textRegions.length > 0) {
      const cut = cutRegionsAtColumnGaps(raw.lines, textRegions);
      columnCuts = cut.cuts;
      if (cut.cuts) {
        const keepExtra = keepRegions.slice(textRegions.length);
        textRegions.splice(0, textRegions.length, ...cut.regions);
        keepRegions.splice(0, keepRegions.length, ...cut.regions, ...keepExtra);
      }
    }
    const balloonBoxes = (layout?.detections ?? []).filter((d) => d.label === 'bubble').map((d) => d.box);
    const page = joinStackedCharacters(await this.readBrokenBalloons(raw.lines.filter((line) => (line.text ?? '').trim()), balloonBoxes, decoded), balloonBoxes);
    if (KOHARU_LAYOUT_BUBBLES_HOLD_TEXT) {
      const blocks = [...keepRegions, ...lineStackRegions(page, keepRegions)];
      page.push(...await this.readSkippedRows(page, blocks, decoded));
    }
    if (KOHARU_LAYOUT_BUBBLES_HOLD_TEXT && textRegions.length > 0) {
      const cut = cutColumns(textRegions, page.map(lineShape));
      columnCuts += cut.cuts;
      keepRegions.splice(0, textRegions.length, ...cut.regions);
      textRegions.splice(0, textRegions.length, ...cut.regions);
    }
    if (textRegions.length > 1) {
      const joined = joinRegionsAlongLines(page, textRegions);
      keepRegions.splice(0, textRegions.length, ...joined);
      textRegions.splice(0, textRegions.length, ...joined);
    }
    let lines = page.flatMap((line) => {
      const pieces = splitAcrossRegions(line, textRegions);
      if (pieces.length > 1) split++;
      return pieces;
    });
    let adopted = 0;
    if (KOHARU_LAYOUT_BUBBLES_HOLD_TEXT && textRegions.length > 0) {
      const grown = adoptAdjoiningLines(textRegions, lines.map(lineShape), balloonBoxes);
      const spoken = takeInBalloonLines(grown.regions, lines.map(lineShape), balloonBoxes);
      adopted = grown.adopted + spoken.taken;
      keepRegions.splice(0, textRegions.length, ...spoken.regions);
      textRegions.splice(0, textRegions.length, ...spoken.regions);
      keepRegions.push(...spoken.apart.map(grow));
    }
    let stackRegions = KOHARU_LAYOUT_BUBBLES_HOLD_TEXT && keepRegions.length > 0 ? lineStackRegions(lines, keepRegions) : [];
    if (stackRegions.length) {
      const cut = cutColumns(stackRegions, lines.map(lineShape));
      if (cut.cuts) {
        columnCuts += cut.cuts;
        // The line read across both columns kept each from stacking whole; with its pieces they do.
        lines = lines.flatMap((line) => splitAcrossRegions(line, cut.regions));
        stackRegions = lineStackRegions(lines, keepRegions);
      }
      const shapes = lines.map(lineShape);
      const taken = new Set(shapes.filter((shape) => regionOf(shape.box, keepRegions) >= 0));
      const grown = adoptAdjoiningLines(stackRegions, shapes.filter((shape) => !taken.has(shape)), []);
      adopted += grown.adopted;
      stackRegions = grown.regions;
    }
    textRegions.push(...stackRegions);
    keepRegions.push(...stackRegions);
    const all = lines.map((line) => {
      const polygon = imageFrameQuad(line.box);
      return { line, text: (line.text ?? '').trim(), polygon, box: boundingBox(polygon), score: scoreOf(line), sure: sureness(line) };
    }).filter(({ text }) => text);
    const isInside = (box: OcrBox): boolean => everyLine || keepRegions.length === 0 || regionOf(box, keepRegions) >= 0;
    const sizes = all.filter(({ text, box }) => isInside(box) && text.length > 1).map(letterSize).sort((a, b) => a - b);
    const isSquare = all.filter(({ text }) => squareLetters(text) > 0).length >= all.length / 2;
    const isUpright = isUprightPage(lines);
    const isDrawn = (line: typeof all[number]): boolean => isSquare && !everyLine && !balloonBoxes.some((balloon) => coverage(line.box, balloon) >= 0.7)
      && isScrap({ ...line, score: line.sure }, isUpright);
    const wanted = new Set(all.filter((line) => !isDrawn(line) && (isInside(line.box) || isWorthReading({ ...line, score: line.sure }, sizes[sizes.length >> 1] ?? 0, layout?.width ?? Infinity, isSquare))));
    // The reading of a word that is translated goes with it.
    for (const line of all) {
      const base = [...wanted].find((other) => other !== line && isReadingOf(line.line, line.box, other.text, other.box));
      if (!base) continue;
      if (!isFurigana(line.text, line.box, base.text, base.box)) line.text = BLURRED;
      wanted.add(line);
    }
    const captions = all.filter((line) => wanted.has(line) && !isInside(line.box)).length;
    for (const line of all) {
      const { text, polygon, box, score } = line;
      if (!wanted.has(line)) {
        dropped++;
        droppedLines.push(`"${text}" ${line.sure.toFixed(2)} ${Math.round(box.x)},${Math.round(box.y)} ${Math.round(box.w)}x${Math.round(box.h)}`);
        continue;
      }
      texts.push(text);
      boxes.push(box);
      scores.push(score);
      polygons.push(polygon);
    }
    console.log(`[OneOcrEngine] ${page.length} OneOCR line(s), ${texts.length} kept in ${textRegions.length} Koharu text region(s)${bubbleRegions ? ` + ${bubbleRegions} balloon(s) without one` : ''}${stackRegions.length ? ` (${stackRegions.length} from line stacks)` : ''}${nested ? ` (${nested} nested dropped)` : ''}, ${dropped} outside${split ? `, ${split} split across regions` : ''}${columnCuts ? `, ${columnCuts} region(s) cut into columns` : ''}${adopted ? `, ${adopted} adjoining line(s) taken in` : ''}${captions ? `, ${captions} caption line(s) outside them kept` : ''}; ${tOcr.toFixed(0)} ms (OneOCR ${msOneOcr.toFixed(0)}, layout ${msLayout.toFixed(0)}).`);
    if (droppedLines.length) console.log(`[OneOcrEngine] outside every text region: ${droppedLines.join(' | ')}`);
    return { texts, boxes, scores, detectionScores: scores.map(() => 1), polygons, textRegions: textRegions.length > 0 ? textRegions : undefined };
  }

  async destroy(): Promise<void> {
    // The OneOCR worker is shared and cheap to keep; it is freed with the offscreen document.
    this.ocr = null;
  }
}
