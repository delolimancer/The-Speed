import type { OcrResult } from '../engines/ocr/BaseOcrEngine';
import { isAcross } from '../services/pageSeams';

/** A line this close to the top or bottom of the picture may go on in the next one. */
const EDGE_PX = 3;
/** Share of the outermost row that strokes of a cut line cover: a clear margin has none, a frame fills it. */
const MIN_STROKES = 0.04;
const MAX_STROKES = 0.7;
/** Letters lower than this share of their full height are not read as what they are. */
const READABLE_HEIGHT = 0.7;
const CJK = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/gu;

type Picture = { width: number; height: number; data: Uint8ClampedArray };
type Box = { x: number; y: number; w: number; h: number };

const median = (values: number[]): number => values.slice().sort((a, b) => a - b)[values.length >> 1] ?? 0;

/** Whether strokes run out of the picture at the end of this line's box that touches it. */
function runsOut(image: Picture, box: Box): boolean {
  const x0 = Math.max(0, Math.round(box.x));
  const x1 = Math.min(image.width, Math.round(box.x + box.w));
  const y0 = Math.max(0, Math.round(box.y));
  const y1 = Math.min(image.height, Math.round(box.y + box.h));
  const rows: number[] = [];
  if (box.y <= EDGE_PX) rows.push(0);
  if (box.y + box.h >= image.height - EDGE_PX) rows.push(image.height - 1);
  if (rows.length === 0 || x1 - x0 < 4 || y1 - y0 < 2) return false;
  const light = (x: number, y: number): number => {
    const i = (y * image.width + x) * 4;
    return (image.data[i] * 77 + image.data[i + 1] * 150 + image.data[i + 2] * 29) >> 8;
  };
  const inside: number[] = [];
  for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) inside.push(light(x, y));
  const paper = median(inside);
  return rows.some((y) => {
    let strokes = 0;
    for (let x = x0; x < x1; x++) if (Math.abs(light(x, y) - paper) > 80) strokes++;
    const share = strokes / (x1 - x0);
    return share >= MIN_STROKES && share <= MAX_STROKES;
  });
}

/**
 * Leaves out lines of which the picture shows only a part of every letter.
 *
 * Long strips are cut into pictures of equal height without regard to the text, so a line can lie on the cut. Read from
 * its lower half, a sentence came out as other characters and their "translation" was written over it. Such a line stays
 * as it is drawn. A line that lost only a little is read correctly and stays in.
 *
 * @param result - The lines as recognised.
 * @param image - The picture they were read from.
 * @returns The result, without the lines cut in half.
 */
export function withoutCutLines(result: OcrResult, image: Picture | undefined): OcrResult {
  const { texts, boxes } = result;
  if (!image || !boxes || boxes.length !== texts.length) return result;
  const flat = (box: Box): boolean => box.w >= 1.5 * box.h;
  const touches = (box: Box): boolean => box.y <= EDGE_PX || box.y + box.h >= image.height - EDGE_PX;
  const usual = median(boxes.filter((box) => flat(box) && !touches(box)).map((box) => box.h));
  const cut = new Set<number>();
  boxes.forEach((box, i) => {
    if (!flat(box) || !touches(box)) return;
    const letters = Array.from(texts[i].replace(/\s/g, ''));
    const square = (texts[i].match(CJK)?.length ?? 0) >= 0.5 * letters.length;
    const full = square ? box.w / Math.max(1, letters.length) : usual; // these letters are as high as they are wide
    if (box.h < READABLE_HEIGHT * full && runsOut(image, box)) cut.add(i);
  });
  if (cut.size === 0) return result;
  console.log(`[OcrManager] Left as drawn, cut off by the edge of the picture: ${[...cut].map((i) => `"${texts[i]}"`).join(' ')}`);
  const keep = <T>(list: T[]): T[] => (list.length === texts.length ? list.filter((_, i) => !cut.has(i)) : list);
  return {
    ...result,
    texts: keep(texts),
    boxes: keep(boxes),
    ...(result.scores && { scores: keep(result.scores) }),
    ...(result.detectionScores && { detectionScores: keep(result.detectionScores) }),
    ...(result.polygons && { polygons: keep(result.polygons) }),
  };
}

/** Keeps some blocks of a result in every list that has one entry per block. */
function pickBlocks(result: OcrResult, kept: number[]): OcrResult {
  const count = result.texts.length;
  const pick = <T>(list: T[] | undefined): T[] | undefined => (list?.length === count ? kept.map((i) => list[i]) : list);
  const place = new Map(kept.map((from, to) => [from, to]));
  return {
    ...result,
    texts: pick(result.texts)!,
    boxes: pick(result.boxes)!,
    scores: pick(result.scores),
    polygons: pick(result.polygons),
    directions: pick(result.directions),
    fontSizes: pick(result.fontSizes),
    angles: pick(result.angles),
    lineCounts: pick(result.lineCounts),
    groupLineIndices: pick(result.groupLineIndices),
    typesetBoxes: pick(result.typesetBoxes),
    contourPoints: pick(result.contourPoints),
    artwork: result.artwork?.flatMap((item) => (place.has(item.index) ? [{ ...item, index: place.get(item.index)! }] : [])),
  };
}

const holds = (box: Box, x: number, y: number, margin = 0): boolean =>
  x >= box.x - margin && x <= box.x + box.w + margin && y >= box.y - margin && y <= box.y + box.h + margin;

/**
 * Leaves out the lines of speeches that are translated together with the next picture of the strip (pageSeams.ts).
 *
 * @param result - The lines as recognised.
 * @param handled - Those speeches, in this picture's coordinates.
 */
export function withoutHandledLines(result: OcrResult, handled: readonly Box[] | undefined): OcrResult {
  if (!handled?.length) return result;
  const kept = result.boxes.flatMap(({ x, y, w, h }, i) =>
    (handled.some((box) => holds(box, x + w / 2, y + h / 2, Math.min(w, h) / 4)) ? [] : [i]));
  if (kept.length === result.texts.length) return result;
  const detectionScores = result.detectionScores?.length === result.texts.length ? kept.map((i) => result.detectionScores![i]) : result.detectionScores;
  return { ...pickBlocks(result, kept), detectionScores };
}

/**
 * Of the joined ends of two pictures, only the speeches across the cut: each picture translates its own.
 *
 * Two speeches can share one balloon, or two that touch. The one across the cut is laid out for the whole balloon, so the
 * other one has to be laid out with it.
 *
 * @param balloons - Balloons of the joined picture.
 */
export function onlyAcross(result: OcrResult, cut: number | undefined, balloons: readonly Box[] = []): OcrResult {
  if (cut === undefined) return result;
  const shared = balloons.filter((balloon) => isAcross(balloon, cut));
  const kept = result.boxes.flatMap((box, i) =>
    (isAcross(box, cut) || shared.some((balloon) => holds(balloon, box.x + box.w / 2, box.y + box.h / 2)) ? [i] : []));
  const boxes = kept.map((i) => result.boxes[i]);
  return {
    ...pickBlocks(result, kept),
    rawPolygons: result.rawPolygons?.filter((line) => {
      const x = line.reduce((sum, p) => sum + p.x, 0) / line.length;
      const y = line.reduce((sum, p) => sum + p.y, 0) / line.length;
      return boxes.some((box) => holds(box, x, y));
    }),
  };
}
