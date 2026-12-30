import { describe, expect, it } from 'vitest';
import type { OcrResult } from '../engines/ocr/BaseOcrEngine';
import { onlyAcross, withoutCutLines, withoutHandledLines } from './cutLines';

const W = 400, H = 300;
/** White paper with upright strokes, one every 20 pixels, in the given boxes. */
function picture(...lines: { x: number; y: number; w: number; h: number }[]) {
  const data = new Uint8ClampedArray(W * H * 4).fill(255);
  for (const { x, y, w, h } of lines) {
    for (let py = y; py < y + h; py++) for (let px = x; px < x + w; px++) if (px % 20 < 4) data.fill(0, (py * W + px) * 4, (py * W + px) * 4 + 3);
  }
  return { width: W, height: H, data };
}
const read = (...lines: [string, { x: number; y: number; w: number; h: number }][]) => ({
  texts: lines.map(([text]) => text), boxes: lines.map(([, box]) => box), scores: lines.map(() => 0.95), detectionScores: lines.map(() => 1),
  polygons: lines.map(([, { x, y, w, h }]) => [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }]),
}) as unknown as OcrResult;

const whole = () => ({ x: 60, y: 120, w: 280, h: 42 });

describe('withoutCutLines', () => {
  const half = { x: 80, y: 0, w: 248, h: 21 };
  const whole = { x: 60, y: 120, w: 280, h: 42 };

  it('leaves out the lower half of a line on the cut between two pictures', () => {
    const result = withoutCutLines(read(['2\u51fa\u592a\u4e03\u30e0\u5341', half], ['\u304a\u8179\u304c\u7a7a\u3044\u305f\u306a', whole]), picture(half, whole));
    expect(result.texts).toEqual(['\u304a\u8179\u304c\u7a7a\u3044\u305f\u306a']);
    expect([result.boxes, result.scores, result.detectionScores, result.polygons].map((list) => list!.length)).toEqual([1, 1, 1, 1]);
  });

  it('compares Latin letters with the other lines of the picture', () => {
    const image = picture(half, whole);
    expect(withoutCutLines(read(['TWNRPOW', half], ['TOMORROW', whole]), image).texts).toEqual(['TOMORROW']);
    expect(withoutCutLines(read(['TWNRPOW', half]), image).texts).toEqual(['TWNRPOW']); // nothing to compare with
  });

  it('keeps lines that lost little, lines with a margin, and upright columns', () => {
    const little = { x: 60, y: 0, w: 280, h: 36 };
    const text = '\u304a\u8179\u304c\u7a7a\u3044\u305f\u306a';
    expect(withoutCutLines(read([text, little]), picture(little)).texts).toHaveLength(1);
    expect(withoutCutLines(read([text, half]), picture({ ...half, y: 4, h: 17 })).texts).toHaveLength(1);
    const column = { x: 300, y: 200, w: 40, h: 100 };
    expect(withoutCutLines(read([text, column]), picture(column)).texts).toHaveLength(1);
  });
});

describe('speeches across the cut between two pictures', () => {
  const across = { x: 100, y: 440, w: 200, h: 90 };
  const above = { x: 100, y: 100, w: 200, h: 40 };
  const merged = { ...read(['above', above], ['across', across]), rawPolygons: [above, across].map(({ x, y, w, h }) => [{ x, y }, { x: x + w, y: y + h }]),
    directions: ['h', 'v'], groupLineIndices: [[0], [1, 2]], artwork: [{ index: 0, kind: 'fragment' }, { index: 1, kind: 'sound-effect' }] } as unknown as OcrResult;

  it('are all that is taken from the joined picture', () => {
    const result = onlyAcross(merged, 480);
    expect(result.texts).toEqual(['across']);
    expect(result.boxes).toEqual([across]);
    expect(result.directions).toEqual(['v']);
    expect(result.groupLineIndices).toEqual([[1, 2]]);
    expect(result.rawPolygons).toHaveLength(1);
    expect(result.artwork).toEqual([{ index: 0, kind: 'sound-effect' }]);
    expect(onlyAcross(merged, 300).texts).toEqual([]);
    expect(onlyAcross(merged, undefined)).toBe(merged);
  });

  it('come with the other speeches of their balloon', () => {
    const balloon = { x: 80, y: 80, w: 260, h: 480 };
    expect(onlyAcross(merged, 480, [balloon]).texts).toEqual(['above', 'across']);
    expect(onlyAcross(merged, 480, [{ ...balloon, h: 120 }]).texts).toEqual(['across']); // ends above the cut
  });

  it('are left out of the pictures themselves', () => {
    const lines = read(['whole', whole()], ['half', { x: 110, y: 270, w: 180, h: 30 }]);
    const result = withoutHandledLines(lines, [{ x: 100, y: 262, w: 200, h: 90 }]);
    expect(result.texts).toEqual(['whole']);
    expect(result.detectionScores).toHaveLength(1);
    expect(withoutHandledLines(lines, [])).toBe(lines);
  });
});
