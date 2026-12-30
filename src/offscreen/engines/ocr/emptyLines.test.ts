import { beforeEach, describe, expect, it, vi } from 'vitest';
import { PaddleOcrEngine, widened } from './PaddleOcrEngine';

const quad = (x: number, y: number, w: number, h: number) => [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }];

/** An engine whose model reads a line only when it is cut out as `needs` says (its thickness), as measured on real pages. */
function engineFor(lines: { text: string; needs: (thickness: number) => boolean }[]) {
  const engine = new PaddleOcrEngine('v6-small') as any;
  engine.isInitialized = true;
  engine.service = { recognitor: {}, options: { recognition: { charactersDictionary: [] } } };
  engine.koreanReader = vi.fn(async () => null);
  engine.readLines = vi.fn(async (_canvas: unknown, polygons: { x: number; y: number }[][]) => polygons.map(([a, b]) => {
    const line = lines[Math.round((a.x + b.x) / 2 / 100)];
    return line.needs(b.x - a.x) ? { text: line.text, confidence: 0.9 } : { text: '', confidence: 0 };
  }));
  return { engine, read: () => engine.recognizeCropsFromCanvas({}, lines.map((_, i) => quad(i * 100 - 15, 50, 30, 200))) };
}
const always = { text: '\u3069\u3053\u3078\u884c\u304f\u306e', needs: () => true };

describe('lines that came back empty', () => {
  beforeEach(() => { vi.spyOn(console, 'log').mockImplementation(() => {}); });

  it('are read again, cut out wider, then narrower', async () => {
    const { engine, read } = engineFor([always, { text: '\u4f7f\u547d', needs: (w) => w > 33 }, always, { text: '\u738b\u56fd', needs: (w) => w < 28 }, always, always]);
    expect((await read()).texts).toEqual([always.text, '\u4f7f\u547d', always.text, '\u738b\u56fd', always.text, always.text]);
    expect(engine.readLines.mock.calls.map(([, polygons]: any) => polygons.length)).toEqual([6, 2, 1]);
  });

  it('cost nothing on a page that was read, and stay empty when nothing helps', async () => {
    const good = engineFor([always, always]);
    await good.read();
    expect(good.engine.readLines).toHaveBeenCalledTimes(1);
    const bad = engineFor([always, always, always, { text: 'x', needs: () => false }]);
    expect((await bad.read()).texts[3]).toBe('');
  });

  it('are left when most of the page is: another script', async () => {
    const { engine, read } = engineFor([always, { text: 'x', needs: () => false }, { text: 'x', needs: () => false }]);
    await read();
    expect(engine.readLines).toHaveBeenCalledTimes(1);
  });
});

describe('a wider cut', () => {
  it('grows by the same amount on all sides, also of a slanted line', () => {
    expect(widened(quad(100, 50, 20, 200), 0.1)).toEqual(quad(98, 48, 24, 204));
    const [a, , c] = widened([{ x: 0, y: 0 }, { x: 30, y: 40 }, { x: 22, y: 46 }, { x: -8, y: 6 }], 0.1);
    expect([a.x, a.y, c.x, c.y].map((v) => Math.round(v * 10) / 10)).toEqual([0.2, -1.4, 21.8, 47.4]);
  });
});
