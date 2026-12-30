import { describe, expect, it } from 'vitest';
import { isTallPicture, pictureSize, takeApart } from './tallPages';

const W = 100;
/** White paper with drawings (stripes) in the given rows. */
function strip(height: number, ...drawn: [number, number][]) {
  const data = new Uint8ClampedArray(W * height * 4).fill(255);
  for (const [from, to] of drawn) for (let y = from; y < to; y++) for (let x = 0; x < W; x++) if (x % 20 < 10) data.fill(0, (y * W + x) * 4, (y * W + x) * 4 + 3);
  return { width: W, height, data };
}

describe('takeApart', () => {
  it('cuts in the blank stretches and leaves them out', () => {
    const { pieces, cuts } = takeApart(strip(1000, [50, 200], [300, 440], [700, 850]));
    expect(cuts).toEqual([]);
    expect(pieces).toEqual([{ top: 45, height: 160 }, { top: 295, height: 150 }, { top: 695, height: 160 }]);
  });

  it('does not cut between two lines of a text', () => {
    // Lines 20 rows high with 5 rows between them, then a real gap.
    const lines = Array.from({ length: 6 }, (_, i): [number, number] => [100 + i * 25, 120 + i * 25]);
    const { pieces, cuts } = takeApart(strip(900, ...lines, [400, 500]));
    expect(cuts).toEqual([]);
    expect(pieces.every(({ top, height }) => lines.every(([from, to]) => (from >= top && to <= top + height) || to <= top || from >= top + height))).toBe(true);
  });

  it('covers a drawing without any gap, cut where the least is drawn', () => {
    const image = strip(700, [0, 700]);
    for (let x = 0; x < W; x++) image.data.fill(x < 50 ? 0 : 255, (170 * W + x) * 4, (170 * W + x) * 4 + 3); // one edge only
    const { pieces, cuts } = takeApart(image);
    expect(cuts[0]).toEqual({ at: 170, isLoose: true });
    expect(pieces[0]).toEqual({ top: 0, height: 170 });
    pieces.slice(1).forEach(({ top }, i) => expect(top).toBe(pieces[i].top + pieces[i].height));
    expect(pieces.reduce((sum, { height }) => sum + height, 0)).toBe(700);
    expect(pieces.every(({ height }) => height <= 240)).toBe(true);
  });

  it('has nothing to do for blank pictures, and knows tall ones', () => {
    expect(takeApart(strip(500)).pieces).toEqual([]);
    expect([isTallPicture(690, 8280), isTallPicture(800, 1200), isTallPicture(690, 2000)]).toEqual([true, false, false]);
  });
});

describe('pictureSize', () => {
  const file = (size: number, ...parts: [number, number[]][]): ArrayBuffer => {
    const bytes = new Uint8Array(size);
    for (const [at, values] of parts) bytes.set(values, at);
    return bytes.buffer;
  };
  const text = (value: string): number[] => Array.from(value, (c) => c.charCodeAt(0));

  it('reads the size of the usual formats without decoding them', () => {
    expect(pictureSize(file(40, [0, [0x89, ...text('PNG')]], [16, [0, 0, 2, 0xb2, 0, 0, 0x37, 0xdc]]))).toEqual({ width: 690, height: 14300 });
    expect(pictureSize(file(60, [0, [0xff, 0xd8, 0xff, 0xe0, 0, 16]], [20, [0xff, 0xc2, 0, 17, 8, 0x37, 0xdc, 0x02, 0xb2]]))).toEqual({ width: 690, height: 14300 });
    expect(pictureSize(file(40, [0, text('RIFF')], [8, text('WEBPVP8X')], [24, [0xb1, 0x02, 0, 0xdb, 0x37, 0]]))).toEqual({ width: 690, height: 14300 });
    expect(pictureSize(file(40, [0, text('RIFF')], [8, text('WEBPVP8 ')], [26, [0xb2, 0x02, 0xdc, 0x37]]))).toEqual({ width: 690, height: 14300 });
    expect(pictureSize(file(40, [0, text('GIF89a')], [6, [0xb2, 0x02, 0xdc, 0x37]]))).toEqual({ width: 690, height: 14300 });
  });

  it('says so when it does not know the file', () => {
    expect(pictureSize(file(40))).toBeNull();
    expect(pictureSize(file(4))).toBeNull();
    expect(pictureSize(file(40, [0, [0xff, 0xd8, 0, 0]]))).toBeNull();
  });
});
