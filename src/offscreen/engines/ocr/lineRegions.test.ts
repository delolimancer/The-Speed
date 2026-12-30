import { describe, expect, it } from 'vitest';
import { adoptAdjoiningLines, columnBorder, cutColumns, findRowGaps, hasInk, type LineShape, takeInBalloonLines } from './lineRegions';

const line = (x: number, y: number, w: number, h: number, words: [number, number][] = [[x, x + w]], letters = 5): LineShape =>
  ({ box: { x, y, w, h }, words: words.map(([a, b]) => ({ x: a, y, w: b - a, h })), letters });

/** Page 1 of One Piece: two texts in a stepped caption, OneOCR's boxes. */
const stepped = [
  line(880, 169, 81, 22), line(867, 196, 106, 23), line(895, 221, 56, 21),
  line(738, 237, 248, 33, [[739, 855], [859, 927], [946, 986]]),
  line(756, 263, 77, 22), line(769, 288, 58, 22), line(894, 271, 55, 24), line(851, 296, 137, 25), line(745, 314, 101, 22),
  line(890, 324, 59, 21), line(742, 338, 108, 24, [[742, 789], [805, 851]]), line(760, 362, 79, 23), line(847, 348, 141, 24),
  line(876, 375, 91, 24, [[876, 898], [914, 968]]), line(769, 388, 49, 21),
];
const caption = { x: 730, y: 160, w: 265, h: 260 };

describe('columns', () => {
  it('finds the border between two texts that OneOCR reads across', () => {
    const border = columnBorder(caption, stepped);
    expect(border).toBeGreaterThan(855);
    expect(border).toBeLessThan(859);
    expect(cutColumns([caption], stepped)).toMatchObject({ cuts: 1, regions: [{ x: 730 }, { x: border }] });
  });

  it('leaves one column alone, also when rows are read in two pieces', () => {
    const paragraph = [line(100, 0, 200, 20), line(110, 26, 80, 20), line(210, 26, 80, 20), line(120, 52, 70, 20), line(205, 53, 80, 20), line(130, 78, 140, 20)];
    expect(columnBorder({ x: 90, y: -5, w: 220, h: 110 }, paragraph)).toBeNull();
  });

  it('leaves vertical text alone', () => {
    const vertical = [0, 30, 60, 90, 120].map((x, i) => line(x, i * 7, 20, 100));
    expect(columnBorder({ x: -5, y: -5, w: 160, h: 150 }, vertical)).toBeNull();
  });
});

describe('adjoining lines', () => {
  const block = [line(149, 1217, 46, 21), line(100, 1240, 142, 24), line(107, 1265, 129, 22), line(85, 1314, 173, 24), line(150, 1339, 45, 28)];
  const region = { x: 81, y: 1213, w: 181, h: 158 };
  const last = line(107, 1355, 127, 43);

  it('takes the emphasised last line of a caption', () => {
    const { regions, adopted } = adoptAdjoiningLines([region], [...block, last], []);
    expect(adopted).toBe(1);
    expect(regions[0].y + regions[0].h).toBe(1398);
  });

  it('leaves out lines that are apart, much larger, beside the block or outside its balloon', () => {
    for (const other of [line(107, 1400, 127, 30), line(60, 1360, 230, 90), line(240, 1355, 127, 30)]) {
      expect(adoptAdjoiningLines([region], [...block, other], []).adopted).toBe(0);
    }
    expect(adoptAdjoiningLines([region], [...block, last], [{ x: 70, y: 1200, w: 200, h: 170 }]).adopted).toBe(0);
  });
});

describe('rows OneOCR left out', () => {
  // "NOW / (YOU'LL) / HAVE TO / TAKE ME", OneOCR's boxes.
  const rows = [line(837, 228, 69, 32), line(816, 299, 115, 35), line(816, 334, 118, 37)];
  const balloon = { x: 780, y: 60, w: 220, h: 380 };

  it('finds the room of a missing row, only inside a block', () => {
    expect(findRowGaps(rows, [balloon])).toEqual([{ gap: { x: 816, y: 260, w: 115, h: 39 }, around: { x: 816, y: 228, w: 115, h: 106 } }]);
    expect(findRowGaps(rows, [])).toEqual([]);
    expect(findRowGaps([rows[0], line(830, 262, 80, 32), rows[1]], [balloon])).toEqual([]);
    expect(findRowGaps([rows[0], line(560, 262, 350, 32), rows[1]], [{ x: 550, y: 60, w: 450, h: 380 }])).toEqual([]);
  });

  it('tells lettering from paper and from artwork', () => {
    const image = (paint: (x: number, y: number) => boolean) => {
      const data = new Uint8ClampedArray(100 * 40 * 4).fill(255);
      for (let y = 0; y < 40; y++) for (let x = 0; x < 100; x++) if (paint(x, y)) data.fill(0, (y * 100 + x) * 4, (y * 100 + x) * 4 + 3);
      return { width: 100, height: 40, data };
    };
    const box = { x: 0, y: 0, w: 100, h: 40 };
    expect(hasInk(image(() => false), box)).toBe(false);
    expect(hasInk(image((x, y) => x % 10 < 2 && y > 8 && y < 30), box)).toBe(true);
    expect(hasInk(image((_, y) => y < 2), box)).toBe(false);
  });
});

describe('takeInBalloonLines', () => {
  const line = (x: number, y: number, w: number, h: number) => ({ box: { x, y, w, h }, words: [], letters: 4 });
  const balloon = { x: 700, y: 80, w: 300, h: 440 };

  it('grows the region of one column over the rest of the speech, column by column', () => {
    const lines = [line(860, 150, 50, 290), line(805, 150, 50, 190), line(750, 150, 50, 140)];
    const grown = takeInBalloonLines([{ x: 855, y: 145, w: 60, h: 300 }], lines, [balloon]);
    expect(grown).toEqual({ regions: [{ x: 750, y: 145, w: 165, h: 300 }], apart: [], taken: 2 });
  });

  it('keeps a line far from the region apart, as another speech of the balloon', () => {
    const grown = takeInBalloonLines([{ x: 720, y: 400, w: 60, h: 100 }], [line(930, 100, 50, 200)], [balloon]);
    expect(grown.apart).toEqual([{ x: 930, y: 100, w: 50, h: 200 }]);
    expect(grown.regions).toEqual([{ x: 720, y: 400, w: 60, h: 100 }]);
  });

  it('leaves alone what is outside the balloon, and balloons without a region', () => {
    const region = { x: 855, y: 145, w: 60, h: 300 };
    const outside = [line(400, 700, 200, 60), line(980, 200, 100, 60)];
    expect(takeInBalloonLines([region], outside, [balloon])).toEqual({ regions: [region], apart: [], taken: 0 });
    expect(takeInBalloonLines([region], [line(100, 900, 50, 200)], [balloon, { x: 50, y: 850, w: 200, h: 300 }]).taken).toBe(0);
  });
});
