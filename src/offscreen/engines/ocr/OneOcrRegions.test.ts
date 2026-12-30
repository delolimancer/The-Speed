import { describe, expect, it } from 'vitest';
import { joinRegionsAlongLines, resolveNestedTextRegions, type OneOcrLine } from './OneOcrEngine';
import { layoutTextRegionOf } from '../../services/OcrManager';

const box = (x0: number, y0: number, x1: number, y1: number) => ({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });

describe('Koharu text regions for line grouping', () => {
  it('splits a double balloon into its two speeches (SPY x FAMILY 146, page 2)', () => {
    // RF-DETR text regions of the top tier: one per balloon, plus the double balloon three times
    // (both columns 0.59, right column 0.53, left column 0.41).
    const single = box(91, 42, 172, 130);
    const both = box(288, 26, 429, 142);
    const right = box(365, 39, 429, 143);
    const left = box(288, 23, 359, 144);
    const resolved = resolveNestedTextRegions([single, both, right, left]);
    expect(resolved).toEqual([single, right, left]);
  });

  it('keeps the outer region when it holds a single nested duplicate', () => {
    const outer = box(100, 100, 200, 260);
    const inner = box(110, 120, 190, 240);
    expect(resolveNestedTextRegions([inner, outer])).toEqual([outer]);
  });

  it('keeps the outer region when its parts leave most of it uncovered', () => {
    const outer = box(0, 0, 200, 200);
    const a = box(10, 10, 60, 60);
    const b = box(120, 120, 170, 170);
    expect(resolveNestedTextRegions([outer, a, b])).toEqual([outer]);
  });

  it('assigns a line to the region that holds most of it', () => {
    const regions = [box(288, 23, 359, 144), box(365, 39, 429, 143)];
    const quad = (x0: number, y0: number, x1: number, y1: number) => [
      { x: x0, y: y0 }, { x: x1, y: y0 }, { x: x1, y: y1 }, { x: x0, y: y1 },
    ];
    expect(layoutTextRegionOf(quad(292, 80, 355, 93), regions)).toBe(0);
    expect(layoutTextRegionOf(quad(370, 80, 425, 93), regions)).toBe(1);
    // A line read across both columns belongs to neither.
    expect(layoutTextRegionOf(quad(292, 80, 432, 93), regions)).toBe(-1);
  });
});

describe('regions drawn around single characters', () => {
  /** An upright line: characters of 38 pixels with the given room between them. */
  const upright = (text: string, gaps: number[]): OneOcrLine => {
    let y = 100;
    const words = Array.from(text).map((letter, i) => {
      y += i ? 38 + gaps[i - 1] : 0;
      return { text: letter, conf: 1, box: [[500, y], [538, y], [538, y + 38], [500, y + 38]] as [[number, number], [number, number], [number, number], [number, number]] };
    });
    return { text, box: [[500, 100], [538, 100], [538, y + 38], [500, y + 38]], words };
  };

  it('become one region when the characters stand in one line', () => {
    const line = upright('\u52a9\u3051\u3066\u304f\u308c', [6, 6, 6, 6]);
    const regions = [{ x: 496, y: 96, w: 46, h: 134 }, { x: 496, y: 228, w: 46, h: 46 }, { x: 496, y: 272, w: 46, h: 46 }, { x: 10, y: 10, w: 50, h: 50 }];
    expect(joinRegionsAlongLines([line], regions)).toEqual([{ x: 496, y: 96, w: 46, h: 222 }, { x: 10, y: 10, w: 50, h: 50 }]);
  });

  it('stay apart when there is room between two speeches, and for words', () => {
    const regions = [{ x: 496, y: 96, w: 46, h: 90 }, { x: 496, y: 216, w: 46, h: 90 }];
    expect(joinRegionsAlongLines([upright('\u3048\u3048\u306f\u3044', [6, 40, 6])], regions)).toEqual(regions);
    expect(joinRegionsAlongLines([upright('ABCD', [6, 6, 6])], [{ x: 496, y: 96, w: 46, h: 46 }, { x: 496, y: 140, w: 46, h: 46 }])).toHaveLength(2);
  });
});
