import { describe, expect, it } from 'vitest';
import { resolveNestedTextRegions } from './OneOcrEngine';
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
