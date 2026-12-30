import { describe, expect, it, vi } from 'vitest';
import { changedPixels, edgeRow, goesOn, isAcross, isPlain, NO_SEAM, reaches, reachesOut, SeamStore } from './pageSeams';

const picture = (width: number, rows: number[][]) => {
  const data = new Uint8ClampedArray(width * rows.length * 4).fill(255);
  rows.forEach((row, y) => row.forEach((value, x) => data.fill(value, (y * width + x) * 4, (y * width + x) * 4 + 3)));
  return { width, height: rows.length, data };
};
const paper = (width: number, ink: [number, number][] = []) =>
  Uint8Array.from({ length: width }, (_, x) => (ink.some(([from, to]) => x >= from && x < to) ? 10 : 250));

describe('the edges of a picture', () => {
  it('knows a blank edge from one where something is cut', () => {
    const image = picture(4, [[250, 252, 249, 251], [250, 10, 249, 251]]);
    expect(isPlain(edgeRow(image, 'above'))).toBe(true);
    expect(isPlain(edgeRow(image, 'below'))).toBe(false);
  });

  it('sees whether a drawing goes on in the next picture', () => {
    const outline = paper(400, [[100, 104], [300, 304]]);
    expect(goesOn(outline, paper(400, [[99, 103], [302, 306]]))).toBe(true); // a balloon, slightly slanted
    expect(goesOn(outline, paper(400, [[20, 60]]))).toBe(false); // another page
    expect(goesOn(outline, paper(400))).toBe(false);
    expect(goesOn(outline, paper(390, [[100, 104]]))).toBe(false); // not the same strip
  });
});

describe('the joined picture', () => {
  it('reaches further when a speech is longer than the first attempt, up to both whole pictures', () => {
    expect(reaches(800, 1200, 1200)).toEqual([{ up: 480, down: 480 }, { up: 960, down: 960 }, { up: 1200, down: 1200 }]);
    expect(reaches(800, 300, 1000)).toEqual([{ up: 300, down: 480 }, { up: 300, down: 960 }, { up: 300, down: 1000 }]);
    expect(reaches(800, 300, 200)).toEqual([{ up: 300, down: 200 }]);
  });

  it('takes only speeches on both sides of the cut', () => {
    expect(isAcross({ x: 0, y: 440, w: 100, h: 80 }, 480)).toBe(true);
    expect(isAcross({ x: 0, y: 400, w: 100, h: 81 }, 480)).toBe(false);
    expect(isAcross({ x: 0, y: 479, w: 100, h: 60 }, 480)).toBe(false);
  });

  it('notices a speech that may go on outside', () => {
    const box = { x: 100, y: 20, w: 300, h: 600 };
    expect(reachesOut(box, 800, 960, { up: true, down: true })).toBe(true);
    expect(reachesOut(box, 800, 960, { up: false, down: true })).toBe(false);
    expect(reachesOut({ ...box, y: 0 }, 800, 960, { up: false, down: true })).toBe(true);
    expect(reachesOut({ ...box, y: 200 }, 800, 960, { up: true, down: true })).toBe(false);
  });

  it('hands over only the pixels that changed', () => {
    const plain = [250, 250, 250];
    const before = picture(3, [plain, plain, [250, 10, 250], plain]);
    const after = picture(3, [plain, plain, [250, 250, 90], plain]);
    const changed = changedPixels(before, after)!;
    expect([changed.top, changed.height]).toEqual([2, 1]);
    expect(Array.from(changed.data)).toEqual([0, 0, 0, 0, 250, 250, 250, 255, 90, 90, 90, 255]);
    expect(changedPixels(before, before)).toBeNull();
  });
});

describe('SeamStore', () => {
  it('works a cut out once for both pictures', async () => {
    const store = new SeamStore();
    const make = vi.fn(async () => ({ ...NO_SEAM }));
    expect(await store.get('a|b', make)).toBe(await store.get('a|b', make));
    expect(make).toHaveBeenCalledTimes(1);
  });

  it('leaves both pictures as drawn when it cannot be worked out', async () => {
    const store = new SeamStore();
    const make = vi.fn(async () => { throw new Error('gone'); });
    expect(await store.get('a|b', make)).toBe(NO_SEAM);
    expect(await store.get('a|b', make)).toBe(NO_SEAM);
    expect(make).toHaveBeenCalledTimes(1);
  });

  it('forgets the oldest cuts', async () => {
    const store = new SeamStore(2);
    const make = vi.fn(async () => NO_SEAM);
    for (const key of ['1', '2', '3', '1']) await store.get(key, make);
    expect(make).toHaveBeenCalledTimes(4);
  });
});
