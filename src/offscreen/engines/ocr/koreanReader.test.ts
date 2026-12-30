import { describe, expect, it } from 'vitest';
import { areKorean, isHangul, isUnread, linesToProbe, settle, squaresOf } from './koreanReader';

const line = (text: string, confidence = 0.99) => ({ text, confidence });

describe('reading Korean pages', () => {
  it('measures how many letters fit into a line, lying or upright', () => {
    const quad = (w: number, h: number) => [{ x: 0, y: 0 }, { x: w, y: 0 }, { x: w, y: h }, { x: 0, y: h }];
    expect(squaresOf(quad(240, 40))).toBe(6);
    expect(squaresOf(quad(40, 240))).toBe(6);
  });

  it('knows a line the usual model could not read', () => {
    expect(isUnread(line('', 0), 6)).toBe(true);
    expect(isUnread(line('H\u536bH', 0.61), 14)).toBe(true);
    expect(isUnread(line('\uff0c ', 0.58), 8)).toBe(true);
    expect(isUnread(line('\u3069\u3053\u3078\u884c\u304f\u306e\uff1f'), 7)).toBe(false);
    expect(isUnread(line('WAIT!'), 3)).toBe(false);
  });

  it('tries the longest lines of a page that is mostly unread', () => {
    const lines = [line('', 0), line('TV'), line('', 0), line('', 0), line('', 0), line('', 0)];
    expect(linesToProbe(lines, [4, 2, 9, 6, 7, 1])).toEqual([2, 4, 3]);
  });

  it('leaves a page alone that was read, whatever its sound effects', () => {
    const read = line('\u4eca\u65e5\u306f\u96e8\u304c\u964d\u308b');
    expect(linesToProbe([read, read, read, line('', 0)], [7, 7, 7, 5])).toEqual([]);
    expect(linesToProbe([line('', 0), line('', 0)], [1.2, 1])).toEqual([]);
    expect(linesToProbe([line('\u4ef6', 0.7), line('\u4ef6rov', 0.44), line('\u516d', 0.81)], [1.3, 2.03, 1.2])).toEqual([]); // three huge effects
    expect(linesToProbe([line('', 0)], [4.5])).toEqual([0]);
    expect(linesToProbe([], [])).toEqual([]);
  });

  it('takes Hangul only when it is clearly there', () => {
    const korean = line('\uc5b4\ub514 \uac00\ub294 \uac70\uc57c?');
    expect(isHangul(korean)).toBe(true);
    expect(isHangul({ ...korean, confidence: 0.4 })).toBe(false);
    expect(isHangul(line('EZ<0?', 0.94))).toBe(false);
    expect(areKorean([korean, korean, line('?', 0.98)])).toBe(true);
    expect(areKorean([korean, line('', 0), line('?', 0.98)])).toBe(false);
    expect(areKorean([])).toBe(false);
  });

  it('takes neither guess for a sound effect both models cannot read', () => {
    const nothing = { text: '', confidence: 0 };
    expect(settle(line('\uc0c1', 0.14), line('\u5f20', 0.55), 1)).toEqual(nothing);
    expect(settle(line('?', 0.6), line('\u5206r', 0.6), 3)).toEqual(nothing);
    expect(settle(line('\ud5c9'), line('\u5f20', 0.9), 1).text).toBe('\ud5c9');
    expect(settle(line('', 0), line('\u5929\u4e0b\u7b2c\u4e00'), 4).text).toBe('\u5929\u4e0b\u7b2c\u4e00'); // Chinese on a Korean page
    expect(settle(line('TV'), undefined, 2).text).toBe('TV');
  });
});
