import { describe, expect, it } from 'vitest';
import { joinStackedCharacters, troubleIn, type OneOcrLine } from './OneOcrEngine';

type Box = [number, number, number, number];
const quad = ([x0, y0, x1, y1]: Box): OneOcrLine['box'] => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
const line = (text: string, box: Box, conf = 0.95, words?: [string, Box][]): OneOcrLine =>
  ({ text, box: quad(box), words: words ? words.map(([t, b]) => ({ text: t, box: quad(b), conf })) : [{ text, box: quad(box), conf }] });
const texts = (lines: OneOcrLine[]) => lines.map((l) => l.text);
const long = line('大変じゃろうが', [500, 16, 526, 181]);

describe('letters of one short column', () => {
  const balloon = { x: 0, y: 0, w: 80, h: 110 };
  it('are put together inside a balloon', () => {
    expect(texts(joinStackedCharacters([long, line('私', [21, 27, 59, 54]), line('も', [28, 54, 44, 81])], [balloon]))).toEqual(['大変じゃろうが', '私も']);
    expect(texts(joinStackedCharacters([long, line('い', [20, 20, 44, 40]), line('い', [20, 44, 44, 64]), line('ぜ', [20, 68, 44, 92])], [balloon]))).toEqual(['大変じゃろうが', 'いいぜ']);
  });

  it('lose the furigana that was read as one sign beside the kanji', () => {
    const me = line('俺书', [19, 25, 59, 51], 0.95, [['俺', [19, 25, 39, 51]], ['书', [47, 25, 59, 49]]]);
    expect(texts(joinStackedCharacters([long, me, line('も', [23, 54, 39, 82])], [balloon]))).toEqual(['大変じゃろうが', '俺も']);
  });

  it('stay apart outside balloons, side by side, far apart, and on pages written from left to right', () => {
    const [a, b] = [line('ゴ', [20, 20, 44, 40]), line('ゴ', [20, 44, 44, 64])];
    expect(joinStackedCharacters([long, a, b], [])).toHaveLength(3);
    expect(joinStackedCharacters([long, line('え', [20, 20, 44, 40]), line('あ', [50, 22, 72, 42])], [balloon])).toHaveLength(3);
    expect(joinStackedCharacters([long, line('え', [20, 10, 44, 30]), line('あ', [20, 70, 44, 90])], [balloon])).toHaveLength(3);
    expect(joinStackedCharacters([line('あいうえお', [200, 20, 300, 44]), a, b], [balloon])).toHaveLength(3);
  });
});

describe('trouble in a balloon', () => {
  it('is letters alone, doubtful lines and lines read across the columns', () => {
    const good = [line('売られた', [20, 20, 44, 110]), line('母親に', [50, 20, 74, 90])];
    expect(troubleIn(good, true)).toEqual({ trouble: 0, letters: 7 });
    expect(troubleIn([...good, line('だ', [80, 20, 100, 40])], true).trouble).toBe(1);
    expect(troubleIn([line('売られた', [20, 20, 44, 110], 0.6)], true).trouble).toBe(1);
    expect(troubleIn([line('売 は 母', [20, 20, 110, 44]), line('られ親', [20, 50, 110, 74])], true).trouble).toBe(2);
    expect(troubleIn([line('売 は 母', [20, 20, 110, 44])], false).trouble).toBe(0);
  });

  it('is half an answer: OneOCR is seldom sure of the letter that is left', () => {
    expect(troubleIn([line('ん', [20, 20, 40, 41], 0.76)], true).trouble).toBe(1);
    expect(troubleIn([line('うん', [20, 20, 40, 66], 0.95)], true).trouble).toBe(0);
  });

  it('is not a short answer, an exclamation or furigana', () => {
    expect(troubleIn([line('え', [20, 20, 44, 44])], true).trouble).toBe(0);
    expect(troubleIn([line('う…', [20, 20, 44, 80]), line('違うんだ', [50, 20, 74, 110])], true).trouble).toBe(0);
    expect(troubleIn([line('お前さんは', [204, 18, 229, 133]), line('まえ', [226, 37, 239, 65], 0.5)], true)).toEqual({ trouble: 0, letters: 5 });
  });
});
