import { describe, expect, it } from 'vitest';
import { isBlurredFurigana, isFurigana } from './furigana';

const box = (x0: number, y0: number, x1: number, y1: number) => ({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });

describe('furigana', () => {
  // Boxes as OneOCR returned them.
  it('are the small kana beside a word', () => {
    expect(isFurigana('まえ', box(226, 37, 239, 65), 'お前さんは', box(204, 18, 229, 133))).toBe(true);
    expect(isFurigana('たいへ', box(190, 22, 205, 66), '大変じゃろうが', box(167, 16, 193, 181))).toBe(true);
    expect(isFurigana('おれ', box(103, 47, 120, 76), '俺のも', box(85, 46, 108, 119))).toBe(true);
    expect(isFurigana('にほん', box(100, 84, 150, 98), '日本語です', box(100, 100, 240, 128))).toBe(true); // above horizontal text
  });

  it('may be read a little wide, or with a mark', () => {
    expect(isFurigana('せんかい', box(120, 20, 136, 63), '開かれた世界は広い', box(97, 0, 118, 162))).toBe(true);
    expect(isFurigana('さいご', box(120, 2, 133, 49), '最後の手紙から', box(98, 0, 118, 133))).toBe(true);
    expect(isFurigana('どうげつ!きろっ', box(125, 30, 142, 130), 'ここに同年同月の記録が', box(100, 0, 127, 244))).toBe(true);
  });

  it('may lie in the box of the word, when that was drawn around both', () => {
    expect(isFurigana('まえ', box(78, 596, 95, 632), '誰だお前?', box(60, 534, 84, 648))).toBe(true);
    expect(isFurigana('さいだい', box(690, 700, 713, 754), '「一年における最大のイベント', box(672, 640, 714, 957))).toBe(true);
    expect(isFurigana('や ろうども!!!', box(321, 354, 338, 426), 'いくぞ野郎共', box(302, 288, 330, 445))).toBe(true);
    expect(isFurigana('.お', { x: 623, y: 250, w: 19, h: 14 }, 'ぼくの家は山奥の村に', { x: 605, y: 136, w: 22, h: 220 })).toBe(true);
    expect(isFurigana('くっ!', box(89, 736, 114, 802), 'もう来やがったか', box(64, 736, 91, 942))).toBe(false); // the next column
  });

  it('may be too small to be read at all', () => {
    expect(isBlurredFurigana(box(120, 20, 133, 63), '明日の中間テスト', box(98, 0, 118, 162))).toBe(true);
    expect(isBlurredFurigana(box(120, 20, 138, 63), '明日の中間テスト', box(98, 0, 118, 162))).toBe(false); // as large as the text
    expect(isBlurredFurigana(box(150, 20, 163, 63), '明日の中間テスト', box(98, 0, 118, 162))).toBe(false);
  });

  it('are not the next column of a speech', () => {
    expect(isFurigana('うるさい', box(52, 46, 77, 140), '好きに', box(24, 49, 46, 139))).toBe(false); // as large as the text
    expect(isFurigana('まえ', box(260, 37, 273, 65), 'お前さんは', box(204, 18, 229, 133))).toBe(false); // too far away
    expect(isFurigana('はい', box(226, 150, 239, 178), 'お前さんは', box(204, 18, 229, 133))).toBe(false); // below its end
  });

  it('need a kanji to belong to, and are kana', () => {
    expect(isFurigana('まえ', box(226, 37, 239, 65), 'おまえさんは', box(204, 18, 229, 133))).toBe(false);
    expect(isFurigana('前', box(226, 37, 239, 51), 'お前さんは', box(204, 18, 229, 133))).toBe(false);
  });
});
