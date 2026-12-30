import { describe, expect, it } from 'vitest';
import { areColumnsOfOneText, isScrap, isSentence, isWorthReading } from './looseText';

const line = (text: string, w: number, h: number, score = 0.97) => ({ text, score, box: { x: 0, y: 0, w, h } });
const japanese = (l: ReturnType<typeof line>, speech = 26) => isWorthReading(l, speech, 822, true);
const english = (l: ReturnType<typeof line>, speech = 22) => isWorthReading(l, speech, 1100, false);

describe('text outside every region', () => {
  // Lines of real pages, with their boxes and how sure OneOCR was of them.
  it('is translated when it says something', () => {
    for (const l of [line('「明日も晴れると信じてはいけない」', 517, 43), line('全て', 37, 85, 0.99), line('アナタは', 38, 184, 0.99),
      line('夏は暑いから冬がいい', 231, 28, 0.99), line('データ量がすごいな', 42, 348, 0.92), line('カメラ3号', 297, 44, 0.99)]) expect(japanese(l), l.text).toBe(true);
    for (const l of [line('TWO DAYS LATER', 160, 24), line('SORRY ...', 86, 22), line('THE NIGHT BEFORE', 200, 26)]) expect(english(l), l.text).toBe(true);
  });

  it('stays as drawn when it is a sound effect', () => {
    for (const l of [line('トクン', 96, 44), line('ドワン', 77, 30), line('ゴゴゴゴゴゴゴ', 40, 260), line('ザッ', 30, 50), line('もぐもぐもぐもぐ', 30, 200)]) expect(japanese(l), l.text).toBe(false);
    for (const l of [line('KRK', 61, 46), line('THUD', 126, 40), line('BANG', 80, 26), line('GH ...', 47, 20), line('ZSH', 69, 25)]) expect(english(l), l.text).toBe(false);
  });

  it('stays as drawn when it was read badly, or only in part', () => {
    for (const l of [line('お食部下', 33, 200, 0.67), line('執局', 35, 82, 0.43), line('猫台', 47, 33, 0.89), line('時間5', 26, 52, 0.95)]) expect(japanese(l), l.text).toBe(false);
  });

  it('stays as drawn when it is a title, or Latin letters on a Japanese page', () => {
    for (const l of [line('新装開店', 324, 105), line('夜空に光る星', 89, 422), line('NATSU NO OWARI NI', 300, 30)]) expect(japanese(l), l.text).toBe(false);
  });
});

describe('scraps of the drawing on a Japanese page', () => {
  // As on a page with English handwriting behind Japanese narration.
  it('are Latin words and sideways lines that could hardly be read', () => {
    for (const l of [line('gote shalla', 172, 40, 0.97), line('written within', 261, 60, 0.9), line('時詳,死', 108, 28, 0.6)]) expect(isScrap(l, true), l.text).toBe(true);
  });

  it('are not narration, short words and numbers, or horizontal captions read well', () => {
    for (const l of [line('その通りになる', 30, 190, 0.7), line('OK!!', 60, 30, 0.9), line('17', 30, 24, 0.9), line('第三隊の総合本部', 200, 28, 0.97)]) expect(isScrap(l, true), l.text).toBe(false);
    expect(isScrap(line('時詳,死', 108, 28, 0.6), false)).toBe(false);
  });
});

describe('columns outside every region', () => {
  it('belong together side by side', () => {
    expect(areColumnsOfOneText({ x: 100, y: 50, w: 26, h: 180 }, { x: 130, y: 52, w: 25, h: 140 })).toBe(true);
    expect(areColumnsOfOneText({ x: 100, y: 50, w: 26, h: 180 }, { x: 170, y: 52, w: 25, h: 140 })).toBe(false);
    expect(areColumnsOfOneText({ x: 100, y: 50, w: 26, h: 80 }, { x: 130, y: 122, w: 25, h: 140 })).toBe(false);
    expect(areColumnsOfOneText({ x: 100, y: 50, w: 180, h: 26 }, { x: 130, y: 52, w: 25, h: 140 })).toBe(false);
  });

  it('are a sentence, or sound effects', () => {
    expect(isSentence([{ text: '迷信', score: 0.93 }, { text: '深すぎだ', score: 0.9 }])).toBe(true);
    expect(isSentence([{ text: 'ゴゴゴ', score: 0.99 }, { text: 'ドドド', score: 0.99 }])).toBe(false);
    expect(isSentence([{ text: 'ご理解の上', score: 0.74 }, { text: 'お食部下', score: 0.67 }])).toBe(false);
  });
});
