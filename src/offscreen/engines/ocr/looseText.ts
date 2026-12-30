/**
 * Text outside every region the layout model found.
 *
 * That model (YOLO26s) knows balloons and the text in them; captions, narration and thoughts written on the drawing get
 * no region, and neither do sound effects. Sound effects stay as drawn, everything else has to be translated. What tells
 * them apart is the text itself: sound effects are short and written in one kana script, or a single word in Latin
 * letters; a sentence has kanji, mixes the scripts or has several words.
 */
import type { OcrBox } from './BaseOcrEngine';

export interface LooseLine { text: string; score: number; box: OcrBox }

const KANJI = /[\u3400-\u9fff\u3005]/gu;
const HIRAGANA = /[\u3041-\u309f]/gu;
const KATAKANA = /[\u30a1-\u30fa]/gu;
const HANGUL = /[\uac00-\ud7a3]/gu;
const LATIN_WORD = /\p{Script=Latin}{2,}/gu;
const count = (text: string, pattern: RegExp): number => text.match(pattern)?.length ?? 0;
/** Letters of the scripts whose signs are as wide as high. */
export const squareLetters = (text: string): number => count(text, KANJI) + count(text, HIRAGANA) + count(text, KATAKANA) + count(text, HANGUL);

const MIN_SCORE = 0.8;
/** Two or three kanji may be a sign in the drawing read wrong; only a sure reading counts. */
const SURE_SCORE = 0.93;
/** Letters this many times as large as those of the speeches are a title or a sound effect. */
const MAX_SIZE = 2;
/** Up to this share of the page's width letters are never too large; a page may have no speech to compare with. */
const MAX_SIZE_ON_PAGE = 0.055;

/** How large the letters of a line are. */
export function letterSize({ text, box }: LooseLine): number {
  const thin = Math.min(box.w, box.h);
  // A box around slanted text is much thicker than its letters.
  const letters = squareLetters(text);
  return letters >= 2 ? Math.min(thin, 1.4 * Math.max(box.w, box.h) / letters) : thin;
}

/**
 * Whether a line outside every region is something to read.
 *
 * @param line - The line.
 * @param speechSize - Usual size of the letters in the page's speeches, 0 without any.
 * @param pageWidth - Width of the page.
 * @param isSquare - Whether the page is written in Japanese, Chinese or Korean: Latin letters on it are decoration.
 */
export function isWorthReading(line: LooseLine, speechSize: number, pageWidth: number, isSquare: boolean): boolean {
  const { text, score } = line;
  if (score < MIN_SCORE) return false;
  const size = letterSize(line);
  if (size > Math.max(MAX_SIZE * speechSize, MAX_SIZE_ON_PAGE * pageWidth)) return false;
  const letters = squareLetters(text);
  if (letters > 0) {
    if (count(text, HANGUL) >= 4) return true;
    const kanji = count(text, KANJI);
    const hiragana = count(text, HIRAGANA);
    const katakana = count(text, KATAKANA);
    // Next to other signs two or three letters are a piece of something that was not read.
    if (kanji > 0) return letters >= 4 || (letters >= 2 && score >= SURE_SCORE && !/[\p{Script=Latin}\p{N}]/u.test(text));
    if (new Set(text.match(/[\u3041-\u30fa]/gu)).size < 4) return false; // the same sound again and again
    return letters >= 7 || (hiragana > 0 && katakana > 0 && letters >= 4) || (hiragana >= 5 && score >= SURE_SCORE);
  }
  if (isSquare) return false;
  const words = text.match(LATIN_WORD) ?? [];
  const inWords = words.join('').length;
  if (words.length >= 3) return inWords >= 8;
  const isSmall = speechSize > 0 && size <= 1.3 * speechSize;
  if (words.length === 2) return isSmall && inWords >= 6;
  // One word: speech trails off ("SORRY ..."), sound effects do not.
  return words.length === 1 && isSmall && inWords >= 3 && score >= SURE_SCORE && /[aeiouy]/i.test(text) && /(\.\s?\.|\u2026|,)\s*$/.test(text);
}

/** Lines read worse than this, across the direction of the page, are scraps of the drawing. */
const SCRAP_SCORE = 0.85;

/**
 * Whether a line outside the balloons of a Japanese or Chinese page belongs to the drawing, also inside a region: words in
 * Latin letters are decoration, and lines across upright text that could hardly be read are lettering seen through other
 * lettering. Translated, both came out as large nonsense over the picture.
 */
export function isScrap({ text, score, box }: LooseLine, isUpright: boolean): boolean {
  return squareLetters(text) === 0 ? count(text, /\p{Script=Latin}/gu) >= 4 : isUpright && box.w > box.h && score < SCRAP_SCORE;
}

/** Columns of upright text next to each other, outside every region: narration or a thought written on the drawing. */
export function areColumnsOfOneText(a: OcrBox, b: OcrBox): boolean {
  if (a.h < 1.5 * a.w || b.h < 1.5 * b.w) return false;
  const size = Math.min(a.w, b.w);
  if (Math.max(a.w, b.w) > 1.6 * size) return false;
  const gap = Math.max(a.x, b.x) - Math.min(a.x + a.w, b.x + b.w);
  const beside = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return gap > -0.4 * size && gap < 0.9 * size && beside >= 0.4 * Math.min(a.h, b.h);
}

/** Whether columns together say something, and were read well: sound effects are kana of one script. */
export function isSentence(columns: { text: string; score: number }[]): boolean {
  const text = columns.map((column) => column.text).join('');
  const letters = squareLetters(text);
  const sure = columns.reduce((sum, column) => sum + column.score * squareLetters(column.text), 0);
  return sure >= MIN_SCORE * letters && letters >= 5 && (count(text, KANJI) > 0 || count(text, HANGUL) >= 5 || (count(text, HIRAGANA) >= 3 && new Set(text.match(/[\u3041-\u30fa]/gu)).size >= 5));
}
