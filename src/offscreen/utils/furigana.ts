/**
 * Furigana: the small kana beside a kanji that say how it is read.
 *
 * The recogniser returns them as lines of their own. Taken for speech they get into the sentence ("captain captain") or
 * are translated beside it ("TIME"), so they are left out; their ink goes when the word they belong to is erased.
 */
type Box = { x: number; y: number; w: number; h: number };

const KANA_ONLY = /^[\u3040-\u30ff\s.\-\u2025\u00b7!?\u3001\u3002]+$/;
const KANJI = /[\u3400-\u9fff\u3005]/;
/**
 * Furigana are set at half size; the boxes around them are a little wider than that. Two or three kana stand beside one
 * kanji, so they also follow each other faster than the letters of the text: [size, pitch] at most, one pair must hold.
 */
const LIMITS = [[0.6, Infinity], [0.7, 0.88], [0.82, 0.75], [0.9, 0.5]];
/** The same for a line whose box reaches into that of the word, as no two columns of a text do. */
const LIMITS_OVERLAPPING = [[0.6, Infinity], [0.82, 0.9], [0.9, 0.5]];
const OVERLAPPING = -0.12;

const lettersOf = (text: string): number => Math.max(1, Array.from(text.replace(/\s/g, '')).length);

/**
 * Whether a line OneOCR is not sure of is furigana it could not read: signs of all kinds where small kana stand.
 *
 * @param box - The small line's box.
 * @param baseText - The line it may belong to.
 * @param base - That line's box.
 */
export const isBlurredFurigana = (box: Box, baseText: string, base: Box): boolean =>
  Math.min(box.w, box.h) <= 0.7 * Math.min(base.w, base.h) && isFurigana(BLURRED, box, baseText, base);
/** Stands for furigana nobody could read; what they say does not matter, they are left out. */
export const BLURRED = '\u3075\u308a\u304c\u306a';

/**
 * Whether a line is the reading of a word in another line.
 *
 * @param text - What the small line says.
 * @param box - Its box.
 * @param baseText - The line it may belong to.
 * @param base - That line's box.
 */
export function isFurigana(text: string, box: Box, baseText: string, base: Box): boolean {
  if (!KANA_ONLY.test(text.trim()) || !KANJI.test(baseText)) return false;
  // Upright text has them on its right, horizontal text above. A single kanji may be either.
  const fits = (size: number, small: number, away: number, before: number, after: number, pitch: number): boolean =>
    // Beside the word, or in the outer half of its box when that was drawn around both.
    away + (size + small) / 2 > 0.15 * size && away < 0.4 * size && before > -0.6 * size && after > -0.6 * size
    && (away < OVERLAPPING * size ? LIMITS_OVERLAPPING : LIMITS).some(([maxSize, maxPitch]) => small <= maxSize * size && pitch <= maxPitch);
  const letters = lettersOf(text);
  const baseLetters = lettersOf(baseText);
  if (base.h >= 0.9 * base.w && fits(base.w, box.w, box.x - (base.x + base.w), box.y - base.y,
    base.y + base.h - (box.y + box.h), (box.h / letters) / (base.h / baseLetters))) return true;
  return base.w >= 0.9 * base.h && fits(base.h, box.h, base.y - (box.y + box.h), box.x - base.x,
    base.x + base.w - (box.x + box.w), (box.w / letters) / (base.w / baseLetters));
}
