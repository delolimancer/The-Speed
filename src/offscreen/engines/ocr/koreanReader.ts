/**
 * When to read a page with the Korean recogniser.
 *
 * PP-OCRv6 knows no Hangul: of a Korean line it returns nothing, or a character or two. The Korean model reads Hangul and
 * Latin letters, and returns no Hangul for anything else. Measured on 210 drawn lines in six languages: the share of
 * Hangul in its answers was 1 for Korean and 0 for Japanese, Chinese, English, Vietnamese and Russian. So a page the
 * usual model cannot read is tried with the Korean one, and nobody has to choose a language.
 */
export interface ReadLine { text: string; confidence: number }

/** A line is unread when it gives fewer letters than this share of the room it takes; a letter is about as wide as high. */
const MIN_LETTERS_PER_SQUARE = 0.25;
const MIN_CONFIDENCE = 0.5;
/** Shorter lines say little about a page: a sound effect or a page number. */
const TELLING_SQUARES = 2;
/** Share of the telling lines that must be unread before the Korean model is tried. */
const UNREAD_SHARE = 0.5;
/** Room for this many letters must be unread: two or three huge ones are a sound effect in any language. */
const MIN_UNREAD_SQUARES = 4;
const MIN_HANGUL_SHARE = 0.5;
const MIN_HANGUL_CONFIDENCE = 0.75;
/** Lines read to find out whether a page is Korean. */
export const PROBE_LINES = 3;

const HANGUL = /[\uac00-\ud7a3]/g;
const LETTER = /[\p{L}\p{N}]/gu;
const count = (text: string, pattern: RegExp): number => text.match(pattern)?.length ?? 0;

/** How many letters fit into a line. */
export function squaresOf(polygon: { x: number; y: number }[]): number {
  const side = (a: number, b: number): number => Math.hypot(polygon[a].x - polygon[b].x, polygon[a].y - polygon[b].y);
  const [w, h] = [Math.max(side(0, 1), side(2, 3)), Math.max(side(0, 3), side(1, 2))];
  return Math.max(w, h) / Math.max(1, Math.min(w, h));
}

export const isUnread = (line: ReadLine, squares: number): boolean =>
  line.confidence < MIN_CONFIDENCE || count(line.text, LETTER) < MIN_LETTERS_PER_SQUARE * squares;

export const isHangul = (line: ReadLine): boolean => {
  const hangul = count(line.text, HANGUL);
  return hangul > 0 && hangul >= MIN_HANGUL_SHARE * count(line.text, LETTER) && line.confidence >= MIN_HANGUL_CONFIDENCE;
};

/**
 * The lines to try with the Korean model, the longest first, when the usual one could not read most of a page.
 *
 * @returns Indices, or none when the page was read.
 */
export function linesToProbe(lines: ReadLine[], squares: number[]): number[] {
  const telling = squares.flatMap((n, i) => (n >= TELLING_SQUARES ? [i] : []));
  const unread = telling.filter((i) => isUnread(lines[i], squares[i]));
  const room = unread.reduce((sum, i) => sum + squares[i], 0);
  if (room < MIN_UNREAD_SQUARES || unread.length < UNREAD_SHARE * telling.length) return [];
  return unread.sort((a, b) => squares[b] - squares[a]).slice(0, PROBE_LINES);
}

/** Whether the lines tried are Korean: most of them, so that one odd sound effect does not decide. */
export const areKorean = (probed: ReadLine[]): boolean => probed.length > 0 && probed.filter(isHangul).length > probed.length / 2;

const MIN_CLEAR_LETTERS = 2;
const MIN_CLEAR_CONFIDENCE = 0.8;
/** Whether the usual model is sure of a line. On a Korean page it makes single Chinese characters out of sound effects. */
export const isClear = (line: ReadLine): boolean => line.confidence >= MIN_CLEAR_CONFIDENCE && count(line.text, LETTER) >= MIN_CLEAR_LETTERS;

/**
 * What a line of a Korean page says.
 *
 * @param korean - The line as the Korean model reads it.
 * @param usual - The line as the usual model reads it, when it was asked.
 * @param squares - How many letters fit into it.
 */
export function settle(korean: ReadLine, usual: ReadLine | undefined, squares: number): ReadLine {
  if (isHangul(korean)) return korean;
  if (usual && isClear(usual)) return usual;
  return isUnread(korean, squares) ? { text: '', confidence: 0 } : korean;
}
